//! Reusable field projections.
//!
//! A [`FieldProjection`] resolves the needed columns once. You then apply it
//! to each record with `project`. Header resolution runs one time, so each
//! record pays one indexed lookup per selected field.

#[cfg(all(not(feature = "std"), not(test)))]
use alloc::boxed::Box;
#[cfg(all(not(feature = "std"), not(test)))]
use alloc::vec::Vec;
#[cfg(all(not(feature = "std"), not(test)))]
use alloc::{format, string::String};
use core::fmt;
use core::hash::{Hash, Hasher};
use core::slice;

use crate::engine::{HeaderLookup, wide_mapping};
use crate::error::{Error, ErrorKind};
use crate::span::ResolvedSource;

/// A resolved positional field projection.
///
/// ```
/// use coseva::{ByteRecord, FieldProjection};
///
/// let headers = ByteRecord::from(vec![b"city".to_vec(), b"state".to_vec(), b"pop".to_vec()]);
/// let projection = FieldProjection::from_headers(&headers, ["pop", "city"])?;
///
/// let record = ByteRecord::from(vec![b"Boston".to_vec(), b"MA".to_vec(), b"650706".to_vec()]);
/// assert_eq!(
///     record.project(&projection).collect::<Vec<_>>(),
///     [Some(&b"650706"[..]), Some(&b"Boston"[..])],
/// );
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone)]
pub struct FieldProjection {
    inline: [usize; 2],
    heap: Box<[usize]>,
    len: usize,
}

impl Default for FieldProjection {
    #[inline]
    fn default() -> Self {
        Self {
            inline: [0; 2],
            heap: Box::default(),
            len: 0,
        }
    }
}

impl PartialEq for FieldProjection {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.indices() == other.indices()
    }
}

impl Eq for FieldProjection {}

impl Hash for FieldProjection {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.indices().hash(state);
    }
}

impl FieldProjection {
    #[inline]
    fn one(first: usize) -> Self {
        Self {
            inline: [first, 0],
            heap: Box::default(),
            len: 1,
        }
    }

    #[inline]
    fn two(values: [usize; 2]) -> Self {
        Self {
            inline: values,
            heap: Box::default(),
            len: 2,
        }
    }

    #[inline]
    fn many(indices: Box<[usize]>) -> Self {
        let len = indices.len();
        Self {
            inline: [0; 2],
            heap: indices,
            len,
        }
    }
}

impl fmt::Debug for FieldProjection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FieldProjection")
            .field("indices", &self.indices())
            .finish()
    }
}

impl AsRef<[usize]> for FieldProjection {
    fn as_ref(&self) -> &[usize] {
        self.indices()
    }
}

#[cfg(feature = "serde")]
impl ::serde::Serialize for FieldProjection {
    fn serialize<S: ::serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        ::serde::Serialize::serialize(self.indices(), serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> ::serde::Deserialize<'de> for FieldProjection {
    fn deserialize<D: ::serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let indices = Vec::<usize>::deserialize(deserializer)?;
        Ok(Self::new(indices))
    }
}

impl FieldProjection {
    /// Select fields by zero-based location.
    ///
    /// ```
    /// use coseva::{ByteRecord, FieldProjection};
    ///
    /// let projection = FieldProjection::new([2, 0]);
    /// let record = ByteRecord::from(vec![b"Boston".to_vec(), b"MA".to_vec(), b"650706".to_vec()]);
    /// assert_eq!(
    ///     record.project(&projection).collect::<Vec<_>>(),
    ///     [Some(&b"650706"[..]), Some(&b"Boston"[..])],
    /// );
    /// ```
    #[must_use]
    pub fn new(indices: impl IntoIterator<Item = usize>) -> Self {
        let mut iter = indices.into_iter();
        let Some(first) = iter.next() else {
            return Self::default();
        };
        let Some(second) = iter.next() else {
            return Self::one(first);
        };
        let Some(third) = iter.next() else {
            return Self::two([first, second]);
        };
        let (lower, _) = iter.size_hint();
        let mut collected = Vec::with_capacity(lower.saturating_add(3));
        collected.push(first);
        collected.push(second);
        collected.push(third);
        collected.extend(iter);
        Self::many(collected.into_boxed_slice())
    }

    /// Resolve names against a sequence of headers.
    ///
    /// The headers can come from any byte-like sequence, so `&ByteRecord`,
    /// `&TextRecord`, and a plain array of names all work.
    ///
    /// Each requested name must occur exactly once. If duplicate headers are
    /// intentional, use positional projection.
    ///
    /// One-name and two-name projections with an exact name count scan
    /// directly without allocating.
    ///
    /// ```
    /// use coseva::{ByteRecord, FieldProjection};
    ///
    /// let headers = ["city", "state", "pop"];
    /// let projection = FieldProjection::from_headers(headers, ["pop", "city"])?;
    /// assert_eq!(projection.indices(), &[2, 0]);
    ///
    /// // A name that is not present is an error.
    /// assert!(FieldProjection::from_headers(headers, ["area"]).is_err());
    /// # Ok::<(), coseva::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error for missing or duplicate requested headers.
    pub fn from_headers<H, N>(headers: H, names: N) -> Result<Self, Error>
    where
        H: IntoIterator,
        H::Item: AsRef<[u8]>,
        N: IntoIterator,
        N::Item: AsRef<[u8]>,
    {
        let headers = headers.into_iter();
        let mut names = names.into_iter();
        if let Some(0..=2) = exact_bound(&names) {
            // A size hint is not trusted for correctness: the names actually
            // read decide the path, and the hint only chose to try this one.
            let Some(first_name) = names.next() else {
                return Ok(Self::default());
            };
            let Some(second_name) = names.next() else {
                let index = resolve_one_name(headers, first_name.as_ref())?;
                return Ok(Self::one(index));
            };
            let Some(third_name) = names.next() else {
                let indices =
                    resolve_two_names(headers, first_name.as_ref(), second_name.as_ref())?;
                return Ok(Self::two(indices));
            };
            let headers_vec: Vec<_> = headers.collect();
            let names_vec: Vec<_> = [first_name, second_name, third_name]
                .into_iter()
                .chain(names)
                .collect();
            return from_headers_bytes(&headers_vec, &names_vec);
        }

        let headers_vec: Vec<_> = headers.collect();
        let names_vec: Vec<_> = names.collect();
        from_headers_bytes(&headers_vec, &names_vec)
    }

    /// Selected source positions.
    #[must_use]
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inlining lets per-record projection loops hoist the index slice"
    )]
    pub const fn indices(&self) -> &[usize] {
        if self.len <= 2 {
            self.inline.split_at(self.len).0
        } else {
            &self.heap
        }
    }

    /// Number of selected fields.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether no fields are selected.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

fn exact_bound<I: Iterator>(iter: &I) -> Option<usize> {
    let (lower, upper) = iter.size_hint();
    (upper == Some(lower)).then_some(lower)
}

fn from_headers_bytes<H, N>(headers: &[H], names: &[N]) -> Result<FieldProjection, Error>
where
    H: AsRef<[u8]>,
    N: AsRef<[u8]>,
{
    match resolution_strategy(headers, names) {
        ResolutionStrategy::Empty => Ok(FieldProjection::default()),
        ResolutionStrategy::One => {
            let index = resolve_one_name(headers.iter(), names[0].as_ref())?;
            Ok(FieldProjection::one(index))
        }
        ResolutionStrategy::Two => {
            let indices = resolve_two_names(headers.iter(), names[0].as_ref(), names[1].as_ref())?;
            Ok(FieldProjection::two(indices))
        }
        ResolutionStrategy::Scan => Ok(FieldProjection::from_vec(resolve_names_scan(
            headers, names,
        )?)),
        ResolutionStrategy::Indexed => Ok(FieldProjection::from_vec(resolve_names_indexed(
            headers, names,
        )?)),
    }
}

impl FieldProjection {
    #[inline]
    fn from_vec(indices: Vec<usize>) -> Self {
        match indices.as_slice() {
            [] => Self::default(),
            &[first] => Self::one(first),
            &[first, second] => Self::two([first, second]),
            _ => Self::many(indices.into_boxed_slice()),
        }
    }
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "inlining length-first short header equality avoids per-header calls in wide scans"
)]
fn short_eq(left: &[u8], right: &[u8]) -> bool {
    let len = left.len();
    if len != right.len() {
        return false;
    }
    if len >= 4 {
        if len <= 8 {
            return left[len - 4..] == right[len - 4..] && left[..4] == right[..4];
        }
        if len <= 16 {
            return left[len - 8..] == right[len - 8..] && left[..8] == right[..8];
        }
        return left[len - 8..] == right[len - 8..] && left == right;
    }
    len == 0
        || (left[len - 1] == right[len - 1]
            && left[0] == right[0]
            && left[len >> 1] == right[len >> 1])
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ResolutionStrategy {
    Empty,
    One,
    Two,
    Scan,
    Indexed,
}

fn resolution_strategy<H, N>(headers: &[H], names: &[N]) -> ResolutionStrategy {
    match names.len() {
        0 => ResolutionStrategy::Empty,
        1 => ResolutionStrategy::One,
        2 => ResolutionStrategy::Two,
        _ if wide_mapping(names.len(), headers.len()) => ResolutionStrategy::Indexed,
        _ => ResolutionStrategy::Scan,
    }
}

fn resolve_one_name<H>(headers: H, name: &[u8]) -> Result<usize, Error>
where
    H: Iterator,
    H::Item: AsRef<[u8]>,
{
    let mut found = None;
    for (index, header) in headers.enumerate() {
        if short_eq(header.as_ref(), name) && found.replace(index).is_some() {
            return Err(header_error(ErrorKind::DuplicateHeader, name));
        }
    }
    found.ok_or_else(|| header_error(ErrorKind::MissingHeader, name))
}

fn resolve_two_names<H>(
    headers: H,
    first_name: &[u8],
    second_name: &[u8],
) -> Result<[usize; 2], Error>
where
    H: Iterator,
    H::Item: AsRef<[u8]>,
{
    if short_eq(first_name, second_name) {
        let index = resolve_one_name(headers, first_name)?;
        return Ok([index, index]);
    }
    let mut first = None;
    let mut second = None;
    let mut first_duplicate = false;
    let mut second_duplicate = false;
    for (index, header) in headers.enumerate() {
        let header = header.as_ref();
        if short_eq(header, first_name) {
            if first.replace(index).is_some() {
                first_duplicate = true;
            }
        } else if short_eq(header, second_name) && second.replace(index).is_some() {
            second_duplicate = true;
        }
    }

    Ok([
        resolved_name(first, first_duplicate, first_name)?,
        resolved_name(second, second_duplicate, second_name)?,
    ])
}

fn resolved_name(index: Option<usize>, duplicate: bool, name: &[u8]) -> Result<usize, Error> {
    if duplicate {
        Err(header_error(ErrorKind::DuplicateHeader, name))
    } else {
        index.ok_or_else(|| header_error(ErrorKind::MissingHeader, name))
    }
}

fn header_error(kind: ErrorKind, name: &[u8]) -> Error {
    let qualifier = match kind {
        ErrorKind::DuplicateHeader => "duplicate",
        _ => "missing",
    };
    Error::detailed(
        kind,
        format!(
            "{qualifier} projected header {:?}",
            String::from_utf8_lossy(name)
        ),
    )
}

/// Resolve each requested name by scanning the headers once per name.
///
/// Linear in `names × headers` and allocation-free, the right choice for a
/// sparse projection. Each name must occur exactly once: no match is a missing
/// header and more than one is a duplicate.
fn resolve_names_scan<H, N>(headers: &[H], names: &[N]) -> Result<Vec<usize>, Error>
where
    H: AsRef<[u8]>,
    N: AsRef<[u8]>,
{
    let mut indices = Vec::with_capacity(names.len());
    for name in names {
        let name = name.as_ref();
        let mut found = None;
        for (index, header) in headers.iter().enumerate() {
            if short_eq(header.as_ref(), name) && found.replace(index).is_some() {
                return Err(header_error(ErrorKind::DuplicateHeader, name));
            }
        }
        let first = found.ok_or_else(|| header_error(ErrorKind::MissingHeader, name))?;
        indices.push(first);
    }
    Ok(indices)
}

/// Resolve each requested name through a temporary header lookup for wide
/// projections where scanning every header per name is quadratic.
///
/// Uses a compact 8-byte-slot open-addressed table when headers fit in `u32`
/// and stay within the probe limit. Otherwise it falls back to
/// [`HeaderLookup`], which switches to a sorted index on adversarial
/// collisions or duplicates to bound worst-case time.
fn resolve_names_indexed<H, N>(headers: &[H], names: &[N]) -> Result<Vec<usize>, Error>
where
    H: AsRef<[u8]>,
    N: AsRef<[u8]>,
{
    if let Some(result) = resolve_names_indexed_compact(headers, names) {
        return result;
    }
    let name_of = |column: usize| headers[column].as_ref();
    let mut lookup = HeaderLookup::default();
    lookup.rebuild_with(headers.len(), name_of);

    let mut indices = Vec::with_capacity(names.len());
    for name in names {
        let name = name.as_ref();
        match lookup.get_with(name, name_of) {
            [] => return Err(header_error(ErrorKind::MissingHeader, name)),
            &[index] => indices.push(index),
            _ => return Err(header_error(ErrorKind::DuplicateHeader, name)),
        }
    }
    Ok(indices)
}

#[inline]
fn hash_compact_name(name: &[u8]) -> u64 {
    const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;
    let len = name.len();
    if (4..=8).contains(&len) {
        let first = u32::from_le_bytes([name[0], name[1], name[2], name[3]]);
        let last = u32::from_le_bytes([name[len - 4], name[len - 3], name[len - 2], name[len - 1]]);
        let word = u64::from(first) | (u64::from(last) << 32);
        return (word ^ (len as u64)).wrapping_mul(SEED);
    }
    crate::engine::hash_header_name(name)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "columns < u32::MAX is verified before building the compact table"
)]
fn resolve_names_indexed_compact<H, N>(
    headers: &[H],
    names: &[N],
) -> Option<Result<Vec<usize>, Error>>
where
    H: AsRef<[u8]>,
    N: AsRef<[u8]>,
{
    const PROBE_LIMIT: usize = 64;

    let columns = headers.len();
    if columns == 0 || columns >= u32::MAX as usize {
        return None;
    }
    let cap = (2 * columns).next_power_of_two();
    let mask = cap - 1;
    let shift = u64::BITS - cap.trailing_zeros();
    let mut slots = alloc::vec![(0_u32, 0_u32); cap];

    for (column, header) in headers.iter().enumerate() {
        let name = header.as_ref();
        let hash = hash_compact_name(name);
        let key = (hash as u32) | 1;
        let mut slot = (hash >> shift) as usize;
        let mut inserted = false;
        for _ in 0..PROBE_LIMIT {
            let entry = &mut slots[slot];
            if entry.0 == 0 {
                *entry = (key, column as u32);
                inserted = true;
                break;
            }
            if entry.0 == key && short_eq(headers[entry.1 as usize].as_ref(), name) {
                return None;
            }
            slot = (slot + 1) & mask;
        }
        if !inserted {
            return None;
        }
    }

    let mut indices = Vec::with_capacity(names.len());
    for name in names {
        let name = name.as_ref();
        let hash = hash_compact_name(name);
        let key = (hash as u32) | 1;
        let mut slot = (hash >> shift) as usize;
        let mut resolved = None;
        for _ in 0..PROBE_LIMIT {
            let (stored, column) = slots[slot];
            if stored == 0 {
                break;
            }
            if stored == key && short_eq(headers[column as usize].as_ref(), name) {
                resolved = Some(column as usize);
                break;
            }
            slot = (slot + 1) & mask;
        }
        match resolved {
            Some(index) => indices.push(index),
            None => return Some(Err(header_error(ErrorKind::MissingHeader, name))),
        }
    }
    Some(Ok(indices))
}

#[derive(Clone, Debug)]
enum ProjectionCursor<'projection> {
    Inline { a: usize, b: usize, rem: u8 },
    Slice(slice::Iter<'projection, usize>),
}

impl ProjectionCursor<'_> {
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inlining lets callers unswitch and unroll 2-column projections"
    )]
    fn next(&mut self) -> Option<usize> {
        match *self {
            Self::Inline {
                ref mut a,
                b,
                ref mut rem,
            } => {
                if *rem == 0 {
                    return None;
                }
                let index = *a;
                *a = b;
                *rem -= 1;
                Some(index)
            }
            Self::Slice(ref mut iter) => iter.next().copied(),
        }
    }

    #[inline]
    fn next_back(&mut self) -> Option<usize> {
        match *self {
            Self::Inline {
                a,
                ref mut b,
                ref mut rem,
            } => match *rem {
                0 => None,
                1 => {
                    *rem = 0;
                    Some(a)
                }
                _ => {
                    *rem = 1;
                    Some(*b)
                }
            },
            Self::Slice(ref mut iter) => iter.next_back().copied(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match *self {
            Self::Inline { rem, .. } => usize::from(rem),
            Self::Slice(ref iter) => iter.len(),
        }
    }
}

impl FieldProjection {
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inlining exposes the 2-column inline cursor for loop unswitching"
    )]
    fn cursor(&self) -> ProjectionCursor<'_> {
        if self.len == 2 {
            ProjectionCursor::Inline {
                a: self.inline[0],
                b: self.inline[1],
                rem: 2,
            }
        } else {
            ProjectionCursor::Slice(self.indices().iter())
        }
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inlining keeps ProjectedFields small enough for callers to inline"
    )]
    fn iter_indices(&self) -> slice::Iter<'_, usize> {
        if self.len == 2 {
            self.inline.iter()
        } else {
            self.indices().iter()
        }
    }
}

/// Iterator over the byte fields selected by a [`FieldProjection`].
///
/// Yields one item per selected position, in projection order. A position past
/// the end of the record yields `None`, so short records never silently shift
/// the remaining fields.
/// For a worked example, see [`FieldProjection`].
#[derive(Clone, Debug)]
pub struct ProjectedFields<'projection, 'record> {
    indices: slice::Iter<'projection, usize>,
    source: ResolvedSource<'record>,
}

impl<'projection, 'record> ProjectedFields<'projection, 'record> {
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inlining lets callers hoist projection indices and fold the source variant"
    )]
    pub(crate) fn new(
        projection: &'projection FieldProjection,
        source: ResolvedSource<'record>,
    ) -> Self {
        Self {
            indices: projection.iter_indices(),
            source,
        }
    }
}

impl<'record> Iterator for ProjectedFields<'_, 'record> {
    type Item = Option<&'record [u8]>;

    // gamma::skip(fn_value.some, reason = "returning a value without consuming an index made collection unbounded and exceeded the memory limit")
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inlining lets per-record consumers fold the source variant"
    )]
    fn next(&mut self) -> Option<Self::Item> {
        let &index = self.indices.next()?;
        Some(self.source.get(index))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.indices.size_hint()
    }
}

impl DoubleEndedIterator for ProjectedFields<'_, '_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        let &index = self.indices.next_back()?;
        Some(self.source.get(index))
    }
}

impl ExactSizeIterator for ProjectedFields<'_, '_> {}

/// Iterator over the string fields selected by a [`FieldProjection`].
///
/// Yields one item per selected position, in projection order. A position past
/// the end of the record yields `None`, so short records never silently shift
/// the remaining fields.
/// For a worked example, see [`FieldProjection`].
#[derive(Clone, Debug)]
pub struct ProjectedTextFields<'projection, 'record> {
    indices: ProjectionCursor<'projection>,
    fields: coseva_unsafe::storage::Utf8FieldsRef<'record>,
}

impl<'projection, 'record> ProjectedTextFields<'projection, 'record> {
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inlining lets callers hoist projection indices out of per-record loops"
    )]
    pub(crate) fn new(
        projection: &'projection FieldProjection,
        record: &'record crate::text_record::TextRecord,
    ) -> Self {
        Self {
            indices: projection.cursor(),
            fields: record.fields_ref(),
        }
    }
}

impl<'record> Iterator for ProjectedTextFields<'_, 'record> {
    type Item = Option<&'record str>;

    // gamma::skip(fn_value.some, reason = "returning a value without consuming an index made collection unbounded and exceeded the memory limit")
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "inlining eliminates per-field iterator call overhead"
    )]
    fn next(&mut self) -> Option<Self::Item> {
        let index = self.indices.next()?;
        Some(self.fields.get(index))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.indices.len();
        (len, Some(len))
    }
}

impl DoubleEndedIterator for ProjectedTextFields<'_, '_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        let index = self.indices.next_back()?;
        Some(self.fields.get(index))
    }
}

impl ExactSizeIterator for ProjectedTextFields<'_, '_> {}

#[cfg_attr(coverage_nightly, coverage(off))]
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collected_name_resolution_preserves_sparse_and_indexed_positions() {
        let headers = ["a", "b", "c"];
        for (names, indices) in [
            (vec![], vec![]),
            (vec!["c"], vec![2]),
            (vec!["c", "a"], vec![2, 0]),
            (vec!["c", "b", "a"], vec![2, 1, 0]),
        ] {
            let projection = from_headers_bytes(&headers, &names).expect("known names");
            assert_eq!(projection.indices(), indices);
        }
        let owned: Vec<_> = (0..128).map(|column| format!("column{column}")).collect();
        let headers: Vec<_> = owned.iter().map(String::as_str).collect();
        let names = [headers[96], headers[0], headers[64], headers[32]];
        let projection = from_headers_bytes(&headers, &names).expect("indexed name lookup");
        assert_eq!(projection.indices(), [96, 0, 64, 32]);
    }

    #[test]
    fn resolution_strategy_holds_each_exact_width_boundary() {
        let strategy = |header_count: usize, name_count: usize| {
            let headers = vec![b"header".as_slice(); header_count];
            let names = vec![b"name".as_slice(); name_count];
            resolution_strategy(&headers, &names)
        };
        assert_eq!(strategy(2, 0), ResolutionStrategy::Empty);
        assert_eq!(strategy(1_024, 1), ResolutionStrategy::One);
        assert_eq!(strategy(1_025, 1), ResolutionStrategy::One);
        assert_eq!(strategy(512, 2), ResolutionStrategy::Two);
        assert_eq!(strategy(513, 2), ResolutionStrategy::Two);
        assert_eq!(strategy(200, 3), ResolutionStrategy::Scan);
        assert_eq!(strategy(96, 4), ResolutionStrategy::Scan);
        assert_eq!(strategy(97, 4), ResolutionStrategy::Indexed);
    }
}
