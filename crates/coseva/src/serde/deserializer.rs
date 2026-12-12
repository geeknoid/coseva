use std::sync::atomic::AtomicU64;
use std::{any, fmt, mem, slice, str};

use serde::de::{self, IntoDeserializer as _, value};

use super::struct_cache::{StructCache, next_wanted_column};
use super::{parse_error, utf8_error};
use crate::error::{Error, ErrorKind};
use crate::field_ends::EndpointNullFlags;
use crate::from_bytes::{
    parse_f32, parse_f64, parse_i8, parse_i16, parse_i32, parse_i64, parse_i128, parse_u8,
    parse_u16, parse_u32, parse_u64, parse_u128,
};
use crate::record::SpanNullFlags;

/// Source of per-field explicit-NULL flags.
pub(super) trait NullSource {
    fn next_null(&mut self) -> bool;
    fn nth_null(&mut self, n: usize) -> bool;
    fn peek_null(&self) -> bool;
}

/// Zero-sized NULL source for ordinary CSV records with no explicit NULLs.
#[derive(Clone, Copy)]
pub(super) struct NoNulls;

impl NullSource for NoNulls {
    #[inline]
    fn next_null(&mut self) -> bool {
        false
    }

    #[inline]
    fn nth_null(&mut self, _n: usize) -> bool {
        false
    }

    #[inline]
    fn peek_null(&self) -> bool {
        false
    }
}

/// Explicit-NULL flag source paired with a field-byte iterator.
///
/// `Endpoints` and `Spans` supply real flags from a NULL-aware
/// [`ByteRecord`] or [`Record`]. The deserializer uses them to distinguish an
/// explicit NULL from a present-but-empty field.
pub(super) enum FieldNulls<'de> {
    #[cfg(test)]
    Disabled,
    Endpoints(EndpointNullFlags<'de>),
    Spans(SpanNullFlags<'de>),
}

#[cfg(test)]
impl FieldNulls<'_> {
    #[inline]
    fn next(&mut self) -> bool {
        self.next_null()
    }

    #[inline]
    fn peek(&self) -> bool {
        self.peek_null()
    }
}

impl NullSource for FieldNulls<'_> {
    #[inline]
    fn next_null(&mut self) -> bool {
        match self {
            #[cfg(test)]
            Self::Disabled => false,
            Self::Endpoints(flags) => flags.next().unwrap_or_default(),
            Self::Spans(flags) => flags.next().unwrap_or_default(),
        }
    }

    #[inline]
    fn nth_null(&mut self, n: usize) -> bool {
        match self {
            #[cfg(test)]
            Self::Disabled => false,
            Self::Endpoints(flags) => flags.nth(n).unwrap_or_default(),
            Self::Spans(flags) => flags.nth(n).unwrap_or_default(),
        }
    }

    /// Whether the next field is an explicit NULL, without consuming it.
    ///
    /// Both flag iterators are cheap `slice::Iter` wrappers, so cloning one to
    /// look ahead costs nothing and keeps the real iterator untouched.
    #[inline]
    fn peek_null(&self) -> bool {
        match self {
            #[cfg(test)]
            Self::Disabled => false,
            Self::Endpoints(flags) => flags.clone().next().unwrap_or_default(),
            Self::Spans(flags) => flags.clone().next().unwrap_or_default(),
        }
    }
}

/// Field-byte iterator paired with its explicit-NULL flags.
///
/// Yields `(bytes, is_null)` so downstream field deserializers can preserve
/// the distinction between an explicit NULL and a present, empty field
/// without allocating.
struct NullableFields<F, N> {
    fields: F,
    nulls: N,
}

impl<'de, F, N> Iterator for NullableFields<F, N>
where
    F: Iterator<Item = &'de [u8]>,
    N: NullSource,
{
    type Item = (&'de [u8], bool);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let bytes = self.fields.next()?;
        Some((bytes, self.nulls.next_null()))
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let bytes = self.fields.nth(n)?;
        Some((bytes, self.nulls.nth_null(n)))
    }

    // Pairing each field with its NULL flag does not change how many items
    // remain, so the inner iterator's hint carries over unchanged. Serde reaches
    // this through `ExactSizeIterator::len`, whose default implementation
    // asserts the hint is exact and panics otherwise.
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.fields.size_hint()
    }
}

impl<'de, F, N> ExactSizeIterator for NullableFields<F, N>
where
    F: ExactSizeIterator<Item = &'de [u8]>,
    N: NullSource,
{
}

/// How record fields line up with the CSV header columns.
#[derive(Clone, Copy)]
pub(crate) enum HeaderView<'de> {
    /// The record holds every CSV column.
    Full(&'de StructCache),
}

/// Record-level Serde deserializer.
pub(super) struct CsvDeserializer<'de, F, N = NoNulls> {
    fields: NullableFields<F, N>,
    headers: Option<HeaderView<'de>>,
    /// Name of the type being read, used as part of the key for the learned
    /// skip-set of a struct.
    target: &'static str,
}

impl<'de, F> CsvDeserializer<'de, F, NoNulls> {
    /// Create a record-level deserializer without per-field NULL flags.
    #[inline]
    pub(super) const fn new(fields: F, headers: Option<HeaderView<'de>>) -> Self {
        Self {
            fields: NullableFields {
                fields,
                nulls: NoNulls,
            },
            headers,
            target: "",
        }
    }
}

impl<'de, F, N> CsvDeserializer<'de, F, N> {
    /// Create a record-level deserializer with explicit per-field NULL flags.
    #[inline]
    pub(super) const fn new_null_aware(
        fields: F,
        nulls: N,
        headers: Option<HeaderView<'de>>,
    ) -> Self {
        Self {
            fields: NullableFields { fields, nulls },
            headers,
            target: "",
        }
    }

    /// Name `T` as the type being read.
    ///
    /// Types that share a visitor and a struct name differ only here. For
    /// example, one hand-written visitor can serve both a lax and a strict type
    /// via a flag it holds.
    #[inline]
    pub(super) fn for_target<T: ?Sized>(mut self) -> Self {
        self.target = any::type_name::<T>();
        self
    }

    /// Return the single field of a one-field record. Returns
    /// [`ErrorKind::FieldCountMismatch`] at the second field when there are
    /// more, just like a one-element tuple.
    fn only_field(mut self) -> Result<FieldDeserializer<'de, NoObserver>, Error>
    where
        F: ExactSizeIterator<Item = &'de [u8]>,
        N: NullSource,
    {
        let actual = self.fields.len();
        if actual > 1 {
            return Err(Error::field(
                ErrorKind::FieldCountMismatch {
                    expected: 1,
                    actual,
                },
                1,
                None,
            ));
        }
        Ok(match self.fields.next() {
            Some((bytes, null)) => FieldDeserializer::present(
                bytes,
                // #[gamma::skip(bool_expr.negate, tag = "equivalent", reason = "only_field feeds scalar and enum methods, none of which reads the NULL flag; record-level deserialize_option handles NULL before this helper")]
                null,
            ),
            None => FieldDeserializer::missing(),
        })
    }
}

/// Forward a method that only takes `visitor` to the only field of the record.
macro_rules! forward_scalar_to_only {
    ($($method:ident)*) => {
        $(
            fn $method<V: de::Visitor<'de>>(self, visitor: V)
                -> Result<V::Value, Error>
            {
                self.only_field()?.$method(visitor)
            }
        )*
    };
}

impl<'de, F, N> de::Deserializer<'de> for CsvDeserializer<'de, F, N>
where
    F: ExactSizeIterator<Item = &'de [u8]>,
    N: NullSource,
{
    type Error = Error;

    /// With headers, the record is a map keyed by header, like
    /// [`deserialize_map`](de::Deserializer::deserialize_map). Untagged and
    /// internally tagged enums reach their fields through this path. Without
    /// headers, it is a sequence of every field.
    fn deserialize_any<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.headers {
            Some(HeaderView::Full(cache)) => {
                reject_repeated_header(cache)?;
                visitor.visit_map(MapDeserializer::full(cache, self.fields, false))
            }
            None => visit_every_field(self.fields, visitor),
        }
    }

    forward_scalar_to_only!(
        deserialize_bool
        deserialize_i8
        deserialize_i16
        deserialize_i32
        deserialize_i64
        deserialize_i128
        deserialize_u8
        deserialize_u16
        deserialize_u32
        deserialize_u64
        deserialize_u128
        deserialize_f32
        deserialize_f64
        deserialize_char
        deserialize_str
        deserialize_string
        deserialize_bytes
        deserialize_byte_buf
        deserialize_identifier
    );

    /// A record with no fields deserializes as `None`.
    ///
    /// A single-field record *is* the value being described, so an explicit
    /// NULL in that field makes the whole record `None`. This matches the
    /// field-level rule. Wider records are always `Some` because the value
    /// spans them and no single field decides its presence.
    fn deserialize_option<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        let len = self.fields.len();
        if len == 0 || (len == 1 && self.fields.nulls.peek_null()) {
            visitor.visit_none()
        } else {
            visitor.visit_some(self)
        }
    }

    /// A unit value carries no field, so it ignores the record, as
    /// [`de::IgnoredAny`] does.
    fn deserialize_unit<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        visitor.visit_unit()
    }

    fn deserialize_unit_struct<V: de::Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Error> {
        visitor.visit_unit()
    }

    fn deserialize_newtype_struct<V: de::Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_seq<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        visit_every_field(self.fields, visitor)
    }

    fn deserialize_tuple<V: de::Visitor<'de>>(
        self,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Error> {
        visit_every_field(self.fields, visitor)
    }

    fn deserialize_tuple_struct<V: de::Visitor<'de>>(
        self,
        _name: &'static str,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Error> {
        visit_every_field(self.fields, visitor)
    }

    fn deserialize_map<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.headers {
            // A flattened struct consumes unknown keys itself, so no column is
            // ever reported as ignored and none may be skipped.
            Some(HeaderView::Full(cache)) => {
                reject_repeated_header(cache)?;
                visitor.visit_map(MapDeserializer::full(cache, self.fields, false))
            }
            None => Err(Error::detailed(
                ErrorKind::Serde,
                "cannot deserialize a map from a CSV record without headers; \
                 set ParseOptions::headers and deserialize through the parser, \
                 for example with Line::deserialized",
            )),
        }
    }

    #[inline]
    fn deserialize_struct<V: de::Visitor<'de>>(
        self,
        name: &'static str,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Error> {
        match self.headers {
            Some(HeaderView::Full(cache)) => {
                let skipping = cache.begin_struct(self.target, name, {
                    // #[gamma::skip(expr.increment, expr.decrement, tag = "equivalent", reason = "The address is an opaque equality-only cache key, never dereferenced; translating every visitor key by the same unit preserves all identities, and executable visitor addresses are not integer overflow boundaries")]
                    visit_map_address::<V, KeyedMap<'static>>()
                });
                if skipping {
                    visitor.visit_map(SkippedMapDeserializer::new(cache, self.fields))
                } else {
                    visitor.visit_map(MapDeserializer::full(cache, self.fields, true))
                }
            }
            None => visit_every_field(self.fields, visitor),
        }
    }

    fn deserialize_enum<V: de::Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Error> {
        self.only_field()?.deserialize_enum(name, variants, visitor)
    }

    fn deserialize_ignored_any<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        visitor.visit_unit()
    }
}

/// Reject ambiguous header names even when a short row omits their values.
fn reject_repeated_header(cache: &StructCache) -> Result<(), Error> {
    match cache.first_repeated_column() {
        Some(column) => {
            let name = cache.names.get(column).unwrap_or(
                // #[gamma::skip(literal.str_to_xyzzy, tag = "equivalent", reason = "first_repeated_column derives its index by enumerating this same validated names prefix, so get(column) is always Some")]
                "",
            );
            Err(Error::field(ErrorKind::DuplicateHeader, column, None)
                .with_field_name(name.to_owned()))
        }
        _ => Ok(()),
    }
}

/// The address of the code with which `V` visits the fields of a map `M`.
///
/// Two functions share an address only when the compiler merged them for
/// having identical code, so visitors that treat any column differently never
/// share one. Unlike `TypeId`, this does not need `V: 'static`.
#[expect(
    clippy::fn_to_numeric_cast_any,
    reason = "the struct cache keys a visitor by the address of its `visit_map` code, and a cast is the only safe way to read that address"
)]
fn visit_map_address<'de, V: de::Visitor<'de>, M: de::MapAccess<'de>>() -> usize {
    let visit_map: fn(V, M) -> Result<V::Value, M::Error> = V::visit_map::<M>;
    // #[gamma::skip(expr.increment, expr.decrement, tag = "equivalent", reason = "This result is an opaque equality-only visitor key, never a callable pointer; translating all non-boundary executable addresses by the same unit preserves cache identity and resource behavior")]
    visit_map as usize
}

/// A map whose visitor code only names a struct and is never called.
///
/// Keys reach the visitor as [`MapDeserializer`] passes them, and a value
/// succeeds only when the visitor discards it. This code therefore differs
/// between visitors that read, discard, or reject any column differently. Every
/// generic it instantiates carries [`value::Error`], so none is shared with the
/// code that runs, which keeps a single caller and stays inlinable.
struct KeyedMap<'a> {
    keys: slice::Iter<'a, &'a str>,
}

impl<'de> de::MapAccess<'de> for KeyedMap<'_> {
    type Error = value::Error;

    fn next_key_seed<K>(&mut self, seed: K) -> Result<Option<K::Value>, value::Error>
    where
        K: de::DeserializeSeed<'de>,
    {
        self.keys
            .next()
            .map(|key| seed.deserialize(key.into_deserializer()))
            .transpose()
    }

    fn next_value_seed<V>(&mut self, seed: V) -> Result<V::Value, value::Error>
    where
        V: de::DeserializeSeed<'de>,
    {
        seed.deserialize(DiscardOnly)
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.keys.len())
    }
}

/// A [`KeyedMap`] value, which only a visitor discarding it accepts, through
/// the same `Option` and newtype layers a [`FieldDeserializer`] passes on.
struct DiscardOnly;

impl<'de> de::Deserializer<'de> for DiscardOnly {
    type Error = value::Error;

    fn deserialize_any<V: de::Visitor<'de>>(self, _visitor: V) -> Result<V::Value, value::Error> {
        Err(de::Error::custom("a value read rather than discarded"))
    }

    fn deserialize_option<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, value::Error> {
        visitor.visit_some(self)
    }

    fn deserialize_newtype_struct<V: de::Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, value::Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_ignored_any<V: de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, value::Error> {
        visitor.visit_unit()
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct seq tuple tuple_struct map struct enum
        identifier
    }
}

// ── FieldDeserializer ─────────────────────────────────────────────────────────

/// Observer notified when Serde discards an unknown column.
trait FieldObserver {
    fn note_ignored(self);
}

/// Zero-sized observer used on every non-observing path (sequences and learned
/// structs).
#[derive(Clone, Copy)]
struct NoObserver;

impl FieldObserver for NoObserver {
    #[inline(always)]
    fn note_ignored(self) {}
}

/// Optional cache observer used while learning ignored columns of a struct.
#[derive(Clone, Copy)]
struct CacheObserver<'de>(Option<(&'de StructCache, usize)>);

impl FieldObserver for CacheObserver<'_> {
    #[inline]
    fn note_ignored(self) {
        if let Some((cache, column)) = self.0 {
            cache.note_ignored(column);
        }
    }
}

#[cold]
#[inline(never)]
fn missing_field_error() -> Error {
    Error::detailed(ErrorKind::Serde, "required CSV field is absent")
}

#[cold]
#[inline(never)]
fn invalid_bool_error() -> Error {
    Error::detailed(
        ErrorKind::Serde,
        "expected \"true\", \"false\", \"1\", or \"0\"",
    )
}

#[cold]
#[inline(never)]
fn annotate_seq_error(index: usize, error: Error) -> Error {
    error.with_field_index(index)
}

#[cold]
#[inline(never)]
fn annotate_map_error(cache: &StructCache, index: usize, has_key: bool, error: Error) -> Error {
    let error = error.with_field_index(index);
    if has_key && let Some(name) = cache.names.get(index) {
        return error.with_field_name(name.to_owned());
    }
    error
}

#[cold]
#[inline(never)]
fn trailing_fields_error(columns: usize, trailing: usize) -> Error {
    Error::field(
        ErrorKind::FieldCountMismatch {
            expected: columns,
            actual: columns + trailing,
        },
        columns,
        None,
    )
}

#[cold]
#[inline(never)]
fn invalid_header_utf8_error(cache: &StructCache) -> Error {
    let (_, error) = cache
        .invalid
        .expect("header names stop at the first invalid UTF-8 column");
    Error::detailed(
        ErrorKind::Serde,
        format!("CSV header is not valid UTF-8: {error}"),
    )
}

/// Field-level Serde deserializer for a single raw byte slice.
struct FieldDeserializer<'de, O = NoObserver> {
    bytes: &'de [u8],
    present: bool,
    /// Whether the source record marked this field as an explicit NULL.
    ///
    /// Always `false` for non-NULL-aware sources, where an empty field is
    /// present data, not `None`.
    null: bool,
    /// Where to report that the visitor discarded this column.
    observer: O,
}

impl<'de> FieldDeserializer<'de, NoObserver> {
    #[inline]
    const fn present(bytes: &'de [u8], null: bool) -> Self {
        Self {
            bytes,
            present: true,
            null,
            observer: NoObserver,
        }
    }

    #[inline]
    const fn missing() -> Self {
        Self {
            bytes: b"",
            present: false,
            null: false,
            observer: NoObserver,
        }
    }

    /// Attach the cache slot that records whether this column was discarded.
    #[inline]
    const fn observed(
        self,
        observer: Option<(&'de StructCache, usize)>,
    ) -> FieldDeserializer<'de, CacheObserver<'de>> {
        FieldDeserializer {
            bytes: self.bytes,
            present: self.present,
            null: self.null,
            observer: CacheObserver(observer),
        }
    }
}

impl<'de, O> FieldDeserializer<'de, O> {
    #[inline]
    fn require(self) -> Result<&'de [u8], Error> {
        if self.present {
            Ok(self.bytes)
        } else {
            Err(missing_field_error())
        }
    }
}

/// Parse a numeric type from the UTF-8 bytes of the field.
///
/// Used for floats, whose parsers require a `&str`. Also used as the cold
/// fallback for integers so error messages stay byte-for-byte identical to the
/// UTF-8 path.
#[cold]
#[inline(never)]
fn parse_numeric_slow<T>(bytes: &[u8], ty: &'static str) -> Result<T, Error>
where
    T: str::FromStr,
    T::Err: fmt::Display,
{
    let s = coseva_unsafe::bytes::borrow_utf8(bytes).map_err(utf8_error)?;
    s.parse().map_err(|e| parse_error(ty, e))
}

/// Parse an integer straight from the raw bytes of the field.
///
/// Digits are consumed directly, so no UTF-8 validation is performed on the
/// happy path. Any rejection falls back to [`parse_numeric_slow`], which
/// reproduces the original UTF-8-based error message.
macro_rules! impl_field_integer {
    ($method:ident, $visit:ident, $ty:ty, $parse:ident) => {
        #[inline]
        fn $method<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
            let bytes = self.require()?;
            let n: $ty = match $parse(bytes) {
                Ok(value) => value,
                Err(_error) => parse_numeric_slow(bytes, stringify!($ty))?,
            };
            visitor.$visit(n)
        }
    };
}

/// Parse a float straight from the raw bytes of the field.
///
/// Bytes are consumed directly by the Eisel-Lemire algorithm, so no UTF-8
/// validation happens on the happy path. Any rejection falls back to
/// [`parse_numeric_slow`], which reproduces the original UTF-8-based error
/// message.
macro_rules! impl_field_float {
    ($method:ident, $visit:ident, $ty:ty, $parse:ident) => {
        #[inline]
        fn $method<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
            let bytes = self.require()?;
            let n: $ty = match $parse(bytes) {
                Ok(value) => value,
                Err(_error) => parse_numeric_slow(bytes, stringify!($ty))?,
            };
            visitor.$visit(n)
        }
    };
}

impl<'de, O: FieldObserver> de::Deserializer<'de> for FieldDeserializer<'de, O> {
    type Error = Error;

    /// Returns raw borrowed `&str` for valid UTF-8, or `&[u8]` otherwise.
    ///
    /// No type inference runs. The value always returns as-is.
    fn deserialize_any<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        let bytes = self.require()?;
        match coseva_unsafe::bytes::borrow_utf8(bytes) {
            Ok(s) => visitor.visit_borrowed_str(s),
            Err(_) => visitor.visit_borrowed_bytes(bytes),
        }
    }

    #[inline]
    fn deserialize_bool<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.require()? {
            b"true" | b"1" => visitor.visit_bool(true),
            b"false" | b"0" => visitor.visit_bool(false),
            _ => Err(invalid_bool_error()),
        }
    }

    impl_field_integer!(deserialize_i8, visit_i8, i8, parse_i8);
    impl_field_integer!(deserialize_i16, visit_i16, i16, parse_i16);
    impl_field_integer!(deserialize_i32, visit_i32, i32, parse_i32);
    impl_field_integer!(deserialize_i64, visit_i64, i64, parse_i64);
    impl_field_integer!(deserialize_i128, visit_i128, i128, parse_i128);
    impl_field_integer!(deserialize_u8, visit_u8, u8, parse_u8);
    impl_field_integer!(deserialize_u16, visit_u16, u16, parse_u16);
    impl_field_integer!(deserialize_u32, visit_u32, u32, parse_u32);
    impl_field_integer!(deserialize_u64, visit_u64, u64, parse_u64);
    impl_field_integer!(deserialize_u128, visit_u128, u128, parse_u128);
    impl_field_float!(deserialize_f32, visit_f32, f32, parse_f32);
    impl_field_float!(deserialize_f64, visit_f64, f64, parse_f64);

    fn deserialize_char<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        let s = coseva_unsafe::bytes::borrow_utf8(self.require()?).map_err(utf8_error)?;
        let mut chars = s.chars();
        let c = chars.next().ok_or_else(|| {
            Error::detailed(
                ErrorKind::Serde,
                "expected a single character, got an empty field",
            )
        })?;
        if chars.next().is_some() {
            return Err(Error::detailed(
                ErrorKind::Serde,
                "expected a single character, got more than one",
            ));
        }
        visitor.visit_char(c)
    }

    #[inline]
    fn deserialize_str<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        let s = coseva_unsafe::bytes::borrow_utf8(self.require()?).map_err(utf8_error)?;
        visitor.visit_borrowed_str(s)
    }

    #[inline]
    fn deserialize_string<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        let s = coseva_unsafe::bytes::borrow_utf8(self.require()?).map_err(utf8_error)?;
        visitor.visit_str(s)
    }

    fn deserialize_bytes<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        visitor.visit_borrowed_bytes(self.require()?)
    }

    fn deserialize_byte_buf<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        visitor.visit_bytes(self.require()?)
    }

    #[inline]
    fn deserialize_option<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        if self.present && !self.null {
            visitor.visit_some(self)
        } else {
            visitor.visit_none()
        }
    }

    fn deserialize_unit<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        visitor.visit_unit()
    }

    fn deserialize_unit_struct<V: de::Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Error> {
        visitor.visit_unit()
    }

    fn deserialize_newtype_struct<V: de::Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_seq<V: de::Visitor<'de>>(self, _visitor: V) -> Result<V::Value, Error> {
        Err(Error::detailed(
            ErrorKind::Serde,
            "sequences are not supported as values within a single CSV field; \
             use a top-level sequence for multiple fields",
        ))
    }

    fn deserialize_tuple<V: de::Visitor<'de>>(
        self,
        _len: usize,
        _visitor: V,
    ) -> Result<V::Value, Error> {
        Err(Error::detailed(
            ErrorKind::Serde,
            "tuples are not supported as values within a single CSV field",
        ))
    }

    fn deserialize_tuple_struct<V: de::Visitor<'de>>(
        self,
        _name: &'static str,
        _len: usize,
        _visitor: V,
    ) -> Result<V::Value, Error> {
        Err(Error::detailed(
            ErrorKind::Serde,
            "tuple structs are not supported as values within a single CSV field",
        ))
    }

    fn deserialize_map<V: de::Visitor<'de>>(self, _visitor: V) -> Result<V::Value, Error> {
        Err(Error::detailed(
            ErrorKind::Serde,
            "maps are not supported as values within a single CSV field",
        ))
    }

    fn deserialize_struct<V: de::Visitor<'de>>(
        self,
        _name: &'static str,
        _fields: &'static [&'static str],
        _visitor: V,
    ) -> Result<V::Value, Error> {
        Err(Error::detailed(
            ErrorKind::Serde,
            "structs are not supported as values within a single CSV field",
        ))
    }

    fn deserialize_enum<V: de::Visitor<'de>>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Error> {
        visitor.visit_enum(UnitEnumAccess {
            bytes: self.require()?,
        })
    }

    fn deserialize_identifier<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_str(visitor)
    }

    /// Serde calls this for a column the visitor does not want. That signal
    /// teaches the cache which columns can be skipped on later records.
    fn deserialize_ignored_any<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        self.observer.note_ignored();
        visitor.visit_unit()
    }
}

// ── SeqDeserializer ───────────────────────────────────────────────────────────

/// Visit `fields` as a sequence and reject any field the visitor left unread.
/// This matches the headered map path so a headerless record cannot silently
/// drop trailing columns.
fn visit_every_field<'de, F, V>(fields: F, visitor: V) -> Result<V::Value, Error>
where
    F: ExactSizeIterator<Item = (&'de [u8], bool)>,
    V: de::Visitor<'de>,
{
    let mut seq = SeqDeserializer::new(fields);
    let value = visitor.visit_seq(&mut seq)?;
    seq.end()?;
    Ok(value)
}

pub(super) struct SeqDeserializer<F> {
    fields: F,
    index: usize,
}

impl<F> SeqDeserializer<F> {
    pub(super) const fn new(fields: F) -> Self {
        Self { fields, index: 0 }
    }

    /// Fail with [`ErrorKind::FieldCountMismatch`] at the first unread field
    /// when the visitor stopped before the end of the record.
    #[inline]
    fn end(&self) -> Result<(), Error>
    where
        F: ExactSizeIterator,
    {
        let trailing = self.fields.len();
        if trailing == 0 {
            return Ok(());
        }
        Err(trailing_fields_error(self.index, trailing))
    }
}

impl<'de, F> de::SeqAccess<'de> for SeqDeserializer<F>
where
    F: ExactSizeIterator<Item = (&'de [u8], bool)>,
{
    type Error = Error;

    #[inline]
    fn next_element_seed<S>(&mut self, seed: S) -> Result<Option<S::Value>, Error>
    where
        S: de::DeserializeSeed<'de>,
    {
        match self.fields.next() {
            None => Ok(None),
            Some((bytes, null)) => {
                let index = self.index;
                self.index += 1;
                seed.deserialize(FieldDeserializer::present(bytes, null))
                    .map(Some)
                    .map_err(|error| annotate_seq_error(index, error))
            }
        }
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.fields.len())
    }
}

// ── SkippedMapDeserializer ────────────────────────────────────────────────────

/// Steady-state map deserializer for a struct with already-learned ignored
/// columns and known valid UTF-8 headers.
pub(super) struct SkippedMapDeserializer<'de, F> {
    cache: &'de StructCache,
    fields: F,
    column: usize,
    wanted_mask: u64,
    ignored: u64,
    wide_ignored: &'de [AtomicU64],
    has_key: bool,
}

impl<'de, F> SkippedMapDeserializer<'de, F> {
    #[inline]
    fn new(cache: &'de StructCache, fields: F) -> Self {
        let ignored = cache.ignored_mask();
        let wide_ignored = cache.wide_ignored();
        let wanted_mask = if
        // #[gamma::skip(cond.always_true, tag = "equivalent", reason = "For wide headers both map access methods ignore wanted_mask and use the wide bitset; computing this bounded scalar mask changes no iteration, allocation, or bitset reads")]
        wide_ignored.is_empty() {
            let valid = if cache.columns >=
                // #[gamma::skip(literal.int_decrement, tag = "equivalent", reason = "At 63 columns the only additional wanted bit is column 63, exactly the same end-of-map sentinel selected by an exhausted valid mask")]
                64
            {
                u64::MAX
            } else {
                (1_u64 << cache.columns) - 1
            };
            !ignored & valid
        } else {
            // #[gamma::skip(literal.int_increment, tag = "equivalent", reason = "wanted_mask is never read for a wide header; both key and entry iteration use next_wanted_column instead")]
            0
        };
        Self {
            cache,
            fields,
            column: 0,
            wanted_mask,
            ignored,
            wide_ignored,
            has_key:
                // #[gamma::skip(literal.bool_flip, tag = "equivalent", reason = "Valid MapAccess consumers request a key before a separate value, which sets has_key true; next_entry does not read it, so the initializer never affects decoding or error annotation")]
                false,
        }
    }
}

impl<'de, F> de::MapAccess<'de> for SkippedMapDeserializer<'de, F>
where
    F: ExactSizeIterator<Item = (&'de [u8], bool)>,
{
    type Error = Error;

    #[inline]
    fn next_key_seed<K>(&mut self, seed: K) -> Result<Option<K::Value>, Error>
    where
        K: de::DeserializeSeed<'de>,
    {
        let wanted = if self.wide_ignored.is_empty() {
            if self.wanted_mask != 0 {
                let w = self.wanted_mask.trailing_zeros() as usize;
                self.wanted_mask &= self.wanted_mask - 1;
                w
            } else {
                self.cache.columns
            }
        } else {
            next_wanted_column(
                self.ignored,
                self.wide_ignored,
                self.column,
                self.cache.columns,
            )
        };
        if let Some(last_skipped) = (wanted - self.column).checked_sub(1) {
            self.fields.nth(last_skipped);
            self.column = wanted;
        }
        if let Some(name) = self.cache.names.get(self.column) {
            self.has_key = true;
            let key: &'de str = name;
            return seed.deserialize(key.into_deserializer()).map(Some);
        }
        let trailing = self.fields.len();
        if trailing != 0 {
            return Err(trailing_fields_error(self.cache.columns, trailing));
        }
        Ok(None)
    }

    #[inline]
    fn next_value_seed<V>(&mut self, seed: V) -> Result<V::Value, Error>
    where
        V: de::DeserializeSeed<'de>,
    {
        let has_key = mem::replace(
            &mut self.has_key,
            // #[gamma::skip(literal.bool_flip, tag = "equivalent", reason = "The replacement does not change the returned pending-key flag; the next valid separate value is preceded by a key that overwrites it, and next_entry never reads it")]
            false,
        );
        let field = match self.fields.next() {
            Some((bytes, null)) => FieldDeserializer::present(bytes, null),
            None => FieldDeserializer::missing(),
        };
        let index = self.column;
        self.column += 1;
        seed.deserialize(field)
            .map_err(|error| annotate_map_error(self.cache, index, has_key, error))
    }

    #[inline]
    fn next_entry_seed<K, V>(
        &mut self,
        kseed: K,
        vseed: V,
    ) -> Result<Option<(K::Value, V::Value)>, Error>
    where
        K: de::DeserializeSeed<'de>,
        V: de::DeserializeSeed<'de>,
    {
        let wanted = if self.wide_ignored.is_empty() {
            if self.wanted_mask != 0 {
                let w = self.wanted_mask.trailing_zeros() as usize;
                self.wanted_mask &= self.wanted_mask - 1;
                w
            } else {
                self.cache.columns
            }
        } else {
            next_wanted_column(
                self.ignored,
                self.wide_ignored,
                self.column,
                self.cache.columns,
            )
        };
        if let Some(last_skipped) = (wanted - self.column).checked_sub(1) {
            self.fields.nth(last_skipped);
            self.column = wanted;
        }
        let Some(name) = self.cache.names.get(self.column) else {
            let trailing = self.fields.len();
            if trailing != 0 {
                return Err(trailing_fields_error(self.cache.columns, trailing));
            }
            return Ok(None);
        };
        let index = self.column;
        self.column = index + 1;
        let key: &'de str = name;
        let k = kseed.deserialize(de::IntoDeserializer::<Error>::into_deserializer(key))?;
        let field = match self.fields.next() {
            Some((bytes, null)) => FieldDeserializer::present(bytes, null),
            None => FieldDeserializer::missing(),
        };
        let v = vseed
            .deserialize(field)
            .map_err(|error| annotate_map_error(self.cache, index, true, error))?;
        Ok(Some((k, v)))
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.cache.columns - self.column)
    }
}

// ── MapDeserializer ───────────────────────────────────────────────────────────

pub(super) struct MapDeserializer<'de, F> {
    cache: &'de StructCache,
    fields: F,
    /// Original CSV column index of the pair currently being yielded.
    column: usize,
    /// Whether ignored columns are being recorded for later skipping.
    observing: bool,
    /// Whether `next_key_seed` yielded the key for the pending value.
    has_key: bool,
}

impl<'de, F> MapDeserializer<'de, F> {
    #[inline]
    pub(super) const fn full(cache: &'de StructCache, fields: F, observing: bool) -> Self {
        Self {
            cache,
            fields,
            column: 0,
            observing,
            has_key: false,
        }
    }
}

impl<'de, F> de::MapAccess<'de> for MapDeserializer<'de, F>
where
    F: ExactSizeIterator<Item = (&'de [u8], bool)>,
{
    type Error = Error;

    #[inline]
    fn next_key_seed<K>(&mut self, seed: K) -> Result<Option<K::Value>, Error>
    where
        K: de::DeserializeSeed<'de>,
    {
        let Some(name) = self.cache.names.get(self.column) else {
            if self.column < self.cache.columns {
                return Err(invalid_header_utf8_error(self.cache));
            }
            let trailing = self.fields.len();
            if trailing != 0 {
                return Err(trailing_fields_error(self.cache.columns, trailing));
            }
            return Ok(None);
        };

        self.has_key = true;
        let key: &'de str = name;
        seed.deserialize(key.into_deserializer()).map(Some)
    }

    #[inline]
    fn next_value_seed<V>(&mut self, seed: V) -> Result<V::Value, Error>
    where
        V: de::DeserializeSeed<'de>,
    {
        let has_key = mem::replace(
            &mut self.has_key,
            // #[gamma::skip(literal.bool_flip, tag = "equivalent", reason = "The replacement does not change the returned pending-key flag; the next valid separate value is preceded by a key that overwrites it, and next_entry never reads it")]
            false,
        );
        let observer = self.observing.then_some((self.cache, self.column));
        let field = match self.fields.next() {
            Some((bytes, null)) => FieldDeserializer::present(bytes, null).observed(observer),
            None => FieldDeserializer::missing().observed(observer),
        };
        let index = self.column;
        self.column += 1;
        seed.deserialize(field)
            .map_err(|error| annotate_map_error(self.cache, index, has_key, error))
    }

    #[inline]
    fn next_entry_seed<K, V>(
        &mut self,
        kseed: K,
        vseed: V,
    ) -> Result<Option<(K::Value, V::Value)>, Error>
    where
        K: de::DeserializeSeed<'de>,
        V: de::DeserializeSeed<'de>,
    {
        let Some(name) = self.cache.names.get(self.column) else {
            if self.column < self.cache.columns {
                return Err(invalid_header_utf8_error(self.cache));
            }
            let trailing = self.fields.len();
            if trailing != 0 {
                return Err(trailing_fields_error(self.cache.columns, trailing));
            }
            return Ok(None);
        };
        let index = self.column;
        self.column = index + 1;
        let key: &'de str = name;
        let k = kseed.deserialize(de::IntoDeserializer::<Error>::into_deserializer(key))?;
        let observer = self.observing.then_some((self.cache, index));
        let field = match self.fields.next() {
            Some((bytes, null)) => FieldDeserializer::present(bytes, null).observed(observer),
            None => FieldDeserializer::missing().observed(observer),
        };
        let v = vseed
            .deserialize(field)
            .map_err(|error| annotate_map_error(self.cache, index, true, error))?;
        Ok(Some((k, v)))
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.cache.columns - self.column)
    }
}

// ── UnitEnumAccess / UnitVariantAccess ────────────────────────────────────────

/// Enum access that only supports unit variants (matched by name).
struct UnitEnumAccess<'de> {
    bytes: &'de [u8],
}

impl<'de> de::EnumAccess<'de> for UnitEnumAccess<'de> {
    type Error = Error;
    type Variant = UnitVariantAccess;

    fn variant_seed<V>(self, seed: V) -> Result<(V::Value, Self::Variant), Error>
    where
        V: de::DeserializeSeed<'de>,
    {
        let s = coseva_unsafe::bytes::borrow_utf8(self.bytes).map_err(utf8_error)?;
        seed.deserialize(s.into_deserializer())
            .map(|val| (val, UnitVariantAccess))
    }
}

/// Variant access that only permits unit variants.
struct UnitVariantAccess;

impl<'de> de::VariantAccess<'de> for UnitVariantAccess {
    type Error = Error;

    fn unit_variant(self) -> Result<(), Error> {
        Ok(())
    }

    fn newtype_variant_seed<T>(self, _seed: T) -> Result<T::Value, Error>
    where
        T: de::DeserializeSeed<'de>,
    {
        Err(Error::detailed(
            ErrorKind::Serde,
            "newtype enum variants are not supported in CSV; only unit variants are allowed",
        ))
    }

    fn tuple_variant<V>(self, _len: usize, _visitor: V) -> Result<V::Value, Error>
    where
        V: de::Visitor<'de>,
    {
        Err(Error::detailed(
            ErrorKind::Serde,
            "tuple enum variants are not supported in CSV; only unit variants are allowed",
        ))
    }

    fn struct_variant<V>(
        self,
        _fields: &'static [&'static str],
        _visitor: V,
    ) -> Result<V::Value, Error>
    where
        V: de::Visitor<'de>,
    {
        Err(Error::detailed(
            ErrorKind::Serde,
            "struct enum variants are not supported in CSV; only unit variants are allowed",
        ))
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
#[cfg(test)]
mod tests {
    use super::super::struct_cache::mask_contains;
    use super::*;
    use crate::config::ParseOptions;
    use crate::stream::adapters::SliceReader;

    #[derive(Debug)]
    struct AnyMap;

    impl<'de> de::Visitor<'de> for AnyMap {
        type Value = Self;
        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a map")
        }
        fn visit_map<M: de::MapAccess<'de>>(self, mut map: M) -> Result<Self, M::Error> {
            while map
                .next_entry::<de::IgnoredAny, de::IgnoredAny>()?
                .is_some()
            {}
            Ok(self)
        }
    }

    impl<'de> de::Deserialize<'de> for AnyMap {
        fn deserialize<D: de::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            deserializer.deserialize_any(Self)
        }
    }

    #[test]
    fn non_struct_maps_do_not_write_struct_learning_bitsets() {
        use super::super::struct_cache::IGNORED_COLUMN_WRITES;
        let input = b"first,second\none,two\n";
        let mut reader =
            SliceReader::<crate::format::Csv>::new(input, ParseOptions::new()).unwrap();
        let mut line = reader.next_line().unwrap().unwrap();
        IGNORED_COLUMN_WRITES.with(|count| count.set(0));
        line.deserialized::<AnyMap>().unwrap();
        assert_eq!(IGNORED_COLUMN_WRITES.with(core::cell::Cell::get), 0);
    }

    #[test]
    fn a_failed_struct_cannot_commit_partial_learning_during_a_later_map_row() {
        use super::super::struct_cache::LEARNED_COLUMN_WRITES;
        #[derive(Debug, ::serde::Deserialize)]
        struct Row {
            wanted: u32,
        }
        let input = b"ignored,wanted\nskip,bad\nkeep,7\nagain,9\n";
        let mut reader =
            SliceReader::<crate::format::Csv>::new(input, ParseOptions::new()).unwrap();
        let error = reader
            .next_line()
            .unwrap()
            .unwrap()
            .deserialized::<Row>()
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Serde);
        assert_eq!(error.location().field, 1);
        LEARNED_COLUMN_WRITES.with(|count| count.set(0));
        reader
            .next_line()
            .unwrap()
            .unwrap()
            .deserialized::<AnyMap>()
            .unwrap();
        assert_eq!(LEARNED_COLUMN_WRITES.with(core::cell::Cell::get), 0);
        assert_eq!(
            reader
                .next_line()
                .unwrap()
                .unwrap()
                .deserialized::<Row>()
                .unwrap()
                .wanted,
            9
        );
    }

    #[test]
    fn skipped_maps_support_interleaved_key_value_and_entry_requests() {
        use serde::de::MapAccess as _;
        let headers: ByteRecord = ["first", "ignored", "third", "fourth"]
            .into_iter()
            .collect();
        let mut cache = StructCache::new();
        cache.sync(Some(&headers));
        assert!(!cache.begin_struct("Target", "MixedAccess", 7));
        cache.note_ignored(1);
        cache.commit();
        for entry_first in [false, true] {
            let fields = [
                (b"1".as_slice(), false),
                (b"\xff", false),
                (b"3", false),
                (b"4", false),
            ];
            let mut map = SkippedMapDeserializer::new(&cache, fields.into_iter());
            for (index, (key, value)) in [("first", 1), ("third", 3), ("fourth", 4)]
                .into_iter()
                .enumerate()
            {
                if (index % 2 == 0) == entry_first {
                    assert_eq!(
                        map.next_entry::<String, u32>().unwrap(),
                        Some((key.into(), value))
                    );
                } else {
                    assert_eq!(map.next_key::<String>().unwrap(), Some(key.into()));
                    assert_eq!(map.next_value::<u32>().unwrap(), value);
                }
            }
            assert_eq!(map.next_entry::<String, u32>().unwrap(), None);
            assert_eq!(map.next_key::<String>().unwrap(), None);
        }
    }

    #[test]
    fn any_map_deserialization_rejects_repeated_headers_even_in_short_rows() {
        let headers: ByteRecord = ["same", "same"].into_iter().collect();
        let mut cache = StructCache::new();
        cache.sync(Some(&headers));
        let deserializer = CsvDeserializer::new(
            [b"value".as_slice()].into_iter(),
            Some(HeaderView::Full(&cache)),
        );
        let error = de::Deserializer::deserialize_any(deserializer, AnyMap).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::DuplicateHeader);
        assert_eq!(error.location().field, 1);
        assert_eq!(error.field_name(), Some("same"));
    }

    #[test]
    fn scalar_errors_preserve_the_exact_expected_value_diagnostics() {
        let boolean = bool::deserialize(FieldDeserializer::present(b"maybe", false))
            .expect_err("not a boolean");
        assert_eq!(boolean.kind(), ErrorKind::Serde);
        assert_eq!(
            boolean.to_string(),
            "expected \"true\", \"false\", \"1\", or \"0\""
        );
        let character = char::deserialize(FieldDeserializer::present(b"ab", false))
            .expect_err("two characters");
        assert_eq!(character.kind(), ErrorKind::Serde);
        assert_eq!(
            character.to_string(),
            "expected a single character, got more than one"
        );
    }

    #[test]
    fn scalar_records_reject_a_second_field_and_keep_present_empty_values() {
        for fields in [vec![b"value".as_slice()], vec![b"".as_slice()]] {
            let decoded = String::deserialize(CsvDeserializer::new(fields.iter().copied(), None))
                .expect("one field");
            assert_eq!(decoded.as_bytes(), fields[0]);
        }
        let error = String::deserialize(CsvDeserializer::new(
            [b"first".as_slice(), b"second"].into_iter(),
            None,
        ))
        .expect_err("a scalar cannot silently discard the second field");
        assert_eq!(
            error.kind(),
            ErrorKind::FieldCountMismatch {
                expected: 1,
                actual: 2
            }
        );
        assert_eq!(error.location().field, 1);
    }

    #[test]
    fn map_entry_deserialization_distinguishes_empty_values_and_nulls_and_propagates_bad_keys() {
        use serde::de::MapAccess as _;
        let headers: ByteRecord = ["empty", "null"].into_iter().collect();
        let mut cache = StructCache::new();
        cache.sync(Some(&headers));
        let fields = [(b"".as_slice(), false), (b"".as_slice(), true)];
        let mut map = MapDeserializer::full(&cache, fields.into_iter(), false);
        assert_eq!(
            map.next_entry::<String, Option<String>>().unwrap(),
            Some(("empty".into(), Some(String::new())))
        );
        assert_eq!(
            map.next_entry::<String, Option<String>>().unwrap(),
            Some(("null".into(), None))
        );
        assert_eq!(map.next_entry::<String, Option<String>>().unwrap(), None);
        let mut map = MapDeserializer::full(&cache, fields.into_iter(), false);
        assert_eq!(
            map.next_entry::<u32, String>().unwrap_err().kind(),
            ErrorKind::Serde
        );

        let headers: ByteRecord = [b"ok".as_slice(), b"\xff"].into_iter().collect();
        let mut cache = StructCache::new();
        cache.sync(Some(&headers));
        let mut map = MapDeserializer::full(&cache, fields.into_iter(), false);
        assert_eq!(
            map.next_entry::<String, Option<String>>().unwrap(),
            Some(("ok".into(), Some(String::new())))
        );
        let error = map.next_entry::<String, Option<String>>().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Serde);
        assert!(
            error
                .to_string()
                .starts_with("CSV header is not valid UTF-8:")
        );
    }

    #[test]
    fn struct_skip_caches_separate_visitors_even_for_the_same_target_and_struct_name() {
        use serde::de::MapAccess;
        struct Switching;
        struct Visitor<const READ_FIRST: bool>;
        impl<'de, const READ_FIRST: bool> de::Visitor<'de> for Visitor<READ_FIRST> {
            type Value = (Option<String>, String);
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a two-column record")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut first = None;
                let mut second = String::new();
                while let Some(key) = map.next_key::<String>()? {
                    if key == "first" && READ_FIRST {
                        first = Some(map.next_value()?);
                    } else if key == "second" {
                        second = map.next_value()?;
                    } else {
                        map.next_value::<de::IgnoredAny>()?;
                    }
                }
                Ok((first, second))
            }
        }
        let headers: ByteRecord = ["first", "second"].into_iter().collect();
        let mut cache = StructCache::new();
        cache.sync(Some(&headers));
        for read_first in [false, false, true, true, false] {
            let fields = [b"retained".as_slice(), b"value"];
            let deserializer =
                CsvDeserializer::new(fields.into_iter(), Some(HeaderView::Full(&cache)))
                    .for_target::<Switching>();
            let value = if read_first {
                de::Deserializer::deserialize_struct(deserializer, "SameName", &[], Visitor::<true>)
            } else {
                de::Deserializer::deserialize_struct(
                    deserializer,
                    "SameName",
                    &[],
                    Visitor::<false>,
                )
            }
            .unwrap();
            cache.commit();
            assert_eq!(
                value,
                (read_first.then(|| "retained".into()), "value".into())
            );
        }
    }

    #[test]
    fn skipped_entry_visitors_preserve_nullable_values_across_word_boundaries() {
        use serde::de::MapAccess as _;

        for columns in [0, 1, 2, 63, 64, 65, 129] {
            let headers: ByteRecord = (0..columns)
                .map(|column| format!("column{column}"))
                .collect();
            let mut cache = StructCache::new();
            cache.sync(Some(&headers));
            assert!(!cache.begin_struct("Target", "Sparse", 7));
            for column in (0..columns).filter(|column| column % 3 == 0) {
                cache.note_ignored(column);
            }
            cache.commit();
            let fields = (0..columns).map(|column| {
                if column % 2 == 0 {
                    (b"7".as_slice(), false)
                } else {
                    (b"".as_slice(), true)
                }
            });
            let mut map = SkippedMapDeserializer::new(&cache, fields);
            assert_eq!(map.size_hint(), Some(columns));
            for column in (0..columns).filter(|column| column % 3 != 0) {
                let expected = (format!("column{column}"), (column % 2 == 0).then_some(7));
                assert_eq!(
                    map.next_entry::<String, Option<u32>>().expect("entry"),
                    Some(expected)
                );
                assert_eq!(map.size_hint(), Some(columns - column - 1));
            }
            assert_eq!(map.next_entry::<String, Option<u32>>().expect("end"), None);
            assert_eq!(map.size_hint(), Some(0));
        }
    }

    #[test]
    fn skipped_entry_visitors_propagate_key_value_and_trailing_field_errors() {
        use serde::de::MapAccess as _;

        let headers: ByteRecord = ["ignore", "kept"].into_iter().collect();
        let mut cache = StructCache::new();
        cache.sync(Some(&headers));
        assert!(!cache.begin_struct("Target", "Sparse", 7));
        cache.note_ignored(0);
        cache.commit();
        let fields = [(b"drop".as_slice(), false), (b"bad".as_slice(), false)];
        let mut map = SkippedMapDeserializer::new(&cache, fields.into_iter());
        assert_eq!(
            map.next_entry::<u32, String>()
                .expect_err("key must fail")
                .kind(),
            ErrorKind::Serde
        );
        let mut map = SkippedMapDeserializer::new(&cache, fields.into_iter());
        let error = map
            .next_entry::<String, u32>()
            .expect_err("value must fail");
        assert_eq!(error.kind(), ErrorKind::Serde);
        assert_eq!(error.location().field, 1);
        assert_eq!(error.field_name(), Some("kept"));

        let fields = [
            (b"drop".as_slice(), false),
            (b"7".as_slice(), false),
            (b"extra".as_slice(), false),
        ];
        let mut map = SkippedMapDeserializer::new(&cache, fields.into_iter());
        assert_eq!(
            map.next_entry::<String, u32>().expect("kept field"),
            Some(("kept".to_owned(), 7))
        );
        let error = map.next_entry::<String, u32>().expect_err("extra field");
        assert_eq!(
            error.kind(),
            ErrorKind::FieldCountMismatch {
                expected: 2,
                actual: 3
            }
        );
    }

    #[test]
    fn no_nulls_skips_never_mark_a_field_null() {
        let mut flags = NoNulls;
        for skip in [0, 1, 63, 64, usize::MAX] {
            assert!(!flags.nth_null(skip));
            assert!(!flags.next_null());
            assert!(!flags.peek_null());
        }
    }
    use crate::ByteRecord;
    use serde::Deserialize as _;
    use serde::de::DeserializeSeed;

    #[test]
    fn skipping_nullable_fields_keeps_null_flags_aligned_with_both_storage_forms() {
        use crate::config::{FormatOptions, Headers, ParseOptions};
        use crate::stream::adapters::SliceReader;

        fn check<'a>(mut fields: impl Iterator<Item = (&'a [u8], bool)>) {
            assert_eq!(fields.nth(1), Some((b"".as_slice(), true)));
            assert_eq!(fields.next(), Some((b"".as_slice(), false)));
            assert_eq!(fields.nth(1), Some((b"kept".as_slice(), false)));
            assert_eq!(fields.next(), None);
        }

        let mut parser = SliceReader::with_options(
            b"skip\t\\N\t\t\\N\tkept\n",
            FormatOptions::MYSQL,
            ParseOptions::new().headers(Headers::None),
        )
        .expect("NULL-aware parser");
        let mut line = parser.next_line().expect("parse").expect("record");
        let record = line.record().expect("fields");
        let owned = ByteRecord::copied_from(&record);
        check(NullableFields {
            fields: record.iter(),
            nulls: FieldNulls::Spans(record.null_flags()),
        });
        check(NullableFields {
            fields: owned.iter(),
            nulls: FieldNulls::Endpoints(owned.null_flags()),
        });
    }

    #[test]
    #[expect(
        clippy::zero_sized_map_values,
        reason = "the map visitor must discard fingerprint values through IgnoredAny"
    )]
    fn cache_fingerprint_maps_accept_discarded_values_but_reject_read_values() {
        use serde::de::IgnoredAny;
        use serde::de::value::MapAccessDeserializer;
        use std::collections::HashMap;

        #[derive(serde::Deserialize)]
        struct Wrapped(Option<IgnoredAny>);

        let keys = ["first", "second"];
        let ignored =
            HashMap::<String, IgnoredAny>::deserialize(MapAccessDeserializer::new(KeyedMap {
                keys: keys.iter(),
            }))
            .expect("discarded values are accepted");
        assert_eq!(ignored.len(), 2);
        assert!(ignored.contains_key("first"));
        assert!(ignored.contains_key("second"));

        let error = HashMap::<String, u32>::deserialize(MapAccessDeserializer::new(KeyedMap {
            keys: keys.iter(),
        }))
        .expect_err("fingerprint values must not be readable");
        assert_eq!(error.to_string(), "a value read rather than discarded");

        let wrapped = Wrapped::deserialize(DiscardOnly)
            .expect("newtype and option wrappers preserve discarding");
        assert!(wrapped.0.is_some());
    }

    #[test]
    fn fingerprint_map_visitors_can_reserve_without_growing_their_entry_buffer() {
        struct Entries;
        impl<'de> de::Visitor<'de> for Entries {
            type Value = Vec<String>;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a map")
            }
            fn visit_map<M: de::MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut entries = Vec::with_capacity(map.size_hint().unwrap_or_default());
                let allocation = entries.as_ptr();
                while let Some((key, _)) = map.next_entry::<String, de::IgnoredAny>()? {
                    entries.push(key);
                    assert_eq!(
                        entries.as_ptr(),
                        allocation,
                        "the exact header hint prevents entry-buffer growth"
                    );
                }
                Ok(entries)
            }
        }
        let keys = ["first", "second"];
        let entries = de::Visitor::visit_map(Entries, KeyedMap { keys: keys.iter() }).unwrap();
        assert_eq!(entries, keys);
    }

    #[derive(Debug, PartialEq)]
    enum Visited {
        Unit,
        None,
        Some(Box<Self>),
        Char(char),
        Bool(bool),
        Str(String),
        BorrowedStr(String),
        String(String),
        Bytes(Vec<u8>),
        BorrowedBytes(Vec<u8>),
        ByteBuf(Vec<u8>),
        Seq(Vec<String>),
        Newtype(Box<Self>),
        Enum(String),
    }

    struct ValueVisitor;
    impl<'de> de::Visitor<'de> for ValueVisitor {
        type Value = Visited;
        fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
            formatter.write_str("a CSV value")
        }
        fn visit_unit<E>(self) -> Result<Visited, E> {
            Ok(Visited::Unit)
        }
        fn visit_none<E>(self) -> Result<Visited, E> {
            Ok(Visited::None)
        }
        fn visit_some<D: de::Deserializer<'de>>(
            self,
            deserializer: D,
        ) -> Result<Visited, D::Error> {
            deserializer
                .deserialize_any(self)
                .map(|value| Visited::Some(Box::new(value)))
        }
        fn visit_char<E>(self, v: char) -> Result<Visited, E> {
            Ok(Visited::Char(v))
        }
        fn visit_bool<E>(self, v: bool) -> Result<Visited, E> {
            Ok(Visited::Bool(v))
        }
        fn visit_str<E>(self, v: &str) -> Result<Visited, E> {
            Ok(Visited::Str(v.to_owned()))
        }
        fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Visited, E> {
            Ok(Visited::BorrowedStr(v.to_owned()))
        }
        fn visit_string<E>(self, v: String) -> Result<Visited, E> {
            Ok(Visited::String(v))
        }
        fn visit_bytes<E>(self, v: &[u8]) -> Result<Visited, E> {
            Ok(Visited::Bytes(v.to_vec()))
        }
        fn visit_borrowed_bytes<E>(self, v: &'de [u8]) -> Result<Visited, E> {
            Ok(Visited::BorrowedBytes(v.to_vec()))
        }
        fn visit_byte_buf<E>(self, v: Vec<u8>) -> Result<Visited, E> {
            Ok(Visited::ByteBuf(v))
        }
        fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Visited, A::Error> {
            let mut fields = Vec::new();
            while let Some(field) = seq.next_element::<String>()? {
                fields.push(field);
            }
            Ok(Visited::Seq(fields))
        }
        fn visit_newtype_struct<D: de::Deserializer<'de>>(
            self,
            deserializer: D,
        ) -> Result<Visited, D::Error> {
            deserializer
                .deserialize_any(self)
                .map(|value| Visited::Newtype(Box::new(value)))
        }
        fn visit_enum<A: de::EnumAccess<'de>>(self, data: A) -> Result<Visited, A::Error> {
            let (variant, access) = data.variant::<String>()?;
            de::VariantAccess::unit_variant(access)?;
            Ok(Visited::Enum(variant))
        }
    }

    struct DummySeed;
    impl<'de> DeserializeSeed<'de> for DummySeed {
        type Value = ();
        fn deserialize<D: de::Deserializer<'de>>(
            self,
            _deserializer: D,
        ) -> Result<Self::Value, D::Error> {
            Ok(())
        }
    }

    #[test]
    fn field_visitor_receives_exact_scalars_and_option_payload() {
        assert_eq!(
            de::Deserializer::deserialize_char(
                FieldDeserializer::present(b"x", false),
                ValueVisitor
            )
            .unwrap(),
            Visited::Char('x')
        );
        for (bytes, expected) in [(b"true".as_slice(), true), (b"0".as_slice(), false)] {
            assert_eq!(
                de::Deserializer::deserialize_bool(
                    FieldDeserializer::present(bytes, false),
                    ValueVisitor
                )
                .unwrap(),
                Visited::Bool(expected)
            );
        }
        assert_eq!(
            de::Deserializer::deserialize_option(
                FieldDeserializer::present(b"value", false),
                ValueVisitor
            )
            .unwrap(),
            Visited::Some(Box::new(Visited::BorrowedStr("value".to_owned())))
        );
        assert_eq!(
            de::Deserializer::deserialize_enum(
                FieldDeserializer::present(b"Red", false),
                "Color",
                &["Red"],
                ValueVisitor
            )
            .unwrap(),
            Visited::Enum("Red".to_owned())
        );
    }

    #[test]
    fn test_field_deserializer_unsupported_methods() {
        let fd = FieldDeserializer::present(b"test", false);
        assert_eq!(
            de::Deserializer::deserialize_seq(fd, ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );

        let fd = FieldDeserializer::present(b"test", false);
        assert_eq!(
            de::Deserializer::deserialize_tuple(fd, 2, ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );

        let fd = FieldDeserializer::present(b"test", false);
        assert_eq!(
            de::Deserializer::deserialize_tuple_struct(fd, "T", 2, ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );

        let fd = FieldDeserializer::present(b"test", false);
        assert_eq!(
            de::Deserializer::deserialize_map(fd, ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );

        let fd = FieldDeserializer::present(b"test", false);
        assert_eq!(
            de::Deserializer::deserialize_struct(fd, "S", &[], ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );

        let uva = UnitVariantAccess;
        assert_eq!(
            de::VariantAccess::newtype_variant_seed(uva, DummySeed)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );

        let uva = UnitVariantAccess;
        assert_eq!(
            de::VariantAccess::tuple_variant(uva, 2, ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );

        let uva = UnitVariantAccess;
        assert_eq!(
            de::VariantAccess::struct_variant(uva, &[], ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "this coverage test walks many unrelated edge cases in sequence"
    )]
    fn test_csv_deserializer_map_no_headers_and_enum() {
        use std::collections::HashMap;

        #[derive(serde::Deserialize, PartialEq, Debug)]
        enum Color {
            Red,
            Green,
        }

        use crate::ByteRecord;

        #[derive(serde::Deserialize, Debug, PartialEq)]
        struct UnheadedStruct {
            a: String,
            b: i32,
        }

        #[derive(serde::Deserialize, Debug, PartialEq)]
        enum TestEnum {
            Foo,
            Bar,
        }

        #[derive(serde::Deserialize, Debug, PartialEq)]
        struct PartialStruct {
            col2: String,
        }
        let fields: &[&[u8]] = &[b"a", b"b"];
        let de =
            CsvDeserializer::new_null_aware(fields.iter().copied(), FieldNulls::Disabled, None);
        assert_eq!(
            <HashMap<String, String> as serde::Deserialize>::deserialize(de)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );

        let fields: &[&[u8]] = &[b"Red"];
        let de =
            CsvDeserializer::new_null_aware(fields.iter().copied(), FieldNulls::Disabled, None);
        let color = <Color as serde::Deserialize>::deserialize(de).unwrap();
        assert_eq!(color, Color::Red);

        // More edge cases:
        // CsvDeserializer deserialize_unit, unit_struct, newtype_struct, tuple_struct, ignored_any
        let de1 =
            CsvDeserializer::new_null_aware(fields.iter().copied(), FieldNulls::Disabled, None);
        assert_eq!(
            de::Deserializer::deserialize_unit(de1, ValueVisitor).unwrap(),
            Visited::Unit
        );

        let de2 =
            CsvDeserializer::new_null_aware(fields.iter().copied(), FieldNulls::Disabled, None);
        assert_eq!(
            de::Deserializer::deserialize_unit_struct(de2, "Unit", ValueVisitor).unwrap(),
            Visited::Unit
        );

        let fields_str: &[&[u8]] = &[b"hello"];
        let de3 =
            CsvDeserializer::new_null_aware(fields_str.iter().copied(), FieldNulls::Disabled, None);
        assert_eq!(
            de::Deserializer::deserialize_newtype_struct(de3, "NewType", ValueVisitor).unwrap(),
            Visited::Newtype(Box::new(Visited::Seq(vec!["hello".to_owned()])))
        );

        let fields_ts: &[&[u8]] = &[b"hello", b"42"];
        let de4 =
            CsvDeserializer::new_null_aware(fields_ts.iter().copied(), FieldNulls::Disabled, None);
        assert_eq!(
            de::Deserializer::deserialize_tuple(de4, 2, ValueVisitor).unwrap(),
            Visited::Seq(vec!["hello".to_owned(), "42".to_owned()])
        );

        let de4_ts =
            CsvDeserializer::new_null_aware(fields_ts.iter().copied(), FieldNulls::Disabled, None);
        assert_eq!(
            de::Deserializer::deserialize_tuple_struct(de4_ts, "TupleStruct", 2, ValueVisitor)
                .unwrap(),
            Visited::Seq(vec!["hello".to_owned(), "42".to_owned()])
        );

        let de5 =
            CsvDeserializer::new_null_aware(fields.iter().copied(), FieldNulls::Disabled, None);
        assert_eq!(
            de::Deserializer::deserialize_ignored_any(de5, ValueVisitor).unwrap(),
            Visited::Unit
        );

        // deserialize_option with 0 fields
        let empty_fields: &[&[u8]] = &[];
        let de_empty = CsvDeserializer::new_null_aware(
            empty_fields.iter().copied(),
            FieldNulls::Disabled,
            None,
        );
        let opt_empty = <Option<String> as serde::Deserialize>::deserialize(de_empty).unwrap();
        assert_eq!(opt_empty, None);

        // deserialize_char errors
        let fd_empty_char = FieldDeserializer::present(b"", false);
        assert_eq!(
            de::Deserializer::deserialize_char(fd_empty_char, ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );
        let fd_two_char = FieldDeserializer::present(b"ab", false);
        assert_eq!(
            de::Deserializer::deserialize_char(fd_two_char, ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );

        // deserialize_bool error
        let fd_bad_bool = FieldDeserializer::present(b"maybe", false);
        assert_eq!(
            de::Deserializer::deserialize_bool(fd_bad_bool, ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );

        // deserialize_byte_buf
        let fd_buf = FieldDeserializer::present(b"abc", false);
        assert_eq!(
            de::Deserializer::deserialize_byte_buf(fd_buf, ValueVisitor).unwrap(),
            Visited::Bytes(b"abc".to_vec())
        );

        // FieldDeserializer unit_struct & newtype_struct
        let fd_unit = FieldDeserializer::present(b"", false);
        assert_eq!(
            de::Deserializer::deserialize_unit(fd_unit, ValueVisitor).unwrap(),
            Visited::Unit
        );
        let fd_unit_struct = FieldDeserializer::present(b"", false);
        assert_eq!(
            de::Deserializer::deserialize_unit_struct(fd_unit_struct, "U", ValueVisitor).unwrap(),
            Visited::Unit
        );
        let fd_nt = FieldDeserializer::present(b"nt", false);
        assert_eq!(
            de::Deserializer::deserialize_newtype_struct(fd_nt, "NewType", ValueVisitor).unwrap(),
            Visited::Newtype(Box::new(Visited::BorrowedStr("nt".to_owned())))
        );
        let fd_bytes = FieldDeserializer::present(b"abc", false);
        assert_eq!(
            de::Deserializer::deserialize_bytes(fd_bytes, ValueVisitor).unwrap(),
            Visited::BorrowedBytes(b"abc".to_vec())
        );
        let fd_str = FieldDeserializer::present(b"abc", false);
        assert_eq!(
            de::Deserializer::deserialize_str(fd_str, ValueVisitor).unwrap(),
            Visited::BorrowedStr("abc".to_owned())
        );
        let fd_string = FieldDeserializer::present(b"abc", false);
        assert_eq!(
            de::Deserializer::deserialize_string(fd_string, ValueVisitor).unwrap(),
            Visited::Str("abc".to_owned())
        );
        let fd_any_err = FieldDeserializer::present(b"\xff\xfe", false);
        assert_eq!(
            de::Deserializer::deserialize_any(fd_any_err, ValueVisitor).unwrap(),
            Visited::BorrowedBytes(b"\xff\xfe".to_vec())
        );

        // FieldDeserializer::missing error paths
        assert_eq!(
            de::Deserializer::deserialize_bool(FieldDeserializer::missing(), ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );
        assert_eq!(
            de::Deserializer::deserialize_i8(FieldDeserializer::missing(), ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );
        assert_eq!(
            de::Deserializer::deserialize_f32(FieldDeserializer::missing(), ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );
        assert_eq!(
            de::Deserializer::deserialize_char(FieldDeserializer::missing(), ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );
        assert_eq!(
            de::Deserializer::deserialize_str(FieldDeserializer::missing(), ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );
        assert_eq!(
            de::Deserializer::deserialize_string(FieldDeserializer::missing(), ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );
        assert_eq!(
            de::Deserializer::deserialize_bytes(FieldDeserializer::missing(), ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );
        assert_eq!(
            de::Deserializer::deserialize_byte_buf(FieldDeserializer::missing(), ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );
        assert_eq!(
            de::Deserializer::deserialize_enum(
                FieldDeserializer::missing(),
                "E",
                &[],
                ValueVisitor
            )
            .unwrap_err()
            .kind(),
            ErrorKind::Serde
        );
        assert_eq!(
            de::Deserializer::deserialize_any(FieldDeserializer::missing(), ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );
        assert_eq!(
            de::Deserializer::deserialize_identifier(FieldDeserializer::missing(), ValueVisitor)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );
        assert_eq!(
            de::Deserializer::deserialize_option(FieldDeserializer::missing(), ValueVisitor)
                .unwrap(),
            Visited::None
        );

        // FieldNulls with Endpoints and Spans
        let mut br = ByteRecord::new();
        br.push_field(b"a");
        br.push_null();
        let nulls_ep = br.null_flags();
        let mut fn_ep = FieldNulls::Endpoints(nulls_ep);
        assert!(!fn_ep.peek());
        assert!(!fn_ep.next());
        assert!(fn_ep.peek());
        assert!(fn_ep.next());
        assert!(!fn_ep.next());

        let mut parser = crate::stream::adapters::SliceReader::with_options(
            b"a,\\N\n",
            crate::config::FormatOptions::CSV.nulls(crate::config::Nulls::Mysql),
            crate::config::ParseOptions::new().headers(crate::config::Headers::None),
        )
        .unwrap();
        let mut line = parser.next_line().unwrap().unwrap();
        let rec = line.record().unwrap();
        let nulls_spans = rec.null_flags();
        let mut field_nulls_spans = FieldNulls::Spans(nulls_spans);
        assert!(!field_nulls_spans.peek());
        assert!(!field_nulls_spans.next());
        assert!(field_nulls_spans.peek());
        assert!(field_nulls_spans.next());
        assert!(!field_nulls_spans.next());

        // Map without headers error
        let de_map_no_hdr =
            CsvDeserializer::new_null_aware(fields.iter().copied(), FieldNulls::Disabled, None);
        assert_eq!(
            <std::collections::HashMap<String, String> as serde::Deserialize>::deserialize(
                de_map_no_hdr,
            )
            .unwrap_err()
            .kind(),
            ErrorKind::Serde
        );

        // Struct without headers
        let de_struct_no_hdr =
            CsvDeserializer::new_null_aware(fields_ts.iter().copied(), FieldNulls::Disabled, None);
        let s: UnheadedStruct = serde::Deserialize::deserialize(de_struct_no_hdr).unwrap();
        assert_eq!(s.a, "hello");
        assert_eq!(s.b, 42);

        // Numeric parsing slow path (fallback)
        let fd_int_slow = FieldDeserializer::present(b"not_an_int", false);
        assert_eq!(
            <i32 as serde::Deserialize>::deserialize(fd_int_slow)
                .unwrap_err()
                .kind(),
            ErrorKind::Serde
        );
        let fd_float_slow = FieldDeserializer::present(b"NaN", false);
        assert!(
            <f64 as serde::Deserialize>::deserialize(fd_float_slow)
                .unwrap()
                .is_nan()
        );

        // Enum unit variant
        let fd_enum = FieldDeserializer::present(b"Foo", false);
        assert_eq!(
            <TestEnum as serde::Deserialize>::deserialize(fd_enum).unwrap(),
            TestEnum::Foo
        );

        // Option Some
        let fd_opt_some = FieldDeserializer::present(b"val", false);
        assert_eq!(
            <Option<String> as serde::Deserialize>::deserialize(fd_opt_some).unwrap(),
            Some("val".to_string())
        );

        // MapDeserializer skipping columns
        let mut cache = crate::serde::struct_cache::StructCache::new();
        let mut headers = ByteRecord::new();
        headers.append_field(b"col1");
        headers.append_field(b"col2");
        cache.sync(Some(&headers));
        let field_slice: &[&[u8]] = &[b"val1", b"val2"];
        let de_map = CsvDeserializer::new_null_aware(
            field_slice.iter().copied(),
            FieldNulls::Disabled,
            Some(HeaderView::Full(&cache)),
        );
        let ps: PartialStruct = serde::Deserialize::deserialize(de_map).unwrap();
        assert_eq!(ps.col2, "val2");
    }

    #[test]
    fn exhausted_null_flag_iterators_stay_false() {
        let record = ByteRecord::new();
        let mut endpoints = FieldNulls::Endpoints(record.null_flags());
        assert!(!endpoints.next());
        assert!(!endpoints.next());

        let spans = crate::span::SpanSet::new();
        let scratch = Vec::new();
        let record = crate::record::Record::new(spans.resolved(b"", &scratch), 0..0, 0)
            .with_null_aware(true);
        let mut spans = FieldNulls::Spans(record.null_flags());
        assert!(!spans.next());
        assert!(!spans.next());
    }

    #[test]
    fn deserialization_shape_errors_keep_their_diagnostics() {
        let fields: &[&[u8]] = &[b"value"];
        let deserializer =
            CsvDeserializer::new_null_aware(fields.iter().copied(), FieldNulls::Disabled, None);
        let error =
            <std::collections::BTreeMap<String, String> as serde::Deserialize>::deserialize(
                deserializer,
            )
            .expect_err("maps need headers");
        assert!(error.to_string().contains(
            "cannot deserialize a map from a CSV record without headers; set ParseOptions::headers and deserialize through the parser, for example with Line::deserialized"
        ));

        let error = FieldDeserializer::missing()
            .require()
            .expect_err("a missing required field must fail");
        assert!(error.to_string().contains("required CSV field is absent"));

        let error = de::Deserializer::deserialize_char(
            FieldDeserializer::present(b"", false),
            ValueVisitor,
        )
        .expect_err("an empty character must fail");
        assert!(
            error
                .to_string()
                .contains("expected a single character, got an empty field")
        );

        let error = de::Deserializer::deserialize_seq(
            FieldDeserializer::present(b"value", false),
            ValueVisitor,
        )
        .expect_err("a sequence cannot occupy one field");
        assert!(error.to_string().contains(
            "sequences are not supported as values within a single CSV field; use a top-level sequence for multiple fields"
        ));

        let error = de::Deserializer::deserialize_tuple_struct(
            FieldDeserializer::present(b"value", false),
            "Pair",
            2,
            ValueVisitor,
        )
        .expect_err("a tuple struct cannot occupy one field");
        assert!(
            error
                .to_string()
                .contains("tuple structs are not supported as values within a single CSV field")
        );

        let error = de::Deserializer::deserialize_map(
            FieldDeserializer::present(b"value", false),
            ValueVisitor,
        )
        .expect_err("a map cannot occupy one field");
        assert!(
            error
                .to_string()
                .contains("maps are not supported as values within a single CSV field")
        );

        let error = de::Deserializer::deserialize_struct(
            FieldDeserializer::present(b"value", false),
            "Nested",
            &[],
            ValueVisitor,
        )
        .expect_err("a struct cannot occupy one field");
        assert!(
            error
                .to_string()
                .contains("structs are not supported as values within a single CSV field")
        );
    }

    #[test]
    fn sequence_errors_report_the_exact_field_index() {
        let fields: &[&[u8]] = &[b"1", b"not-a-number"];
        let deserializer =
            CsvDeserializer::new_null_aware(fields.iter().copied(), FieldNulls::Disabled, None);
        let error = <(u32, u32) as serde::Deserialize>::deserialize(deserializer)
            .expect_err("the second field is invalid");
        assert_eq!(error.location().field, 1);
    }

    #[test]
    fn struct_observation_records_ignored_columns() {
        #[derive(Debug, serde::Deserialize, PartialEq)]
        struct OnlyKept {
            kept: String,
        }

        let mut headers = ByteRecord::new();
        headers.push_field("ignored");
        headers.push_field("kept");
        let fields: &[&[u8]] = &[b"drop", b"keep"];
        let mut cache = StructCache::new();
        cache.sync(Some(&headers));

        let deserializer = CsvDeserializer::new_null_aware(
            fields.iter().copied(),
            FieldNulls::Disabled,
            Some(HeaderView::Full(&cache)),
        );
        let value = OnlyKept::deserialize(deserializer).expect("the kept field deserializes");
        assert_eq!(
            value,
            OnlyKept {
                kept: "keep".to_owned()
            }
        );
        cache.commit();
        assert!(mask_contains(cache.ignored_mask(), 0));
        assert!(!mask_contains(cache.ignored_mask(), 1));
    }

    #[test]
    fn maps_neither_skip_learned_columns_nor_observe_ignored_values() {
        use serde::de::{IgnoredAny, Visitor};

        #[derive(Debug, serde::Deserialize)]
        struct OnlyKept {
            kept: String,
        }

        #[derive(Debug)]
        struct IgnoreValues;

        impl<'de> serde::Deserialize<'de> for IgnoreValues {
            fn deserialize<D: de::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct IgnoreVisitor;

                impl<'de> Visitor<'de> for IgnoreVisitor {
                    type Value = IgnoreValues;

                    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                        formatter.write_str("a CSV map")
                    }

                    fn visit_map<A: de::MapAccess<'de>>(
                        self,
                        mut map: A,
                    ) -> Result<Self::Value, A::Error> {
                        while map.next_key::<String>()?.is_some() {
                            map.next_value::<IgnoredAny>()?;
                        }
                        Ok(IgnoreValues)
                    }
                }

                deserializer.deserialize_map(IgnoreVisitor)
            }
        }

        let mut headers = ByteRecord::new();
        headers.push_field("ignored");
        headers.push_field("kept");
        let fields: &[&[u8]] = &[b"drop", b"keep"];
        let mut cache = StructCache::new();
        cache.sync(Some(&headers));

        let train = CsvDeserializer::new_null_aware(
            fields.iter().copied(),
            FieldNulls::Disabled,
            Some(HeaderView::Full(&cache)),
        );
        let row = OnlyKept::deserialize(train).expect("training struct");
        assert_eq!(row.kept, "keep");
        cache.commit();
        assert!(mask_contains(cache.ignored_mask(), 0));

        let map = CsvDeserializer::new_null_aware(
            fields.iter().copied(),
            FieldNulls::Disabled,
            Some(HeaderView::Full(&cache)),
        );
        let decoded =
            <std::collections::BTreeMap<String, String>>::deserialize(map).expect("full map");
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded.get("ignored").map(String::as_str), Some("drop"));
        assert_eq!(decoded.get("kept").map(String::as_str), Some("keep"));

        cache.reset();
        cache.sync(Some(&headers));
        assert!(!cache.begin_struct("", "Pending", 0));
        let ignored = CsvDeserializer::new_null_aware(
            fields.iter().copied(),
            FieldNulls::Disabled,
            Some(HeaderView::Full(&cache)),
        );
        IgnoreValues::deserialize(ignored).expect("ignored values are accepted");
        cache.commit();
        assert_eq!(
            cache.ignored_mask(),
            0,
            "map values must not train the struct skip cache"
        );
    }

    #[test]
    fn map_skipping_consumes_fields_and_stops_at_the_header_boundary() {
        use serde::de::MapAccess as _;

        let mut headers = ByteRecord::new();
        headers.push_field("ignored");
        headers.push_field("kept");
        let mut cache = StructCache::new();
        cache.sync(Some(&headers));
        assert!(!cache.begin_struct("", "OnlyKept", 0));
        cache.note_ignored(0);
        cache.commit();

        let fields: &[&[u8]] = &[b"drop", b"keep"];
        let nullable = fields.iter().copied().map(|field| (field, false));
        let mut map = SkippedMapDeserializer::new(&cache, nullable);
        assert_eq!(map.next_key::<String>().unwrap().as_deref(), Some("kept"));
        assert_eq!(map.next_value::<String>().unwrap(), "keep");
        assert_eq!(map.next_key::<String>().unwrap(), None);
        assert_eq!(map.column, cache.columns);

        let mut one_header = ByteRecord::new();
        one_header.push_field("only");
        let mut boundary_cache = StructCache::new();
        boundary_cache.sync(Some(&one_header));
        assert!(!boundary_cache.begin_struct("", "NoneKept", 0));
        boundary_cache.note_ignored(0);
        boundary_cache.note_ignored(1);
        boundary_cache.commit();

        let fields: &[&[u8]] = &[b"drop"];
        let nullable = fields.iter().copied().map(|field| (field, false));
        let mut map = SkippedMapDeserializer::new(&boundary_cache, nullable);
        assert_eq!(map.next_key::<String>().unwrap(), None);
        assert_eq!(
            map.column, boundary_cache.columns,
            "skipping must not advance beyond the header count"
        );
    }

    #[test]
    fn skipped_maps_support_entry_visitors_and_name_key_value_errors() {
        use serde::de::MapAccess as _;

        let mut headers = ByteRecord::new();
        headers.push_field("ignored");
        headers.push_field("kept");
        let mut cache = StructCache::new();
        cache.sync(Some(&headers));
        assert!(!cache.begin_struct("", "OnlyKept", 0));
        cache.note_ignored(0);
        cache.commit();

        let fields = [(b"drop".as_slice(), false), (b"42".as_slice(), false)];
        let mut map = SkippedMapDeserializer::new(&cache, fields.into_iter());
        assert_eq!(
            map.next_entry::<String, u32>().expect("kept entry"),
            Some(("kept".to_owned(), 42))
        );
        assert_eq!(map.next_entry::<String, u32>().expect("map end"), None);

        let fields = [(b"drop".as_slice(), false), (b"invalid".as_slice(), false)];
        let mut map = SkippedMapDeserializer::new(&cache, fields.into_iter());
        assert_eq!(
            map.next_key::<String>().expect("key").as_deref(),
            Some("kept")
        );
        let error = map.next_value::<u32>().expect_err("invalid kept value");
        assert_eq!(error.location().field, 1);
        assert_eq!(error.field_name(), Some("kept"));
    }

    #[test]
    fn invalid_header_errors_begin_at_the_invalid_column() {
        use serde::de::MapAccess as _;

        let mut headers = ByteRecord::new();
        headers.push_field("valid");
        headers.push_field(b"\xff");
        let mut cache = StructCache::new();
        cache.sync(Some(&headers));
        let fields: &[&[u8]] = &[b"first", b"second"];
        let nullable = fields.iter().copied().map(|field| (field, false));
        let mut map = MapDeserializer::full(&cache, nullable, false);

        assert_eq!(
            map.next_key::<String>().expect("valid key").as_deref(),
            Some("valid")
        );
        assert_eq!(map.next_value::<String>().expect("valid value"), "first");
        let error = map
            .next_key::<String>()
            .expect_err("the second header is invalid");
        assert!(error.to_string().contains("CSV header is not valid UTF-8"));
    }

    #[test]
    fn map_value_errors_keep_the_header_name_and_column_index() {
        #[derive(Debug, serde::Deserialize)]
        #[expect(dead_code, reason = "deserialization fails on the second field")]
        struct Numbers {
            first: u32,
            second: u32,
        }

        let mut headers = ByteRecord::new();
        headers.push_field("first");
        headers.push_field("second");
        let fields: &[&[u8]] = &[b"1", b"bad"];
        let mut cache = StructCache::new();
        cache.sync(Some(&headers));
        let deserializer = CsvDeserializer::new_null_aware(
            fields.iter().copied(),
            FieldNulls::Disabled,
            Some(HeaderView::Full(&cache)),
        );
        let error = Numbers::deserialize(deserializer).expect_err("second is not a number");
        assert_eq!(error.location().field, 1);
        assert_eq!(error.field_name(), Some("second"));
    }

    #[test]
    fn map_size_hint_tracks_remaining_header_columns() {
        use serde::de::MapAccess as _;

        let mut headers = ByteRecord::new();
        headers.push_field("a");
        headers.push_field("b");
        headers.push_field("c");
        let fields: &[&[u8]] = &[b"1", b"2", b"3"];
        let mut cache = StructCache::new();
        cache.sync(Some(&headers));
        let nullable = fields.iter().copied().map(|field| (field, false));
        let mut map = MapDeserializer::full(&cache, nullable, false);

        assert_eq!(map.size_hint(), Some(3));
        assert_eq!(map.next_key::<String>().unwrap().as_deref(), Some("a"));
        assert_eq!(map.next_value::<String>().unwrap(), "1");
        assert_eq!(map.size_hint(), Some(2));
        assert_eq!(map.next_key::<String>().unwrap().as_deref(), Some("b"));
        assert_eq!(map.next_value::<String>().unwrap(), "2");
        assert_eq!(map.size_hint(), Some(1));
        assert_eq!(map.next_key::<String>().unwrap().as_deref(), Some("c"));
        assert_eq!(map.next_value::<String>().unwrap(), "3");
        assert_eq!(map.size_hint(), Some(0));
    }
}

// ── RecordSerializer ─────────────────────────────────────────────────────────────
