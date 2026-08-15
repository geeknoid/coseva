//! The header-name lookup and the pieces that keep it cheap to build.
//!
//! The lookup is built lazily, because the paths that read it — looking a
//! column up or filtering by name, and mapping a wide typed record — are the
//! exception. The Serde path and narrow typed decoding resolve their columns by
//! scanning the header record directly, so for the common case of parsing a
//! file into a struct the lookup is never built at all.
//!
//! The header names come from the input, so whoever wrote the file chooses them,
//! and no choice of names may make the lookup slow. The hash is unkeyed, because
//! without `std` there is no randomness to key it with, so names can be built to
//! collide in all 64 bits or to crowd one stretch of the table. The bound is
//! therefore structural rather than secret.
//!
//! An ordinary header row goes into an open-addressed table at most half full,
//! where a name probes at most [`PROBE_LIMIT`] slots, so building it is linear
//! and a lookup costs a bounded number of probes. A row that defeats the table
//! — a name that would probe further, or a name that repeats — is indexed
//! instead by sorting its columns by the hash of their names, then by name, then
//! by column, and searched by bisection. That takes O(n log n) comparisons to
//! build and O(log n) to look up, whatever the names.
//!
//! In both forms the hash only makes most comparisons cheap: the bytes of two
//! names are compared only when their hashes are equal, which happens for a
//! repeated name and for names built to collide. Colliding names make each such
//! comparison read the names, but they never add comparisons.
//!
//! The lookup copies no name. It holds column numbers and reads a name back from
//! the header record when it has to compare one, because the engine owns that
//! record for exactly as long as it owns the lookup.

#[cfg(all(not(feature = "std"), not(test)))]
use alloc::vec::Vec;
use core::slice;

use crate::ByteRecord;

/// The most slots a name may probe in the table. A header row that needs more
/// is indexed by sorting instead.
const PROBE_LIMIT: usize = 64;

/// A table slot holding no name.
///
/// Storing `0` for the vacant key lets the table allocate zeroed memory
/// directly via `calloc` instead of running an initialization loop. Occupied
/// slots always store a non-zero `table_key(hash)` while preserving the raw
/// `hash` for bucket placement (`home_with_shift`) and the sorted fallback.
const VACANT: (u64, usize) = (0, 0);

#[inline]
const fn table_key(hash: u64) -> u64 {
    if hash == 0 { 1 } else { hash }
}

/// Maps a header name to the columns carrying it.
///
/// A bounded hash table, or a sorted index when the table would not stay
/// bounded; see the module docs.
#[derive(Debug, Default)]
pub(crate) struct HeaderLookup {
    /// The table or the sorted index, as `sorted` says.
    ///
    /// The table has a power-of-two number of slots, at least twice the number
    /// of columns, and each slot holds a non-zero hash key and its zero-based
    /// column, or `(0, 0)` when the slot is vacant. The sorted index holds
    /// the raw hash of each column's name and the column, in ascending order.
    entries: Vec<(u64, usize)>,
    /// The columns a sorted lookup returns a run of, populated only when
    /// `sorted` is true.
    order: Vec<usize>,
    /// Whether `entries` is the sorted index rather than the table.
    sorted: bool,
}

impl HeaderLookup {
    /// Forget every entry, keeping the allocations for the next header row.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.sorted = false;
    }

    /// Build the lookup over `headers`, replacing whatever it held.
    #[inline]
    pub(crate) fn rebuild(&mut self, headers: &ByteRecord) {
        self.rebuild_with(headers.len(), |column| field(headers, column));
    }

    /// The columns named `name`, in ascending order, or none if no column
    /// carries it.
    ///
    /// `headers` must be the record the lookup was built over.
    #[inline]
    pub(crate) fn get(&self, headers: &ByteRecord, name: &[u8]) -> &[usize] {
        self.get_with(name, |column| field(headers, column))
    }

    /// Build the lookup over `columns` names, replacing whatever it held.
    ///
    /// `name_of` returns the name of a column below `columns`.
    #[inline]
    pub(crate) fn rebuild_with<'n>(&mut self, columns: usize, name_of: impl Fn(usize) -> &'n [u8]) {
        self.clear();
        if columns == 0 {
            return;
        }
        let cap = (2 * columns).next_power_of_two();
        if self.entries.capacity() == 0 {
            self.entries = alloc::vec![VACANT; cap];
        } else {
            self.entries.resize(cap, VACANT);
        }
        let mask = cap - 1;
        let shift = u64::BITS - cap.trailing_zeros();
        for column in 0..columns {
            let name = name_of(column);
            if !self.insert(hash_name(name), column, name, &name_of, mask, shift) {
                self.sort(columns, name_of);
                return;
            }
        }
    }

    /// Put `column`, named `name`, into the table, or return `false` if the
    /// name repeats or would probe past [`PROBE_LIMIT`].
    #[inline]
    fn insert<'n>(
        &mut self,
        hash: u64,
        column: usize,
        name: &[u8],
        name_of: impl Fn(usize) -> &'n [u8],
        mask: usize,
        shift: u32,
    ) -> bool {
        let key = table_key(hash);
        let mut slot = home_with_shift(hash, shift);
        for _ in 0..PROBE_LIMIT {
            let entry = &mut self.entries[slot];
            if entry.0 == 0 {
                *entry = (key, column);
                return true;
            }
            if entry.0 == key && short_eq(name_of(entry.1), name) {
                return false;
            }
            slot = (slot + 1) & mask;
        }
        false
    }

    /// Replace the table with the sorted index over `columns` names.
    fn sort<'n>(&mut self, columns: usize, name_of: impl Fn(usize) -> &'n [u8]) {
        self.entries.clear();
        self.entries
            .extend((0..columns).map(|column| (hash_name(name_of(column)), column)));
        self.entries.sort_unstable();
        self.order.clear();
        self.order
            .extend(self.entries.iter().map(|&(_, column)| column));
        let mut start = 0;
        for run in self.entries.chunk_by(|left, right| left.0 == right.0) {
            let end = start + run.len();
            if run.len() > 1 {
                self.order[start..end].sort_unstable_by(|&left, &right| {
                    name_of(left).cmp(name_of(right)).then(left.cmp(&right))
                });
            }
            start = end;
        }
        self.sorted = true;
    }

    /// The columns named `name`, in ascending order, or none if no column
    /// carries it.
    ///
    /// `name_of` must return the names the lookup was built over.
    #[inline]
    pub(crate) fn get_with<'n>(
        &self,
        name: &[u8],
        name_of: impl Fn(usize) -> &'n [u8],
    ) -> &[usize] {
        let hash = hash_name(name);
        if self.sorted {
            return self.get_sorted(hash, name, name_of);
        }
        if self.entries.is_empty() {
            return &[];
        }
        let key = table_key(hash);
        let mask = self.entries.len() - 1;
        let shift = u64::BITS - self.entries.len().trailing_zeros();
        let mut slot = home_with_shift(hash, shift);
        for _ in 0..PROBE_LIMIT {
            let (stored, column) = self.entries[slot];
            if stored == 0 {
                break;
            }
            if stored == key && short_eq(name_of(column), name) {
                return slice::from_ref(&self.entries[slot].1);
            }
            slot = (slot + 1) & mask;
        }
        &[]
    }

    #[cold]
    fn get_sorted<'n>(
        &self,
        hash: u64,
        name: &[u8],
        name_of: impl Fn(usize) -> &'n [u8],
    ) -> &[usize] {
        let start = self.entries.partition_point(|&(key, _)| key < hash);
        let len = self.entries[start..].partition_point(|&(key, _)| key == hash);
        let run = &self.order[start..start + len];
        let rest = &run[run.partition_point(|&column| name_of(column) < name)..];
        &rest[..rest.partition_point(|&column| name_of(column) == name)]
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "slot index is bounded by table capacity which always fits in usize"
)]
const fn home_with_shift(hash: u64, shift: u32) -> usize {
    (hash >> shift) as usize
}

#[inline]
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

/// The name of `column` in `headers`, which always has one.
#[inline]
fn field(headers: &ByteRecord, column: usize) -> &[u8] {
    headers.get(column).unwrap_or_default()
}

/// The hash of a name.
///
/// The mix is the familiar rotate-xor-multiply used by `rustc` itself. It is not
/// a strong hash and the lookup does not rely on it being one: names that hash
/// alike cost a comparison of their bytes, and never an unbounded search.
#[inline]
pub(crate) fn hash_name(name: &[u8]) -> u64 {
    let mut state = 0_u64;
    let mut rest = name;
    if rest.len() >= 8 {
        while let Some((chunk, tail)) = rest.split_first_chunk::<8>() {
            state = mix(state, u64::from_le_bytes(*chunk));
            // gamma::skip(stmt.delete_assign, reason = "an eight-byte chunk would be processed forever")
            rest = tail;
        }
    }
    // The tail is folded in two more fixed-width steps rather than byte-by-byte,
    // so a name of any length costs at most three mixes after its whole words.
    if let Some((chunk, tail)) = rest.split_first_chunk::<4>() {
        state = mix(state, u64::from(u32::from_le_bytes(*chunk)));
        rest = tail;
    }
    let remainder = match rest {
        [] => 0,
        &[a] => u64::from(a),
        &[a, b] => (u64::from(a) << 8) | u64::from(b),
        &[a, b, c] => (u64::from(a) << 16) | (u64::from(b) << 8) | u64::from(c),
        _ => unreachable!(),
    };
    // Unconditional, so that trailing bytes cannot alias a shorter name whose
    // whole words are identical.
    mix(state, remainder ^ name.len() as u64)
}

/// Multiplier for the mix. An odd constant with a well-distributed bit pattern,
/// which is all the mix requires of it.
const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

/// Fold one machine word into the hash state.
#[inline]
const fn mix(state: u64, word: u64) -> u64 {
    (state.rotate_left(5) ^ word).wrapping_mul(SEED)
}

#[cfg_attr(coverage_nightly, coverage(off))]
#[cfg(test)]
mod header_lookup_tests {
    use core::cell::Cell;

    use super::{HeaderLookup, SEED, hash_name};
    use crate::ByteRecord;

    fn record(names: &[&[u8]]) -> ByteRecord {
        names.iter().copied().collect()
    }

    /// The inverse of `SEED` modulo 2^64, by Newton's iteration.
    fn seed_inverse() -> u64 {
        let mut inverse = SEED;
        for _ in 0..5 {
            inverse = inverse.wrapping_mul(2_u64.wrapping_sub(SEED.wrapping_mul(inverse)));
        }
        assert_eq!(SEED.wrapping_mul(inverse), 1);
        inverse
    }

    /// The eight-byte name that hashes to `hash`.
    ///
    /// One word and the length are mixed in, and each mix is invertible, so a
    /// caller can choose the hash of a name outright.
    fn name_hashing_to(hash: u64) -> [u8; 8] {
        let inverse = seed_inverse();
        let state = (hash.wrapping_mul(inverse) ^ 8).rotate_right(5);
        let name = state.wrapping_mul(inverse).to_le_bytes();
        assert_eq!(hash_name(&name), hash);
        name
    }

    /// A sixteen-byte name starting with `first` that hashes to `hash`, so names
    /// with different first words collide in all 64 bits.
    fn colliding_name(first: u64, hash: u64) -> [u8; 16] {
        let inverse = seed_inverse();
        let before_length = (hash.wrapping_mul(inverse) ^ 16).rotate_right(5);
        let second = first.wrapping_mul(SEED).rotate_left(5) ^ before_length.wrapping_mul(inverse);
        let mut name = [0; 16];
        name[..8].copy_from_slice(&first.to_le_bytes());
        name[8..].copy_from_slice(&second.to_le_bytes());
        assert_eq!(hash_name(&name), hash);
        name
    }

    #[test]
    fn colliding_names_keep_their_own_columns() {
        let names = [
            colliding_name(1, 7),
            colliding_name(2, 7),
            colliding_name(3, 7),
        ];
        let headers = record(&[&names[0], &names[1], &names[2]]);
        let mut lookup = HeaderLookup::default();
        lookup.rebuild(&headers);

        for (index, name) in names.iter().enumerate() {
            assert_eq!(lookup.get(&headers, name), &[index]);
        }
    }

    #[test]
    fn a_duplicate_joins_its_own_name_rather_than_the_one_it_collided_with() {
        let alpha = colliding_name(1, 7);
        let beta = colliding_name(2, 7);
        let headers = record(&[&alpha, &beta, &alpha]);
        let mut lookup = HeaderLookup::default();
        lookup.rebuild(&headers);

        assert_eq!(lookup.get(&headers, &alpha), &[0, 2]);
        assert_eq!(lookup.get(&headers, &beta), &[1]);
    }

    #[test]
    fn an_absent_name_is_not_found_among_colliding_names() {
        let headers = record(&[&colliding_name(1, 7), &colliding_name(3, 7)]);
        let mut lookup = HeaderLookup::default();
        lookup.rebuild(&headers);

        assert_eq!(lookup.get(&headers, &colliding_name(2, 7)), &[] as &[usize]);
        assert_eq!(lookup.get(&headers, &colliding_name(4, 7)), &[] as &[usize]);
    }

    #[test]
    fn names_resolve_to_their_columns() {
        let headers = record(&[b"alpha", b"beta", b"alpha"]);
        let mut lookup = HeaderLookup::default();
        lookup.rebuild(&headers);

        assert_eq!(lookup.get(&headers, b"alpha"), &[0, 2]);
        assert_eq!(lookup.get(&headers, b"beta"), &[1]);
        assert_eq!(lookup.get(&headers, b"gamma"), &[] as &[usize]);
    }

    #[test]
    fn clear_and_rebuild_remove_every_stale_name() {
        let first = record(&[b"alpha", b"beta", b"alpha"]);
        let second = record(&[b"gamma"]);
        let mut lookup = HeaderLookup::default();

        lookup.rebuild(&first);
        lookup.clear();
        assert_eq!(lookup.order, &[] as &[usize]);
        assert_eq!(lookup.get(&first, b"alpha"), &[] as &[usize]);

        lookup.rebuild(&first);
        lookup.rebuild(&second);
        assert_eq!(lookup.order, &[] as &[usize]);
        assert!(!lookup.sorted);
        assert_eq!(lookup.get(&second, b"alpha"), &[] as &[usize]);
        assert_eq!(lookup.get(&second, b"gamma"), &[0]);

        lookup.rebuild(&record(&[]));
        assert_eq!(lookup.get(&second, b"gamma"), &[] as &[usize]);
    }

    /// Names that share a home slot, fill one stretch of the table, or collide
    /// in all 64 bits are what a header row built against the hash looks like.
    /// Building over them and finding each one must still read only
    /// O(n log n) names.
    #[test]
    fn crafted_header_names_cost_a_bounded_number_of_comparisons() {
        const COUNT: usize = 4096;
        let homed: Vec<Vec<u8>> = (0..COUNT as u64)
            .map(|offset| name_hashing_to(0x5eed_0000 + offset).to_vec())
            .collect();
        let clustered: Vec<Vec<u8>> = (0..COUNT as u64)
            .map(|slot| name_hashing_to(slot << 51).to_vec())
            .collect();
        let colliding: Vec<Vec<u8>> = (0..COUNT as u64)
            .map(|first| colliding_name(first, 0x5eed).to_vec())
            .collect();
        let bound = 8 * COUNT * COUNT.ilog2() as usize;

        for (shape, names) in [
            ("homed", homed),
            ("clustered", clustered),
            ("colliding", colliding),
            ("duplicate", vec![b"same".to_vec(); 2]),
        ] {
            let reads = Cell::new(0_usize);
            let name_of = |column: usize| {
                reads.set(reads.get() + 1);
                names[column].as_slice()
            };
            let mut lookup = HeaderLookup::default();
            lookup.rebuild_with(names.len(), name_of);
            for (index, name) in names.iter().enumerate() {
                let expected = if shape == "duplicate" {
                    vec![0, 1]
                } else {
                    vec![index]
                };
                assert_eq!(
                    lookup.get_with(name, name_of),
                    expected,
                    "{shape} name {index}"
                );
            }
            assert!(lookup.get_with(b"absent", name_of).is_empty(), "{shape}");
            assert!(
                reads.get() <= bound,
                "{shape} names read {} names, more than {bound}",
                reads.get()
            );
        }
    }

    #[test]
    fn header_hash_covers_every_chunk_and_tail_width() {
        let cases = [
            (&b""[..], 0x0000_0000_0000_0000),
            (&b"a"[..], 0x8ec8_a4ae_acc3_f7e0),
            (&b"abc"[..], 0xb756_958f_b746_01e0),
            (&b"abcde"[..], 0x8c33_229a_137f_aaea),
            (&b"abcdefgh"[..], 0xd434_aa35_efa3_16c4),
            (&b"abcdefghi"[..], 0x8fb2_eed4_0cf4_be0c),
            (&b"abcdefghijkl"[..], 0xde13_704a_bf63_1b57),
            (&b"abcdefghijklm"[..], 0xc7b8_a053_071c_43a3),
            (&b"abcdefghijklmnopq"[..], 0x375f_a916_6a94_194f),
        ];

        for (name, expected) in cases {
            assert_eq!(hash_name(name), expected, "wrong hash for {name:?}");
        }
    }
}
