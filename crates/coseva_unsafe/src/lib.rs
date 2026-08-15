#![no_std]
#![doc(hidden)]
#![cfg_attr(coverage_nightly, feature(coverage_attribute))]
#![expect(
    clippy::inline_always,
    clippy::multiple_unsafe_ops_per_block,
    clippy::must_use_candidate,
    clippy::too_many_lines,
    clippy::unnecessary_semicolon,
    reason = "private hot-path internals retain the code shape and API annotations of their \
              former crate-private definitions"
)]
#![cfg_attr(
    target_arch = "x86_64",
    expect(
        clippy::question_mark,
        reason = "private x86_64 hot-path internals retain explicit option checks"
    )
)]
//! Internal implementation details for the [`coseva`](https://docs.rs/coseva) crate.
//!
//! Do not depend on this crate directly. Use [`coseva`](https://docs.rs/coseva) instead.

extern crate alloc;
#[cfg(any(feature = "std", test))]
extern crate std;

pub mod buf;
pub mod bytes;
pub mod quote_scan;
pub mod reclaim;
pub mod record;
pub mod search;
pub mod span;
pub mod storage;
#[cfg(feature = "std")]
pub mod sync;
#[cfg(feature = "benchmarking")]
pub mod tuning;
pub mod xxh3;
