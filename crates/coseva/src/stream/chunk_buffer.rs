//! Pooled output chunk buffer backed by [`bytesbuf::BytesBuf`].

use bytesbuf::mem::Memory;
use bytesbuf::{BytesBuf, BytesView};
use core::num::NonZeroUsize;

/// Accumulates committed encoded CSV bytes into pooled memory and slices out
/// `chunk_size`-bounded [`BytesView`] blocks.
#[derive(Debug)]
pub(super) struct ChunkBuffer<'m> {
    bytes: BytesBuf,
    memory: &'m (dyn Memory + Sync),
    chunk_size: NonZeroUsize,
}

impl<'m> ChunkBuffer<'m> {
    /// Create an empty chunk buffer backed by `memory` with target `chunk_size`.
    pub(super) fn new(memory: &'m (dyn Memory + Sync), chunk_size: NonZeroUsize) -> Self {
        Self {
            bytes: BytesBuf::new(),
            memory,
            chunk_size,
        }
    }

    /// Append a slice of committed record bytes into the pooled buffer.
    #[inline]
    pub(super) fn put_slice(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.bytes.remaining_capacity() < data.len() {
            let additional = data.len().max(self.chunk_size.get());
            self.bytes.reserve(additional, self.memory);
        }
        self.bytes.put_slice(data);
    }

    /// Take one full chunk of exactly `chunk_size` bytes when at least that
    /// many bytes are buffered.
    #[inline]
    pub(super) fn take_full_chunk(&mut self) -> Option<BytesView> {
        let size = self.chunk_size.get();
        (self.bytes.len() >= size).then(|| self.bytes.consume(size))
    }

    /// Take all currently buffered bytes, or `None` when empty.
    #[inline]
    pub(super) fn take_all(&mut self) -> Option<BytesView> {
        if self.bytes.is_empty() {
            None
        } else {
            let len = self.bytes.len();
            Some(self.bytes.consume(len))
        }
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "std")]
    #[test]
    fn chunk_buffer_emits_full_chunks_and_flushes_tail() {
        let memory = bytesbuf::mem::GlobalPool::new();
        let mut buf = ChunkBuffer::new(&memory, NonZeroUsize::new(4).expect("nonzero"));
        assert!(buf.bytes.is_empty());
        buf.put_slice(b"ab");
        assert_eq!(buf.bytes.len(), 2);
        assert!(buf.take_full_chunk().is_none());

        buf.put_slice(b"cdefg");
        let first = buf.take_full_chunk().expect("first chunk");
        assert_eq!(first.to_vec(), b"abcd");
        assert!(buf.take_full_chunk().is_none());

        let tail = buf.take_all().expect("tail");
        assert_eq!(tail.to_vec(), b"efg");
        assert!(buf.take_all().is_none());
        assert!(buf.bytes.is_empty());
    }
}
