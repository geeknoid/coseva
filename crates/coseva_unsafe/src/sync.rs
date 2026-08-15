//! Safe concurrency primitives used by `coseva::parallel`.
//!
//! All `unsafe` memory management lives here behind safe, panic-safe APIs so
//! the `coseva` crate can keep `#![forbid(unsafe_code)]`.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::fmt;
use core::mem::{self, ManuallyDrop, MaybeUninit};
use core::ptr;
use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, PoisonError};

const SENDER_CLOSED: u8 = 1 << 0;
const RECEIVER_CLOSED: u8 = 1 << 1;

const SEND_WAITING: u8 = 1 << 0;
const RECV_WAITING: u8 = 1 << 1;

/// Cache-line padded wrapper to prevent false sharing between producer and
/// consumer indices.
#[repr(align(64))]
struct CachePadded<T>(T);

/// Error returned by [`SpscSender::try_send`].
#[derive(Debug, Eq, PartialEq)]
pub enum SpscTrySendError<T> {
    Full(T),
    Disconnected(T),
}

/// Error returned by [`SpscReceiver::try_recv`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpscTryRecvError {
    Empty,
    Disconnected,
}

/// Error returned by [`SpscReceiver::recv`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpscRecvError;

struct SpscState<T> {
    buf: Box<[UnsafeCell<MaybeUninit<T>>]>,
    mask: usize,
    limit: usize,
    tail: CachePadded<AtomicUsize>,
    head: CachePadded<AtomicUsize>,
    closed: AtomicU8,
    waiters: AtomicU8,
    wait_lock: Mutex<()>,
    wait_cv: Condvar,
}

// SAFETY: Access to each ring slot is strictly partitioned between the single
// producer (`tail`) and single consumer (`head`) via Acquire/Release handoffs.
unsafe impl<T: Send> Sync for SpscState<T> {}

impl<T> SpscState<T> {
    fn wake(&self) {
        let _guard = self
            .wait_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.wait_cv.notify_all();
    }
}

impl<T> Drop for SpscState<T> {
    fn drop(&mut self) {
        let mut head = *self.head.0.get_mut();
        let tail = *self.tail.0.get_mut();
        while head != tail {
            // SAFETY: Every slot in `head..tail` was initialized by the
            // producer and never read by the consumer, and `&mut self`
            // guarantees exclusive access.
            unsafe {
                (*self.buf[head & self.mask].get()).assume_init_drop();
            }
            head = head.wrapping_add(1);
        }
    }
}

/// Single-producer half of a bounded SPSC channel.
pub struct SpscSender<T> {
    state: Arc<SpscState<T>>,
}

// SAFETY: `SpscSender` may be moved across threads (single producer at a time).
unsafe impl<T: Send> Send for SpscSender<T> {}

/// Single-consumer half of a bounded SPSC channel.
pub struct SpscReceiver<T> {
    state: Arc<SpscState<T>>,
}

// SAFETY: `SpscReceiver` may be moved across threads (single consumer at a time).
unsafe impl<T: Send> Send for SpscReceiver<T> {}

/// Creates a bounded single-producer single-consumer channel holding up to
/// `capacity` items (at least 1).
pub fn spsc_channel<T>(capacity: usize) -> (SpscSender<T>, SpscReceiver<T>) {
    let limit = capacity.max(1);
    let ring = limit.next_power_of_two();
    let mut slots = Vec::with_capacity(ring);
    for _ in 0..ring {
        slots.push(UnsafeCell::new(MaybeUninit::uninit()));
    }
    let state = Arc::new(SpscState {
        buf: slots.into_boxed_slice(),
        mask: ring - 1,
        limit,
        tail: CachePadded(AtomicUsize::new(0)),
        head: CachePadded(AtomicUsize::new(0)),
        closed: AtomicU8::new(0),
        waiters: AtomicU8::new(0),
        wait_lock: Mutex::new(()),
        wait_cv: Condvar::new(),
    });
    (
        SpscSender {
            state: Arc::clone(&state),
        },
        SpscReceiver { state },
    )
}

impl<T> SpscSender<T> {
    /// Attempts to enqueue `value` without blocking.
    #[inline]
    pub fn try_send(&self, value: T) -> Result<(), SpscTrySendError<T>> {
        let s = &*self.state;
        if s.closed.load(Ordering::Acquire) & RECEIVER_CLOSED != 0 {
            return Err(SpscTrySendError::Disconnected(value));
        }
        let tail = s.tail.0.load(Ordering::Relaxed);
        let head = s.head.0.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= s.limit {
            return Err(SpscTrySendError::Full(value));
        }
        // SAFETY: `tail - head < limit <= ring` and we are the sole producer, so slot
        // `tail & mask` is uninitialized and exclusively owned by us until
        // `tail` is published with Release.
        unsafe {
            (*s.buf[tail & s.mask].get()).write(value);
        }
        s.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        fence(Ordering::SeqCst);
        if s.waiters.load(Ordering::Relaxed) & RECV_WAITING != 0 {
            s.wake();
        }
        Ok(())
    }

    /// Enqueues `value`, blocking until space is available or the receiver
    /// disconnects.
    #[inline]
    pub fn send(&self, mut value: T) -> Result<(), T> {
        loop {
            match self.try_send(value) {
                Ok(()) => return Ok(()),
                Err(SpscTrySendError::Disconnected(v)) => return Err(v),
                Err(SpscTrySendError::Full(v)) => {
                    value = v;
                    let s = &*self.state;
                    let mut guard = s.wait_lock.lock().unwrap_or_else(PoisonError::into_inner);
                    s.waiters.fetch_or(SEND_WAITING, Ordering::SeqCst);
                    loop {
                        if s.closed.load(Ordering::Acquire) & RECEIVER_CLOSED != 0 {
                            s.waiters.fetch_and(!SEND_WAITING, Ordering::Relaxed);
                            return Err(value);
                        }
                        let tail = s.tail.0.load(Ordering::Relaxed);
                        let head = s.head.0.load(Ordering::Acquire);
                        if tail.wrapping_sub(head) < s.limit {
                            break;
                        }
                        guard = s
                            .wait_cv
                            .wait(guard)
                            .unwrap_or_else(PoisonError::into_inner);
                    }
                    s.waiters.fetch_and(!SEND_WAITING, Ordering::Relaxed);
                }
            }
        }
    }
}

impl<T> Drop for SpscSender<T> {
    fn drop(&mut self) {
        self.state.closed.fetch_or(SENDER_CLOSED, Ordering::Release);
        fence(Ordering::SeqCst);
        if self.state.waiters.load(Ordering::Relaxed) & RECV_WAITING != 0 {
            self.state.wake();
        }
    }
}

impl<T> SpscReceiver<T> {
    /// Attempts to dequeue the next item without blocking.
    #[inline]
    pub fn try_recv(&self) -> Result<T, SpscTryRecvError> {
        let s = &*self.state;
        let head = s.head.0.load(Ordering::Relaxed);
        let tail = s.tail.0.load(Ordering::Acquire);
        if head != tail {
            // SAFETY: `head != tail` and Acquire synchronizes with the
            // producer's Release store to `tail`, so slot `head & mask` is
            // initialized and exclusively ours until `head` is advanced.
            let value = unsafe { (*s.buf[head & s.mask].get()).assume_init_read() };
            s.head.0.store(head.wrapping_add(1), Ordering::Release);
            fence(Ordering::SeqCst);
            if s.waiters.load(Ordering::Relaxed) & SEND_WAITING != 0 {
                s.wake();
            }
            return Ok(value);
        }
        if s.closed.load(Ordering::Acquire) & SENDER_CLOSED != 0 {
            // Re-check `tail` once after observing `SENDER_CLOSED` so items
            // pushed immediately before the sender dropped are not lost.
            let tail = s.tail.0.load(Ordering::Acquire);
            if head != tail {
                // SAFETY: Same as above.
                let value = unsafe { (*s.buf[head & s.mask].get()).assume_init_read() };
                s.head.0.store(head.wrapping_add(1), Ordering::Release);
                return Ok(value);
            }
            return Err(SpscTryRecvError::Disconnected);
        }
        Err(SpscTryRecvError::Empty)
    }

    /// Dequeues the next item, blocking until one arrives or the sender
    /// disconnects.
    #[inline]
    pub fn recv(&self) -> Result<T, SpscRecvError> {
        loop {
            match self.try_recv() {
                Ok(value) => return Ok(value),
                Err(SpscTryRecvError::Disconnected) => return Err(SpscRecvError),
                Err(SpscTryRecvError::Empty) => {
                    let s = &*self.state;
                    let mut guard = s.wait_lock.lock().unwrap_or_else(PoisonError::into_inner);
                    s.waiters.fetch_or(RECV_WAITING, Ordering::SeqCst);
                    loop {
                        let head = s.head.0.load(Ordering::Relaxed);
                        let tail = s.tail.0.load(Ordering::Acquire);
                        if head != tail {
                            break;
                        }
                        if s.closed.load(Ordering::Acquire) & SENDER_CLOSED != 0 {
                            break;
                        }
                        guard = s
                            .wait_cv
                            .wait(guard)
                            .unwrap_or_else(PoisonError::into_inner);
                    }
                    s.waiters.fetch_and(!RECV_WAITING, Ordering::Relaxed);
                }
            }
        }
    }
}

impl<T> Drop for SpscReceiver<T> {
    fn drop(&mut self) {
        self.state
            .closed
            .fetch_or(RECEIVER_CLOSED, Ordering::Release);
        fence(Ordering::SeqCst);
        if self.state.waiters.load(Ordering::Relaxed) & SEND_WAITING != 0 {
            self.state.wake();
        }
    }
}

/// Owning iterator over a [`SpscReceiver`].
pub struct SpscIntoIter<T> {
    receiver: SpscReceiver<T>,
}

impl<T> Iterator for SpscIntoIter<T> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        self.receiver.recv().ok()
    }
}

impl<T> IntoIterator for SpscReceiver<T> {
    type Item = T;
    type IntoIter = SpscIntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        SpscIntoIter { receiver: self }
    }
}

const CHUNK_EMPTY: u8 = 0;
const CHUNK_WRITING: u8 = 1;
const CHUNK_WRITTEN: u8 = 2;

/// Parallel `Vec<T>` assembler that lets multiple worker threads move disjoint
/// chunks directly into one pre-allocated output buffer without main-thread
/// copying.
///
/// If dropped without calling [`Self::into_vec`] (for example after a worker
/// panic), every chunk that finished writing is cleanly dropped and the buffer
/// is freed without leaking or double-dropping elements.
pub struct DisjointVecBuilder<T> {
    buf: ManuallyDrop<Vec<T>>,
    total_len: usize,
    offsets: Box<[usize]>,
    lens: Box<[usize]>,
    state: Box<[AtomicU8]>,
}

// SAFETY: `write_chunk` partitions `buf` into non-overlapping `[offset..offset+len]`
// ranges validated at construction and guards each chunk with an atomic
// `CHUNK_EMPTY -> CHUNK_WRITING` transition.
unsafe impl<T: Send> Sync for DisjointVecBuilder<T> {}
// SAFETY: `DisjointVecBuilder<T>` owns `Vec<T>` and moves `T` across threads.
unsafe impl<T: Send> Send for DisjointVecBuilder<T> {}

impl<T> DisjointVecBuilder<T> {
    /// Creates an assembler for contiguous chunks of the given lengths.
    ///
    /// Computes prefix-sum offsets and allocates a single `Vec<T>` with exact
    /// capacity for the sum of `lens`.
    pub fn from_chunk_lens(lens: &[usize]) -> Self {
        let mut offsets = Vec::with_capacity(lens.len());
        let mut state = Vec::with_capacity(lens.len());
        let mut total_len = 0usize;
        for &len in lens {
            offsets.push(total_len);
            total_len = total_len
                .checked_add(len)
                .expect("disjoint vec total length overflowed usize");
            state.push(AtomicU8::new(CHUNK_EMPTY));
        }
        Self {
            buf: ManuallyDrop::new(Vec::with_capacity(total_len)),
            total_len,
            offsets: offsets.into_boxed_slice(),
            lens: lens.to_vec().into_boxed_slice(),
            state: state.into_boxed_slice(),
        }
    }

    /// Moves every element of `items` into the disjoint slice reserved for
    /// `chunk_index`.
    ///
    /// # Panics
    ///
    /// Panics if `chunk_index` is out of bounds, `items.len()` does not match
    /// the declared chunk length, or `chunk_index` was already written.
    pub fn write_chunk(&self, chunk_index: usize, mut items: Vec<T>) {
        assert_eq!(
            items.len(),
            self.lens[chunk_index],
            "disjoint chunk length mismatch"
        );
        assert!(
            self.state[chunk_index]
                .compare_exchange(
                    CHUNK_EMPTY,
                    CHUNK_WRITING,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok(),
            "disjoint chunk written more than once"
        );
        let len = items.len();
        if len != 0 {
            let offset = self.offsets[chunk_index];
            // SAFETY: `buf` was allocated with `total_len` capacity,
            // `offset + len <= total_len`, no other thread can access this
            // disjoint range (`compare_exchange` succeeded), and setting
            // `items`'s length to 0 transfers ownership of every `T` without
            // running their destructors when `items` is dropped.
            unsafe {
                let dst = self.buf.as_ptr().cast_mut().add(offset);
                ptr::copy_nonoverlapping(items.as_ptr(), dst, len);
                items.set_len(0);
            }
        }
        self.state[chunk_index].store(CHUNK_WRITTEN, Ordering::Release);
    }

    /// Finalizes and returns the assembled `Vec<T>`.
    ///
    /// # Panics
    ///
    /// Panics if any chunk was not written before calling `into_vec`.
    pub fn into_vec(mut self) -> Vec<T> {
        for slot in &self.state {
            assert_eq!(
                slot.load(Ordering::Acquire),
                CHUNK_WRITTEN,
                "disjoint chunk was not written before finalizing"
            );
        }
        // SAFETY: Every disjoint chunk partitioning `0..total_len` has reached
        // `CHUNK_WRITTEN` with Release/Acquire synchronization, and `self` is
        // owned exclusively here. `ManuallyDrop::take` transfers `buf` out and
        // `mem::forget(self)` prevents `Drop` from dropping it again; we drop
        // the small metadata boxes explicitly first so nothing leaks.
        unsafe {
            let mut vec = ManuallyDrop::take(&mut self.buf);
            vec.set_len(self.total_len);
            let offsets = ptr::read(&raw const self.offsets);
            let lens = ptr::read(&raw const self.lens);
            let state = ptr::read(&raw const self.state);
            mem::forget(self);
            drop(offsets);
            drop(lens);
            drop(state);
            vec
        }
    }
}

impl<T> Drop for DisjointVecBuilder<T> {
    fn drop(&mut self) {
        let base = self.buf.as_mut_ptr();
        for i in 0..self.state.len() {
            if *self.state[i].get_mut() == CHUNK_WRITTEN {
                let len = self.lens[i];
                if len != 0 {
                    // SAFETY: Chunk `i` was initialized and we have exclusive
                    // access in `Drop`.
                    unsafe {
                        ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                            base.add(self.offsets[i]),
                            len,
                        ));
                    }
                }
            }
        }
        // SAFETY: `self.buf` has len 0 so dropping it frees only its backing
        // allocation without double-dropping any elements.
        unsafe {
            ManuallyDrop::drop(&mut self.buf);
        }
    }
}

impl<T> fmt::Debug for SpscSender<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpscSender").finish_non_exhaustive()
    }
}

impl<T> fmt::Debug for SpscReceiver<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpscReceiver").finish_non_exhaustive()
    }
}

impl<T> fmt::Debug for SpscIntoIter<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpscIntoIter").finish_non_exhaustive()
    }
}

impl<T> fmt::Debug for DisjointVecBuilder<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DisjointVecBuilder")
            .field("total_len", &self.total_len)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use std::thread;

    use super::*;

    #[test]
    fn spsc_transfers_items_in_order_and_handles_disconnect() {
        let (tx, rx) = spsc_channel::<usize>(4);
        let handle = thread::spawn(move || {
            for i in 0..1_000 {
                tx.send(i).expect("receiver alive");
            }
        });
        for expected in 0..1_000 {
            assert_eq!(rx.recv(), Ok(expected));
        }
        assert_eq!(rx.recv(), Err(SpscRecvError));
        handle.join().unwrap();
    }

    #[test]
    fn spsc_drops_unread_items_on_close() {
        static DROPS: AtomicUsize = AtomicUsize::new(0);
        #[derive(Debug)]
        struct Counted;
        impl Drop for Counted {
            fn drop(&mut self) {
                DROPS.fetch_add(1, Ordering::Relaxed);
            }
        }
        DROPS.store(0, Ordering::Relaxed);
        let (tx, rx) = spsc_channel(4);
        tx.send(Counted).unwrap();
        tx.send(Counted).unwrap();
        tx.send(Counted).unwrap();
        let _ = rx.recv().unwrap();
        assert_eq!(DROPS.load(Ordering::Relaxed), 1);
        drop(rx);
        assert!(tx.send(Counted).is_err());
        assert_eq!(DROPS.load(Ordering::Relaxed), 2);
        drop(tx);
        assert_eq!(DROPS.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn disjoint_vec_builder_assembles_parallel_chunks_and_drops_cleanly_on_abort() {
        static PARTIAL_DROPS: AtomicUsize = AtomicUsize::new(0);
        struct Tracked;
        impl Drop for Tracked {
            fn drop(&mut self) {
                PARTIAL_DROPS.fetch_add(1, Ordering::Relaxed);
            }
        }

        let builder = Arc::new(DisjointVecBuilder::<String>::from_chunk_lens(&[3, 0, 2]));
        let b1 = Arc::clone(&builder);
        let b2 = Arc::clone(&builder);
        let t1 = thread::spawn(move || {
            b1.write_chunk(0, vec!["a".into(), "b".into(), "c".into()]);
        });
        let t2 = thread::spawn(move || {
            b2.write_chunk(1, Vec::new());
            b2.write_chunk(2, vec!["d".into(), "e".into()]);
        });
        t1.join().unwrap();
        t2.join().unwrap();
        let out = Arc::try_unwrap(builder).ok().unwrap().into_vec();
        assert_eq!(out, vec!["a", "b", "c", "d", "e"]);

        // Partial write + drop must drop only written chunks without UB.
        PARTIAL_DROPS.store(0, Ordering::Relaxed);
        let partial = DisjointVecBuilder::<Tracked>::from_chunk_lens(&[2, 3]);
        partial.write_chunk(0, vec![Tracked, Tracked]);
        drop(partial);
        assert_eq!(PARTIAL_DROPS.load(Ordering::Relaxed), 2);
    }
}
