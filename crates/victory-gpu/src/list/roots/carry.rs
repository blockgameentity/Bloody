//! The root-parameter slices each list wrote since its `Reset`, so the
//! submission that carries the list stamps them with its own lane and value
//! when it is issued (`victory_vulkan::slice_carry`): a list recorded early,
//! run on the async compute lane or held behind a title `Wait` is then waited
//! for on the timeline that actually runs it before the ring reuses a slice.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::{Acquire, Release, Relaxed}};
use victory_vulkan::pipeline::PARAMETERS_SLICE_BYTES;

use super::store::{ListMeta, with_list};

// The recording thread appends. Submission reads only after Close, using a clone
// of the metadata so even a concurrent Reset cannot invalidate the storage.
// Keep short lists entirely in the existing metadata allocation. Longer lists
// overflow to chunks of their own, never a shard shared by other recording jobs.
const INLINE: usize = 32;
/// Entries of the first overflow chunk; each later one holds twice the one before.
const FIRST: usize = 128;
const CHUNKS: usize = 32;

/// One `(slice index, lap)`.
struct Slot {
    idx: AtomicU32,
    lap: AtomicU64,
}

impl Slot {
    const fn new() -> Self {
        Self { idx: AtomicU32::new(0), lap: AtomicU64::new(0) }
    }

    #[inline]
    fn get(&self) -> (u32, u64) {
        (self.idx.load(Relaxed), self.lap.load(Relaxed))
    }

    #[inline]
    fn set(&self, (idx, lap): (u32, u64)) {
        self.idx.store(idx, Relaxed);
        self.lap.store(lap, Relaxed);
    }
}

type Chunk = OnceLock<Box<[Slot]>>;

static NEXT_RECORDING: AtomicU64 = AtomicU64::new(1);

/// An append-only log with one writer.
///
/// A push takes no lock on purpose. It runs right after a 1 KiB slice went into the write-combined
/// ring, and a locked instruction there waits until all those stores have left the core. The
/// overflow was a mutexed `Vec`, so every publish past the 32nd of a list paid that wait here.
/// Chunks never move, so an entry below `len` stays readable while the writer appends.
pub(super) struct History {
    len: AtomicUsize,
    recording: AtomicU64,
    prefix: [Slot; INLINE],
    overflow: OnceLock<Box<[Chunk; CHUNKS]>>,
}

/// `(chunk, place in it)` of overflow entry `at`.
#[inline]
fn locate(at: usize) -> (usize, usize) {
    let chunk = (at / FIRST + 1).ilog2() as usize;
    (chunk, at - FIRST * ((1 << chunk) - 1))
}

impl History {
    pub(super) fn new() -> Self {
        Self {
            len: AtomicUsize::new(0),
            recording: AtomicU64::new(NEXT_RECORDING.fetch_add(1, Relaxed)),
            prefix: [const { Slot::new() }; INLINE],
            overflow: OnceLock::new(),
        }
    }

    /// The slot of entry `at`, its chunk allocated on first use.
    #[inline]
    fn slot(&self, at: usize) -> &Slot {
        if let Some(slot) = self.prefix.get(at) {
            return slot;
        }
        let (chunk, place) = locate(at - INLINE);
        let chunks = self.overflow.get_or_init(|| Box::new([const { Chunk::new() }; CHUNKS]));
        &chunks[chunk].get_or_init(|| (0..FIRST << chunk).map(|_| Slot::new()).collect())[place]
    }

    #[inline]
    fn push(&self, at: (u32, u64)) {
        let n = self.len.load(Relaxed);
        if n != 0 && self.slot(n - 1).get() == at {
            return;
        }
        self.slot(n).set(at);
        self.len.store(n + 1, Release);
    }

    /// Unique id of the current recording since the last [`History::clear`].
    #[inline]
    pub(super) fn recording(&self) -> u64 {
        self.recording.load(Relaxed)
    }

    fn extend(&self, out: &mut Vec<(u32, u64)>) {
        let n = self.len.load(Acquire);
        out.reserve(n);
        out.extend(self.prefix.iter().take(n).map(Slot::get));
        let mut left = n.saturating_sub(INLINE);
        for chunk in self.overflow.get().into_iter().flat_map(|c| c.iter()) {
            let Some(chunk) = chunk.get().filter(|_| left != 0) else { break };
            let take = left.min(chunk.len());
            out.extend(chunk[..take].iter().map(Slot::get));
            left -= take;
        }
    }

    /// Forgets the entries and keeps the chunks.
    pub(super) fn clear(&self) {
        self.recording.store(NEXT_RECORDING.fetch_add(1, Relaxed), Relaxed);
        self.len.store(0, Release);
    }
}

/// `(slice index, lap)` of the slice at ring byte offset `offset`, as written now.
pub(crate) fn slice_at(offset: u32) -> (u32, u64) {
    let idx = (u64::from(offset) / PARAMETERS_SLICE_BYTES) as u32;
    (idx, victory_vulkan::slice_carry::lap_of(idx as usize))
}

/// Mesh fallback or a publish without a pre-existing list entry.
pub(crate) fn note(list: usize, offset: u32) {
    let meta = with_list(list, |m| m.entry(list).or_default().meta.clone());
    note_cached(offset, &meta);
}

#[inline]
pub(super) fn note_cached(offset: u32, meta: &ListMeta) {
    meta.history.push(slice_at(offset));
}

/// Like [`note_cached`] when the caller already holds the ring `lap` written at `offset`,
/// avoiding a redundant `slice_carry::lap_of` load.
#[inline]
pub(super) fn note_cached_lap(offset: u32, lap: u64, meta: &ListMeta) {
    let idx = (u64::from(offset) / PARAMETERS_SLICE_BYTES) as u32;
    meta.history.push((idx, lap));
}

/// Every slice since Reset. A list executed twice is carried twice.
pub(crate) fn of(lists: &[crate::object::This]) -> Vec<(u32, u64)> {
    let mut out = Vec::new();
    for &list in lists {
        let id = list as usize;
        if let Some(meta) = with_list(id, |m| m.get(&id).map(|e| e.meta.clone())) {
            meta.history.extend(&mut out);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_cached_matches_note_across_repeats_and_switches() {
        let _serial = crate::test_serial::lock();
        let id = 0xDEAD_BEEF_0042usize;
        let list = id as crate::object::This;
        let meta = with_list(id, |m| m.entry(id).or_default().meta.clone());
        let step = PARAMETERS_SLICE_BYTES as u32;
        for at in [0, 0, step, step, 0] {
            note_cached(at, &meta);
        }
        assert_eq!(of(&[list]), vec![slice_at(0), slice_at(step), slice_at(0)]);
        note(id, step);
        assert_eq!(of(&[list, list]).len(), 8);
        super::super::clear_list(list);
        assert!(of(&[list]).is_empty());
    }

    #[test]
    fn overflow_preserves_order_and_wide_laps() {
        for before in [0, 7, INLINE, INLINE + 1] {
            let history = History::new();
            let mut expected = Vec::new();
            for i in 0..(INLINE + 5) {
                let at = (i as u32, if i == before { 1 << 40 } else { 42 });
                history.push(at);
                history.push(at);
                expected.push(at);
            }
            let mut got = Vec::new();
            history.extend(&mut got);
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn overflow_places_are_dense_and_inside_their_chunk() {
        let mut expected = (0, 0);
        for at in 0..FIRST * 40 {
            assert_eq!(locate(at), expected, "entry {at}");
            expected.1 += 1;
            if expected.1 == FIRST << expected.0 {
                expected = (expected.0 + 1, 0);
            }
        }
        assert!(locate(u32::MAX as usize).0 < CHUNKS);
    }

    /// Against the rule itself: every entry in order, a repeat of the last one once.
    #[test]
    fn matches_a_plain_vec_at_every_length_and_after_clear() {
        let history = History::new();
        for lap in [3u64, 1 << 40, u64::MAX] {
            let mut expected: Vec<(u32, u64)> = Vec::new();
            for i in 0..(INLINE + FIRST * 7 + 3) as u32 {
                // Every third entry repeats the one before; indices come back after a while.
                let at = ((i - u32::from(i % 3 == 2)) % 97, lap);
                history.push(at);
                if expected.last() != Some(&at) {
                    expected.push(at);
                }
                let n = expected.len();
                if n <= INLINE + 2 || n.is_multiple_of(FIRST) || n % FIRST == INLINE {
                    let mut got = vec![(7, 7)];
                    history.extend(&mut got);
                    assert_eq!(got[0], (7, 7));
                    assert_eq!(got[1..], expected);
                }
            }
            history.clear();
            let mut got = Vec::new();
            history.extend(&mut got);
            assert!(got.is_empty());
        }
    }

    /// Submission reads through its own clone; what it sees is always a whole prefix.
    #[test]
    fn a_reader_beside_the_writer_sees_a_prefix() {
        const N: u32 = 20_000;
        let history = History::new();
        std::thread::scope(|s| {
            s.spawn(|| (0..N).for_each(|i| history.push((i, u64::from(i) << 8))));
            loop {
                let mut got = Vec::new();
                history.extend(&mut got);
                assert!(got.iter().enumerate().all(|(i, &e)| e == (i as u32, (i as u64) << 8)));
                if got.len() == N as usize {
                    break;
                }
            }
        });
    }
}
