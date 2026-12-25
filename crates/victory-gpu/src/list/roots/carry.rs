//! The root-parameter slices each list wrote since its `Reset`, so the
//! submission that carries the list stamps them with its own lane and value
//! when it is issued (`victory_vulkan::slice_carry`): a list recorded early,
//! run on the async compute lane or held behind a title `Wait` is then waited
//! for on the timeline that actually runs it before the ring reuses a slice.

use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Release, Relaxed}};
use victory_vulkan::pipeline::PARAMETERS_SLICE_BYTES;

use super::store::{ListMeta, with_list};

// The recording thread appends. Submission reads only after Close, using a clone
// of the metadata so even a concurrent Reset cannot invalidate the storage.
// Keep short lists entirely in the existing metadata allocation. Longer lists
// overflow to their own vector, never a shard shared by other recording jobs.
const INLINE: usize = 32;

pub(super) struct History {
    len: AtomicUsize,
    prefix: [AtomicU64; INLINE],
    overflow: Mutex<Vec<(u32, u64)>>,
}

impl History {
    pub(super) fn new() -> Self {
        Self {
            len: AtomicUsize::new(0),
            prefix: [const { AtomicU64::new(0) }; INLINE],
            overflow: Mutex::new(Vec::new()),
        }
    }

    fn push(&self, at: (u32, u64)) {
        let n = self.len.load(Relaxed);
        if n <= INLINE && let Some(p) = pack(at) {
            if n != 0 && self.prefix[n - 1].load(Relaxed) == p {
                return;
            }
            if n < INLINE {
                self.prefix[n].store(p, Relaxed);
                self.len.store(n + 1, Release);
                return;
            }
        }
        // Stay on the overflow path even for a non-packable lap before the prefix fills.
        let mut tail = self.overflow.lock();
        if tail.last() != Some(&at) {
            tail.push(at);
        }
        if n <= INLINE {
            self.len.store(INLINE + 1 + n, Release);
        }
    }

    fn extend(&self, out: &mut Vec<(u32, u64)>) {
        let n = self.len.load(Acquire);
        let prefix = if n > INLINE { n - INLINE - 1 } else { n };
        out.extend(self.prefix[..prefix].iter().map(|slot| {
            let p = slot.load(Relaxed);
            ((p & 0xff_ffff) as u32, p >> 24)
        }));
        if n > INLINE {
            out.extend_from_slice(&self.overflow.lock());
        }
    }

    pub(super) fn clear(&self) {
        let n = self.len.swap(0, Release);
        if n > INLINE {
            self.overflow.lock().clear();
        }
    }
}

/// `(slice index, lap)` of the slice at ring byte offset `offset`, as written now.
pub(crate) fn slice_at(offset: u32) -> (u32, u64) {
    let idx = (u64::from(offset) / PARAMETERS_SLICE_BYTES) as u32;
    (idx, victory_vulkan::slice_carry::lap_of(idx as usize))
}

#[inline]
fn pack(at: (u32, u64)) -> Option<u64> {
    let (idx, lap) = at;
    if idx < (1 << 24) && lap < (1 << 40) {
        let p = (lap << 24) | u64::from(idx);
        (p != u64::MAX).then_some(p)
    } else {
        None
    }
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
}
