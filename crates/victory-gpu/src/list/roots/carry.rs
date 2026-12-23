//! The root-parameter slices each list wrote since its `Reset`, so the
//! submission that carries the list stamps them with its own lane and value
//! when it is issued (`victory_vulkan::slice_carry`): a list recorded early,
//! run on the async compute lane or held behind a title `Wait` is then waited
//! for on the timeline that actually runs it before the ring reuses a slice.

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use victory_vulkan::pipeline::PARAMETERS_SLICE_BYTES;

#[repr(align(64))]
struct SliceShard(Mutex<Option<FxHashMap<usize, Vec<(u32, u64)>>>>);

impl SliceShard {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }
}

/// By list, in the root store's shards (one map behind one mutex was a lock every recording
/// thread took on every publish).
static SLICES: [SliceShard; super::store::SHARDS] =
    [const { SliceShard::new() }; super::store::SHARDS];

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

fn note_inner(list: usize, at: (u32, u64)) {
    let mut m = SLICES[super::store::shard_of(list)].0.lock();
    let v = m.get_or_insert_with(FxHashMap::default).entry(list).or_default();
    // A republish of the same words lands on the same slice (the offset cache).
    if v.last() != Some(&at) {
        v.push(at);
    }
}

/// `list` wrote the slice at `offset`.
pub(crate) fn note(list: usize, offset: u32) {
    note_inner(list, slice_at(offset));
}

/// [`note`] skipping the shard lock when `meta` already recorded this exact `(slice, lap)` last.
pub(super) fn note_cached(list: usize, offset: u32, meta: &super::store::ListMeta) {
    let at = slice_at(offset);
    let packed = pack(at);
    if let Some(p) = packed
        && meta.last_carry() == p
    {
        return;
    }
    note_inner(list, at);
    if let Some(p) = packed {
        meta.set_last_carry(p);
    }
}

/// `list` was reset: its slices go with its recording.
pub(crate) fn forget(list: usize) {
    if let Some(m) = SLICES[super::store::shard_of(list)].0.lock().as_mut() {
        m.remove(&list);
    }
}

/// Every slice `lists` wrote since their resets (a list executed twice is
/// carried twice).
pub(crate) fn of(lists: &[crate::object::This]) -> Vec<(u32, u64)> {
    let mut out = Vec::new();
    for l in lists {
        let id = *l as usize;
        if let Some(v) = SLICES[super::store::shard_of(id)].0.lock().as_ref().and_then(|m| m.get(&id)) {
            out.extend_from_slice(v);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_cached_matches_note_across_repeats_and_switches() {
        let list = 0xDEAD_BEEF_0042usize;
        let meta = super::super::store::ListMeta::new();
        let step = PARAMETERS_SLICE_BYTES as u32;
        forget(list);
        note_cached(list, 0, &meta);
        note_cached(list, 0, &meta);
        note_cached(list, step, &meta);
        note_cached(list, step, &meta);
        note_cached(list, 0, &meta);
        let got = of(&[list as crate::object::This]);
        assert_eq!(got, vec![slice_at(0), slice_at(step), slice_at(0)]);
        forget(list);
    }
}
