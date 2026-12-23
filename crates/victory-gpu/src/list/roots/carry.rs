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

/// `list` wrote the slice at `offset`.
pub(crate) fn note(list: usize, offset: u32) {
    let at = slice_at(offset);
    let mut m = SLICES[super::store::shard_of(list)].0.lock();
    let v = m.get_or_insert_with(FxHashMap::default).entry(list).or_default();
    // A republish of the same words lands on the same slice (the offset cache).
    if v.last() != Some(&at) {
        v.push(at);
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
