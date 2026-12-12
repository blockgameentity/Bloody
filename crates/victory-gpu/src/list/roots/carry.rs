//! The root-parameter slices each list wrote since its `Reset`, so the
//! submission that carries the list stamps them with its own lane and value
//! when it is issued (`victory_vulkan::slice_carry`): a list recorded early,
//! run on the async compute lane or held behind a title `Wait` is then waited
//! for on the timeline that actually runs it before the ring reuses a slice.

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use victory_vulkan::pipeline::PARAMETERS_SLICE_BYTES;

static SLICES: Mutex<Option<FxHashMap<usize, Vec<(u32, u64)>>>> = Mutex::new(None);

/// `(slice index, lap)` of the slice at ring byte offset `offset`, as written now.
pub(crate) fn slice_at(offset: u32) -> (u32, u64) {
    let idx = (u64::from(offset) / PARAMETERS_SLICE_BYTES) as u32;
    (idx, victory_vulkan::slice_carry::lap_of(idx as usize))
}

/// `list` wrote the slice at `offset`.
pub(crate) fn note(list: usize, offset: u32) {
    let at = slice_at(offset);
    let mut m = SLICES.lock();
    let v = m.get_or_insert_with(FxHashMap::default).entry(list).or_default();
    // A republish of the same words lands on the same slice (the offset cache).
    if v.last() != Some(&at) {
        v.push(at);
    }
}

/// `list` was reset: its slices go with its recording.
pub(crate) fn forget(list: usize) {
    if let Some(m) = SLICES.lock().as_mut() {
        m.remove(&list);
    }
}

/// Every slice `lists` wrote since their resets (a list executed twice is
/// carried twice).
pub(crate) fn of(lists: &[crate::object::This]) -> Vec<(u32, u64)> {
    let guard = SLICES.lock();
    let Some(m) = guard.as_ref() else { return Vec::new() };
    let mut out = Vec::new();
    for l in lists {
        if let Some(v) = m.get(&(*l as usize)) {
            out.extend_from_slice(v);
        }
    }
    out
}
