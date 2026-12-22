//! Structure views to slot values (`docs/rt-plan.md` step 4, section 2.4).
//!
//! A program reads a top level through a shader view of dimension 11
//! (`D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`): no resource,
//! the top level's title address in description words 4 and 5 (vodka's
//! `descriptor::structure_address`). Under `VICTORY_HOST_RT=1` the stamped
//! slot of such a view holds the device address of the host top level built
//! at that title address (`dxr_record::Store::top_level`), or 0 while there is
//! none: the translated walk takes 0 as a miss (`rt_walk::trace`), so a view
//! seen before its build costs a shadowless frame, never a query on a null
//! structure. Without the switch the slot is stamped as before (the same 0:
//! a view with no resource has no buffer).
//!
//! The slot is stamped again when a top level gets its device address
//! ([`restamp`]): every slot is noted by the title address it names.

use parking_lot::Mutex;
use rustc_hash::FxHashMap as HashMap;

use crate::descriptor::View;

/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`.
pub const DIMENSION: u32 = 11;

/// The title address of the top level a view names, if it is a structure
/// view (0 is no structure).
pub(crate) fn title_address(view: &View) -> Option<u64> {
    match view {
        View::Shader(_, Some(d)) if d[1] == DIMENSION => {
            Some(u64::from(d[4]) | u64::from(d[5]) << 32).filter(|&a| a != 0)
        }
        _ => None,
    }
}

/// Slots stamped from structure views, by the title address they name.
static SLOTS: Mutex<Option<HashMap<u64, Vec<u64>>>> = Mutex::new(None);

/// Most slots kept per title address: a top level is named by a few views
/// (one per frame in flight); more is a heap ring rewriting its slots.
const SLOTS_PER_TOP: usize = 64;

fn note(slot: u64, title: u64) {
    let mut map = SLOTS.lock();
    let list = map.get_or_insert_with(HashMap::default).entry(title).or_default();
    if !list.contains(&slot) {
        if list.len() == SLOTS_PER_TOP {
            list.remove(0);
        }
        list.push(slot);
    }
}

/// What a structure view's slot holds: `Some(device address or 0)` for a
/// structure view under `VICTORY_HOST_RT=1`, `None` for any other view (or
/// without the switch), which the stamp handles as it always did.
pub(crate) fn slot_value(slot: u64, view: &View) -> Option<u64> {
    if !crate::dxr_host::enabled() {
        return None;
    }
    let title = title_address(view)?;
    note(slot, title);
    crate::dxr_host::count(crate::dxr_host::C::ViewsStamped, 1);
    let device = crate::dxr_record::submit::address(title);
    if device == 0 {
        crate::dxr_host::count(crate::dxr_host::C::ViewsNoTop, 1);
    }
    Some(device)
}

/// What the slot of a structure view holds at +12: the mark that tells a cut
/// walk (`rt_sites::cut`) that +16 is a host structure's device address. With
/// no structure the size stays, so the walk makes no query on anything.
pub(crate) fn slot_size(top: u64, size: u32) -> u32 {
    if top != 0 { victory_shader::rt_sites::cut::STRUCTURE_MARK } else { size }
}

/// The slots last stamped from views of the top level at `title`.
pub(crate) fn slots_of(title: u64) -> Vec<u64> {
    SLOTS.lock().as_ref().and_then(|m| m.get(&title)).cloned().unwrap_or_default()
}

/// The top level at `title` got its device address (or lost it): stamps the
/// slots of its views again after successful submission.
pub(crate) fn restamp(title: u64) {
    for slot in slots_of(title) {
        let Some(words) = crate::descriptor::record_at(slot) else { continue };
        if crate::descriptor::view_of_record(words).as_ref().and_then(title_address) == Some(title) {
            let _ = crate::list::restamp_slot(slot, Some(words));
        }
    }
}

#[cfg(test)]
#[path = "dxr_view_tests.rs"]
mod tests;
