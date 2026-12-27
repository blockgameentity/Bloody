//! A placed texture's image against the memory as it is now: giving up one of old bytes, and making
//! or finding one that shows it (`super::make_placed_texture`).

use super::{Plane, placed_slots};
use crate::pipeline::placed_volatile::{self, Before};
use crate::resource::ResourceDesc;

/// Gives up the placed image at `addr`: its slots, its record (if still the one `seen`) and, when it
/// is known to show old bytes, its place in the physical cache. The next make fills a new image.
pub(super) fn give_up_image(addr: u64, seen: Option<u64>) {
    placed_volatile::unshare_rewritten(addr);
    placed_volatile::forget(addr, seen);
    if let Some(m) = placed_slots(addr).write().as_mut() {
        m.remove(&addr);
    }
    crate::hazard::retiring(addr as usize, crate::hazard::Reason::Stale);
    crate::target::retire(addr as usize);
    crate::target::reopen_dead::reopen(&[addr as usize]);
}

/// `view` (makes or finds the image of the placed texture at `addr`; sets its argument when it filled
/// one), noted in `placed_volatile`. An image another address filled before the CPU rewrote the pages
/// is given up and `view` asked once more, before anyone is handed a slot of it: bound as it is, the
/// next lookup would refuse it and show the stand-in until a worker had made the new one.
/// One that `addr` had before is the lookup's business (its slots stay while it is remade).
pub(super) fn view_of_memory_now<V>(
    addr: u64,
    desc: &ResourceDesc,
    before: &mut Before,
    mut view: impl FnMut(&mut bool) -> Option<V>,
) -> Option<V> {
    let had_image = crate::target::has(addr as usize as crate::object::This);
    let mut uploaded = false;
    let made = view(&mut uploaded);
    // Also without a view: an uploaded image stays and a later bind reuses it.
    let old = (uploaded || made.is_some()) && placed_volatile::made(addr, desc, before, uploaded);
    if !old || had_image || made.is_none() {
        return made;
    }
    crate::target::shared_bytes::unshare(addr as usize);
    give_up_image(addr, placed_volatile::seen(addr));
    // The hash still precedes the upload; no second one.
    before.seen = placed_volatile::seen(addr);
    uploaded = false;
    let made = view(&mut uploaded);
    if uploaded || made.is_some() {
        placed_volatile::made(addr, desc, before, uploaded);
    }
    made
}

/// The slot the placed image at `addr` itself has for this view.
pub(super) fn placed_slot_now(addr: u64, desc: &ResourceDesc, first: u32, plane: Plane, view_key: u64) -> Option<u32> {
    let map = placed_slots(addr).read();
    let entries = map.as_ref()?.get(&addr)?;
    entries
        .iter()
        .find(|&&(f, p, v, _, _)| f == first && p == plane && v == view_key)
        .filter(|e| e.3.current(addr as usize) && e.4.phys_signature() == desc.phys_signature())
        .map(|e| e.3.slot)
}

/// Writes the placed image at `addr` again from its memory, in place; `false`: it could not and the image is given up.
pub(crate) fn remake_placed_now(addr: u64, desc: &ResourceDesc) -> bool {
    let key = addr as usize;
    let before = placed_volatile::before(addr, desc);
    crate::target::mark_remake_pending(key);
    if let Some(_running) = crate::target::take_remake_pending(key)
        && let Some(recorder) = crate::record::shared()
        && crate::target::remake_in_place(recorder.device(), key, addr, desc, 0, 0, true)
    {
        placed_volatile::made(addr, desc, &before, true);
        return true;
    }
    give_up_image(addr, before.seen);
    false
}
