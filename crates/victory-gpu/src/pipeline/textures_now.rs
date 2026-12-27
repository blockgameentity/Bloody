//! A placed texture's image against the memory as it is now: giving up one of old bytes, and making
//! or finding one that shows it (`super::make_placed_texture`).

use super::{Plane, placed_slots};
use crate::pipeline::placed_volatile::{self, Before};
use crate::resource::ResourceDesc;

/// Gives up the placed image at `addr`: its slots, its record (if still the one `seen`) and, when it
/// is known to show old bytes, its place in the physical cache. The next make fills a new image.
pub(super) fn give_up_image(addr: u64, seen: Option<u64>) {
    drop_image(addr, seen);
    crate::target::reopen_dead::reopen(&[addr as usize]);
}

/// [`give_up_image`] but for the heap's descriptors, which go on naming the old image (it lives `remap::MARGIN` submissions).
fn drop_image(addr: u64, seen: Option<u64>) {
    placed_volatile::unshare_rewritten(addr);
    placed_volatile::forget(addr, seen);
    if let Some(m) = placed_slots(addr).write().as_mut() {
        m.remove(&addr);
    }
    crate::hazard::retiring(addr as usize, crate::hazard::Reason::Stale);
    crate::target::retire(addr as usize);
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
    remake_or(addr, desc, |seen| give_up_image(addr, seen))
}

/// [`remake_placed_now`] for a texture that is on screen: when its image is given up the new one is made before the heap's descriptors are
/// opened again. A descriptor stamped without an image shows the stand-in until a worker has made it.
pub(crate) fn remake_placed_shown(addr: u64, desc: &ResourceDesc) -> bool {
    remake_or(addr, desc, |seen| {
        drop_image(addr, seen);
        crate::list::heap_owners::make_views(addr);
        crate::target::reopen_dead::reopen(&[addr as usize]);
    })
}

fn remake_or(addr: u64, desc: &ResourceDesc, give_up: impl FnOnce(Option<u64>)) -> bool {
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
    // A worker may have taken our mark, or held the texture's claim, and written the image meanwhile: that one stays.
    let until = std::time::Instant::now() + std::time::Duration::from_millis(100);
    while crate::target::is_remake_running(key) && std::time::Instant::now() < until {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    if crate::target::shows_memory(key) {
        crate::target::gpu_detile::wait_if_pending_owner(key);
        return true;
    }
    give_up(before.seen);
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The worker's part is its record: it took the mark, wrote the image from the memory of now and ended.
    #[test]
    fn an_image_a_worker_wrote_meanwhile_is_not_given_up() {
        let _serial = crate::test_serial::lock();
        let mut buf = vec![0u8; 0x2000];
        let desc = ResourceDesc::sampled(71, 64, 64);
        let addr = buf.as_ptr() as u64;
        let key = addr as usize;
        crate::target::test_uploaded(key, addr, 0x2000, &desc);
        buf.fill(9);
        std::hint::black_box(&buf);
        crate::target::mark_remake_pending(key);
        let running = crate::target::take_remake_pending(key).expect("in place");
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(20));
                crate::target::test_uploaded(key, addr, 0x2000, &desc);
                drop(running);
            });
            assert!(remake_placed_now(addr, &desc), "the worker's image shows the memory");
        });
        assert!(crate::target::shows_memory(key));
        buf.fill(7);
        std::hint::black_box(&buf);
        assert!(!remake_placed_now(addr, &desc), "one of old bytes goes");
        assert!(!crate::target::shows_memory(key));
    }
}
