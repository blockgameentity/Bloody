//! A stale or volatile texture made again in its own `VkImage` (`VICTORY_REMAKE_IN_PLACE=1`, on by default).
//!
//! The title rewrites a texture's memory (streaming, a recycled heap page, or
//! per-frame CPU writes) and the next bind finds the image stale. Until now
//! that retired the target (a deferred destroy of image + views, every Set 1
//! slot back to the stand-in, the root tables stamped again) and made a new
//! image: `vkCreateImage`, a block placement, a view, a descriptor write and a
//! stamp per rewrite, ~100k makes in a 150 s load (b14). When the description
//! is unchanged, nothing shares the image, and the GPU detile can write it,
//! the same compute dispatches write the same image instead:
//! [`run_detile_in_place`] starts with a barrier that waits for every earlier
//! submission of the graphics queue (write after read) and keeps the layout; with
//! an async compute lane its submission also waits for what that queue was given
//! before it, and later compute work waits for it (`device/lane_order.rs`). So frames still in
//! flight finish with the old texels and lists recorded later see the new
//! ones. The slots, views and root tables stay valid: nothing is stamped again.
//!
//! Refused (the caller then retires and makes a new image, as before):
//! `VICTORY_REMAKE_IN_PLACE=0`, `VICTORY_ASYNC_REMAKE_IN_PLACE=0` with an async
//! compute lane, GPU-writable
//! texture, another key shares the image (`phys_cache`), a view of a later mip
//! or a depth twin exists in a way the plain image would not survive
//! (`from`/`mip_shift` differ from the request), no block-view image (the CPU
//! path has no in-place barrier), the description changed, someone else is
//! making it, or the GPU detile declines.
//!
//! [`run_detile_in_place`]: victory_vulkan::detile::run_detile_in_place

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use victory_vulkan::device::Device;

use super::{DESCRIPTIONS, TARGETS, gpu_detile, made, phys_cache, prep, shared_bytes};
use crate::resource::ResourceDesc;

/// `with_async`: `VICTORY_ASYNC_REMAKE_IN_PLACE` (`0` = no remake in place beside an async compute lane, as before
/// 2026-12-28: every rewritten texture was a new image and the old one waited ~1,000 submissions, +10.6 GiB).
fn enabled_with(var: Option<&str>, async_compute: bool, with_async: Option<&str>) -> bool {
    var != Some("0") && !(async_compute && with_async == Some("0"))
}

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = enabled_with(
        std::env::var("VICTORY_REMAKE_IN_PLACE").ok().as_deref(),
        crate::record::submit2::async_compute_enabled(),
        std::env::var("VICTORY_ASYNC_REMAKE_IN_PLACE").ok().as_deref(),
    );
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// On by default unless `VICTORY_REMAKE_IN_PLACE=0`.
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[derive(Clone, Copy, Default)]
struct Asked {
    /// A remake is wanted and nobody took it yet.
    marked: bool,
    /// Workers between [`take_pending`] and the end of their remake.
    running: u32,
}

/// Keys whose cached bind found them stale/rewritten and left the image for a
/// worker to write again (`take_pending`), and those being written.
static PENDING: parking_lot::Mutex<Option<std::collections::HashMap<usize, Asked>>> = parking_lot::Mutex::new(None);
static ANY_PENDING: AtomicBool = AtomicBool::new(false);

fn asked(key: usize) -> Asked {
    if !ANY_PENDING.load(Acquire) {
        return Asked::default();
    }
    PENDING.lock().as_ref().and_then(|m| m.get(&key).copied()).unwrap_or_default()
}

pub(crate) fn mark_pending(key: usize) {
    PENDING.lock().get_or_insert_with(Default::default).entry(key).or_default().marked = true;
    ANY_PENDING.store(true, Release);
}

/// [`mark_pending`] for a texture whose `placed_volatile` record says it is rewritten. Nothing while
/// a remake runs: that record is the one the remake replaces when it ends, and a rewrite the remake
/// missed makes the new record differ. (A mark taken from `target::stale` is kept nowhere else: that
/// one always goes to [`mark_pending`].)
pub(crate) fn mark_rewritten(key: usize) {
    let mut guard = PENDING.lock();
    let asked = guard.get_or_insert_with(Default::default).entry(key).or_default();
    if asked.running == 0 {
        asked.marked = true;
    }
    ANY_PENDING.store(true, Release);
}

pub(crate) fn is_pending(key: usize) -> bool {
    asked(key).marked
}

/// Whether a worker is writing `key`'s image again now.
pub(crate) fn is_running(key: usize) -> bool {
    asked(key).running != 0
}

/// A taken mark. Hold it until the remake's result is noted.
pub(crate) struct Running(usize);

impl Drop for Running {
    fn drop(&mut self) {
        let mut guard = PENDING.lock();
        let Some(map) = guard.as_mut() else { return };
        if let Some(asked) = map.get_mut(&self.0) {
            asked.running = asked.running.saturating_sub(1);
            if asked.running == 0 && !asked.marked {
                map.remove(&self.0);
            }
        }
        if map.is_empty() {
            ANY_PENDING.store(false, Release);
        }
    }
}

/// Takes `key`'s mark: the caller makes the texture again.
pub(crate) fn take_pending(key: usize) -> Option<Running> {
    if !enabled() || !ANY_PENDING.load(Acquire) {
        return None;
    }
    let mut guard = PENDING.lock();
    let asked = guard.as_mut()?.get_mut(&key).filter(|a| a.marked)?;
    asked.marked = false;
    asked.running += 1;
    Some(Running(key))
}

static DONE: AtomicU64 = AtomicU64::new(0);
static REFUSED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const WHY: [&str; 6] = ["no_target", "desc_changed", "shared", "shape", "claimed", "detile_declined"];

fn refuse(why: usize) -> bool {
    REFUSED[why].fetch_add(1, Relaxed);
    false
}

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("remake_in_place.done".to_owned(), DONE.load(Relaxed)));
    out.push(("remake_in_place.compute_waits".to_owned(), victory_vulkan::device::rewrite_waits()));
    for (name, n) in WHY.iter().zip(&REFUSED) {
        out.push((format!("remake_in_place.refused.{name}"), n.load(Relaxed)));
    }
}

/// What a target must look like for its image to be written again: pure, so
/// the rules are unit-tested without a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    /// The target's image is held by exactly this target (no other key shares it).
    pub(super) exclusive: bool,
    pub(super) from: u32,
    pub(super) mip_shift: u32,
    pub(super) block_view: bool,
    pub(super) general: bool,
}

/// `Err(index into WHY)` when the image cannot be written in place for a
/// request that starts at mip `base` with `mip_shift`.
pub(super) fn admit(s: Shape, base: u32, mip_shift: u32) -> Result<(), usize> {
    if !s.exclusive {
        return Err(2);
    }
    if s.from != base || s.mip_shift != mip_shift || base != 0 || s.general || !s.block_view {
        return Err(3);
    }
    Ok(())
}

/// Runs `detile` (writes `key`'s image from its memory again; `false`: it wrote nothing). What the
/// image was noted to show is forgotten first: only a small placed texture is noted again after,
/// and an address handed a committed texture's image must not be told of the bytes before.
/// The record of the memory it is filled from is made before `detile` too (`made::filling`).
pub(super) fn rewrite(
    key: usize,
    addr: u64,
    span: u64,
    desc: &ResourceDesc,
    phys: Option<&phys_cache::PhysKey>,
    is_placed: bool,
    detile: impl FnOnce() -> bool,
) -> bool {
    let shown = shared_bytes::take(key);
    let fill = made::filling(key, addr, span, desc, phys, is_placed);
    if !detile() {
        if let Some(hash) = shown {
            shared_bytes::note(key, hash);
        }
        return false;
    }
    fill.done();
    made::filled_with_phys(key, addr, span, desc, phys.cloned(), is_placed);
    true
}

/// Writes the texture `key` (title memory at `addr`, described by `desc`) into
/// its existing image again. `true`: done, the image, its views and slots are
/// as they were and now show the memory; `false`: nothing changed, retire it.
pub(crate) fn remake(
    device: &Device,
    key: usize,
    addr: u64,
    desc: &ResourceDesc,
    base: u32,
    mip_shift: u32,
    is_placed: bool,
) -> bool {
    if !enabled() || desc.gpu_writable() || addr < 0x10000 {
        return false;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    if DESCRIPTIONS.get(key).as_ref() != Some(desc) {
        return refuse(1);
    }
    // Others wait on this claim and look again at the same image.
    let _held = match prep::claim(key) {
        prep::Claim::Mine(g) => Some(g),
        prep::Claim::Unclaimed => None,
        prep::Claim::Waited => return refuse(4),
    };
    if DESCRIPTIONS.get(key).as_ref() != Some(desc) {
        return refuse(1);
    }
    let Some(target_res) = TARGETS.with_ref(key, |target| {
        let shape = Shape {
            // The target's own `Arc<Image>` and the tracked image's: two; any
            // other key sharing the tracked image holds one more of either.
            exclusive: std::sync::Arc::strong_count(&target._tracked) == 1
                && std::sync::Arc::strong_count(&target.image) == 2,
            from: target.from,
            mip_shift: target.mip_shift,
            block_view: target.image.description().block_view_compatible,
            general: target.image.is_general(),
        };
        match admit(shape, base, mip_shift) {
            Ok(()) => Ok((std::sync::Arc::clone(&target.image), std::sync::Arc::clone(&target._tracked))),
            Err(why) => Err(why),
        }
    }) else {
        return refuse(0);
    };
    let (image, tracked) = match target_res {
        Ok(pair) => pair,
        Err(why) => return refuse(why),
    };
    let needed = tracked.mip0_bytes;
    let span = super::span(desc, needed);
    let phys_key = if is_placed {
        crate::phys::backing_of(addr, span).map(|backing| phys_cache::PhysKey {
            backing,
            desc: phys_cache::PhysDescKey::from_desc(desc),
        })
    } else {
        super::resolve_phys_key(key as crate::object::This, desc, needed).map(|(_, _, pk)| pk)
    };
    let wrote = rewrite(key, addr, span, desc, phys_key.as_ref(), is_placed, || {
        gpu_detile::try_detile_gpu_in(device, &image, addr, desc, base, mip_shift, true)
    });
    if !wrote {
        return refuse(5);
    }
    tracked.gpu_wrote.store(false, Release);
    if let Some(pk) = phys_key {
        phys_cache::record(pk.clone(), &tracked, base, mip_shift, key, true, span);
        made::detach_if_rewritten(key, &pk, &tracked);
    }
    crate::counters::memory::texture_made(addr, span);
    let n = DONE.fetch_add(1, Relaxed) + 1;
    if n == 1 {
        tracing::info!("a stale texture was remade in its own image (VICTORY_REMAKE_IN_PLACE=1)");
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const OK: Shape = Shape { exclusive: true, from: 0, mip_shift: 0, block_view: true, general: false };

    #[test]
    fn an_exclusive_plain_image_is_written_in_place() {
        assert_eq!(admit(OK, 0, 0), Ok(()));
    }

    #[test]
    fn a_shared_image_is_never_overwritten() {
        assert_eq!(admit(Shape { exclusive: false, ..OK }, 0, 0), Err(2));
    }

    #[test]
    fn a_streamed_level_or_a_writable_image_is_made_again_the_old_way() {
        assert_eq!(admit(Shape { from: 2, ..OK }, 0, 0), Err(3));
        assert_eq!(admit(OK, 2, 0), Err(3));
        assert_eq!(admit(Shape { mip_shift: 1, ..OK }, 0, 0), Err(3));
        assert_eq!(admit(Shape { general: true, ..OK }, 0, 0), Err(3));
        assert_eq!(admit(Shape { block_view: false, ..OK }, 0, 0), Err(3));
    }

    #[test]
    fn a_texture_layout_is_built_once_per_description() {
        let desc = ResourceDesc::sampled(71, 512, 512);
        let a = crate::resource::texture_layout(&desc).expect("BC1 layout");
        let b = crate::resource::texture_layout(&desc).expect("BC1 layout");
        assert!(std::sync::Arc::ptr_eq(&a, &b), "the second call is the cached layout");
        let other = ResourceDesc::sampled(71, 256, 512);
        let c = crate::resource::texture_layout(&other).expect("BC1 layout");
        assert!(!std::sync::Arc::ptr_eq(&a, &c));
        assert_ne!(a.size, c.size);
    }

    #[test]
    fn an_async_compute_lane_does_not_turn_it_off() {
        for async_compute in [false, true] {
            assert!(enabled_with(None, async_compute, None));
            assert!(enabled_with(Some("1"), async_compute, Some("1")));
            assert!(!enabled_with(Some("0"), async_compute, None));
        }
        assert!(enabled_with(None, false, Some("0")), "the switch is about the compute lane alone");
        assert!(!enabled_with(None, true, Some("0")));
    }

    #[test]
    fn a_pending_remake_is_taken_once() {
        let _serial = crate::test_serial::lock();
        mark_pending(0x1234);
        assert!(is_pending(0x1234));
        assert_eq!(take_pending(0x1234).is_some(), enabled());
        assert!(take_pending(0x1234).is_none());
        PENDING.lock().take();
        ANY_PENDING.store(false, Release);
    }

    /// A bind that sees the old record during the remake asks for nothing more; a stale mark taken
    /// meanwhile does, and outlives the remake.
    #[test]
    fn a_rewrite_seen_during_its_remake_is_not_asked_for_again() {
        let _serial = crate::test_serial::lock();
        if !enabled() {
            return;
        }
        let key = 0x1238;
        mark_rewritten(key);
        let running = take_pending(key).expect("marked");
        assert!(is_running(key));
        mark_rewritten(key);
        assert!(!is_pending(key));
        assert!(take_pending(key).is_none());
        mark_pending(key);
        drop(running);
        assert!(!is_running(key) && is_pending(key));
        drop(take_pending(key).expect("the stale mark is kept"));
        assert!(!is_running(key) && !is_pending(key));
        mark_rewritten(key);
        assert!(is_pending(key), "the next rewrite is asked for");
        drop(take_pending(key));
        assert!(PENDING.lock().as_ref().is_none_or(|m| !m.contains_key(&key)));
    }

    #[test]
    fn an_image_written_again_no_longer_claims_its_old_bytes() {
        let _serial = crate::test_serial::lock();
        let key = 0x1240;
        let desc = ResourceDesc::sampled(41, 64, 64);
        // No readable memory there: the record gets no hash, which this test is not about.
        let rewrite = |detile: &dyn Fn() -> bool| rewrite(key, 0x1000, 0x4000, &desc, None, false, detile);
        let image = shared_bytes::fake::Image::default();
        shared_bytes::fake::hold(key, &image);
        shared_bytes::note(key, 5);
        assert!(!rewrite(&|| false));
        assert_eq!(shared_bytes::of(key), Some(5), "nothing was written");
        assert!(rewrite(&|| {
            assert_eq!(shared_bytes::of(key), None, "forgotten before the texels change");
            true
        }));
        assert_eq!(shared_bytes::of(key), None);
        shared_bytes::fake::release(key);
        made::retire(key);
    }

    #[test]
    fn refusal_reasons_have_names() {
        assert_eq!(WHY.len(), REFUSED.len());
    }
}
