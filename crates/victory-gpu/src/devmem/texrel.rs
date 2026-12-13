//! Texture-backed release, the live half (`VICTORY_DEVMEM_RELEASE_TEX=1`).
//!
//! `scan` (devmem tick, ~1/s) picks read-only uploaded textures and proves each reproducible BEFORE
//! offering it to the executor: (1) the layout walk re-tiles the title's own bytes to themselves
//! (`TexPlan::verify_exact`: padding and tail slack are zero), (2) the VRAM image reads back (one
//! `vkCmdCopyImageToBuffer` per level) to exactly the rows the layout detiles out of the title's
//! pages. Only then are the texture's whole interior 64 KiB granules offered. `restore` (called by
//! the executor on a CPU touch) reads the image again, re-tiles with `TexPlan::restore` and writes
//! the interior granules back into the punched memfd pages. Textures with a dropped front mip
//! (`mip_shift`, O14 clamp), a streamed `from`, aliases, MSAA, 3D or linear layouts are refused (counted).

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use victory_devmem::GRANULE;
use victory_vulkan::image::Image;

use super::retile::TexPlan;
use crate::resource::ResourceDesc;

struct Reg {
    image: Arc<Image>,
    desc: ResourceDesc,
    start: u64,
}

static REG: Mutex<BTreeMap<u64, Reg>> = Mutex::new(BTreeMap::new());
static SEEN: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

macro_rules! counters {
    ($($n:ident),*) => { $(static $n: AtomicU64 = AtomicU64::new(0);)* };
}
counters!(
    CANDIDATES, OFFERED, REFUSED_SHAPE, REFUSED_MIP_SHIFT, REFUSED_FORMAT, REFUSED_SMALL, REFUSED_SPAN, REFUSED_UNREADABLE,
    REFUSED_EXACT, REFUSED_IMAGE, REFUSED_READ, REFUSED_EXEC, VERIFIED_BYTES, FAULTBACKS, FAULTBACK_US, FAULTBACK_BYTES,
    FAULTBACK_FAILED, FAULTBACK_MAX_US
);

const PER_TICK: usize = 16;
const BYTES_PER_TICK: u64 = 96 << 20;

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    for (k, v) in [
        ("candidates", &CANDIDATES),
        ("offered", &OFFERED),
        ("refused.shape", &REFUSED_SHAPE),
        ("refused.mip_shift", &REFUSED_MIP_SHIFT),
        ("refused.format", &REFUSED_FORMAT),
        ("refused.smaller_than_a_granule", &REFUSED_SMALL),
        ("refused.span", &REFUSED_SPAN),
        ("refused.unreadable", &REFUSED_UNREADABLE),
        ("refused.verify_exact", &REFUSED_EXACT),
        ("refused.image_mismatch", &REFUSED_IMAGE),
        ("refused.image_read", &REFUSED_READ),
        ("refused.executor", &REFUSED_EXEC),
        ("verified_bytes", &VERIFIED_BYTES),
        ("faultback.count", &FAULTBACKS),
        ("faultback.failed", &FAULTBACK_FAILED),
        ("faultback.bytes", &FAULTBACK_BYTES),
        ("faultback.us_total", &FAULTBACK_US),
        ("faultback.us_max", &FAULTBACK_MAX_US),
    ] {
        out.push((format!("devmem.tex.{k}"), v.load(Relaxed)));
    }
}

/// `Some(plan inputs)` when the shape is one the release can reproduce; counts the refusal otherwise.
fn plan_for(desc: &ResourceDesc, image: &Image, from: u32, mip_shift: u32) -> Option<std::sync::Arc<victory_formats::texture::Texture>> {
    if from != 0 {
        REFUSED_SHAPE.fetch_add(1, Relaxed);
        return None;
    }
    if mip_shift != 0 {
        REFUSED_MIP_SHIFT.fetch_add(1, Relaxed);
        return None;
    }
    let Some(t) = crate::resource::texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        REFUSED_FORMAT.fetch_add(1, Relaxed);
        return None;
    };
    let l = &t.planes[0].layout;
    let d = image.description();
    let plan = TexPlan { layout: l };
    if !plan.supported() || d.mips as usize != l.mips.len() || d.layers != l.slices || d.depth != 1 {
        REFUSED_SHAPE.fetch_add(1, Relaxed);
        return None;
    }
    Some(t)
}

/// One scan: examine a few new textures, offer the ones that verify. Never holds the executor lock
/// while it reads the image.
pub(super) fn scan(offer: &mut dyn FnMut(u64, u64, u64) -> bool) {
    let Some(dev) = crate::record::shared().map(|q| q.device()) else { return };
    let seen_now: HashSet<usize> = SEEN.lock().get_or_insert_with(HashSet::new).clone();
    let mut verified = 0u64;
    for s in crate::target::texsrc::sources(&seen_now, PER_TICK) {
        if verified >= BYTES_PER_TICK {
            break;
        }
        SEEN.lock().get_or_insert_with(HashSet::new).insert(s.key);
        CANDIDATES.fetch_add(1, Relaxed);
        let Some(t) = plan_for(&s.desc, &s.image, s.from, s.mip_shift) else { continue };
        let layout = &t.planes[0].layout;
        let plan = TexPlan { layout };
        let (first, last) = (s.start.next_multiple_of(GRANULE), (s.start + layout.size) / GRANULE * GRANULE);
        if s.end < s.start + layout.size {
            REFUSED_SPAN.fetch_add(1, Relaxed);
            continue;
        }
        if last <= first {
            REFUSED_SMALL.fetch_add(1, Relaxed);
            continue;
        }
        if !crate::resource::readable_end(s.start).is_some_and(|e| e >= s.start + layout.size) {
            REFUSED_UNREADABLE.fetch_add(1, Relaxed);
            continue;
        }
        // SAFETY: just checked readable; read-only upload data nobody writes (the title would trap otherwise).
        let raw = unsafe { std::slice::from_raw_parts(s.start as *const u8, layout.size as usize) };
        let memory = crate::target::detile::pull_if_wc(s.start, raw);
        if !plan.verify_exact(&memory) {
            REFUSED_EXACT.fetch_add(1, Relaxed);
            continue;
        }
        let Ok(rows) = plan.rows_of(&memory) else {
            REFUSED_EXACT.fetch_add(1, Relaxed);
            continue;
        };
        match read_image(&s.image, &plan) {
            Err(e) => {
                if REFUSED_READ.fetch_add(1, Relaxed) < 4 {
                    tracing::warn!(key = s.key, "texture release: image not readable: {e}");
                }
                continue;
            }
            Ok(got) => {
                verified += layout.size;
                VERIFIED_BYTES.fetch_add(layout.size, Relaxed);
                if got.iter().zip(rows.iter()).any(|(a, (_, b))| a != b) {
                    REFUSED_IMAGE.fetch_add(1, Relaxed);
                    continue;
                }
            }
        }
        let _ = dev;
        let id = s.key as u64;
        REG.lock().insert(id, Reg { image: s.image, desc: s.desc, start: s.start });
        if offer(id, first, last - first) {
            OFFERED.fetch_add(1, Relaxed);
        } else {
            REG.lock().remove(&id);
            REFUSED_EXEC.fetch_add(1, Relaxed);
            SEEN.lock().get_or_insert_with(HashSet::new).remove(&s.key);
        }
    }
}

fn read_image(image: &Image, plan: &TexPlan) -> Result<Vec<Vec<u8>>, String> {
    let dev = crate::record::shared().map(|q| q.device()).ok_or("no device")?;
    let levels: Vec<_> = plan.levels().into_iter().map(|(m, s)| (m, s, plan.rows_bytes(m) as u64)).collect();
    victory_vulkan::image_rows::read_levels(dev, image, victory_vulkan::target_layout::get(image.handle()), &levels)
}

pub(crate) fn forget(id: u64) {
    REG.lock().remove(&id);
}

/// The executor's restore: the image's texels, re-tiled, as the bytes of `va..va+len` (the interior
/// granules of the texture), handed to `write(va, bytes)`.
pub(crate) fn restore(id: u64, va: u64, len: u64, write: &dyn Fn(u64, &[u8]) -> Result<(), String>) -> Result<(), String> {
    let started = std::time::Instant::now();
    let r = (|| {
        let (image, desc, start) = {
            let g = REG.lock();
            let r = g.get(&id).ok_or("texture not registered")?;
            (Arc::clone(&r.image), r.desc, r.start)
        };
        let t = crate::resource::texture_layout(&desc).ok_or("no layout")?;
        let layout = &t.planes[0].layout;
        let plan = TexPlan { layout };
        let got = read_image(&image, &plan)?;
        let levels: Vec<_> = plan.levels().into_iter().zip(got).collect();
        let memory = plan.restore(&levels).map_err(str::to_owned)?;
        let (lo, hi) = (va.checked_sub(start).ok_or("granule before the texture")?, va + len - start);
        let bytes = memory.get(lo as usize..hi as usize).ok_or("granules outside the texture")?;
        write(va, bytes)?;
        FAULTBACK_BYTES.fetch_add(len, Relaxed);
        Ok(())
    })();
    let us = started.elapsed().as_micros() as u64;
    match &r {
        Ok(()) => {
            FAULTBACKS.fetch_add(1, Relaxed);
            FAULTBACK_US.fetch_add(us, Relaxed);
            FAULTBACK_MAX_US.fetch_max(us, Relaxed);
        }
        Err(e) => {
            if FAULTBACK_FAILED.fetch_add(1, Relaxed) < 4 {
                tracing::error!("texture release: fault-back failed: {e}");
            }
        }
    }
    r
}
