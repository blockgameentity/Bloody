//! Host import windows over pages that are tiles (`vram_tiles_hostview.rs`). `phys::place` stops at a tile, and an import made before the
//! promotion was cut there or not: the host copy of a mixed view is one device range only when the holes are filled.

use super::super::super::{CHUNK, CHUNKS, LOOKUP, Place, Slot, clip, limits, make, plan, trim};
use super::{Why, page_of};
use crate::resource;
use victory_devmem::GRANULE;

/// Whether the host imports hold `[start, start + len)` as one device range, after making the windows that are missing.
pub(super) fn cover(start: u64, len: u64) -> Result<(), Why> {
    let covered = || resource::host_view_room(start).is_some_and(|room| room >= len);
    if covered() {
        return Ok(());
    }
    let end = start.saturating_add(len);
    let mut at = start;
    while at < end {
        if let Some((_, hi)) = resource::import_range(at) {
            at = hi;
            continue;
        }
        if super::super::owns(at, 1) {
            // Over the tile pages of the hole only: a host page in it keeps the ordinary import.
            let mut hi = page_of(at) + GRANULE;
            while hi < end && super::super::owns(hi, 1) && resource::import_range(hi).is_none() {
                hi += GRANULE;
            }
            // What of the page an import holds already stays as it is.
            let lo = if resource::import_range(page_of(at)).is_some() { at & !4095 } else { page_of(at) };
            let hi = hi.min(resource::next_import_start(at, hi));
            resource::hold_chunk(&place_through(at, lo, hi).ok_or(Why::NoImport)?);
        } else {
            resource::import_at(at);
        }
        if resource::import_range(at).is_none() {
            return Err(Why::NoImport);
        }
    }
    if covered() { Ok(()) } else { Err(Why::Scattered) }
}

/// `phys::place` for a page that is a tile: the window `[lo, hi)` of its chunk import around `address`, its own device address.
fn place_through(address: u64, lo: u64, hi: u64) -> Option<Place> {
    if super::super::super::mode() != super::super::super::Mode::On {
        return None;
    }
    let run = LOOKUP.get()?(address)?;
    let limits = limits(crate::record::shared()?.device())?;
    let plan = clip::clip(&plan(&run, address, CHUNK, limits.alignment, limits.max_size)?, &run, address, limits.alignment)?;
    if plan.va_lo < plan.into {
        return None;
    }
    let hplan = trim::apply(&run, &plan, limits.alignment).unwrap_or(plan);
    let known = CHUNKS.read().as_ref().and_then(|m| match m.get(&(run.backing, hplan.chunk)) {
        Some(Slot::Ready(c)) if c.keep.strong_count() > 0 => Some(Some(c.clone())),
        Some(Slot::Bad) => Some(None),
        _ => None,
    });
    let chunk = match known {
        Some(found) => found?,
        None => make(&run, &hplan)?,
    };
    let (va_lo, va_hi) = (plan.va_lo.max(lo), plan.va_hi.min(hi));
    let into = hplan.into + (va_lo - plan.va_lo);
    (va_lo <= address && address < va_hi && !super::super::is_window_bda(chunk.device)).then(|| Place {
        va_lo,
        va_hi,
        buffer: chunk.buffer,
        device: chunk.device + into,
        into,
    })
}
