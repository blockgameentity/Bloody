//! Resolve source addresses afresh for each detile, retaining the pins through submission.
use super::{PAGE_BYTES, PageBdaScratch, PinVec};
use rustc_hash::FxHashSet;
use std::sync::Arc;

type Span<T> = (u64, u64, Option<Arc<T>>);

/// Probe the first page fragment and use the returned extent to decide
/// contiguous vs scatter. An existing import already covers its first byte,
/// so import_at there would only return that same buffer. A partial mirror
/// can hide a longer import: preserve the whole-range lookup's precedence.
fn first_span<T>(
    addr: u64,
    len: u64,
    mut lookup: impl FnMut(u64, u64) -> Option<Span<T>>,
    mut import: impl FnMut(u64),
) -> Option<Span<T>> {
    let first = len.min(PAGE_BYTES - (addr & (PAGE_BYTES - 1)));
    if let Some(span) = lookup(addr, first) {
        if span.1 >= len || span.2.is_some() {
            return Some(span);
        }
        if let Some(full) = lookup(addr, len) {
            return Some(full);
        }
    }
    import(addr);
    let span = lookup(addr, first)?;
    if span.1 < len && span.2.is_none() {
        return lookup(addr, len).or(Some(span));
    }
    Some(span)
}

pub(super) enum GpuSource {
    Contiguous {
        bda: u64,
        pin: Option<Arc<victory_vulkan::mirror::Held>>,
    },
    Scattered {
        page_bdas: PageBdaScratch,
        first_offset: u32,
        pins: PinVec<victory_vulkan::mirror::Held>,
    },
}

/// Steps across `[addr, addr + cover_len)` in 64 KiB pages, advancing over
/// every consecutive page covered by a single `resolve_span` result with zero
/// extra lock acquisitions or `Arc::clone`s.
pub(super) fn resolve_scattered_pages<T>(
    addr: u64,
    cover_len: u64,
    page_bdas: &mut Vec<u64>,
    pins: &mut PinVec<T>,
    mut resolve_span: impl FnMut(u64, u64) -> Option<(u64, u64, Option<Arc<T>>)>,
) -> Option<u32> {
    let first_offset = (addr & (PAGE_BYTES - 1)) as u32;
    let total_rel = u64::from(first_offset).checked_add(cover_len)?;
    if total_rel > u64::from(u32::MAX) {
        return None;
    }
    let num_pages = total_rel.div_ceil(PAGE_BYTES) as usize;
    if num_pages <= 1 || num_pages > 65_536 {
        return None;
    }
    let end_va = addr.checked_add(cover_len)?;
    let base_page_va = addr & !(PAGE_BYTES - 1);
    page_bdas.clear();
    if page_bdas.capacity() < num_pages {
        page_bdas.reserve(num_pages - page_bdas.len());
    }
    pins.clear();
    let mut last_pin_ptr: usize = 0;
    let mut pin_set: Option<FxHashSet<usize>> = None;
    let mut k = 0usize;
    while k < num_pages {
        let (seg_va, seg_len) = if k == 0 {
            (addr, (PAGE_BYTES - u64::from(first_offset)).min(cover_len))
        } else {
            let va = base_page_va + (k as u64) * PAGE_BYTES;
            (va, (end_va - va).min(PAGE_BYTES))
        };
        let (seg_bda, avail, seg_pin) = resolve_span(seg_va, seg_len)?;
        let covered_end_va = seg_va.saturating_add(avail);
        let page_base = if k == 0 {
            seg_bda.checked_sub(u64::from(first_offset))?
        } else {
            seg_bda
        };
        page_bdas.push(page_base);
        k += 1;
        while k < num_pages {
            let next_va = base_page_va + (k as u64) * PAGE_BYTES;
            let next_seg_len = (end_va - next_va).min(PAGE_BYTES);
            if next_va >= covered_end_va || covered_end_va - next_va < next_seg_len {
                break;
            }
            page_bdas.push(seg_bda.checked_add(next_va - seg_va)?);
            k += 1;
        }
        if let Some(arc) = seg_pin {
            let ptr = Arc::as_ptr(&arc) as usize;
            if ptr != last_pin_ptr {
                last_pin_ptr = ptr;
                if let Some(set) = pin_set.as_mut() {
                    if set.insert(ptr) {
                        pins.push(arc);
                    }
                } else if !pins.iter().any(|existing| Arc::ptr_eq(existing, &arc)) {
                    pins.push(arc);
                    if pins.len() >= 8 {
                        let mut set =
                            FxHashSet::with_capacity_and_hasher(pins.len() * 2, Default::default());
                        for p in pins.iter() {
                            set.insert(Arc::as_ptr(p) as usize);
                        }
                        pin_set = Some(set);
                    }
                }
            }
        }
    }
    Some(first_offset)
}

/// Resolves `[addr, addr + reads)` into either a single contiguous GPU device
/// address or a per-64-KiB-page BDA table for `XMemMapPhysicalPagesScatter`
/// textures spanning non-contiguous physical runs.
pub(super) fn resolve_gpu_source(addr: u64, reads: u64, elem_bytes: u32) -> Option<GpuSource> {
    if reads == 0 {
        return None;
    }
    // 1B/2B shaders read their enclosing 4-byte aligned word (`elem_addr & !3`).
    if elem_bytes < 4 && (addr & 3) != 0 {
        return None;
    }
    let cover_len = if elem_bytes < 4 {
        reads.next_multiple_of(4)
    } else {
        reads
    };
    // Batched detile runs on its own timeline (not tracked by `sparse_window::ORDER`), so reading
    // an unpinned `vram_tiles` sparse-window BDA can race with tile demotion and read zeros.
    // Demote any overlapping tiles (e.g. partial boundary pages or `inplace::remake`) first so
    // the source resolves strictly to pinned `MIRRORS`/`IMPORTS` backing memory.
    // Holding `_pin` blocks any concurrent promotion across the whole `[addr, addr + cover_len)`
    // range (re-checked under `REG` in `vram_tiles_batch`), so the scattered fallback below does
    // not need to re-pin, re-check `owns`, or demote per 64 KiB page.
    let _pin = crate::phys::vram_tiles::pin_host_import(addr, cover_len);
    if crate::phys::vram_tiles::owns(addr, cover_len) {
        let _ = crate::phys::vram_tiles::demote_for_texture(addr, cover_len);
        if crate::phys::vram_tiles::owns(addr, cover_len) {
            return None;
        }
    }
    let (bda, available, pin) = first_span(
        addr,
        cover_len,
        crate::resource::device_address_pinned_span,
        |va| {
            crate::resource::import_at(va);
        },
    )?;
    if available >= cover_len {
        return Some(GpuSource::Contiguous { bda, pin });
    }
    let mut first = Some((bda, available, pin));

    // Scattered fallback: step through `[addr, addr + cover_len)` by covering span.
    let est_pages = ((addr & (PAGE_BYTES - 1)).saturating_add(cover_len)).div_ceil(PAGE_BYTES).min(65_536) as usize;
    let mut page_bdas = PageBdaScratch::take(est_pages);
    let mut pins: PinVec<victory_vulkan::mirror::Held> = PinVec::new();
    let first_offset = resolve_scattered_pages(
        addr,
        cover_len,
        &mut page_bdas.0,
        &mut pins,
        |seg_va, seg_len| {
            if seg_va == addr {
                return first.take();
            }
            match crate::resource::device_address_pinned_span(seg_va, seg_len) {
                Some(span) => Some(span),
                None => {
                    crate::resource::import_at(seg_va);
                    crate::resource::device_address_pinned_span(seg_va, seg_len)
                }
            }
        },
    )?;
    Some(GpuSource::Scattered {
        page_bdas,
        first_offset,
        pins,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_first_run_needs_one_probe_and_no_import() {
        let pin = Arc::new(1);
        for available in [PAGE_BYTES - 8, 3 * PAGE_BYTES] {
            let mut calls = 0;
            let span = first_span(
                0x10008,
                2 * PAGE_BYTES,
                |va, min| {
                    calls += 1;
                    assert_eq!((va, min), (0x10008, PAGE_BYTES - 8));
                    Some((0x20008, available, Some(pin.clone())))
                },
                |_| panic!("already imported"),
            )
            .unwrap();
            assert_eq!(calls, 1);
            assert_eq!(span.1, available);
            assert!(Arc::ptr_eq(&span.2.unwrap(), &pin));
        }
    }

    #[test]
    fn partial_mirror_does_not_hide_whole_import() {
        let span = first_span(
            0x10000,
            2 * PAGE_BYTES,
            |_, min| {
                if min == PAGE_BYTES {
                    Some((1, PAGE_BYTES, None))
                } else {
                    Some((2, 2 * PAGE_BYTES, Some(Arc::new(1))))
                }
            },
            |_| panic!("already covered"),
        )
        .unwrap();
        assert_eq!(span.0, 2);
    }

    #[test]
    fn cold_first_page_reprobes_after_one_import_and_refuses_a_gap() {
        use std::cell::Cell;
        for covered in [false, true] {
            let imports = Cell::new(0);
            let result = first_span(
                0x10008,
                32,
                |_, min| {
                    assert_eq!(min, 32);
                    (covered && imports.get() == 1).then(|| (9, 32, Some(Arc::new(1))))
                },
                |va| {
                    assert_eq!(va, 0x10008);
                    imports.set(imports.get() + 1);
                },
            );
            assert_eq!(imports.get(), 1);
            assert_eq!(result.is_some(), covered);
        }
    }
}
