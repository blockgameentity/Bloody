//! Resolve source addresses afresh for each detile, retaining the pins through submission.
use super::{PAGE_BYTES, PageBdaScratch, PinVec};
use rustc_hash::FxHashSet;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::Arc;

type Span<T> = (u64, u64, Option<Arc<T>>);

/// Parts of `dur.gpu_detile_source.*`: the calls that left the lock-free path (`_pinned`, imports
/// included) and each `import_at` among them (`_import`: a new range's `vkAllocateMemory`, or the
/// wait for the thread already making it).
static PINNED: victory_vulkan::waitstat::Stat = victory_vulkan::waitstat::Stat::dur_named("gpu_detile_source_pinned");
static IMPORT: victory_vulkan::waitstat::Stat = victory_vulkan::waitstat::Stat::dur_named("gpu_detile_source_import");

fn timed_import(va: u64) -> Option<u64> {
    let _time = IMPORT.time();
    if super::lows_v4::enabled() {
        let began = std::time::Instant::now();
        let got = crate::resource::import_at(va);
        super::lows_v4::note_source_import_us(began.elapsed().as_micros() as u64);
        got
    } else {
        crate::resource::import_at(va)
    }
}

#[cold]
fn init_fast_source(slot: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_GPU_DETILE_FAST_SOURCE").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether already-imported/mirrored GPU detile sources skip the global `vram_tiles::PINS`
/// mutex and `SeqCst` counter via an even-generation `owns()`-validated fast path
/// (default ON; `VICTORY_GPU_DETILE_FAST_SOURCE=0` reverts to always pinning).
#[inline]
pub(super) fn fast_source_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_fast_source(&ON),
    }
}

/// Probe the first page fragment and use the returned extent to decide
/// contiguous vs scatter. An existing import already covers its first byte,
/// so import_at there would only return that same buffer. A partial mirror
/// can hide a longer import: preserve the whole-range lookup's precedence.
/// `import` returns `true` when an import was made (or already existed); when it
/// returns `false`, skip the redundant second lookup.
fn first_span<T>(
    addr: u64,
    len: u64,
    mut lookup: impl FnMut(u64, u64) -> Option<Span<T>>,
    mut import: impl FnMut(u64) -> bool,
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
    if !import(addr) {
        return None;
    }
    let span = lookup(addr, first)?;
    if span.1 < len && span.2.is_none() {
        return lookup(addr, len).or(Some(span));
    }
    Some(span)
}

enum FastSource<T> {
    Contiguous(Span<T>),
    Scattered { first_offset: u32 },
}

/// Attempts to resolve `[addr, addr + cover_len)` purely from existing `MIRRORS`/`IMPORTS`
/// without acquiring `vram_tiles::PINS` or calling `demote_for_texture`/`import_at`.
///
/// Soundness: `vram_tiles::store_map` brackets every `PUBLISHED` swap with odd/even
/// `begin_publish()`/`end_publish()` increments. Observing an even `g0`, `!owns(addr, cover_len)`,
/// resolving strictly from `MIRRORS`/`IMPORTS`, and re-observing `get_gen() == g0` guarantees no
/// live tile overlapped `[addr, addr + cover_len)` during the lookup, and no `pin_user_pages`
/// import syscall runs on this path.
fn resolve_unpinned_fast<T>(
    addr: u64,
    cover_len: u64,
    page_bdas: &mut Vec<u64>,
    pins: &mut PinVec<T>,
    mut get_gen: impl FnMut() -> u64,
    mut owns: impl FnMut(u64, u64) -> bool,
    mut lookup: impl FnMut(u64, u64) -> Option<Span<T>>,
) -> Option<FastSource<T>> {
    let g0 = get_gen();
    if (g0 & 1) != 0 || owns(addr, cover_len) {
        return None;
    }
    let first_len = cover_len.min(PAGE_BYTES - (addr & (PAGE_BYTES - 1)));
    let mut span = lookup(addr, first_len)?;
    if span.1 < cover_len && span.2.is_none()
        && let Some(full) = lookup(addr, cover_len)
    {
        span = full;
    }
    if span.1 >= cover_len {
        return (get_gen() == g0).then_some(FastSource::Contiguous(span));
    }
    let mut first = Some(span);
    let first_offset = resolve_scattered_pages(addr, cover_len, page_bdas, pins, |seg_va, seg_len| {
        if seg_va == addr {
            first.take()
        } else {
            lookup(seg_va, seg_len)
        }
    })?;
    (get_gen() == g0).then_some(FastSource::Scattered { first_offset })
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
        if k < num_pages {
            let first_rem_va = base_page_va + (k as u64) * PAGE_BYTES;
            if first_rem_va < covered_end_va {
                let full_pages = ((covered_end_va - first_rem_va) / PAGE_BYTES) as usize;
                let run = if covered_end_va >= end_va {
                    num_pages - k
                } else {
                    full_pages.min(num_pages - k)
                };
                if run >= 16
                    && victory_blood::placed_fast::enabled()
                    && let Some(start_bda) = seg_bda.checked_add(first_rem_va - seg_va)
                    && start_bda.checked_add(((run - 1) as u64).saturating_mul(PAGE_BYTES)).is_some()
                {
                    let old_len = page_bdas.len();
                    page_bdas.resize(old_len + run, 0);
                    if victory_blood::placed_fast::fill_page_bdas(
                        start_bda,
                        run,
                        &mut page_bdas[old_len..old_len + run],
                    ) {
                        k += run;
                    } else {
                        page_bdas.truncate(old_len);
                    }
                }
            }
        }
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
    if fast_source_enabled() {
        let max_attempts = if super::lows_v4::enabled() {
            1 + super::lows_v4::FAST_SOURCE_MAX_RETRIES
        } else {
            1
        };
        for attempt in 0..max_attempts {
            let g0 = crate::phys::vram_tiles::generation();
            if (g0 & 1) != 0 {
                if attempt + 1 < max_attempts {
                    super::lows_v4::note_source_fast_retry();
                    std::hint::spin_loop();
                    continue;
                }
                break;
            }
            if crate::phys::vram_tiles::owns(addr, cover_len) {
                break;
            }
            let first_len = cover_len.min(PAGE_BYTES - (addr & (PAGE_BYTES - 1)));
            let Some(mut span) = crate::resource::device_address_pinned_span(addr, first_len) else {
                break;
            };
            if span.1 < cover_len && span.2.is_none()
                && let Some(full) = crate::resource::device_address_pinned_span(addr, cover_len)
            {
                span = full;
            }
            if span.1 >= cover_len {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                if crate::phys::vram_tiles::generation() == g0 {
                    if attempt > 0 {
                        super::lows_v4::note_source_fast_retry_hit();
                    }
                    return Some(GpuSource::Contiguous {
                        bda: span.0,
                        pin: span.2,
                    });
                }
            } else {
                let est_pages = ((addr & (PAGE_BYTES - 1)).saturating_add(cover_len))
                    .div_ceil(PAGE_BYTES)
                    .min(65_536) as usize;
                let mut page_bdas = PageBdaScratch::take(est_pages);
                let mut pins: PinVec<victory_vulkan::mirror::Held> = PinVec::new();
                let mut first = Some(span);
                if let Some(first_offset) = resolve_scattered_pages(
                    addr,
                    cover_len,
                    &mut page_bdas.0,
                    &mut pins,
                    |seg_va, seg_len| {
                        if seg_va == addr {
                            first.take()
                        } else {
                            crate::resource::device_address_pinned_span(seg_va, seg_len)
                        }
                    },
                ) {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                    if crate::phys::vram_tiles::generation() == g0 {
                        if attempt > 0 {
                            super::lows_v4::note_source_fast_retry_hit();
                        }
                        return Some(GpuSource::Scattered {
                            page_bdas,
                            first_offset,
                            pins,
                        });
                    }
                } else {
                    break;
                }
            }
            if attempt + 1 < max_attempts {
                super::lows_v4::note_source_fast_retry();
                std::thread::yield_now();
            }
        }
    }
    resolve_gpu_source_pinned(addr, cover_len)
}

fn resolve_gpu_source_pinned(addr: u64, cover_len: u64) -> Option<GpuSource> {
    if crate::phys::ahead::defer(addr, cover_len) {
        return None;
    }
    let _time = PINNED.time();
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
        |va| timed_import(va).is_some(),
    )?;
    if available >= cover_len {
        return Some(GpuSource::Contiguous { bda, pin });
    }
    let mut first = Some((bda, available, pin));

    // Scattered fallback: step through `[addr, addr + cover_len)` by covering span.
    let est_pages = ((addr & (PAGE_BYTES - 1)).saturating_add(cover_len))
        .div_ceil(PAGE_BYTES)
        .min(65_536) as usize;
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
                    timed_import(seg_va)?;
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
            let lookups = Cell::new(0);
            let result = first_span(
                0x10008,
                32,
                |_, min| {
                    lookups.set(lookups.get() + 1);
                    assert_eq!(min, 32);
                    (covered && imports.get() == 1).then(|| (9, 32, Some(Arc::new(1))))
                },
                |va| {
                    assert_eq!(va, 0x10008);
                    imports.set(imports.get() + 1);
                    covered
                },
            );
            assert_eq!(imports.get(), 1);
            assert_eq!(lookups.get(), if covered { 2 } else { 1 });
            assert_eq!(result.is_some(), covered);
        }
    }

    #[test]
    fn unpinned_fast_path_accepts_stable_contiguous_and_scattered_and_rejects_races_or_tiles() {
        use std::cell::Cell;
        let p0 = Arc::new(10u32);
        let p1 = Arc::new(20u32);
        let mut page_bdas = Vec::new();
        let mut pins = PinVec::new();

        // Contiguous hit with even stable generation and no overlapping tile.
        let res = resolve_unpinned_fast(
            0x10000,
            2 * PAGE_BYTES,
            &mut page_bdas,
            &mut pins,
            || 4,
            |_, _| false,
            |_, _| Some((0xA000_0000, 2 * PAGE_BYTES, Some(Arc::clone(&p0)))),
        );
        assert!(matches!(res, Some(FastSource::Contiguous((0xA000_0000, _, _)))));

        // Scattered hit across two already-imported spans with stable generation.
        let res = resolve_unpinned_fast(
            0x10000,
            2 * PAGE_BYTES,
            &mut page_bdas,
            &mut pins,
            || 6,
            |_, _| false,
            |va, _| {
                if va == 0x10000 {
                    Some((0xA000_0000, PAGE_BYTES, Some(Arc::clone(&p0))))
                } else {
                    Some((0xB000_0000, PAGE_BYTES, Some(Arc::clone(&p1))))
                }
            },
        );
        assert!(matches!(res, Some(FastSource::Scattered { first_offset: 0 })));
        assert_eq!(page_bdas, vec![0xA000_0000, 0xB000_0000]);
        assert_eq!(pins.len(), 2);

        // Partial mirror does not hide a longer contiguous import.
        let res = resolve_unpinned_fast(
            0x10000,
            2 * PAGE_BYTES,
            &mut page_bdas,
            &mut pins,
            || 8,
            |_, _| false,
            |_, min| {
                if min == PAGE_BYTES {
                    Some((1, PAGE_BYTES, None))
                } else {
                    Some((2, 2 * PAGE_BYTES, Some(Arc::clone(&p0))))
                }
            },
        );
        assert!(matches!(res, Some(FastSource::Contiguous((2, _, _)))));

        // Odd generation (publish in flight) falls back.
        let res = resolve_unpinned_fast::<u32>(
            0x10000,
            PAGE_BYTES,
            &mut page_bdas,
            &mut pins,
            || 5,
            |_, _| panic!("must not query owns during odd gen"),
            |_, _| panic!("must not lookup during odd gen"),
        );
        assert!(res.is_none());

        // Tile-owned range falls back.
        let res = resolve_unpinned_fast::<u32>(
            0x10000,
            PAGE_BYTES,
            &mut page_bdas,
            &mut pins,
            || 4,
            |_, _| true,
            |_, _| panic!("must not lookup owned tile"),
        );
        assert!(res.is_none());

        // Generation bumped mid-lookup falls back.
        let g = Cell::new(4u64);
        let res = resolve_unpinned_fast(
            0x10000,
            PAGE_BYTES,
            &mut page_bdas,
            &mut pins,
            || {
                let v = g.get();
                g.set(v + 2);
                v
            },
            |_, _| false,
            |_, _| Some((0xA000_0000, PAGE_BYTES, Some(Arc::clone(&p0)))),
        );
        assert!(res.is_none());

        // Missing page in scattered range falls back.
        let res = resolve_unpinned_fast(
            0x10000,
            2 * PAGE_BYTES,
            &mut page_bdas,
            &mut pins,
            || 4,
            |_, _| false,
            |va, _| (va == 0x10000).then(|| (0xA000_0000, PAGE_BYTES, Some(Arc::clone(&p0)))),
        );
        assert!(res.is_none());
    }
}
