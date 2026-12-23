//! The device address a stamp writes, without a lock in the common case.
//!
//! Every `stamp_slot` asked [`super::import_span`] and then
//! [`super::device_address_of`]: three or four read guards of `MIRRORS` and
//! `IMPORTS`, the `phys::clip` exclusion mutex and the global import-hit counter,
//! all shared cache lines that every recording and heap-scan thread writes
//! (a read guard is an atomic add on the lock word). `rr1`: 39M stamps, 34M of
//! them import hits. Consecutive stamps land in the same import (a 64 MiB chunk
//! or a physical window), so each thread keeps the last range it found, valid
//! while neither table has taken a write guard since
//! (`crate::held::TrackedRw::generation`, `MIRRORS_GEN`): the answer is the
//! one the tables would give, and a write invalidates every thread's copy.
//! `VICTORY_IMPORT_CACHE=0` turns it off (the old calls, for an A/B).

use std::cell::Cell;
use std::sync::atomic::Ordering;

#[derive(Clone, Copy)]
struct Last {
    mirrors_gen: u64,
    imports_gen: u64,
    tiles_gen: u64,
    is_tile: bool,
    start: u64,
    end: u64,
    device: u64,
}

thread_local! {
    static LAST: Cell<Option<Last>> = const { Cell::new(None) };
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_IMPORT_CACHE").is_some_and(|v| v == "0"))
}

/// [`super::import_span`] of `address..address + byte_size`, then the device
/// address of `address` ([`super::device_address_of`]): what a descriptor stamp
/// writes. From this thread's last import range when it still covers the span.
pub(crate) fn stamp_device_address(address: u64, byte_size: u64) -> u64 {
    if !enabled() {
        crate::phys::vram_seam::before_stamp(address, byte_size);
        let _ = super::import_span(address, byte_size);
        return super::device_address_for(address, byte_size);
    }
    let tiles_on = crate::phys::vram_tiles::enabled();
    let tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
    let tiles_even = tiles_gen & 1 == 0;
    let mirrors_gen = super::MIRRORS_GEN.load(Ordering::Acquire);
    let imports_gen = super::IMPORTS.generation();
    if let Some(l) = LAST.with(Cell::get)
        && l.start <= address
        && address.saturating_add(byte_size) <= l.end
    {
        if l.is_tile {
            if tiles_on && tiles_even && l.tiles_gen == tiles_gen {
                crate::phys::vram_tiles::count_fast_hit();
                return l.device + (address - l.start);
            }
        } else if l.mirrors_gen == mirrors_gen
            && l.imports_gen == imports_gen
            && (!tiles_on || (tiles_even && l.tiles_gen == tiles_gen))
        {
            if tiles_on {
                crate::phys::vram_tiles::maybe_request_promote(address, byte_size);
            }
            return l.device + (address - l.start);
        }
    }
    if tiles_on {
        if let Some((lo, end, base_dev)) = crate::phys::vram_tiles::stamp_device_span(address, byte_size) {
            if tiles_even && crate::phys::vram_tiles::generation() == tiles_gen {
                LAST.with(|l| l.set(Some(Last {
                    mirrors_gen,
                    imports_gen,
                    tiles_gen,
                    is_tile: true,
                    start: lo,
                    end,
                    device: base_dev,
                })));
            }
            return base_dev + (address - lo);
        }
    }
    // A pool view over several VRAM windows stays on the host (`VICTORY_VRAM_SEAM`).
    crate::phys::vram_seam::before_stamp(address, byte_size);
    let _ = super::import_span(address, byte_size);
    let device = super::device_address_for(address, byte_size);
    let found = lookup_import(address, tiles_on, tiles_gen);
    LAST.with(|l| l.set(found));
    device
}

/// The write generations of the mirror and import tables: a device address
/// [`super::device_address_of`] answered holds while both are unchanged (the
/// stamp memo keeps them beside each address it remembers).
#[inline]
pub(crate) fn tables_generation() -> (u64, u64) {
    (super::MIRRORS_GEN.load(Ordering::Acquire), super::IMPORTS.generation())
}

/// Finds the import range over `address` if no mirrored heap shares any of it
/// (the mirror table is asked first and would answer there). When `tiles_on`,
/// intersects with the uncovered host gap at `tiles_gen`.
fn lookup_import(address: u64, tiles_on: bool, tiles_gen: u64) -> Option<Last> {
    // One table at a time (no guard of one is held while the other is taken).
    let import = {
        let imports = super::IMPORTS.read();
        let imports_gen = super::IMPORTS.generation();
        imports.get_key_value(&address).map(|(range, &(_, device, _))| (range.clone(), device, imports_gen))
    };
    import.and_then(|(range, device, imports_gen)| {
        let mirrors = super::MIRRORS.read();
        let mirrors_gen = super::MIRRORS_GEN.load(Ordering::Acquire);
        if mirrors.overlaps(&range) {
            return None;
        }
        let (start, end, dev) = if tiles_on {
            if tiles_gen & 1 != 0 || crate::phys::vram_tiles::generation() != tiles_gen {
                return None;
            }
            let (glo, ghi) = crate::phys::vram_tiles::host_gap_for(address, range.start, range.end)?;
            if crate::phys::vram_tiles::generation() != tiles_gen {
                return None;
            }
            (glo, ghi, device + (glo - range.start))
        } else {
            (range.start, range.end, device)
        };
        Some(Last {
            mirrors_gen,
            imports_gen,
            tiles_gen,
            is_tile: false,
            start,
            end,
            device: dev,
        })
    })
}

/// Import ranges each thread keeps for root arguments: a draw's root slots name a handful of
/// allocations (tables, constant buffers, the instance buffer), so one range is too few.
const ROOT_RANGES: usize = 8;

thread_local! {
    static ROOT_LAST: std::cell::RefCell<([Option<Last>; ROOT_RANGES], usize)> =
        const { std::cell::RefCell::new(([None; ROOT_RANGES], 0)) };
    /// Import hits answered from [`ROOT_LAST`], added to the shared counter every 256.
    static ROOT_HITS: Cell<u32> = const { Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// Tests: root addresses answered from this thread's ranges.
    pub(crate) static ROOT_FAST: Cell<u64> = const { Cell::new(0) };
}

/// What a root argument's publish needs of `address`: whether [`super::import_at`] answered a
/// buffer (it imports the range when none covers it yet), and [`super::device_address_of`].
///
/// The old path asked both every time, per root slot per publish: `excluded_va`'s mutex, three
/// read guards of the shared tables and the import-hit counter, ~1.9 us a slot with five recording
/// threads at once (`roots/bench.rs`). An address inside a range this thread already found in the
/// import table (and no mirror shares), with neither table written since and nothing excluded, is
/// a hit there and has the same device address: answered from the thread's own copy.
pub(crate) fn root_device_address(address: u64) -> (bool, u64) {
    let found = root_device_address_inner(address);
    if found.0 && crate::phys::vram_tiles::coherent::observing() {
        crate::phys::vram_tiles::coherent::observe_stamp(address, 1, found.1);
    }
    found
}

fn root_device_address_inner(address: u64) -> (bool, u64) {
    let tiles_on = crate::phys::vram_tiles::enabled();
    let tiles_ro = tiles_on && !crate::phys::vram_tiles::written::allowed();
    let tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
    let tiles_even = tiles_gen & 1 == 0;
    if enabled() && !crate::phys::clip::excluded_va(address) {
        let (mirrors_gen, imports_gen) = tables_generation();
        let hit = ROOT_LAST.with(|r| {
            r.borrow().0.iter().flatten().find_map(|l| {
                if !(l.start <= address && address < l.end) {
                    return None;
                }
                if l.is_tile {
                    (tiles_on && !tiles_ro && tiles_even && l.tiles_gen == tiles_gen).then(|| {
                        crate::phys::vram_tiles::count_fast_hit();
                        l.device + (address - l.start)
                    })
                } else {
                    (l.mirrors_gen == mirrors_gen
                        && l.imports_gen == imports_gen
                        && (tiles_ro || !tiles_on || (tiles_even && l.tiles_gen == tiles_gen)))
                    .then(|| {
                        if tiles_on && !tiles_ro {
                            crate::phys::vram_tiles::maybe_request_promote(address, 1);
                        }
                        l.device + (address - l.start)
                    })
                }
            })
        });
        if let Some(device) = hit {
            #[cfg(test)]
            ROOT_FAST.with(|c| c.set(c.get() + 1));
            root_hit();
            return (true, device);
        }
    }
    if tiles_on && !tiles_ro {
        if let Some((lo, end, base_dev)) = crate::phys::vram_tiles::stamp_device_span(address, 1) {
            if enabled() && tiles_even && crate::phys::vram_tiles::generation() == tiles_gen {
                let (mirrors_gen, imports_gen) = tables_generation();
                let entry = Last {
                    mirrors_gen,
                    imports_gen,
                    tiles_gen,
                    is_tile: true,
                    start: lo,
                    end,
                    device: base_dev,
                };
                ROOT_LAST.with(|r| {
                    let mut r = r.borrow_mut();
                    let (ranges, next) = &mut *r;
                    let at = ranges.iter().position(|e| e.is_none_or(|e| e.is_tile && e.start == entry.start)).unwrap_or(*next);
                    ranges[at] = Some(entry);
                    *next = (at + 1) % ROOT_RANGES;
                });
            }
            return (true, base_dev + (address - lo));
        }
    }
    if (tiles_ro || !tiles_on) && !crate::phys::clip::excluded_va(address) {
        if let Some(device) = super::range_blood::lookup_host(address) {
            root_hit();
            return (true, device);
        }
    }
    let (imported, device) = if tiles_ro {
        if let Some(device) = super::host_device_address_of(address) {
            (true, device)
        } else {
            let imported = super::import_at(address).is_some();
            let device = super::host_device_address_of(address)
                .unwrap_or_else(|| super::device_address_of(address));
            (imported, device)
        }
    } else {
        let imported = super::import_at(address).is_some();
        let device = super::device_address_of(address);
        (imported, device)
    };
    // Kept when a table answered (`lookup_import` keeps only an import range no mirror shares).
    if device != address && enabled() {
        if let Some(l) = lookup_import(address, tiles_on && !tiles_ro, tiles_gen)
            && l.start <= address
            && address < l.end
        {
            ROOT_LAST.with(|r| {
                let mut r = r.borrow_mut();
                let (ranges, next) = &mut *r;
                let at = ranges.iter().position(|e| e.is_none_or(|e| !e.is_tile && e.start == l.start)).unwrap_or(*next);
                ranges[at] = Some(l);
                *next = (at + 1) % ROOT_RANGES;
            });
        }
    }
    (imported, device)
}

/// One import hit, counted in this thread and added to the shared counter every 256 (exact to
/// within 255 per thread, as `counters::stamp_called`).
fn root_hit() {
    let n = ROOT_HITS.with(Cell::get) + 1;
    if n < 256 {
        ROOT_HITS.with(|c| c.set(n));
        return;
    }
    ROOT_HITS.with(|c| c.set(0));
    crate::counters::import_hits(u64::from(n));
}

/// A plain host import range of this thread's last answer: title addresses `start..end` map linearly to
/// `device..` (no promoted tile inside it, no mirror sharing it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostSpan {
    pub start: u64,
    pub end: u64,
    pub device: u64,
}

/// The thread's last import range when it is a plain host range that holds `address..address + size` under the
/// rules `stamp_device_address` and [`covered_device_address`] use for it (neither table written since, the tile
/// map not in flux and unchanged): what a lean stamp (`list::stamp_cbv`) may map a nearby address with.
pub(crate) fn host_span(address: u64, size: u64) -> Option<HostSpan> {
    if !enabled() {
        return None;
    }
    let tiles_on = crate::phys::vram_tiles::enabled();
    let tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
    let (mirrors_gen, imports_gen) = tables_generation();
    let l = LAST.with(Cell::get)?;
    (!l.is_tile
        && l.start <= address
        && address.saturating_add(size) <= l.end
        && l.mirrors_gen == mirrors_gen
        && l.imports_gen == imports_gen
        && (!tiles_on || (tiles_gen & 1 == 0 && l.tiles_gen == tiles_gen)))
    .then_some(HostSpan { start: l.start, end: l.end, device: l.device })
}

/// The device address [`super::device_address_covered`] answers for `address..address + size`, without its pin
/// and without the `IMPORT_HELD` table (the stamp memo's `fixed` check wants the address alone, once per whole
/// stamp, and every guard it takes is an atomic add on a line the other recording threads write too). From this
/// thread's last import range under the rules `stamp_device_address` uses for it: the range covers the whole
/// span, neither table was written since, and no promoted tile can lie inside the host gap it names.
/// `VICTORY_COVERED_FAST=0` = the full call.
pub(crate) fn covered_device_address(address: u64, size: u64) -> Option<u64> {
    if size == 0 {
        return None;
    }
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let fast = victory_core::ab::live::get(victory_core::ab::live::Live::CoveredFast)
        .unwrap_or_else(|| *FAST.get_or_init(|| !std::env::var_os("VICTORY_COVERED_FAST").is_some_and(|v| v == "0")));
    if enabled() && fast {
        let tiles_on = crate::phys::vram_tiles::enabled();
        let tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
        let (mirrors_gen, imports_gen) = tables_generation();
        if let Some(l) = LAST.with(Cell::get)
            && !l.is_tile
            && l.start <= address
            && address.saturating_add(size) <= l.end
            && l.mirrors_gen == mirrors_gen
            && l.imports_gen == imports_gen
            && (!tiles_on || (tiles_gen & 1 == 0 && l.tiles_gen == tiles_gen))
        {
            return Some(l.device + (address - l.start));
        }
    }
    if let Some((range, &(_, device))) = super::MIRRORS.read().get_key_value(&address)
        && range.end.saturating_sub(address) >= size
    {
        return Some(device + (address - range.start));
    }
    if let Some(device) = crate::phys::vram_tiles::device_address_for(address, size) {
        return Some(device);
    }
    let imports = super::IMPORTS.read();
    let (range, &(_, device, _)) = imports.get_key_value(&address)?;
    (range.end.saturating_sub(address) >= size).then(|| device + (address - range.start))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_covered_address_is_the_one_the_full_call_answers() {
        let _serial = crate::test_serial::lock();
        let base = 0x6200_0000_0000u64;
        super::super::hold_import(base, 1 << 20, 9, 0xd300_0000_0000);
        let full = |a: u64, n: u64| super::super::device_address_covered(a, n).map(|(d, _)| d);
        // Cold (nothing cached yet), then from the range the stamp of the first one cached.
        for _ in 0..2 {
            for (a, n) in [(base, 256), (base + 0x4000, 64), (base + (1 << 20) - 64, 64), (base + (1 << 20) - 32, 64), (base - 16, 64), (base + 5, 0), (base + (2 << 20), 8)] {
                assert_eq!(covered_device_address(a, n), full(a, n), "{a:#x} {n}");
                let _ = stamp_device_address(a, n.max(1));
            }
        }
        // A write to the table and the range moved: the cache does not outlive it.
        super::super::retire_imports(base, base + (1 << 20));
        super::super::hold_import(base, 1 << 20, 10, 0xd400_0000_0000);
        assert_eq!(covered_device_address(base + 0x4000, 64), Some(0xd400_0000_4000));
        super::super::retire_imports(base, base + (1 << 20));
        assert_eq!(covered_device_address(base + 0x4000, 64), None);
    }

    #[test]
    fn a_cached_range_answers_as_the_tables_do_until_either_is_written() {
        let _serial = crate::test_serial::lock();
        let base = 0x6100_0000_0000u64;
        super::super::hold_import(base, 1 << 20, 7, 0xd100_0000_0000);
        assert_eq!(stamp_device_address(base + 0x40, 64), 0xd100_0000_0040);
        // From the cache now: same answer, and a span past the range is not.
        assert_eq!(stamp_device_address(base + 0x1000, 64), 0xd100_0000_1000);
        assert_eq!(stamp_device_address(base + (1 << 20) - 32, 64), super::super::device_address_of(base + (1 << 20) - 32));
        // A write to the table (another import) and the range moved: the new answer.
        super::super::retire_imports(base, base + (1 << 20));
        super::super::hold_import(base, 1 << 20, 8, 0xd200_0000_0000);
        assert_eq!(stamp_device_address(base + 0x1000, 64), 0xd200_0000_1000);
        super::super::retire_imports(base, base + (1 << 20));
        assert_eq!(stamp_device_address(base + 0x1000, 64), base + 0x1000, "no import: the title's pointer");
    }
}
