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

use std::cell::{OnceCell, RefCell};
use std::sync::atomic::{AtomicU8, Ordering};

#[path = "root_memo.rs"]
pub(crate) mod root_memo;

#[path = "root_ranges.rs"]
pub(crate) mod root_ranges;

#[path = "root_last.rs"]
mod root_last;

#[path = "root_resolve.rs"]
mod root_resolve;
#[cfg(test)]
pub(crate) use root_resolve::ROOT_FAST;
pub(crate) use root_resolve::{resolve_roots_into, root_device_address};

const TILE_TAG: u64 = 1 << 63;
const NO_TILES_TAG: u64 = 1 << 62;

#[derive(Clone, Copy)]
struct Last {
    mirrors_gen: u64,
    imports_gen: u64,
    /// `NO_TILES_TAG` = host range with tiles off, `tiles_gen` = host range with tiles on,
    /// `tiles_gen | TILE_TAG` = promoted tile range.
    tiles_tag: u64,
    start: u64,
    end: u64, // 0 = empty sentinel
    device: u64,
}

impl Last {
    const EMPTY: Self = Self { mirrors_gen: 0, imports_gen: 0, tiles_tag: NO_TILES_TAG, start: 0, end: 0, device: 0 };

    #[inline]
    fn is_tile(self) -> bool {
        (self.tiles_tag & TILE_TAG) != 0
    }
}

const LAST_SLOTS: usize = 8;

/// Boxed 8-slot MTF cache for `stamp_device_address` / `host_span` / `covered_device_address`
/// (only 8 bytes inline in `PT_TLS`).
struct LastCache {
    entries: [Last; LAST_SLOTS],
    next: usize,
}

impl LastCache {
    #[cold]
    fn new() -> Box<RefCell<Self>> {
        Box::new(RefCell::new(Self { entries: [Last::EMPTY; LAST_SLOTS], next: 0 }))
    }

    #[inline]
    fn insert(&mut self, entry: Last) {
        let match_tile = entry.is_tile();
        if let Some(slot) = self
            .entries
            .iter_mut()
            .find(|e| e.end == 0 || (e.is_tile() == match_tile && e.start == entry.start))
        {
            *slot = entry;
            return;
        }
        let at = self.next;
        self.entries[at] = entry;
        self.next = (at + 1) & (LAST_SLOTS - 1);
    }

    #[inline]
    fn find_host(&mut self, address: u64, end: u64, mirrors_gen: u64, imports_gen: u64, host_tag: u64) -> Option<Last> {
        for i in 0..LAST_SLOTS {
            let l = self.entries[i];
            if l.start <= address
                && end <= l.end
                && l.tiles_tag == host_tag
                && l.mirrors_gen == mirrors_gen
                && l.imports_gen == imports_gen
            {
                if i > 0 {
                    self.entries.swap(i, i - 1);
                }
                return Some(l);
            }
        }
        None
    }

    #[inline]
    fn find_stamp(
        &mut self,
        address: u64,
        end: u64,
        mirrors_gen: u64,
        imports_gen: u64,
        host_tag: u64,
        tile_tag: u64,
    ) -> Option<(bool, u64)> {
        for i in 0..LAST_SLOTS {
            let l = self.entries[i];
            if l.start <= address && end <= l.end {
                if l.tiles_tag == tile_tag {
                    if i > 0 {
                        self.entries.swap(i, i - 1);
                    }
                    return Some((true, l.device + (address - l.start)));
                }
                if l.tiles_tag == host_tag && l.mirrors_gen == mirrors_gen && l.imports_gen == imports_gen {
                    if i > 0 {
                        self.entries.swap(i, i - 1);
                    }
                    return Some((false, l.device + (address - l.start)));
                }
            }
        }
        None
    }
}

thread_local! {
    static LAST: OnceCell<Box<RefCell<LastCache>>> = const { OnceCell::new() };
}

#[cfg(test)]
static FORCE_ENABLED: AtomicU8 = AtomicU8::new(0);

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_IMPORT_CACHE").is_some_and(|v| v == "0");
    cell.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
fn enabled() -> bool {
    #[cfg(test)]
    match FORCE_ENABLED.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[inline]
fn tags(tiles_on: bool, tiles_even: bool, tiles_gen: u64) -> (u64, u64) {
    let host_tag = if !tiles_on {
        NO_TILES_TAG
    } else if tiles_even {
        tiles_gen
    } else {
        u64::MAX
    };
    let tile_tag = if tiles_on && tiles_even { tiles_gen | TILE_TAG } else { u64::MAX };
    (host_tag, tile_tag)
}

/// [`super::import_span`] of `address..address + byte_size`, then the device
/// address of `address` ([`super::device_address_of`]): what a descriptor stamp
/// writes. From this thread's last import ranges when one still covers the span.
pub(crate) fn stamp_device_address(address: u64, byte_size: u64) -> u64 {
    if !enabled() {
        crate::phys::vram_seam::before_stamp(address, byte_size);
        let _ = super::import_span(address, byte_size);
        return super::device_address_for(address, byte_size);
    }
    let tiles_on = crate::phys::vram_tiles::enabled();
    let tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
    let tiles_even = tiles_gen & 1 == 0;
    let (host_tag, tile_tag) = tags(tiles_on, tiles_even, tiles_gen);
    let mirrors_gen = super::MIRRORS_GEN.load(Ordering::Acquire);
    let imports_gen = super::IMPORTS.generation();
    let end = address.saturating_add(byte_size);
    let hit = LAST.with(|c| {
        c.get()
            .and_then(|cell| cell.borrow_mut().find_stamp(address, end, mirrors_gen, imports_gen, host_tag, tile_tag))
    });
    if let Some((is_tile, dev)) = hit {
        if is_tile {
            crate::phys::vram_tiles::count_fast_hit();
        } else if tiles_on {
            crate::phys::vram_tiles::maybe_request_promote(address, byte_size);
        }
        return dev;
    }
    if tiles_on {
        if let Some((lo, span_end, base_dev)) = crate::phys::vram_tiles::stamp_device_span(address, byte_size) {
            if tiles_even && crate::phys::vram_tiles::generation() == tiles_gen {
                LAST.with(|c| {
                    c.get_or_init(LastCache::new).borrow_mut().insert(Last {
                        mirrors_gen,
                        imports_gen,
                        tiles_tag: tiles_gen | TILE_TAG,
                        start: lo,
                        end: span_end,
                        device: base_dev,
                    });
                });
            }
            return base_dev + (address - lo);
        }
    }
    // A pool view over several VRAM windows stays on the host (`VICTORY_VRAM_SEAM`).
    crate::phys::vram_seam::before_stamp(address, byte_size);
    let _ = super::import_span(address, byte_size);
    let device = super::device_address_for(address, byte_size);
    if let Some(found) = lookup_import(address, tiles_on, tiles_gen) {
        LAST.with(|c| {
            c.get_or_init(LastCache::new).borrow_mut().insert(found);
        });
    }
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
        let (start, end, dev, tiles_tag) = if tiles_on {
            if tiles_gen & 1 != 0 || crate::phys::vram_tiles::generation() != tiles_gen {
                return None;
            }
            let (glo, ghi) = crate::phys::vram_tiles::host_gap_for(address, range.start, range.end)?;
            if crate::phys::vram_tiles::generation() != tiles_gen {
                return None;
            }
            (glo, ghi, device + (glo - range.start), tiles_gen)
        } else {
            (range.start, range.end, device, NO_TILES_TAG)
        };
        Some(Last {
            mirrors_gen,
            imports_gen,
            tiles_tag,
            start,
            end,
            device: dev,
        })
    })
}

/// A plain host import range of this thread's last answer: title addresses `start..end` map linearly to
/// `device..` (no promoted tile inside it, no mirror sharing it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostSpan {
    pub start: u64,
    pub end: u64,
    pub device: u64,
}

#[cold]
fn init_covered_fast(cell: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_COVERED_FAST").is_some_and(|v| v == "0");
    cell.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
fn covered_fast_enabled() -> bool {
    if let Some(on) = victory_core::ab::live::get(victory_core::ab::live::Live::CoveredFast) {
        return on;
    }
    static FAST: AtomicU8 = AtomicU8::new(0);
    match FAST.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_covered_fast(&FAST),
    }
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
    let (host_tag, _) = tags(tiles_on, tiles_gen & 1 == 0, tiles_gen);
    let (mirrors_gen, imports_gen) = tables_generation();
    let end = address.saturating_add(size);
    let l = LAST.with(|c| {
        c.get().and_then(|cell| cell.borrow_mut().find_host(address, end, mirrors_gen, imports_gen, host_tag))
    })?;
    Some(HostSpan { start: l.start, end: l.end, device: l.device })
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
    if enabled() && covered_fast_enabled() {
        let tiles_on = crate::phys::vram_tiles::enabled();
        let tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
        let (host_tag, _) = tags(tiles_on, tiles_gen & 1 == 0, tiles_gen);
        let (mirrors_gen, imports_gen) = tables_generation();
        let end = address.saturating_add(size);
        if let Some(l) = LAST.with(|c| {
            c.get().and_then(|cell| cell.borrow_mut().find_host(address, end, mirrors_gen, imports_gen, host_tag))
        }) {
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
