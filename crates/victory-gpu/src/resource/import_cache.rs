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
    if crate::phys::vram_tiles::enabled() {
        if let Some(dev) = crate::phys::vram_tiles::stamp_device_address(address, byte_size) {
            return dev;
        }
    }
    let mirrors_gen = super::MIRRORS_GEN.load(Ordering::Acquire);
    let imports_gen = super::IMPORTS.generation();
    if let Some(l) = LAST.with(Cell::get)
        && l.mirrors_gen == mirrors_gen
        && l.imports_gen == imports_gen
        && l.start <= address
        && address.saturating_add(byte_size) <= l.end
        // Promotion changes ownership without writing IMPORTS.
        && !crate::phys::vram_tiles::owns(address, byte_size.max(1))
    {
        return l.device + (address - l.start);
    }
    // A pool view over several VRAM windows stays on the host (`VICTORY_VRAM_SEAM`).
    crate::phys::vram_seam::before_stamp(address, byte_size);
    let _ = super::import_span(address, byte_size);
    let device = super::device_address_for(address, byte_size);
    remember(address);
    device
}

/// The write generations of the mirror and import tables: a device address
/// [`super::device_address_of`] answered holds while both are unchanged (the
/// stamp memo keeps them beside each address it remembers).
#[inline]
pub(crate) fn tables_generation() -> (u64, u64) {
    (super::MIRRORS_GEN.load(Ordering::Acquire), super::IMPORTS.generation())
}

/// Keeps the import range over `address` for this thread, if no mirrored heap
/// shares any of it (the mirror table is asked first and would answer there).
fn remember(address: u64) {
    // One table at a time (no guard of one is held while the other is taken).
    let import = {
        let imports = super::IMPORTS.read();
        let imports_gen = super::IMPORTS.generation();
        imports.get_key_value(&address).map(|(range, &(_, device, _))| (range.clone(), device, imports_gen))
    };
    let found = import.and_then(|(range, device, imports_gen)| {
        let mirrors = super::MIRRORS.read();
        let mirrors_gen = super::MIRRORS_GEN.load(Ordering::Acquire);
        (!mirrors.overlaps(&range)).then_some(Last { mirrors_gen, imports_gen, start: range.start, end: range.end, device })
    });
    LAST.with(|l| l.set(found));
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
    let tiles_ro = crate::phys::vram_tiles::enabled() && !crate::phys::vram_tiles::written::allowed();
    if crate::phys::vram_tiles::enabled() && !tiles_ro {
        if let Some(device) = crate::phys::vram_tiles::stamp_device_address(address, 1) {
            return (true, device);
        }
    }
    if enabled() && !crate::phys::clip::excluded_va(address) {
        let (mirrors_gen, imports_gen) = tables_generation();
        let hit = ROOT_LAST.with(|r| {
            r.borrow().0.iter().flatten().find_map(|l| {
                (l.mirrors_gen == mirrors_gen
                    && l.imports_gen == imports_gen
                    && l.start <= address
                    && address < l.end
                    && (tiles_ro || !crate::phys::vram_tiles::owns(address, 1)))
                .then(|| l.device + (address - l.start))
            })
        });
        if let Some(device) = hit {
            #[cfg(test)]
            ROOT_FAST.with(|c| c.set(c.get() + 1));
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
    // Kept when a table answered (`remember` keeps only an import range no mirror shares).
    if device != address && enabled() {
        remember(address);
        if let Some(l) = LAST.with(Cell::get)
            && l.start <= address
            && address < l.end
        {
            ROOT_LAST.with(|r| {
                let mut r = r.borrow_mut();
                let (ranges, next) = &mut *r;
                let at = ranges.iter().position(|e| e.is_none_or(|e| e.start == l.start)).unwrap_or(*next);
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

#[cfg(test)]
mod tests {
    use super::*;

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
