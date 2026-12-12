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
        let _ = super::import_span(address, byte_size);
        return super::device_address_of(address);
    }
    let mirrors_gen = super::MIRRORS_GEN.load(Ordering::Acquire);
    let imports_gen = super::IMPORTS.generation();
    if let Some(l) = LAST.with(Cell::get)
        && l.mirrors_gen == mirrors_gen
        && l.imports_gen == imports_gen
        && l.start <= address
        && address.saturating_add(byte_size) <= l.end
    {
        return l.device + (address - l.start);
    }
    let _ = super::import_span(address, byte_size);
    let device = super::device_address_of(address);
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
