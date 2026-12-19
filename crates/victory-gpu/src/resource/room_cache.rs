//! [`super::device_room_for`] from this thread's last answers (`VICTORY_ROOM_CACHE=0` = every call asks the tables).
//!
//! Every whole stamp of a view clamps its length to the room left in the device range its address lies in
//! (`list::stamp_room`): the mirror table's read guard, the tile snapshot, and the import table's guard for the walk
//! over contiguous imports, shared lines every recording and heap-scan thread writes (a read guard is an atomic add
//! on the lock word: `bench_whole_stamp` 4 threads, 930 ns a stamp against 300 on one).
//!
//! The room from `a` is `end - a` for every `a` in the run that ends at `end`, so one answer serves a run: the walk
//! from a later address of the same first segment meets the same segments, the same device continuity and the same
//! breaks. It holds while neither table was written (`tables_generation`), and for an answer that used the tile map
//! while the map's generation is the one it was found at. Not kept: a run no mirror may cut (any mirror overlapping
//! it was left out of the walk), a walk that stopped at its segment cap, a tile map in flux.

use std::cell::Cell;

use rangemap::RangeMap;

#[derive(Clone, Copy)]
struct Run {
    mirrors_gen: u64,
    imports_gen: u64,
    /// Whether the answer used the tile map, and its generation then.
    with_tiles: bool,
    tiles_gen: u64,
    /// A mirror's range (any address in it answers with the mirror's end) rather than an import run.
    mirror: bool,
    lo: u64,
    hi: u64,
}

const RUNS: usize = 4;

thread_local! {
    static LAST: Cell<([Option<Run>; RUNS], usize)> = const { Cell::new(([None; RUNS], 0)) };
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_ROOM_CACHE").is_some_and(|v| v == "0"))
}

pub(super) fn device_room_for(address: u64, dev_addr: u64) -> Option<u64> {
    if !enabled() {
        return super::device_room_for_tables(address, dev_addr);
    }
    // Which answer the tables would give: the tile map counts only where it names this very backing.
    let tiles = crate::phys::vram_tiles::snapshot();
    let with_tiles = tiles.as_deref().is_some_and(|map| crate::phys::vram_tiles::written::allowed() || map.device_address(address) == Some(dev_addr));
    let tiles_gen = if with_tiles { crate::phys::vram_tiles::generation() } else { 0 };
    let (mirrors_gen, imports_gen) = super::tables_generation();
    let current = tiles_gen & 1 == 0;
    if current {
        let hit = LAST.with(|l| {
            l.get()
                .0
                .iter()
                .flatten()
                .find(|r| r.lo <= address && address < r.hi && r.mirrors_gen == mirrors_gen && (r.mirror || (r.imports_gen == imports_gen && r.with_tiles == with_tiles && r.tiles_gen == tiles_gen)))
                .map(|r| r.hi - address)
        });
        if hit.is_some() {
            return hit;
        }
    }
    let mut run = None;
    let room = {
        let mirrors = super::MIRRORS.read();
        if let Some((range, _)) = mirrors.get_key_value(&address) {
            run = Some(Run { mirrors_gen, imports_gen, with_tiles: false, tiles_gen: 0, mirror: true, lo: range.start, hi: range.end });
            Some(range.end - address)
        } else {
            let imports = super::IMPORTS.read();
            let tiles_ref = if with_tiles { tiles.as_deref().map(|map| map.as_ref()) } else { None };
            let (room, capped) = super::room::contiguous_capped(address, &imports, tiles_ref);
            if let Some(r) = room.filter(|&r| r != 0 && !capped && !overlaps_any(&mirrors, address, address.saturating_add(r))) {
                run = Some(Run { mirrors_gen, imports_gen, with_tiles, tiles_gen, mirror: false, lo: address, hi: address + r });
            }
            room
        }
    };
    // Kept only when no table or tile map was written while it was found.
    if let Some(run) = run
        && current
        && super::tables_generation() == (mirrors_gen, imports_gen)
        && (!with_tiles || crate::phys::vram_tiles::generation() == tiles_gen)
    {
        LAST.with(|l| {
            let (mut runs, next) = l.get();
            runs[next] = Some(run);
            l.set((runs, (next + 1) % RUNS));
        });
    }
    room
}

fn overlaps_any(mirrors: &RangeMap<u64, (u64, u64)>, lo: u64, hi: u64) -> bool {
    lo < hi && mirrors.overlaps(&(lo..hi))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every answer of the cache is the tables' own, cold, from a cached run, at its end, past it, after a table write.
    #[test]
    fn the_cached_room_is_the_tables_room() {
        let _serial = crate::test_serial::lock();
        let base = 0x6300_0000_0000u64;
        super::super::hold_import(base, 1 << 20, 21, 0xd500_0000_0000);
        // A second import that continues the first on the device (joins the run) and one that does not.
        super::super::hold_import(base + (1 << 20), 1 << 20, 21, 0xd500_0010_0000);
        super::super::hold_import(base + (3 << 20), 1 << 20, 22, 0xd600_0000_0000);
        let probes = [base, base + 0x40, base + (1 << 20) - 8, base + (1 << 20), base + (2 << 20) - 1, base + (2 << 20), base + (3 << 20) + 5, base + (4 << 20) - 1, base - 4];
        for _ in 0..3 {
            for a in probes {
                let dev = super::super::device_address_of(a);
                assert_eq!(device_room_for(a, dev), super::super::device_room_for_tables(a, dev), "{a:#x}");
            }
        }
        // The first import is retired and replaced by a shorter one: the cache does not outlive the write.
        super::super::retire_imports(base, base + (2 << 20));
        super::super::hold_import(base, 1 << 16, 23, 0xd700_0000_0000);
        for a in probes {
            let dev = super::super::device_address_of(a);
            assert_eq!(device_room_for(a, dev), super::super::device_room_for_tables(a, dev), "after the write {a:#x}");
        }
        super::super::retire_imports(base, base + (4 << 20));
    }
}
