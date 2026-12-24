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

use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use rangemap::RangeMap;

const MIRROR_TAG: u64 = 1 << 63;
const NO_TILES_TAG: u64 = 1 << 62;
/// Beside the tile generation: a run of the host copy that may lie over granted tiles (`room::contiguous_host`). A grant, and whatever ends
/// one, moves the generation.
const HOST_TAG: u64 = 1 << 61;

#[derive(Clone, Copy)]
struct Run {
    mirrors_gen: u64,
    imports_gen: u64,
    /// `MIRROR_TAG` = mirror range, `NO_TILES_TAG` = host run without tile map, `HOST_TAG` | generation = host run over granted tiles, else even `tiles_gen`.
    tiles_tag: u64,
    lo: u64,
    hi: u64, // 0 = empty sentinel
}

impl Run {
    const EMPTY: Self = Self { mirrors_gen: 0, imports_gen: 0, tiles_tag: NO_TILES_TAG, lo: 0, hi: 0 };
}

const RUNS: usize = 8;

thread_local! {
    static LAST: RefCell<([Run; RUNS], usize)> = const { RefCell::new(([Run::EMPTY; RUNS], 0)) };
}

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_ROOM_CACHE").is_some_and(|v| v == "0");
    cell.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
fn enabled() -> bool {
    if let Some(on) = victory_core::ab::live::get(victory_core::ab::live::Live::RoomCache) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

/// What decides whether a cached run answers a call: the tables' write generations, whether the tile map counts for
/// this address and backing, and the map's generation then.
struct Keys {
    with_tiles: bool,
    /// The walk is of the host copy (`hostview::walks_host`).
    host: bool,
    tiles_gen: u64,
    tiles_tag: u64,
    mirrors_gen: u64,
    imports_gen: u64,
    /// The tile map is not being published (always true when it does not count).
    current: bool,
}

impl Keys {
    #[inline]
    fn now(tiles: Option<&std::sync::Arc<victory_devmem::vram_tiles::TileMap>>, address: u64, dev_addr: u64) -> Keys {
        let with_tiles = tiles.is_some_and(|map| crate::phys::vram_tiles::written::allowed() || map.device_address(address) == Some(dev_addr));
        let tiles_gen = if with_tiles { crate::phys::vram_tiles::generation() } else { 0 };
        let host = with_tiles && super::walks_host(dev_addr);
        let tiles_tag = match (with_tiles, host) {
            (true, true) => tiles_gen | HOST_TAG,
            (true, false) => tiles_gen,
            _ => NO_TILES_TAG,
        };
        let (mirrors_gen, imports_gen) = super::tables_generation();
        Keys { with_tiles, host, tiles_gen, tiles_tag, mirrors_gen, imports_gen, current: tiles_gen & 1 == 0 }
    }

    #[inline]
    fn now_fast(address: u64, dev_addr: u64) -> Keys {
        if !crate::phys::vram_tiles::enabled() {
            let (mirrors_gen, imports_gen) = super::tables_generation();
            return Keys { with_tiles: false, host: false, tiles_gen: 0, tiles_tag: NO_TILES_TAG, mirrors_gen, imports_gen, current: true };
        }
        if !crate::phys::vram_tiles::written::allowed() && !crate::phys::vram_tiles::is_window_bda(dev_addr) {
            let (mirrors_gen, imports_gen) = super::tables_generation();
            return Keys { with_tiles: false, host: false, tiles_gen: 0, tiles_tag: NO_TILES_TAG, mirrors_gen, imports_gen, current: true };
        }
        let tiles = crate::phys::vram_tiles::snapshot();
        Self::now(tiles.as_deref(), address, dev_addr)
    }

    /// The end of the cached run that holds `address` under these keys (transposes hit one step forward).
    #[inline]
    fn find(&self, address: u64) -> Option<u64> {
        LAST.with(|l| {
            let mut guard = l.borrow_mut();
            let runs = &mut guard.0;
            for i in 0..RUNS {
                let r = runs[i];
                if r.lo <= address
                    && address < r.hi
                    && r.mirrors_gen == self.mirrors_gen
                    && (r.tiles_tag == MIRROR_TAG || (r.imports_gen == self.imports_gen && r.tiles_tag == self.tiles_tag))
                {
                    if i > 0 {
                        runs.swap(i, i - 1);
                    }
                    return Some(r.hi);
                }
            }
            None
        })
    }
}

/// The title address the cached run that holds `address` ends at, when one is valid now: `device_room_for(address,
/// dev_addr)` is `end - address` then, and for every later address of the run that starts at `address` (a run is
/// the device-contiguous bytes from the first address asked; `list::stamp_cbv` maps its nearby addresses with it).
pub(super) fn cached_end(address: u64, dev_addr: u64) -> Option<u64> {
    if !enabled() {
        return None;
    }
    let k = Keys::now_fast(address, dev_addr);
    if k.current { k.find(address) } else { None }
}

pub(super) fn device_room_for(address: u64, dev_addr: u64) -> Option<u64> {
    if !enabled() {
        return super::device_room_for_tables(address, dev_addr);
    }
    let k = Keys::now_fast(address, dev_addr);
    if k.current && let Some(end) = k.find(address) {
        return Some(end - address);
    }
    let (with_tiles, tiles_gen, tiles_tag, mirrors_gen, imports_gen, current) =
        (k.with_tiles, k.tiles_gen, k.tiles_tag, k.mirrors_gen, k.imports_gen, k.current);
    let tiles = if with_tiles { crate::phys::vram_tiles::snapshot() } else { None };
    let mut run = None;
    let room = {
        let mirrors = super::MIRRORS.read();
        if let Some((range, _)) = mirrors.get_key_value(&address) {
            run = Some(Run { mirrors_gen, imports_gen, tiles_tag: MIRROR_TAG, lo: range.start, hi: range.end });
            Some(range.end - address)
        } else {
            let imports = super::IMPORTS.read();
            let tiles_ref = if with_tiles { tiles.as_deref().map(|map| map.as_ref()) } else { None };
            let (room, capped, whole_run) = super::room::walk(address, &imports, tiles_ref, k.host);
            if let Some(r) = room.filter(|&r| r != 0 && !capped && whole_run && !overlaps_any(&mirrors, address, address.saturating_add(r))) {
                run = Some(Run { mirrors_gen, imports_gen, tiles_tag, lo: address, hi: address + r });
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
            let mut guard = l.borrow_mut();
            let (runs, next) = &mut *guard;
            runs[*next] = run;
            *next = (*next + 1) % RUNS;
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
