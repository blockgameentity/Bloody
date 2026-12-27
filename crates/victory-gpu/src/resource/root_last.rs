//! The import ranges a thread keeps for root arguments, and which of them holds an address.
//!
//! Two ways to look, same answers: one range after the other, a hit moving one step to the front (Rust), or all
//! sixteen at once (`blood/kernels/root_scan.blood`, AVX2; default, `VICTORY_BLOOD_ROOT_SCAN=0` = the first way).
//! For the second the starts and ends lie in a table of their own, and which entries are in force is worked out once
//! for the generations they are asked under, not at each look. Nothing moves there: the order never matters to the
//! answer, as two entries in force that hold one address give it one device address (both come from the same tables).

use std::cell::{OnceCell, RefCell};
use std::sync::atomic::{AtomicU8, Ordering};

use victory_blood::root_scan::{RANGES, Table};

use super::{Last, TILE_TAG};

/// Import ranges each thread keeps for root arguments: widened to 16 so shaders touching 9-14
/// distinct allocations (tables, constant buffers, instance buffers) do not thrash them.
const ROOT_RANGES: usize = RANGES;

/// What an entry is held against: the tile switches and the generations of the three tables.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Now {
    pub tiles_on: bool,
    pub tiles_ro: bool,
    pub tiles_even: bool,
    pub tiles_gen: u64,
    pub mirrors_gen: u64,
    pub imports_gen: u64,
}

#[inline]
fn in_force(l: &Last, now: &Now) -> bool {
    if l.is_tile() {
        now.tiles_on && !now.tiles_ro && now.tiles_even && l.tiles_tag == (now.tiles_gen | TILE_TAG)
    } else {
        let host_ok = now.tiles_ro || !now.tiles_on || (now.tiles_even && l.tiles_tag == now.tiles_gen);
        l.mirrors_gen == now.mirrors_gen && l.imports_gen == now.imports_gen && host_ok
    }
}

/// Whether `l` is a promoted tile and the device address of `address`, if it holds it and is in force.
#[inline]
pub(super) fn match_root_entry(l: &Last, address: u64, now: &Now) -> Option<(bool, u64)> {
    (l.start <= address && address < l.end && in_force(l, now)).then(|| (l.is_tile(), l.device + (address - l.start)))
}

pub(super) struct RootLast {
    entries: [Last; ROOT_RANGES],
    next: usize,
    /// The entries' ranges again, for the scan. In step with `entries` while [`blood`] is on.
    table: Table,
    /// Entries in force under `settled`, and those of them that are tiles.
    valid: u32,
    tiles: u32,
    settled: Option<Now>,
}

impl RootLast {
    const EMPTY: Self = Self {
        entries: [Last::EMPTY; ROOT_RANGES],
        next: 0,
        table: Table::EMPTY,
        valid: 0,
        tiles: 0,
        settled: None,
    };

    #[inline]
    fn mark(&mut self, at: usize, now: &Now) {
        let (l, bit) = (&self.entries[at], 1 << at);
        let (valid, tile) = (in_force(l, now), l.is_tile());
        self.valid = if valid { self.valid | bit } else { self.valid & !bit };
        self.tiles = if tile { self.tiles | bit } else { self.tiles & !bit };
    }

    #[inline]
    fn settle(&mut self, now: &Now) {
        if self.settled != Some(*now) {
            for at in 0..ROOT_RANGES {
                self.mark(at, now);
            }
            self.settled = Some(*now);
        }
    }

    /// The entry holding `address`, whether it is a tile, and the device address. `last` = where the caller's
    /// previous hit was (the Rust way looks there first).
    #[inline]
    pub(super) fn find(&mut self, last: usize, address: u64, now: &Now) -> Option<(usize, bool, u64)> {
        if !blood() {
            return find_in_turn(&mut self.entries, last, address, now);
        }
        self.settle(now);
        let holding = self.table.holding(address) & self.valid;
        if holding == 0 {
            return None;
        }
        let at = holding.trailing_zeros() as usize % ROOT_RANGES;
        let l = &self.entries[at];
        Some((at, l.is_tile(), l.device + (address - l.start)))
    }

    /// [`Self::find`] for `addresses` in order until one is not found: the count found, their device addresses in
    /// `devices` and, a bit an entry, whether each came from a tile. Only while [`blood`] is on.
    #[inline]
    pub(super) fn find_run(&mut self, addresses: &[u64], now: &Now, devices: &mut [u64; RUN]) -> (usize, u32) {
        debug_assert!(blood());
        self.settle(now);
        let mut at = [0u32; RUN];
        let found = self.table.resolve(self.valid, addresses, devices, &mut at);
        let mut tiles = 0;
        if self.tiles & self.valid != 0 {
            for (i, at) in at[..found].iter().enumerate() {
                tiles |= (self.tiles >> at & 1) << i;
            }
        }
        (found, tiles)
    }

    #[inline]
    pub(super) fn entry(&self, at: usize) -> Last {
        self.entries[at]
    }

    /// Any entry over `address`, in force or not.
    pub(super) fn over(&self, address: u64) -> Option<Last> {
        self.entries.iter().find(|l| l.start <= address && address < l.end).copied()
    }

    pub(super) fn insert(&mut self, entry: Last) {
        let at = self
            .entries
            .iter()
            .position(|e| e.end == 0 || (e.is_tile() == entry.is_tile() && e.start == entry.start))
            .unwrap_or(self.next);
        self.entries[at] = entry;
        self.table.set(at, entry.start, entry.end, entry.device);
        self.next = (at + 1) % ROOT_RANGES;
        if let Some(now) = self.settled {
            self.mark(at, &now);
        }
    }
}

/// Addresses [`RootLast::find_run`] takes at once: more than most flushes have.
pub(super) const RUN: usize = 16;

#[inline]
fn find_in_turn(
    ranges: &mut [Last; ROOT_RANGES],
    last: usize,
    address: u64,
    now: &Now,
) -> Option<(usize, bool, u64)> {
    if last < ROOT_RANGES
        && let Some((is_tile, dev)) = match_root_entry(&ranges[last], address, now)
    {
        return Some((last, is_tile, dev));
    }
    for i in 0..ROOT_RANGES {
        if i == last {
            continue;
        }
        if let Some((is_tile, dev)) = match_root_entry(&ranges[i], address, now) {
            // Transpose one step toward the front so hot allocations stay in the first cache lines
            // without shifting the whole array or thrashing slot 0.
            let at = i.saturating_sub(1);
            ranges.swap(i, at);
            return Some((at, is_tile, dev));
        }
    }
    None
}

thread_local! {
    static ROOT_LAST: OnceCell<Box<RefCell<RootLast>>> = const { OnceCell::new() };
}

#[cold]
fn fresh() -> Box<RefCell<RootLast>> {
    Box::new(RefCell::new(RootLast::EMPTY))
}

/// This thread's ranges. `f` must not come back here.
#[inline]
pub(super) fn with<R>(f: impl FnOnce(&mut RootLast) -> R) -> R {
    ROOT_LAST.with(|r| f(&mut r.get_or_init(fresh).borrow_mut()))
}

#[cold]
fn init_blood(cell: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_BLOOD_ROOT_SCAN").is_none_or(|v| v != "0") && victory_blood::root_scan::supported();
    cell.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Whether the ranges are scanned by the Blood kernel (`VICTORY_BLOOD_ROOT_SCAN`, default on). The same for the whole
/// process: the Rust way moves entries and leaves the table behind.
#[inline]
pub(super) fn blood() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::FORCE.with(std::cell::Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_blood(&ON),
    }
}

#[cfg(test)]
#[path = "root_last_tests.rs"]
pub(super) mod tests;
