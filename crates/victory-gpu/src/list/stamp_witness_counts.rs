//! Counters of the slot witnesses (split from `stamp_witness`): counted per thread, added in batches (a shared line per
//! slot would cost what the witness saves). `stamp_witness.<name>` in `counters-*.json`.
//!
//! The first eight are the old counters (`skip`, `miss`, `record`, `refused`, ...); the rest split them by cause so a live
//! run says why a slot was not left alone (w199: `skip` 8.18M of 30.0M slot visits):
//! - `miss` = `miss_absent` + `miss_frame` + `miss_world` + `miss_holds` (what the thread's table and the shared level
//!   answered); `miss_absent_full` is the part of `miss_absent` whose set already held two live witnesses of this frame,
//!   which the new one evicts (thrash);
//! - `refused` = `nomemo_*` + `refused_stale` + `refused_cas` (why no witness was made after a stamp); `nomemo_const` /
//!   `nomemo_placed` are the run-stamped views (`stamp_cbv`: no memo entry), `nomemo_entry` records of table entries (kind 0) the
//!   memo does not hold on this thread;
//! - `addr_skip` / `addr_record` are the address-keyed witnesses of indexed heap slots (also counted in `skip` / `record`);
//!   `indexed` now only counts those slots when `VICTORY_WITNESS_INDEXED=0`;
//! - `refreshed`: a texture witness of an earlier frame answered after the texture was touched (also in `skip`);
//!   `refresh_failed`: the touch (or a volatile / remake-pending texture) sent it the memo's way;
//! - `stale_{frame,unfixed,world,other}` split `refused_stale` (also counted there) by what made the memo entry unusable:
//!   another frame, an address that is not a fixed one (`gens == MAX`: tile-window or uncovered, w219 5.47M of its refusals),
//!   a fixed address of an older generation, or a retired key / freed entry / missing buffer;
//! - `run_{seen,repeat}` (`VICTORY_WITNESS_RUN_PROBE=1`, off): run-stamped views (no memo entry), first and repeated sights of the same
//!   32 bytes in one frame on this thread, i.e. what a witness made from the whole-stamp result could ever skip;
//! - `fill_tables` / `nofill_tables` / `nofill_indexed` (`VICTORY_WITNESS_CENSUS=1`, off): scans of tables the title fill hook
//!   announced (`table_fill::fill_gen_at`), those it did not, and the indexed heap slots visited in the latter (never marked
//!   transient, so never witnessed);
//! - `scans` counts the table scans that used witnesses and `world_moves` the ones whose `gens_now` differed from the previous
//!   scan of the same thread: every move makes every witness (and memo entry) of that thread a miss once, so
//!   `world_moves` per frame says how much of `miss_world` + `record` is the generation and not the records.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(super) const C_SKIP: usize = 0;
pub(super) const C_MISS: usize = 1;
pub(super) const C_RECORD: usize = 2;
pub(super) const C_REFUSED: usize = 3;
pub(super) const C_SHARED_HIT: usize = 4;
pub(super) const C_SHARED_PUT: usize = 5;
pub(super) const C_RETRY: usize = 6;
pub(super) const C_INDEXED: usize = 7;
pub(super) const C_MISS_ABSENT: usize = 8;
pub(super) const C_MISS_ABSENT_FULL: usize = 9;
pub(super) const C_MISS_FRAME: usize = 10;
pub(super) const C_MISS_WORLD: usize = 11;
pub(super) const C_MISS_HOLDS: usize = 12;
pub(super) const C_NOMEMO_ENTRY: usize = 13;
pub(super) const C_NOMEMO_CONST: usize = 14;
pub(super) const C_NOMEMO_PLACED: usize = 15;
pub(super) const C_REFUSED_STALE: usize = 16;
pub(super) const C_REFUSED_CAS: usize = 17;
pub(super) const C_ADDR_SKIP: usize = 18;
pub(super) const C_ADDR_RECORD: usize = 19;
pub(super) const C_REFRESHED: usize = 20;
pub(super) const C_REFRESH_FAILED: usize = 21;
pub(super) const C_WORLD_MOVES: usize = 22;
pub(super) const C_SCANS: usize = 23;
pub(super) const C_STALE_FRAME: usize = 24;
pub(super) const C_STALE_UNFIXED: usize = 25;
pub(super) const C_STALE_WORLD: usize = 26;
pub(super) const C_STALE_OTHER: usize = 27;
pub(super) const C_RUN_SEEN: usize = 28;
pub(super) const C_RUN_REPEAT: usize = 29;
pub(super) const C_FILL_TABLES: usize = 30;
pub(super) const C_NOFILL_TABLES: usize = 31;
pub(super) const C_NOFILL_INDEXED: usize = 32;

pub(in crate::list) const N: usize = 33;

const NAMES: [&str; N] = [
    "skip",
    "miss",
    "record",
    "refused",
    "shared_hit",
    "shared_put",
    "retry",
    "indexed",
    "miss_absent",
    "miss_absent_full",
    "miss_frame",
    "miss_world",
    "miss_holds",
    "nomemo_entry",
    "nomemo_const",
    "nomemo_placed",
    "refused_stale",
    "refused_cas",
    "addr_skip",
    "addr_record",
    "refreshed",
    "refresh_failed",
    "world_moves",
    "scans",
    "stale_frame",
    "stale_unfixed",
    "stale_world",
    "stale_other",
    "run_seen",
    "run_repeat",
    "fill_tables",
    "nofill_tables",
    "nofill_indexed",
];

static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

thread_local! {
    static HERE: [Cell<u32>; N] = const { [const { Cell::new(0) }; N] };
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in NAMES.iter().zip(&TOTAL) {
        out.push((format!("stamp_witness.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
thread_local! {
    /// Every count of this thread since it started, never flushed (a bench thread's own deltas).
    static LOCAL: [Cell<u64>; N] = const { [const { Cell::new(0) }; N] };
}

/// This thread's counts so far (tests, bench).
#[cfg(test)]
pub(in crate::list) fn local_all() -> [u64; N] {
    LOCAL.with(|l| std::array::from_fn(|i| l[i].get()))
}

#[inline]
pub(super) fn count(i: usize) {
    #[cfg(test)]
    LOCAL.with(|l| l[i].set(l[i].get() + 1));
    HERE.with(|h| {
        let n = h[i].get() + 1;
        if n < 256 {
            h[i].set(n);
        } else {
            h[i].set(0);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::counters::register_provider(fields));
            TOTAL[i].fetch_add(u64::from(n), Relaxed);
        }
    });
}

/// The counters so far, this thread's unflushed counts included (tests, bench): every one of [`N`].
#[cfg(test)]
pub(in crate::list) fn totals_all() -> [u64; N] {
    let mut out = [0; N];
    HERE.with(|h| {
        for (i, v) in TOTAL.iter().enumerate() {
            out[i] = v.load(Relaxed) + u64::from(h[i].get());
        }
    });
    out
}

/// The first eight (skip, miss, record, refused, shared_hit, shared_put, retry, indexed).
#[cfg(test)]
pub(in crate::list) fn totals() -> [u64; 8] {
    let all = totals_all();
    std::array::from_fn(|i| all[i])
}
