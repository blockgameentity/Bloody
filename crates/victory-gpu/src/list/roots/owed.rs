//! Compute root tables set for a dispatch that is dropped are stamped only if a live dispatch reads
//! them (`VICTORY_OWED_TABLES`, default on, `=0` = stamp at every set).
//!
//! A title sets a table's stamps (`Set*RootDescriptorTable` -> `stamp_defer::ensure`: the GPU
//! addresses of the views in the table, written into its 32-byte records) for the draw or dispatch
//! that reads it. In w207 30 % of the run's dispatches (491k of 1.6M, `taint.dropped_by_policy`)
//! were of programs the policy skips (ray tracing off) or of pipelines still compiling: their
//! pipeline binds nothing (`Command::unbind`), the dispatch is refused at recording, and no GPU
//! command reads the tables set for them, yet each table took the whole `table_stamp` (10 us wall,
//! 7.6 us CPU).
//!
//! A list entry knows whether its compute bind point is dead (its last compute bind pushed an
//! unbind, `set_compute_state`). A compute table set then is owed: its slot's bit is kept in
//! `ListRoots::owed` and nothing is stamped. What can read a compute table is a dispatch under the
//! compute bind in force: the flush before a dispatch (`flush_if_dirty`, which a dispatch and an
//! indirect dispatch call) stamps every owed slot that still names a table, in slot order, once the
//! bind point is live (`take_due`). A pipeline bind's own publish does not pay: the title sets the
//! tables it needs after the bind, and a slot set again drops its debt. A root signature change and
//! a reset drop the debt too; a table set while the bind point is live is stamped at the set as before.
//!
//! What no longer happens is the stamp of a table no recorded command reads. Every table a live
//! dispatch can name has been stamped before the dispatch is recorded (tests: `owed_tests`).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use super::store::{ListRoots, Root, SLOTS, with_list};

/// Test hook: 0 = the switch decides, 1 = on, 2 = off.
#[cfg(test)]
pub(crate) static FORCE: AtomicU8 = AtomicU8::new(0);

#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    match FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_OWED_TABLES").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// The table stamp of the shared path, behind one name (tests count it).
pub(super) fn stamp(address: u64) {
    #[cfg(test)]
    STAMPED.with(|s| s.borrow_mut().push(address));
    super::super::stamp_late::ensure(address);
}

#[cfg(test)]
thread_local! {
    pub(super) static STAMPED: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

static DEFERRED: AtomicU64 = AtomicU64::new(0);
static PAID: AtomicU64 = AtomicU64::new(0);
static FORGOTTEN: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread's deferred and forgotten counts not yet added to the totals (a shared atomic per deferred table was
    /// a line five job threads wrote 3.2 M times a run: w219).
    static HERE: std::cell::Cell<[u32; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// Counts one deferred (`0`) or forgotten (`1`) table, added to the totals every 256.
fn bump(i: usize) {
    HERE.with(|h| {
        let mut a = h.get();
        a[i] += 1;
        if a[i] >= 256 {
            [&DEFERRED, &FORGOTTEN][i].fetch_add(u64::from(a[i]), Relaxed);
            a[i] = 0;
        }
        h.set(a);
    });
}

/// `owed_tables.*`: tables not stamped at their set because their dispatch was dropped, those a live bind
/// then stamped, and those whose slot changed first (stamps the old path made for nothing).
fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [("deferred", &DEFERRED), ("paid", &PAID), ("forgotten", &FORGOTTEN)] {
        out.push((format!("owed_tables.{name}"), v.load(Relaxed)));
    }
}

/// A root set on `entry`'s bind point `w` (slot `at` is in range): `true` when the table at `address`
/// is owed and must not be stamped now. The slot's debt is settled either way.
pub(super) fn note_set(entry: &mut ListRoots, w: usize, at: usize, table: bool) -> bool {
    if w != 1 {
        return false;
    }
    let bit = 1u64 << at;
    if table && entry.compute_dead && enabled() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::counters::register_provider(fields));
        if entry.owed & bit != 0 {
            bump(1);
        }
        entry.meta.owes_tables.store(true, std::sync::atomic::Ordering::Release);
        entry.owed |= bit;
        bump(0);
        true
    } else {
        if entry.owed & bit != 0 {
            bump(1);
            entry.owed &= !bit;
            entry.meta.owes_tables.store(entry.owed != 0, std::sync::atomic::Ordering::Release);
        }
        false
    }
}

/// The compute bind point of `list` is dead (its pipeline binds nothing) or live.
pub(crate) fn set_compute_state(list: crate::object::This, dead: bool) {
    let id = list as usize;
    with_list(id, |lists| {
        if dead {
            let entry = lists.entry(id).or_default();
            entry.pristine = false;
            entry.compute_dead = true;
            entry.meta.compute_dead.store(true, std::sync::atomic::Ordering::Release);
        } else if let Some(entry) = lists.get_mut(&id).filter(|e| !e.pristine) {
            entry.compute_dead = false;
            entry.meta.compute_dead.store(false, std::sync::atomic::Ordering::Release);
        }
    });
}

/// The tables a live compute dispatch is about to read that were set while the bind point was dead: taken
/// off `entry`'s debt, in slot order (a dead bind point pays nothing).
pub(super) fn take_due(entry: &mut ListRoots, due: &mut smallvec::SmallVec<[u64; 8]>) {
    if entry.owed == 0 || entry.compute_dead {
        return;
    }
    let mut mask = entry.owed & entry.table_mask[1];
    entry.owed = 0;
    entry.meta.owes_tables.store(false, std::sync::atomic::Ordering::Release);
    while mask != 0 {
        let slot = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if slot < SLOTS
            && let Root::Address(a) = entry.roots[1][slot]
            && a >= 0x10000
        {
            due.push(a);
        }
    }
}

/// Stamps what [`take_due`] took.
pub(super) fn pay(due: smallvec::SmallVec<[u64; 8]>) {
    PAID.fetch_add(due.len() as u64, Relaxed);
    for address in due {
        stamp(address);
    }
}

/// [`take_due`] and [`pay`] for `list` alone: what a live dispatch's flush does (tests).
#[cfg(test)]
pub(crate) fn pay_for(list: crate::object::This) {
    let id = list as usize;
    let mut due = smallvec::SmallVec::new();
    with_list(id, |lists| {
        if let Some(entry) = lists.get_mut(&id).filter(|e| !e.pristine) {
            take_due(entry, &mut due);
        }
    });
    pay(due);
}

/// A bind point's roots were cleared.
pub(super) fn forget(entry: &mut ListRoots, w: usize) {
    if w == 1 && entry.owed != 0 {
        FORGOTTEN.fetch_add(u64::from(entry.owed.count_ones()), Relaxed);
        entry.owed = 0;
        entry.meta.owes_tables.store(false, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(test)]
#[path = "owed_tests.rs"]
mod tests;

/// `(deferred, paid, forgotten)` so far (benches and tests).
#[cfg(test)]
pub(crate) fn counts() -> (u64, u64, u64) {
    let h = HERE.with(std::cell::Cell::get);
    (DEFERRED.load(Relaxed) + u64::from(h[0]), PAID.load(Relaxed), FORGOTTEN.load(Relaxed) + u64::from(h[1]))
}
