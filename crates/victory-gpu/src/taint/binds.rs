//! What each command list has bound at the compute point, apart from the taint book (`VICTORY_TAINT_BIND_SHARDS`, default on,
//! `=0` = a bind also takes the book's lock, as before).
//!
//! Every compute `SetPipelineState` filed its program under the one global `Mutex<Book>`, for a record only the threads that
//! record or dispatch that list ask for: 24 ns a bind on one thread, 381 ns on five (`docs/status/record-hooks-2026-12-25.md`).
//! w309 waited for that lock 38 k times only, so the price is the lock's and the maps' cache lines moving between cores, which no
//! wait counter shows. The records now live in [`SHARDS`] maps on lines of their own.
//!
//! The lock-free summary ([`Quick`]) keeps a direct-mapped cell per list. Its writers must exclude each other, colliding lists
//! included, so a list's shard is the top bits of its cell's index ([`Quick::cell`]): one cell is written under one shard lock.
//! Lock order: the book, then one shard. A bind takes a shard only.

use std::sync::{Arc, OnceLock};

use parking_lot::{Mutex, MutexGuard};

use super::book::Bound;
use super::book_hash::Map as HashMap;
use super::quick::{self, Quick};
use crate::counters::lockstat::LockStat;
use crate::pipeline::hook_switch::Switch;

const SHARD_BITS: u32 = 6;
const SHARDS: usize = 1 << SHARD_BITS;

pub(super) static SHARDED: Switch = Switch::new("VICTORY_TAINT_BIND_SHARDS");
static STAT: LockStat = LockStat::new("taint_binds");

/// A list's compute bind.
pub(super) struct Bind {
    pub(super) hash: Arc<str>,
    pub(super) bound: Bound,
    /// The program updates memory with atomics (see [`super::accumulates`]).
    pub(super) accumulating: bool,
}

type Lists = HashMap<usize, Bind>;

#[repr(align(128))]
#[derive(Default)]
struct Shard(Mutex<Lists>);

pub(super) struct Binds(Box<[Shard]>);

impl Default for Binds {
    fn default() -> Self {
        Self((0..SHARDS).map(|_| Shard::default()).collect())
    }
}

/// The shard of `list`: lists that share a cell of [`Quick`] share it.
#[inline]
pub(super) fn shard_of(list: usize) -> usize {
    Quick::cell(list) >> (quick::READY_BITS - SHARD_BITS)
}

impl Binds {
    /// The map that holds `list`'s bind.
    #[inline]
    pub(super) fn lock(&self, list: usize) -> MutexGuard<'_, Lists> {
        STAT.lock(&self.0[shard_of(list)].0)
    }

    /// `list` bound program `hash`; `quick` is told before the shard is let go.
    pub(super) fn set(&self, list: usize, hash: &Arc<str>, bound: Bound, accumulating: bool, quick: Option<&Quick>) {
        let mut lists = self.lock(list);
        match lists.get_mut(&list) {
            Some(b) => {
                // The same program again: its count, a line every thread that binds it writes, is left alone.
                if !Arc::ptr_eq(&b.hash, hash) {
                    b.hash = Arc::clone(hash);
                }
                b.bound = bound;
                b.accumulating = accumulating;
            }
            None => {
                lists.insert(list, Bind { hash: Arc::clone(hash), bound, accumulating });
            }
        }
        if let Some(q) = quick {
            q.set_ready(list, bound == Bound::Ready);
            if matches!(bound, Bound::Policy(_)) {
                q.set_dead(list);
            }
        }
    }

    /// Tells `quick` of every list that is ready.
    pub(super) fn seed(&self, quick: &Quick) {
        for shard in &self.0 {
            for (&list, b) in shard.0.lock().iter() {
                if b.bound == Bound::Ready {
                    quick.set_ready(list, true);
                }
            }
        }
    }

    /// Forgets every bind and makes the maps anew (a map keeps the hasher it was made with).
    #[cfg(test)]
    pub(super) fn reset(&self) {
        for shard in &self.0 {
            *shard.0.lock() = Lists::default();
        }
    }
}

/// The binds of the global book.
pub(super) fn global() -> &'static Arc<Binds> {
    static BINDS: OnceLock<Arc<Binds>> = OnceLock::new();
    BINDS.get_or_init(Default::default)
}

/// `list` bound `hash` in the global book's records.
pub(super) fn file(list: usize, hash: &Arc<str>, bound: Bound, accumulating: bool) {
    // Made first: attaching the summary to the book clears its cells.
    super::book();
    // Both arms write the very same shard and quick summary under its lock.
    // The control adds the old book lock, even on a list reset across arms.
    let sharded = victory_core::ab::live::get(victory_core::ab::live::Live::TaintBindShards).unwrap_or_else(|| SHARDED.on());
    let _book = (!sharded).then(super::book_lock);
    global().set(list, hash, bound, accumulating, quick::enabled().then(super::quick_summary));
}
