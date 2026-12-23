//! Where the root arguments live: each list's own entry, and the last set anywhere.
//!
//! Five Subrender job threads record lists side by side and every `Set*Root*` and every draw's
//! flush took the one `ROOTS` mutex (~9 times a draw): 290 ns an acquisition with five threads
//! at once against ~20 alone (`roots/bench.rs`). A list is recorded by one thread at a time, so
//! its entry sits in one of [`SHARDS`] maps by its address and two lists rarely share a lock.
//!
//! The "last set anywhere" view ([`last`], what `parameters` and the submission's `publish`
//! read) is a per-slot atomic: one store when a slot changes, no lock. Readers get each slot as
//! some thread last wrote it, which is what the shared table gave too (its order between threads
//! was the lock's); a single thread's sequence reads back exactly as before. Its constants keep
//! a mutex of their own: their order of first use decides where they pack in a slice.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use super::super::table_cache::TableStampCache;

/// The most root parameters any signature here declares: a console signature
/// has at most 64, and a block of 64 addresses is 512 bytes.
pub(super) const SLOTS: usize = 64;

/// Maximum 32-bit constants in a single root parameter slot (D3D12's hard
/// limit for an entire root signature is 64 dwords).
pub(super) const MAX_CONSTANTS: usize = 64;

pub(super) type ConstantSlot = ([u32; MAX_CONSTANTS], u8);
pub(super) type ConstantList = SmallVec<[(u8, ConstantSlot); 2]>;
pub(super) type ConstantSnapshot = SmallVec<[(u32, [u32; MAX_CONSTANTS], u8); 4]>;

/// What a root argument is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Root {
    /// Not set.
    None,
    /// The address of a buffer, view or descriptor table.
    Address(u64),
    /// Inline 32-bit root constants (`Set*Root32BitConstant(s)`), stored in
    /// `ListRoots::constants`.
    Constants,
}

/// Consolidated per-command-list root state (`[0]` graphics, `[1]` compute).
pub(super) struct ListRoots {
    pub(super) roots: [[Root; SLOTS]; 2],
    pub(super) constants: [ConstantList; 2],
    pub(super) offsets: [Option<u32>; 2],
    pub(super) dirty: [bool; 2],
    pub(super) heap_dev: [u64; 2],
    pub(super) sigs: [usize; 2],
    pub(super) table_mask: [u64; 2],
    pub(super) table_cache: TableStampCache,
    /// The compute bind point binds nothing (see `owed`): a compute table set now is not stamped.
    pub(super) compute_dead: bool,
    /// Compute slots whose table was set while the bind point was dead and not stamped yet.
    pub(super) owed: u64,
}

impl Default for ListRoots {
    fn default() -> Self {
        Self {
            roots: [[Root::None; SLOTS]; 2],
            constants: [ConstantList::new(), ConstantList::new()],
            offsets: [None, None],
            dirty: [false, false],
            heap_dev: [0, 0],
            sigs: [0, 0],
            table_mask: [0, 0],
            table_cache: TableStampCache::default(),
            compute_dead: false,
            owed: 0,
        }
    }
}

/// Lists' entries, by list address.
pub(super) type Lists = FxHashMap<usize, ListRoots>;

#[repr(align(128))]
struct Shard(Mutex<Option<Lists>>);

pub(super) const SHARDS: usize = 64;
static SHARD: [Shard; SHARDS] = [const { Shard(Mutex::new(None)) }; SHARDS];
/// Waits for a list shard (the submit thread reading lists a job thread is recording): `lock.roots_shard.*`.
static SHARD_LOCK: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("roots_shard");

pub(super) fn shard_of(id: usize) -> usize {
    // List objects are heap allocations a few hundred bytes apart: mix before taking bits.
    ((id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize % SHARDS
}

/// The map holding `id`'s entry (and some other lists'), locked for `f`.
pub(super) fn with_list<R>(id: usize, f: impl FnOnce(&mut Lists) -> R) -> R {
    let mut guard = SHARD_LOCK.lock(&SHARD[shard_of(id)].0);
    f(guard.get_or_insert_with(FxHashMap::default))
}

/// Encoding of a slot of [`last`]: the kind beside the address.
const NONE: u8 = 0;
const ADDRESS: u8 = 1;
const CONSTANTS: u8 = 2;

struct Last {
    kind: [[AtomicU8; SLOTS]; 2],
    value: [[AtomicU64; SLOTS]; 2],
}

static LAST: Last = Last {
    kind: [const { [const { AtomicU8::new(NONE) }; SLOTS] }; 2],
    value: [const { [const { AtomicU64::new(0) }; SLOTS] }; 2],
};

/// Most recent graphics/compute constants, in the order their slots were first set.
static LAST_CONSTANTS: Mutex<Option<[ConstantList; 2]>> = Mutex::new(None);

/// `last[w][at] = root`, storing only what changes (an unchanged slot is a read of a shared line).
pub(super) fn set_last(w: usize, at: usize, root: Root) {
    let (kind, value) = match root {
        Root::None => (NONE, 0),
        Root::Address(a) => (ADDRESS, a),
        Root::Constants => (CONSTANTS, 0),
    };
    if kind == ADDRESS && LAST.value[w][at].load(Ordering::Relaxed) != value {
        LAST.value[w][at].store(value, Ordering::Relaxed);
    }
    if LAST.kind[w][at].load(Ordering::Relaxed) != kind {
        LAST.kind[w][at].store(kind, Ordering::Release);
    }
}

/// `last[w] = roots`.
pub(super) fn set_last_all(w: usize, roots: &[Root; SLOTS]) {
    for (at, &root) in roots.iter().enumerate() {
        set_last(w, at, root);
    }
}

/// The last root arguments set at `w`, each slot as some thread last wrote it.
pub(super) fn last(w: usize) -> [Root; SLOTS] {
    std::array::from_fn(|at| match LAST.kind[w][at].load(Ordering::Acquire) {
        ADDRESS => Root::Address(LAST.value[w][at].load(Ordering::Relaxed)),
        CONSTANTS => Root::Constants,
        _ => Root::None,
    })
}

/// Upserts `slot`'s constants into the last-set view.
pub(super) fn set_last_constants(w: usize, slot: u8, value: ConstantSlot) {
    if super::last_constants::enabled() {
        return super::last_constants::set(w, slot, value);
    }
    let mut all = LAST_CONSTANTS.lock();
    let list = &mut all.get_or_insert_with(Default::default)[w];
    if let Some((_, existing)) = list.iter_mut().find(|(s, _)| *s == slot) {
        *existing = value;
    } else {
        list.push((slot, value));
    }
}

/// The last-set view's constants at `w` that `roots` still names as constants.
pub(super) fn last_constants(w: usize, roots: &[Root; SLOTS]) -> ConstantSnapshot {
    if super::last_constants::enabled() {
        return super::last_constants::snapshot_last(w, roots);
    }
    LAST_CONSTANTS.lock().as_ref().map_or_else(ConstantSnapshot::new, |all| snapshot_constants(&all[w], roots))
}

/// Every address slot of `roots`, as `(slot, address)`, without a heap allocation.
pub(super) fn collect_roots(roots: &[Root; SLOTS]) -> SmallVec<[(u32, u64); 16]> {
    roots
        .iter()
        .enumerate()
        .filter_map(|(slot, root)| match root {
            Root::None | Root::Constants => None,
            Root::Address(address) => Some((slot as u32, *address)),
        })
        .collect()
}

/// The constants of `consts` whose slot `roots` names as constants, in their order.
pub(super) fn snapshot_constants(consts: &ConstantList, roots: &[Root; SLOTS]) -> ConstantSnapshot {
    let mut out = ConstantSnapshot::new();
    for &(slot, (words, len)) in consts {
        if roots[usize::from(slot)] == Root::Constants && len > 0 {
            out.push((u32::from(slot), words, len));
        }
    }
    out
}

/// Tests: every list's entry, taken out of the shards (put back with [`put_all`]).
#[cfg(test)]
pub(super) fn take_all() -> Lists {
    let mut all = Lists::default();
    for shard in &SHARD {
        if let Some(m) = shard.0.lock().as_mut() {
            all.extend(m.drain());
        }
    }
    all
}

#[cfg(test)]
pub(super) fn put_all(all: Lists) {
    for (id, entry) in all {
        with_list(id, |lists| lists.insert(id, entry));
    }
}
