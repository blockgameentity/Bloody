//! Where the root arguments live: each list's own entry, and the last set anywhere.
//!
//! Five Subrender job threads record lists side by side and every `Set*Root*` and every draw's
//! flush took the one `ROOTS` mutex (~9 times a draw): 290 ns an acquisition with five threads
//! at once against ~20 alone (`roots/bench.rs`). A list is recorded by one thread at a time, so
//! its entry sits in one of [`SHARDS`] maps by its address and two lists rarely share a lock.
//!
//! The "last set anywhere" view ([`last`], what `parameters` and the submission's `publish`
//! read) is written to each thread's own wait-free seqlock table stamped with `_rdtsc()` on
//! x86_64 (fallback: shared atomic counter), eliminating cross-core cache-line ping-pong on
//! `Set*Root*` (`VICTORY_LAST_ROOTS_SHARDED=0` restores the old global atomic array). Readers
//! merge the per-thread tables picking the highest stamp per slot, which matches last-writer-wins;
//! a single thread's sequence reads back exactly as before. Its constants keep a sharded table
//! of their own (`last_constants`): their order of first use decides where they pack in a slice.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering, fence};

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
#[path = "store_constants.rs"]
mod constants;
pub(super) use constants::ConstantSnapshot;

/// What a root argument is.
/// `#[repr(C, u64)]` guarantees a 16-byte layout (`0`=None, `1`=Address with payload at +8,
/// `2`=Constants) shared directly with `blood/kernels/root_args.blood`.
#[repr(C, u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Root {
    /// Not set.
    None = 0,
    /// The address of a buffer, view or descriptor table.
    Address(u64) = 1,
    /// Inline 32-bit root constants (`Set*Root32BitConstant(s)`), stored in
    /// `ListRoots::constants`.
    Constants = 2,
}

static NEXT_META_ID: AtomicU64 = AtomicU64::new(1);

/// Per-list published slice metadata shared by `Arc` so `write_and_record` can update
/// `offsets`, `heap_dev` and slice history without re-locking `SHARD`.
pub(in crate::list) struct ListMeta {
    /// `0` = `None`, `offset + 1` = `Some(offset)` (lossless for all `u32` values).
    offsets: [AtomicU64; 2],
    pub(super) clean: [std::sync::atomic::AtomicBool; 2],
    pub(super) owes_tables: std::sync::atomic::AtomicBool,
    heap_dev: [AtomicU64; 2],
    /// The list's sampler heap word, 0 for none (`sampler_heap::named`).
    samplers: AtomicU64,
    /// The device address of that heap when each bind point's slice was written (`sampler_heap::moved`).
    pub(super) sampler_dev: [AtomicU64; 2],
    pub(super) history: super::carry::History,
    pub(in crate::list) meta_id: u64,
    pub(in crate::list) pipeline_ver: AtomicU64,
    pub(in crate::list) root_ver: AtomicU64,
    pub(in crate::list) const_ver: AtomicU64,
    pub(in crate::list) compute_ready: std::sync::atomic::AtomicBool,
    /// Mirrors `ListRoots::compute_dead` so `set_fast` can dup-hit compute slots lock-free.
    pub(super) compute_dead: std::sync::atomic::AtomicBool,
    reset_flag: std::sync::atomic::AtomicBool,
}

impl ListMeta {
    pub(super) fn new() -> Self {
        Self {
            offsets: [AtomicU64::new(0), AtomicU64::new(0)],
            clean: [const { std::sync::atomic::AtomicBool::new(false) }; 2],
            owes_tables: std::sync::atomic::AtomicBool::new(false),
            heap_dev: [AtomicU64::new(0), AtomicU64::new(0)],
            samplers: AtomicU64::new(0),
            sampler_dev: [AtomicU64::new(0), AtomicU64::new(0)],
            history: super::carry::History::new(),
            meta_id: NEXT_META_ID.fetch_add(1, Ordering::Relaxed),
            pipeline_ver: AtomicU64::new(0),
            root_ver: AtomicU64::new(0),
            const_ver: AtomicU64::new(0),
            compute_ready: std::sync::atomic::AtomicBool::new(false),
            compute_dead: std::sync::atomic::AtomicBool::new(false),
            reset_flag: std::sync::atomic::AtomicBool::new(false),
        }
    }

    #[inline]
    pub(in crate::list) fn memo_token(&self) -> crate::list::hooks_memo_v3::MemoToken {
        crate::list::hooks_memo_v3::MemoToken {
            meta_id: self.meta_id,
            pipeline_ver: self.pipeline_ver.load(Ordering::Acquire),
            root_ver: self.root_ver.load(Ordering::Acquire),
            compute_ready: self.compute_ready.load(Ordering::Acquire),
        }
    }
    #[inline] pub(super) fn bump_root_ver(&self) { self.root_ver.fetch_add(1, Ordering::Release); }
    #[inline] pub(super) fn bump_const_ver(&self) { self.const_ver.fetch_add(1, Ordering::Release); }
    #[inline] pub(super) fn is_reset(&self) -> bool { self.reset_flag.load(Ordering::Acquire) }
    #[inline]
    pub(super) fn set_compute_pipeline(&self, ready: bool) {
        self.reset_flag.store(false, Ordering::Release);
        self.compute_ready.store(ready, Ordering::Release);
        self.pipeline_ver.fetch_add(1, Ordering::Release);
    }
    #[inline]
    pub(super) fn mark_reset(&self) {
        self.reset_flag.store(true, Ordering::Release);
        self.compute_ready.store(false, Ordering::Release);
        self.pipeline_ver.fetch_add(1, Ordering::Release);
        self.root_ver.fetch_add(1, Ordering::Release);
    }

    #[inline] pub(super) fn offset(&self, w: usize) -> Option<u32> {
        let v = self.offsets[w].load(Ordering::Relaxed); (v != 0).then(|| (v - 1) as u32)
    }
    #[inline] pub(super) fn set_offset(&self, w: usize, at: u32) { self.offsets[w].store(u64::from(at) + 1, Ordering::Relaxed); }
    #[inline] pub(super) fn clear_offset(&self, w: usize) {
        self.clean[w].store(false, Ordering::Release); self.offsets[w].store(0, Ordering::Relaxed);
    }
    #[inline] pub(super) fn heap_dev(&self, w: usize) -> u64 { self.heap_dev[w].load(Ordering::Relaxed) }
    #[inline] pub(super) fn set_heap_dev(&self, w: usize, dev: u64) { self.heap_dev[w].store(dev, Ordering::Relaxed); }
    #[inline] pub(super) fn samplers(&self) -> u64 { self.samplers.load(Ordering::Relaxed) }
    #[inline] pub(super) fn set_samplers(&self, heap: u64) { self.samplers.store(heap, Ordering::Relaxed); }

    pub(super) fn reset(&self) {
        self.samplers.store(0, Ordering::Relaxed);
        self.clean[0].store(false, Ordering::Release);
        self.clean[1].store(false, Ordering::Release);
        self.offsets[0].store(0, Ordering::Relaxed);
        self.offsets[1].store(0, Ordering::Relaxed);
        self.owes_tables.store(false, Ordering::Release);
        self.compute_dead.store(false, Ordering::Release);
        self.heap_dev[0].store(0, Ordering::Relaxed);
        self.heap_dev[1].store(0, Ordering::Relaxed);
        self.history.clear();
    }
}

/// Consolidated per-command-list root state (`[0]` graphics, `[1]` compute).
pub(super) struct ListRoots {
    pub(super) roots: [[Root; SLOTS]; 2],
    /// Bit `slot` is set iff `roots[w][slot]` is `Root::Address(_)`.
    pub(super) addr_mask: [u64; 2],
    pub(super) constants: [ConstantList; 2],
    pub(super) meta: Arc<ListMeta>,
    pub(super) dirty: [bool; 2],
    /// Set when a root signature change / `clear_kind` cleared slots without calling `set_last`.
    pub(super) last_needs_sync: [bool; 2],
    pub(super) sigs: [usize; 2],
    pub(super) table_mask: [u64; 2],
    pub(super) table_cache: TableStampCache,
    /// The compute bind point binds nothing (see `owed`): a compute table set now is not stamped.
    pub(super) compute_dead: bool,
    /// Compute slots whose table was set while the bind point was dead and not stamped yet.
    pub(super) owed: u64,
    /// Set by `reset_list` so readers treat a retained empty slot the same as an absent entry.
    pub(super) pristine: bool,
}

impl Drop for ListRoots {
    fn drop(&mut self) {
        // A thread may retain the metadata after Reset or Release, even at a recycled id.
        (0..2).for_each(|w| self.meta.clear_offset(w));
        self.meta.mark_reset();
    }
}

impl Default for ListRoots {
    fn default() -> Self {
        Self {
            roots: [[Root::None; SLOTS]; 2],
            addr_mask: [0, 0],
            constants: [ConstantList::new(), ConstantList::new()],
            meta: Arc::new(ListMeta::new()),
            dirty: [false, false],
            last_needs_sync: [false, false],
            sigs: [0, 0],
            table_mask: [0, 0],
            table_cache: TableStampCache::default(),
            compute_dead: false,
            owed: 0,
            pristine: false,
        }
    }
}

/// Lists' entries, by list address.
pub(super) type Lists = FxHashMap<usize, ListRoots>;

#[repr(align(128))]
struct Shard(Mutex<Option<Lists>>);

impl Shard {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }
}

pub(super) const SHARDS: usize = 64;
static SHARD: [Shard; SHARDS] = [const { Shard::new() }; SHARDS];
/// Waits for a list shard (the submit thread reading lists a job thread is recording): `lock.roots_shard.*`.
static SHARD_LOCK: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("roots_shard");

#[inline]
pub(super) fn shard_of(id: usize) -> usize {
    // List objects are heap allocations a few hundred bytes apart: mix before taking bits.
    ((id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize % SHARDS
}

/// The map holding `id`'s entry (and some other lists'), locked for `f`.
#[inline]
pub(super) fn with_list<R>(id: usize, f: impl FnOnce(&mut Lists) -> R) -> R {
    let mut guard = SHARD_LOCK.lock(&SHARD[shard_of(id)].0);
    f(guard.get_or_insert_with(FxHashMap::default))
}

/// Encoding of a slot of [`last`]: the kind beside the address.
const NONE: u8 = 0;
const ADDRESS: u8 = 1;
const CONSTANTS: u8 = 2;

/// Whether the per-thread seqlock `last` table is enabled (`VICTORY_LAST_ROOTS_SHARDED=0` = global `LAST`).
#[inline]
fn last_sharded_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_LAST_ROOTS_SHARDED").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

#[repr(align(128))]
struct GlobalLastSlot {
    kind: AtomicU8,
    value: AtomicU64,
}

impl GlobalLastSlot {
    const fn new() -> Self {
        Self {
            kind: AtomicU8::new(NONE),
            value: AtomicU64::new(0),
        }
    }
}

struct GlobalLast {
    slots: [[GlobalLastSlot; SLOTS]; 2],
}

static GLOBAL_LAST: GlobalLast = GlobalLast {
    slots: [const { [const { GlobalLastSlot::new() }; SLOTS] }; 2],
};

/// Single-writer, lock-free seqlock slot owned by one thread.
struct ThreadLastSlot {
    seq: AtomicU64,
    stamp: AtomicU64,
    value: AtomicU64,
    kind: AtomicU8,
}

impl ThreadLastSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            stamp: AtomicU64::new(0),
            value: AtomicU64::new(0),
            kind: AtomicU8::new(NONE),
        }
    }

    #[inline]
    fn write(&self, stamp: u64, kind: u8, value: u64) {
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        self.value.store(value, Ordering::Relaxed);
        self.kind.store(kind, Ordering::Relaxed);
        self.stamp.store(stamp, Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(2), Ordering::Release);
    }

    #[inline]
    fn read(&self) -> (u64, u8, u64) {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let stamp = self.stamp.load(Ordering::Relaxed);
            let kind = self.kind.load(Ordering::Relaxed);
            let value = self.value.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            if self.seq.load(Ordering::Relaxed) == s1 {
                return (stamp, kind, value);
            }
        }
    }
}

/// One thread's private last-set root slots: never written by another thread.
struct ThreadLast {
    slots: [[ThreadLastSlot; SLOTS]; 2],
    last_stamp: std::cell::Cell<u64>,
}

// SAFETY: `last_stamp` is only touched by the owning thread (`MINE`), while readers only
// inspect `slots` through the atomic seqlock protocol.
unsafe impl Sync for ThreadLast {}

impl ThreadLast {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| std::array::from_fn(|_| ThreadLastSlot::new())),
            last_stamp: std::cell::Cell::new(0),
        }
    }

    #[inline]
    fn next_stamp(&self) -> u64 {
        let raw = global_stamp();
        let next = raw.max(self.last_stamp.get().wrapping_add(1));
        self.last_stamp.set(next);
        next
    }
}

static LAST_STAMP: AtomicU64 = AtomicU64::new(1);
static LAST_TABLES: Mutex<Vec<Arc<ThreadLast>>> = Mutex::new(Vec::new());

#[inline]
fn global_stamp() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        let _ = &LAST_STAMP;
        // SAFETY: reads the time-stamp counter; no memory is touched.
        unsafe { core::arch::x86_64::_rdtsc() }.max(1)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        LAST_STAMP.fetch_add(1, Ordering::Relaxed)
    }
}

thread_local! {
    static MINE_LAST: Arc<ThreadLast> = {
        let t = Arc::new(ThreadLast::new());
        LAST_TABLES.lock().push(Arc::clone(&t));
        t
    };
}

/// Most recent graphics/compute constants, in the order their slots were first set.
static LAST_CONSTANTS: Mutex<Option<[ConstantList; 2]>> = Mutex::new(None);

#[inline]
fn encode_root(root: Root) -> (u8, u64) {
    match root {
        Root::None => (NONE, 0),
        Root::Address(a) => (ADDRESS, a),
        Root::Constants => (CONSTANTS, 0),
    }
}

#[inline]
fn decode_root(kind: u8, value: u64) -> Root {
    match kind {
        ADDRESS => Root::Address(value),
        CONSTANTS => Root::Constants,
        _ => Root::None,
    }
}

/// `last[w][at] = root`, storing into this thread's own cache line by default.
#[inline]
pub(super) fn set_last(w: usize, at: usize, root: Root) {
    let (kind, value) = encode_root(root);
    if last_sharded_enabled() {
        MINE_LAST.with(|t| {
            let stamp = t.next_stamp();
            update_thread_slot(&t.slots[w][at], stamp, kind, value);
        });
        return;
    }
    let slot = &GLOBAL_LAST.slots[w][at];
    if kind == ADDRESS && slot.value.load(Ordering::Relaxed) != value {
        slot.value.store(value, Ordering::Relaxed);
    }
    if slot.kind.load(Ordering::Relaxed) != kind {
        slot.kind.store(kind, Ordering::Release);
    }
}

/// Updates a single-writer [`ThreadLastSlot`]. When the slot already holds the exact same
/// `(kind, value)` with a non-zero stamp, only the timestamp is refreshed (Relaxed) — skipping
/// both `seq` stores, the `Release` fence, and the `kind`/`value` writes while preserving exact
/// cross-thread last-writer-wins ordering.
#[inline]
fn update_thread_slot(slot: &ThreadLastSlot, stamp: u64, kind: u8, value: u64) {
    if slot.stamp.load(Ordering::Relaxed) != 0
        && slot.kind.load(Ordering::Relaxed) == kind
        && slot.value.load(Ordering::Relaxed) == value
    {
        slot.stamp.store(stamp, Ordering::Relaxed);
    } else {
        slot.write(stamp, kind, value);
    }
}

/// `last[w] = roots`.
pub(super) fn set_last_all(w: usize, roots: &[Root; SLOTS]) {
    if last_sharded_enabled() {
        MINE_LAST.with(|t| {
            let stamp = t.next_stamp();
            for (at, &root) in roots.iter().enumerate() {
                let (kind, value) = encode_root(root);
                update_thread_slot(&t.slots[w][at], stamp, kind, value);
            }
        });
        return;
    }
    for (at, &root) in roots.iter().enumerate() {
        set_last(w, at, root);
    }
}

/// Tests: current seqlock sequence counter of this thread's `(w, at)` slot.
#[cfg(test)]
pub(super) fn last_seq_of(w: usize, at: usize) -> u64 {
    MINE_LAST.with(|t| t.slots[w][at].seq.load(Ordering::Relaxed))
}

/// The last root arguments set at `w`, each slot as some thread last wrote it.
pub(super) fn last(w: usize) -> [Root; SLOTS] {
    if last_sharded_enabled() {
        let mut best_stamp = [0u64; SLOTS];
        let mut out = [Root::None; SLOTS];
        let tables = LAST_TABLES.lock();
        for t in tables.iter() {
            for at in 0..SLOTS {
                let (stamp, kind, value) = t.slots[w][at].read();
                if stamp != 0 && stamp >= best_stamp[at] {
                    best_stamp[at] = stamp;
                    out[at] = decode_root(kind, value);
                }
            }
        }
        return out;
    }
    std::array::from_fn(|at| {
        let slot = &GLOBAL_LAST.slots[w][at];
        match slot.kind.load(Ordering::Acquire) {
            ADDRESS => Root::Address(slot.value.load(Ordering::Relaxed)),
            CONSTANTS => Root::Constants,
            _ => Root::None,
        }
    })
}

/// Upserts `slot`'s active constant words into the last-set view.
pub(super) fn set_last_constants_slice(w: usize, slot: u8, words: &[u32]) {
    if super::last_constants::enabled() {
        return super::last_constants::set_slice(w, slot, words);
    }
    let len = words.len().min(MAX_CONSTANTS);
    let mut all = LAST_CONSTANTS.lock();
    let list = &mut all.get_or_insert_with(Default::default)[w];
    if let Some((_, existing)) = list.iter_mut().find(|(s, _)| *s == slot) {
        let old_len = usize::from(existing.1).min(MAX_CONSTANTS);
        if old_len != len || existing.0[..len] != words[..len] {
            existing.0[..len].copy_from_slice(&words[..len]);
            if len < old_len {
                existing.0[len..old_len].fill(0);
            }
            existing.1 = len as u8;
        }
    } else {
        let mut value = ([0u32; MAX_CONSTANTS], len as u8);
        value.0[..len].copy_from_slice(&words[..len]);
        list.push((slot, value));
    }
}

/// Upserts `slot`'s constants into the last-set view.
#[allow(dead_code)]
pub(super) fn set_last_constants(w: usize, slot: u8, value: &ConstantSlot) {
    let len = usize::from(value.1).min(MAX_CONSTANTS);
    set_last_constants_slice(w, slot, &value.0[..len]);
}

/// The last-set view's constants at `w` that `roots` still names as constants.
pub(super) fn last_constants(w: usize, roots: &[Root; SLOTS]) -> ConstantSnapshot {
    if super::last_constants::enabled() {
        return super::last_constants::snapshot_last(w, roots);
    }
    LAST_CONSTANTS.lock().as_ref().map_or_else(ConstantSnapshot::new, |all| snapshot_constants(&all[w], roots))
}

/// Every address slot of `roots` named by `mask`, as `(slot, address)`, without a heap allocation.
#[inline]
pub(super) fn collect_roots_masked(roots: &[Root; SLOTS], mut mask: u64) -> SmallVec<[(u32, u64); 16]> {
    if super::blood::enabled() {
        return super::blood::collect_roots_masked(roots, mask);
    }
    let mut out = SmallVec::new();
    while mask != 0 {
        let slot = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if let Root::Address(address) = roots[slot] {
            out.push((slot as u32, address));
        }
    }
    out
}

/// Bitmask of slots holding `Root::Address(_)` in `roots`.
#[inline]
pub(super) fn address_mask(roots: &[Root; SLOTS]) -> u64 {
    if super::blood::enabled() {
        return super::blood::address_mask(roots);
    }
    let mut mask = 0u64;
    for (slot, root) in roots.iter().enumerate() {
        if matches!(root, Root::Address(_)) {
            mask |= 1u64 << slot;
        }
    }
    mask
}

/// Every address slot of `roots`, as `(slot, address)`, without a heap allocation.
pub(super) fn collect_roots(roots: &[Root; SLOTS]) -> SmallVec<[(u32, u64); 16]> {
    collect_roots_masked(roots, address_mask(roots))
}

/// The constants of `consts` whose slot `roots` names as constants, in their order.
pub(super) fn snapshot_constants(consts: &ConstantList, roots: &[Root; SLOTS]) -> ConstantSnapshot {
    let mut out = ConstantSnapshot::new();
    for &(slot, ref slot_buf) in consts {
        let len = usize::from(slot_buf.1).min(MAX_CONSTANTS);
        if roots[usize::from(slot)] == Root::Constants && len > 0 {
            out.push(u32::from(slot), &slot_buf.0[..len]);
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
