//! The slot witnesses' second level: one table every stamping thread reads and fills
//! (`VICTORY_WITNESS_SHARED=1`, off; `=0`/unset leaves only the per-thread level of [`super`]).
//!
//! w132 side 5 (`VICTORY_TABLE_TRANSIENT=1`, witnesses live for the first time): `stamp_witness.skip` 3.28M against
//! `miss` 9.0M, so a slot is left alone 27 % of the time (the bench's shape: 91 %), and `table_stamp` is still 14.6 us a
//! table, ~11 of it the 7.6 slots a table has that no witness answered, each a memo hit's chain of cold loads plus the
//! cost of making a witness that is read back 0.67 times. The five job threads each hold witnesses of their own: a
//! record every draw of a material copies is a first sight once per *thread* and frame, five times what it needs.
//!
//! What a witness says (the slot's 32 bytes, stamp words included, were stamped and found settled in this frame at
//! this generation, under these texture epochs) is checked on use against global state only (`still_holds`, the frame,
//! `gens_now`), never against the thread that made it, so one made on a thread is as good on another: the same
//! assumption the per-thread level already makes between two tables of one thread at different addresses.
//!
//! Layout: `1 << LOG2` sets of two entries (default 2^15 sets, 4 MiB), each entry one 64-byte line of eight atomic
//! words, a seqlock over the first seven; word 7 holds the version (low half) and the flags (high half). A reader
//! copies the words between two reads of word 7 and takes the copy only when they agree and the version is even. A
//! writer takes the version odd with one CAS and gives up when another writer holds it (a lost fill is a later memo
//! hit). Nothing blocks. A writer first looks at the entry it would replace and leaves it alone when it already holds
//! the same witness of this frame, so a record every thread meets writes its line once, not once a thread.

use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicU64, fence,
    Ordering::{Acquire, Relaxed, Release},
};

use super::W;

const DEFAULT_LOG2: u32 = 15;

#[repr(C, align(64))]
struct Entry([AtomicU64; 8]);

impl Entry {
    const fn new() -> Entry {
        Entry([const { AtomicU64::new(0) }; 8])
    }
}

struct Table {
    sets: Box<[[Entry; 2]]>,
    mask: usize,
}

static TABLE_STORE: OnceLock<Table> = OnceLock::new();
static TABLE_PTR: std::sync::atomic::AtomicPtr<Table> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

#[inline]
fn table() -> &'static Table {
    let p = TABLE_PTR.load(Acquire);
    if !p.is_null() {
        // SAFETY: `TABLE_STORE` lives forever and is initialized before `TABLE_PTR` is released.
        return unsafe { &*p };
    }
    init_table()
}

#[cold]
fn init_table() -> &'static Table {
    let t = TABLE_STORE.get_or_init(|| {
        let log2 = std::env::var("VICTORY_WITNESS_SHARED_LOG2")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(DEFAULT_LOG2, |n| n.clamp(4, 22));
        let n = 1usize << log2;
        let mut sets = Vec::with_capacity(n);
        sets.resize_with(n, || [Entry::new(), Entry::new()]);
        Table { sets: sets.into_boxed_slice(), mask: n - 1 }
    });
    TABLE_PTR.store((t as *const Table).cast_mut(), Release);
    t
}

thread_local! {
    /// This thread is a `stamp-defer-N` worker ([`mark_pool_worker`]).
    static POOL_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the calling thread a stamp-pool worker: its scans use the shared level (`VICTORY_STAMP_DEFER_WITNESS_SHARED`,
/// default on; `=0` off). A table's jobs are spread over the workers by address, so a record every table copies is a
/// first sight once per worker; the job threads of the inline path see the same record once per thread too, but there
/// the shared level was never measured live and stays opt-in (`VICTORY_WITNESS_SHARED=1`).
pub(in crate::list) fn mark_pool_worker() {
    POOL_WORKER.with(|w| w.set(true));
}

#[cold]
fn init_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_WITNESS_SHARED").is_some_and(|v| v == "1");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether the shared level is used.
#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = super::TEST_SHARED.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let on = match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    };
    on || (POOL_WORKER.with(std::cell::Cell::get) && workers_shared())
}

#[cold]
fn init_workers_shared(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_STAMP_DEFER_WITNESS_SHARED").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
fn workers_shared() -> bool {
    #[cfg(test)]
    if WORKER_SHARED.load(Relaxed) != 2 {
        return WORKER_SHARED.load(Relaxed) == 1;
    }
    static WORKERS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match WORKERS.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_workers_shared(&WORKERS),
    }
}

/// Tests (bench): whether pool workers use the shared level (`2`: as configured).
#[cfg(test)]
pub(in crate::list) static WORKER_SHARED: AtomicU64 = AtomicU64::new(2);

#[inline]
fn set_of(t: &Table, digest: u64) -> &[Entry; 2] {
    &t.sets[(digest >> 20) as usize & t.mask]
}

/// Pulls in the two lines of the set a digest lives in.
#[inline]
pub(super) fn prefetch(digest: u64) {
    let t = table();
    let p = std::ptr::from_ref(set_of(t, digest)).cast::<u8>();
    super::super::stamp_memo::prefetch::line(p);
    super::super::stamp_memo::prefetch::line(p.wrapping_add(64));
}

/// Whether an entry of this digest is there (one load a way, no copy; the lines were prefetched).
#[inline]
pub(super) fn known(digest: u64) -> bool {
    set_of(table(), digest).iter().any(|e| e.0[0].load(Relaxed) == digest)
}

fn pack(w: &W) -> [u64; 7] {
    [
        w.digest,
        w.world,
        w.frame,
        w.keys[0] as u64,
        w.keys[1] as u64,
        u64::from(w.epochs[0]) | u64::from(w.epochs[1]) << 32,
        u64::from(w.frees) | u64::from(w.entry) << 32,
    ]
}

/// A consistent copy of the entry for `digest`, if one is stored.
pub(super) fn get(digest: u64) -> Option<W> {
    for e in set_of(table(), digest) {
        if e.0[0].load(Relaxed) != digest {
            continue;
        }
        let v1 = e.0[7].load(Acquire);
        if v1 & 1 != 0 {
            continue;
        }
        let mut w = [0u64; 7];
        for (dst, src) in w.iter_mut().zip(&e.0) {
            *dst = src.load(Relaxed);
        }
        fence(Acquire);
        if e.0[7].load(Relaxed) == v1 && w[0] == digest {
            return Some(W {
                digest,
                world: w[1],
                frame: w[2],
                keys: [w[3] as usize, w[4] as usize],
                epochs: [w[5] as u32, (w[5] >> 32) as u32],
                frees: w[6] as u32,
                entry: (w[6] >> 32) as u32,
                flags: (v1 >> 32) as u32,
            });
        }
    }
    None
}

/// Stores `w`. Returns whether the line was written (false: the entry already held this witness of this frame, or
/// another writer had it).
pub(super) fn put(w: &W, frame: u64) -> bool {
    let t = table();
    let set = set_of(t, w.digest);
    // The same digest replaces itself; else a free way; else one of an older frame or generation; else the hash picks.
    let way = if set[0].0[0].load(Relaxed) == w.digest {
        0
    } else if set[1].0[0].load(Relaxed) == w.digest {
        1
    } else if set[0].0[0].load(Relaxed) == 0 {
        0
    } else if set[1].0[0].load(Relaxed) == 0 {
        1
    } else if set[0].0[1].load(Relaxed) != w.world || stale(set[0].0[2].load(Relaxed), frame) {
        0
    } else if set[1].0[1].load(Relaxed) != w.world || stale(set[1].0[2].load(Relaxed), frame) {
        1
    } else {
        (w.digest >> 19) as usize & 1
    };
    let e = &set[way].0;
    if e[0].load(Relaxed) == w.digest
        && e[1].load(Relaxed) == w.world
        && e[2].load(Relaxed) == w.frame
        && e[3].load(Relaxed) == w.keys[0] as u64
        && e[4].load(Relaxed) == w.keys[1] as u64
        && e[5].load(Relaxed) == (u64::from(w.epochs[0]) | u64::from(w.epochs[1]) << 32)
    {
        return false;
    }
    let v = e[7].load(Relaxed);
    if v & 1 != 0 {
        return false;
    }
    // The version is the low half; a carry must not reach the flags.
    let ver = v as u32;
    let flags = v & !0xffff_ffff;
    if e[7].compare_exchange(v, flags | u64::from(ver.wrapping_add(1)), Acquire, Relaxed).is_err() {
        return false;
    }
    for (dst, x) in e.iter().zip(pack(w)) {
        dst.store(x, Relaxed);
    }
    e[7].store(u64::from(w.flags) << 32 | u64::from(ver.wrapping_add(2)), Release);
    true
}

#[inline]
fn stale(frame: u64, now: u64) -> bool {
    frame != now && frame != u64::MAX
}

/// Empties the table (tests).
#[cfg(test)]
pub(super) fn clear() {
    for set in &table().sets {
        for e in set {
            let v = e.0[7].load(Relaxed);
            e.0[7].store(u64::from((v as u32 | 1).wrapping_add(1)), Release);
            for w in &e.0[..7] {
                w.store(0, Relaxed);
            }
        }
    }
}
