//! Promotion off the title's threads (`VICTORY_VRAM_TILES_ASYNC`, on with tiles; `=0` = the old
//! synchronous promotion inside the stamp / import that asked).
//!
//! A stamp or import of an address no tile serves yet is answered from host memory at once, and
//! the address is queued for the `vram-promote` worker, which promotes it (`batch::ensure_span`:
//! uploads, binds, a fence wait). When a drained batch promoted anything, its ranges are retired
//! once (`heap_roots::on_imports_retired`), so the descriptors stamped from host memory are stamped
//! again and pick up the tiles.
//!
//! Why: w38-tiles3 recorded the world's first frame for 30 s (frame 8,880, no present, title
//! watchdog at `+0x23cf683`): every buffer that frame touched for the first time promoted its
//! 8 MiB window on the recording thread, one upload and fence wait at a time.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::time::Instant;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::{Condvar, Mutex};
use rustc_hash::{FxHashMap, FxHashSet};

/// Requests kept at most (beyond that a request is dropped; a later stamp asks again).
const QUEUE_MOST: usize = 8192;
/// A window processed this recently is not asked again (it was promoted, or cannot be yet).
const RETRY_AFTER: std::time::Duration = std::time::Duration::from_secs(2);
/// Processed windows remembered at most (older ones are forgotten first, by a sweep).
const DONE_MOST: usize = 1 << 16;

#[derive(Default)]
struct Queue {
    pending: VecDeque<(u64, u64)>,
    /// 8 MiB windows in `pending`.
    queued: FxHashSet<u64>,
    /// 8 MiB windows the worker processed, and when.
    done: FxHashMap<u64, Instant>,
}

static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);
static WAKE: Condvar = Condvar::new();
static STARTED: OnceLock<()> = OnceLock::new();
pub(super) static REQUESTED: AtomicU64 = AtomicU64::new(0);
pub(super) static DROPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static RETIRES: AtomicU64 = AtomicU64::new(0);

/// Whether promotion is asynchronous (default on; `VICTORY_VRAM_TILES_ASYNC=0` = synchronous).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VRAM_TILES_ASYNC").map_or(true, |v| v != "0"))
}

/// The 8 MiB window of `address`: one request per window is queued (w38-tiles4 queued one per
/// 64 KiB page and dropped 310k on a full queue), and a window processed within `RETRY_AFTER` is
/// not asked again (w38-tiles5 never asked a window twice: 1,416 requests, worker idle, 3,390 tiles).
fn window(address: u64) -> u64 {
    address >> 23
}

/// Queues `[address, address + span)` for promotion; never waits.
pub(super) fn request(address: u64, span: u64) {
    let key = window(address);
    {
        let mut q = QUEUE.lock();
        let q = q.get_or_insert_with(Queue::default);
        if q.queued.contains(&key) || q.done.get(&key).is_some_and(|t| t.elapsed() < RETRY_AFTER) {
            return;
        }
        if q.pending.len() >= QUEUE_MOST {
            DROPPED.fetch_add(1, Relaxed);
            return;
        }
        q.queued.insert(key);
        q.pending.push_back((address, span.max(1)));
    }
    REQUESTED.fetch_add(1, Relaxed);
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new().name("vram-promote".into()).spawn(worker);
    });
    WAKE.notify_one();
}

fn worker() {
    loop {
        let batch: Vec<(u64, u64)> = {
            let mut q = QUEUE.lock();
            while q.as_ref().is_none_or(|q| q.pending.is_empty()) {
                WAKE.wait(&mut q);
            }
            let mut all: Vec<(u64, u64)> = q.as_mut().map(|q| q.pending.drain(..).collect()).unwrap_or_default();
            all.sort_unstable();
            all
        };
        let mut promoted = Vec::new();
        for &(address, span) in &batch {
            let before = super::PROMOTED.load(Relaxed) + super::ALIAS_BINDS.load(Relaxed);
            super::batch::ensure_span(address, span);
            if super::PROMOTED.load(Relaxed) + super::ALIAS_BINDS.load(Relaxed) != before {
                let lo = address & !(super::GRANULE - 1);
                promoted.push((lo, address.saturating_add(span)));
            }
        }
        {
            let mut q = QUEUE.lock();
            let q = q.get_or_insert_with(Queue::default);
            let now = Instant::now();
            if q.done.len() >= DONE_MOST {
                q.done.retain(|_, t| now.duration_since(*t) < RETRY_AFTER);
            }
            for &(address, _) in &batch {
                let key = window(address);
                q.queued.remove(&key);
                q.done.insert(key, now);
            }
        }
        if !promoted.is_empty() {
            RETIRES.fetch_add(1, Relaxed);
            crate::list::heap_roots::on_imports_retired(&promoted);
        }
    }
}
