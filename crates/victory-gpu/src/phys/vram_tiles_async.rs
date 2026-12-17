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
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashSet;

/// Requests kept at most (beyond that a request is dropped; a later stamp asks again).
const QUEUE_MOST: usize = 8192;
/// Requested 64 KiB pages remembered (cleared past this, so a page may be asked again).
const SEEN_MOST: usize = 1 << 20;

#[derive(Default)]
struct Queue {
    pending: VecDeque<(u64, u64)>,
    seen: FxHashSet<u64>,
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

/// Queues `[address, address + span)` for promotion; never waits.
pub(super) fn request(address: u64, span: u64) {
    let page = address >> 16;
    {
        let mut q = QUEUE.lock();
        let q = q.get_or_insert_with(Queue::default);
        if q.seen.len() >= SEEN_MOST {
            q.seen.clear();
        }
        if !q.seen.insert(page) {
            return;
        }
        if q.pending.len() >= QUEUE_MOST {
            q.seen.remove(&page);
            DROPPED.fetch_add(1, Relaxed);
            return;
        }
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
            q.as_mut().map(|q| q.pending.drain(..).collect()).unwrap_or_default()
        };
        let mut promoted = Vec::new();
        for (address, span) in batch {
            let before = super::PROMOTED.load(Relaxed) + super::ALIAS_BINDS.load(Relaxed);
            super::batch::ensure_span(address, span);
            if super::PROMOTED.load(Relaxed) + super::ALIAS_BINDS.load(Relaxed) != before {
                let lo = address & !(super::GRANULE - 1);
                promoted.push((lo, address.saturating_add(span)));
            }
        }
        if !promoted.is_empty() {
            RETIRES.fetch_add(1, Relaxed);
            crate::list::heap_roots::on_imports_retired(&promoted);
        }
    }
}
