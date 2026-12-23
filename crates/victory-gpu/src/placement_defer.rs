//! The placement census, classified off the recording threads (`VICTORY_PLACEMENT_DEFER`, default on, `=0` = in the hook).
//!
//! A census frame (one in 16) used to classify every distinct view range of a dispatch or draw inside the
//! title's job-thread hook: `placement::classify` takes the tile registry's `REG` lock
//! (`uncovered_reason_at`), which the promoter holds for up to 60 ms at a time. In w214 every
//! `list_record.dispatch` stall of 40 ms or more (41, 64, 82, 133, 58 ms) was on a census frame, a census
//! frame cost 130 ms on the critical path against 82 ms for the others, and all five job threads classified
//! the same ranges five times.
//!
//! Now the hook only adds `(range -> weight)` to its thread's map (one hash per range, a lock nobody else
//! takes); the `placement-census` worker merges the maps of a finished frame, classifies each distinct range
//! once and adds the same totals the hook would have (`bytes * weight`, `views += weight`). The counters are
//! the same ones, filled up to ~0.1 s later; a range is classified when the worker looks at it, not when the
//! dispatch was recorded (a promotion in between shows in the later answer).

use std::cell::OnceCell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::placement::{Access, Class, Tally};

/// Weights per range: `[read, write, skipped read, skipped write]`.
type Weights = FxHashMap<(u64, u64), [u64; 4]>;

/// `VICTORY_PLACEMENT_DEFER` (default on, `=0` = classify in the hook, as before).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACEMENT_DEFER").is_none_or(|v| v != "0"))
}

/// The most distinct ranges one thread keeps for one frame (past it the rest of the frame is not counted).
const MAX_RANGES: usize = 1 << 16;
/// Finished frames a thread keeps for the worker.
const MAX_DONE: usize = 4;

#[derive(Default)]
struct Pending {
    frame: u64,
    map: Weights,
    done: Vec<(u64, Weights)>,
}

static REGISTRY: Mutex<Vec<Arc<Mutex<Pending>>>> = Mutex::new(Vec::new());
static DRAIN: Mutex<()> = Mutex::new(());
static NOTED: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static MINE: OnceCell<Arc<Mutex<Pending>>> = const { OnceCell::new() };
    static NOTED_BATCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn flush_noted() {
    let n = NOTED_BATCH.replace(0);
    if n != 0 {
        NOTED.fetch_add(n, Relaxed);
    }
}

/// Adds one dispatch's (or a sampled draw's) views to this thread's frame, `weight` times each.
pub(crate) fn note(frame: u64, writes: &[(u64, u64)], reads: &[(u64, u64)], weight: u64) {
    note_raw_body(frame, writes, reads, weight, 0, true);
}

/// [`note`] for a dispatch that never runs (weight 1, `Tally::add_skipped`).
pub(crate) fn note_skipped(frame: u64, writes: &[(u64, u64)], reads: &[(u64, u64)]) {
    note_raw_body(frame, writes, reads, 1, 2, true);
}

#[cfg(test)]
fn note_raw(frame: u64, writes: &[(u64, u64)], reads: &[(u64, u64)], weight: u64, row: usize) {
    note_raw_body(frame, writes, reads, weight, row, false);
}

fn note_raw_body(frame: u64, writes: &[(u64, u64)], reads: &[(u64, u64)], weight: u64, row: usize, worker: bool) {
    if writes.is_empty() && reads.is_empty() {
        return;
    }
    MINE.with(|cell| {
        let mine = cell.get_or_init(|| {
            if worker {
                start_worker();
            }
            let p = Arc::new(Mutex::new(Pending { frame: u64::MAX, ..Pending::default() }));
            REGISTRY.lock().push(Arc::clone(&p));
            p
        });
        let mut p = mine.lock();
        if p.frame != frame {
            flush_noted();
            if !p.map.is_empty() {
                let old = (p.frame, std::mem::take(&mut p.map));
                if p.done.len() < MAX_DONE {
                    p.done.push(old);
                } else {
                    DROPPED.fetch_add(1, Relaxed);
                }
            }
            p.frame = frame;
        }
        let mut full = p.map.len() >= MAX_RANGES;
        for (list, access) in [(writes, Access::Write), (reads, Access::Read)] {
            let idx = row + access as usize;
            for &(a, n) in list {
                if n == 0 || a < 0x10000 {
                    continue;
                }
                if !full {
                    p.map.entry((a, n)).or_default()[idx] += weight;
                    full = p.map.len() >= MAX_RANGES;
                } else if let Some(w) = p.map.get_mut(&(a, n)) {
                    w[idx] += weight;
                } else {
                    DROPPED.fetch_add(1, Relaxed);
                }
            }
        }
    });
    let n = NOTED_BATCH.get() + 1;
    if n >= 64 {
        NOTED_BATCH.set(0);
        NOTED.fetch_add(n, Relaxed);
    } else {
        NOTED_BATCH.set(n);
    }
}

/// The totals `census` would have made for these maps: every distinct range classified once, in ascending
/// frame order; `after` sees each range with its weights (the `not_promoted` queue-state counts).
pub(crate) fn process(
    frames: BTreeMap<u64, Weights>,
    classify: &mut dyn FnMut(u64, u64) -> Class,
    after: &mut dyn FnMut(u64, u64, [u64; 2]),
    reset: &mut dyn FnMut(),
) -> Tally {
    let mut t = Tally::default();
    for (_, map) in frames {
        reset();
        for ((a, n), w) in map {
            let class = classify(a, n);
            for access in [Access::Write, Access::Read] {
                let (ran, dropped) = (w[access as usize], w[2 + access as usize]);
                if ran != 0 {
                    t.add_at(a, access, class, n, ran);
                }
                if dropped != 0 {
                    t.add_skipped(access, class, n, dropped);
                }
            }
            if w[0] | w[1] != 0 {
                after(a, n, [w[0], w[1]]);
            }
        }
    }
    t
}

/// Takes what is ready: every finished frame, and with `all` the frame in progress too.
fn take(all: bool) -> BTreeMap<u64, Weights> {
    let now = crate::frame::current();
    let mut frames: BTreeMap<u64, Weights> = BTreeMap::new();
    let registry: Vec<_> = REGISTRY.lock().clone();
    let mut merge = |frame: u64, map: Weights| {
        let into = frames.entry(frame).or_default();
        for (k, w) in map {
            let e = into.entry(k).or_default();
            for (e, w) in e.iter_mut().zip(w) {
                *e += w;
            }
        }
    };
    for p in registry {
        let (done, current) = {
            let mut p = p.lock();
            let current = (p.frame != u64::MAX && (all || p.frame < now) && !p.map.is_empty())
                .then(|| (p.frame, std::mem::take(&mut p.map)));
            (std::mem::take(&mut p.done), current)
        };
        for (frame, map) in done.into_iter().chain(current) {
            merge(frame, map);
        }
    }
    frames
}

/// Classifies and counts what the threads noted (`all`: the unfinished frame too). Called by the worker, and by the
/// counters read so a run that ends inside a census frame still reports it.
pub(crate) fn drain(all: bool) {
    let _one = DRAIN.lock();
    let frames = take(all);
    if frames.is_empty() {
        return;
    }
    FRAMES.fetch_add(frames.len() as u64, Relaxed);
    let t = process(
        frames,
        &mut |a, n| crate::placement::classify(a, n),
        &mut |a, n, w| {
            crate::placement_np::count(&[(a, n)], &[], w[1]);
            crate::placement_np::count(&[], &[(a, n)], w[0]);
        },
        &mut crate::placement_np::reset,
    );
    crate::placement::flush(&t);
}

fn start_worker() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let spawned = std::thread::Builder::new().name("placement-census".into()).spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(100));
                drain(false);
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "placement census worker not started; the counters read drains the maps");
        }
    });
}

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    flush_noted();
    drain(true);
    out.push(("placement.defer.noted".into(), NOTED.load(Relaxed)));
    out.push(("placement.defer.frames".into(), FRAMES.load(Relaxed)));
    out.push(("placement.defer.dropped".into(), DROPPED.load(Relaxed)));
}

#[cfg(test)]
#[path = "placement_defer_tests.rs"]
mod tests;
