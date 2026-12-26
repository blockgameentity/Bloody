//! The `tex-prep-N` workers of `prep`: the queue of descriptor slots written
//! into the shader-visible heap, and making their committed textures' images.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Once;
use std::time::Instant;

use parking_lot::{Condvar, Mutex};
use victory_vulkan::view_shape::ViewShape;

use super::{CLAIMS, PREPARED, PREPARED_N, enabled, fingerprint};
use crate::descriptor::View;
use crate::object::This;
use crate::target::Plane;

/// `tex_prep.*` in `counters-*.json`.
pub(in crate::target) struct Counters {
    pub(in crate::target) queued: AtomicU64,
    pub(in crate::target) dropped: AtomicU64,
    pub(in crate::target) looked: AtomicU64,
    pub(in crate::target) skipped_made: AtomicU64,
    pub(in crate::target) skipped_claimed: AtomicU64,
    pub(in crate::target) skipped_other: AtomicU64,
    pub(in crate::target) skipped_unnamed: AtomicU64,
    pub(in crate::target) skipped_gpu_written: AtomicU64,
    pub(in crate::target) skipped_no_span: AtomicU64,
    pub(in crate::target) made: AtomicU64,
    pub(in crate::target) made_us: AtomicU64,
    pub(in crate::target) failed: AtomicU64,
    pub(in crate::target) hit: AtomicU64,
    pub(in crate::target) stale: AtomicU64,
    pub(in crate::target) checks: AtomicU64,
    pub(in crate::target) check_us: AtomicU64,
    pub(in crate::target) waits: AtomicU64,
    pub(in crate::target) wait_us: AtomicU64,
    pub(in crate::target) wait_expired: AtomicU64,
    pub(in crate::target) claim_found_made: AtomicU64,
    pub(in crate::target) prefiltered: crate::sharded::Sharded,
}

const ZERO: AtomicU64 = AtomicU64::new(0);
pub(in crate::target) static C: Counters = Counters {
    queued: ZERO,
    dropped: ZERO,
    looked: ZERO,
    skipped_made: ZERO,
    skipped_claimed: ZERO,
    skipped_other: ZERO,
    skipped_unnamed: ZERO,
    skipped_gpu_written: ZERO,
    skipped_no_span: ZERO,
    made: ZERO,
    made_us: ZERO,
    failed: ZERO,
    hit: ZERO,
    stale: ZERO,
    checks: ZERO,
    check_us: ZERO,
    waits: ZERO,
    wait_us: ZERO,
    wait_expired: ZERO,
    claim_found_made: ZERO,
    prefiltered: crate::sharded::Sharded::new(),
};

/// One more `n`, and the microseconds since `since` into `us`.
pub(in crate::target) fn count(n: &AtomicU64, us: &AtomicU64, since: Instant) {
    n.fetch_add(1, Relaxed);
    us.fetch_add(since.elapsed().as_micros() as u64, Relaxed);
}

fn fields(out: &mut Vec<(String, u64)>) {
    let c = &C;
    for (name, v) in [
        ("queued", &c.queued),
        ("dropped", &c.dropped),
        ("looked", &c.looked),
        ("skipped_made", &c.skipped_made),
        ("skipped_claimed", &c.skipped_claimed),
        ("skipped_other", &c.skipped_other),
        ("skipped_unnamed", &c.skipped_unnamed),
        ("skipped_gpu_written", &c.skipped_gpu_written),
        ("skipped_no_span", &c.skipped_no_span),
        ("made", &c.made),
        ("made_us", &c.made_us),
        ("failed", &c.failed),
        ("hit", &c.hit),
        ("stale", &c.stale),
        ("checks", &c.checks),
        ("check_us", &c.check_us),
        ("waits", &c.waits),
        ("wait_us", &c.wait_us),
        ("wait_expired", &c.wait_expired),
        ("claim_found_made", &c.claim_found_made),
    ] {
        out.push((format!("tex_prep.{name}"), v.load(Relaxed)));
    }
    out.push(("tex_prep.prefiltered".to_owned(), c.prefiltered.get()));
    out.push(("tex_prep.queue_now".to_owned(), QUEUE.lock().as_ref().map_or(0, |q| q.order.len() as u64)));
}

/// Descriptor slots to look at, newest last, at most `cap` (the oldest go).
#[derive(Default)]
pub(super) struct Slots {
    order: VecDeque<u64>,
    cap: usize,
}

impl Slots {
    pub(super) fn new(cap: usize) -> Slots {
        Slots { order: VecDeque::new(), cap }
    }

    /// Queues `slot`; answers how many old ones were dropped for it.
    pub(super) fn push(&mut self, slot: u64) -> u64 {
        if self.order.back() == Some(&slot) {
            return 0;
        }
        self.order.push_back(slot);
        let mut dropped = 0;
        while self.order.len() > self.cap {
            self.order.pop_front();
            dropped += 1;
        }
        dropped
    }

    /// The newest slot: the descriptor most likely to be stamped next.
    pub(super) fn pop(&mut self) -> Option<u64> {
        self.order.pop_back()
    }
}

/// Slots kept: a publish stamps what was written since the last one, a few
/// thousand at a burst; older ones are stamped (inline) before a worker could
/// help.
const CAP: usize = 8192;
static QUEUE: Mutex<Option<Slots>> = Mutex::new(None);
static WAKE: Condvar = Condvar::new();

/// `count` descriptors were written at `at` (`step` bytes apart) in the
/// shader-visible heap: their committed textures are made ahead if they need
/// an image.
pub(crate) fn wrote(at: u64, count: u32, step: u64) {
    if !enabled() || step == 0 || count == 0 {
        return;
    }
    start();
    let n = (count as usize).min(CAP) as u64;
    // Most slots written name no texture (constants, placed views, samplers: `names` says `None` to each,
    // 2.2M of 3.25M queued in w148). Those are left out here, from the record the hook just wrote, and the
    // rest go in under one lock a call. `VICTORY_TEX_PREP_FILTER=0`: every slot, one lock acquisition each.
    let filter = prefilter_enabled();
    let mut kept = [0u64; 64];
    let mut have = 0;
    let (mut queued, mut dropped) = (0, 0);
    let mut flush = |slots: &[u64]| {
        if slots.is_empty() {
            return;
        }
        let mut queue = QUEUE.lock();
        let q = queue.get_or_insert_with(|| Slots::new(CAP));
        for &slot in slots {
            dropped += q.push(slot);
        }
        queued += slots.len() as u64;
    };
    for i in 0..n {
        let slot = at + i * step;
        if !filter {
            flush(&[slot]);
            continue;
        }
        if !crate::descriptor::names_table_entry(slot) {
            C.prefiltered.add(1);
            continue;
        }
        kept[have] = slot;
        have += 1;
        if have == kept.len() {
            flush(&kept[..have]);
            have = 0;
        }
    }
    flush(&kept[..have]);
    if queued != 0 {
        C.queued.fetch_add(queued, Relaxed);
        if dropped != 0 {
            C.dropped.fetch_add(dropped, Relaxed);
        }
        WAKE.notify_one();
    }
}

#[cold]
fn init_prefilter_enabled(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_TEX_PREP_FILTER").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// `VICTORY_TEX_PREP_FILTER` (default on, `=0` queues every written slot).
#[inline]
fn prefilter_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_prefilter_enabled(&ON),
    }
}

fn workers() -> usize {
    std::env::var("VICTORY_TEX_PREP_WORKERS").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 8)
}

fn start() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        crate::counters::register_provider(fields);
        let n = workers();
        for i in 0..n {
            let spawned = std::thread::Builder::new().name(format!("tex-prep-{i}")).spawn(run);
            if let Err(why) = spawned {
                tracing::warn!(%why, "tex-prep worker not started");
            }
        }
        tracing::info!(workers = n, "committed textures are made ahead of their first stamp (VICTORY_TEX_PREP=0: at the stamp)");
    });
}

fn run() {
    victory_core::topology::pin_background_worker();
    loop {
        let slot = {
            let mut queue = QUEUE.lock();
            loop {
                if let Some(slot) = queue.as_mut().and_then(Slots::pop) {
                    break slot;
                }
                WAKE.wait(&mut queue);
            }
        };
        look(slot);
    }
}

fn names(slot: u64) -> Option<usize> {
    match crate::descriptor::view(slot) {
        Some(View::Shader(res, _)) if res != 0 => Some(res),
        _ => None,
    }
}

fn look(slot: u64) {
    let Some(res) = names(slot) else {
        C.skipped_unnamed.fetch_add(1, Relaxed);
        return;
    };
    C.looked.fetch_add(1, Relaxed);
    if crate::target::has(res as This) {
        C.skipped_made.fetch_add(1, Relaxed);
        return;
    }
    let Some(_held) = CLAIMS.try_claim(res) else {
        C.skipped_claimed.fetch_add(1, Relaxed);
        return;
    };
    // Claimed: a release of `res` now waits for this make (`prep::dying`), up to a bound. Pinned: past it, `res` is
    // still not freed. The pin goes before the claim, so the release that waited frees it itself.
    let named = crate::descriptor::record_at(slot).and_then(crate::descriptor::live::pinned_view_of_record);
    let Some((View::Shader(now, _), _, Some(pin))) = named else {
        C.skipped_other.fetch_add(1, Relaxed);
        return;
    };
    if now != res || crate::target::has(res as This) {
        C.skipped_other.fetch_add(1, Relaxed);
        return;
    }
    let Some(recorder) = crate::record::shared().filter(|_| !pin.desc().gpu_writable()) else {
        C.skipped_gpu_written.fetch_add(1, Relaxed);
        return;
    };
    let Some(before) = fingerprint(res as This) else {
        C.skipped_no_span.fetch_add(1, Relaxed);
        return;
    };
    let started = Instant::now();
    let made = super::super::sampled::make(recorder.device(), res as This, 0, Plane::Default, 0, ViewShape::PLAIN);
    if made.is_some() && crate::target::made_from_memory(res as This) {
        let mut book = PREPARED.lock();
        let map = book.get_or_insert_with(Default::default);
        map.insert(res, before);
        PREPARED_N.store(map.len(), Relaxed);
        drop(book);
        count(&C.made, &C.made_us, started);
    } else {
        C.failed.fetch_add(1, Relaxed);
    }
}
