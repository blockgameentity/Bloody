//! The `tex-prep-N` workers of `prep`: the queue of descriptor slots written
//! into the shader-visible heap, and making their committed textures' images.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Once;
use std::time::Instant;

use victory_core::ab::live::Live;
use victory_vulkan::view_shape::ViewShape;

use super::queue::{Queue, Worker};
use super::{CLAIMS, PREPARED, PREPARED_N, enabled, fingerprint, place_of};
use crate::descriptor::View;
use crate::object::This;
use crate::pipeline::hook_switch::{Switch, TEX_PREP_SMOOTH};
use crate::target::Plane;

/// `tex_prep.*` in `counters-*.json`.
pub(in crate::target) struct Counters {
    pub(in crate::target) queued: crate::sharded::Sharded,
    /// Writes that woke a worker.
    pub(in crate::target) wakes: crate::sharded::Sharded,
    pub(in crate::target) dropped: AtomicU64,
    /// Set aside instead of dropped (`VICTORY_TEX_PREP_SMOOTH`).
    pub(in crate::target) spilled: AtomicU64,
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
    queued: crate::sharded::Sharded::new(),
    wakes: crate::sharded::Sharded::new(),
    dropped: ZERO,
    spilled: ZERO,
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
        ("dropped", &c.dropped),
        ("spilled", &c.spilled),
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
    for (name, v) in [("queued", &c.queued), ("wakes", &c.wakes), ("prefiltered", &c.prefiltered)] {
        out.push((format!("tex_prep.{name}"), v.get()));
    }
    out.push(("tex_prep.queue_now".to_owned(), QUEUE.len() as u64));
    crate::phys::ahead::fields(out);
}

/// Slots kept: a publish stamps what was written since the last one, a few
/// thousand at a burst; older ones are stamped (inline) before a worker could
/// help.
const CAP: usize = 8192;
static QUEUE: Queue = Queue::new(CAP);
/// `VICTORY_TEX_PREP_LINGER`: a write need not wake a worker while one keeps looking ([`super::queue`]).
pub(super) static LINGER: Switch = Switch::new("VICTORY_TEX_PREP_LINGER").flippable(Live::TexPrepLinger);

/// `count` descriptors were written at `at` (`step` bytes apart) in the
/// shader-visible heap: their committed textures are made ahead if they need
/// an image.
pub(crate) fn wrote(at: u64, count: u32, step: u64) {
    if !enabled() || step == 0 || count == 0 {
        return;
    }
    start();
    let smooth = TEX_PREP_SMOOTH.on();
    // The slots past `CAP` of one write were left out, uncounted.
    let n = if smooth { u64::from(count) } else { (count as usize).min(CAP) as u64 };
    // Most slots written name no texture (constants, placed views, samplers: `names` says `None` to each,
    // 2.2M of 3.25M queued in w148). Those are left out here, from the record the hook just wrote, and the
    // rest go in under one lock a call. `VICTORY_TEX_PREP_FILTER=0`: every slot, one lock acquisition each.
    let filter = prefilter_enabled();
    let mut kept = [0u64; 64];
    let mut have = 0;
    let (mut queued, mut dropped, mut unwatched) = (0, 0, false);
    let mut flush = |slots: &[u64]| {
        if slots.is_empty() {
            return;
        }
        let (gone, asleep) = if smooth { QUEUE.put_all(slots) } else { QUEUE.put(slots) };
        dropped += gone;
        unwatched = asleep;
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
        C.queued.add(queued);
        if dropped != 0 {
            if smooth { &C.spilled } else { &C.dropped }.fetch_add(dropped, Relaxed);
        }
        if unwatched || !LINGER.on() {
            C.wakes.add(1);
            QUEUE.wake();
        }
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
        crate::target::gpu_detile::ready::start();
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
    let mut me = QUEUE.worker();
    let mut done = 0u64;
    loop {
        let slot = QUEUE.take(&mut me, || LINGER.on());
        look(slot, &mut me);
        done = done.wrapping_add(1);
        if done.is_multiple_of(64) && victory_core::slim::host_trim_v2() && victory_core::arena::trim_thread_due() {
            victory_core::arena::trim_thread_v2();
        }
    }
}

fn names(slot: u64) -> Option<usize> {
    match crate::descriptor::view(slot) {
        Some(View::Shader(res, _)) if res != 0 => Some(res),
        _ => None,
    }
}

/// Imports the chunks under the texture `slot` names, unclaimed: the import reads the backing, which it keeps, not the
/// title's address, so a release meanwhile takes nothing from under it.
fn import_ahead(slot: u64, me: &mut Worker<'_>) {
    let named = crate::descriptor::record_at(slot).and_then(crate::descriptor::live::pinned_view_of_record);
    let Some((_, _, Some(pin))) = named else { return };
    if pin.desc().gpu_writable() {
        return;
    }
    if let Some((at, len)) = pin.texture_memory().and_then(|(ptr, desc)| place_of(ptr, &desc)) {
        crate::phys::ahead::warm(at, len, || QUEUE.hand_over(me));
    }
}

fn look(slot: u64, me: &mut Worker<'_>) {
    let Some(res) = names(slot) else {
        C.skipped_unnamed.fetch_add(1, Relaxed);
        return;
    };
    C.looked.fetch_add(1, Relaxed);
    if crate::target::has(res as This) {
        C.skipped_made.fetch_add(1, Relaxed);
        return;
    }
    if TEX_PREP_SMOOTH.on() {
        import_ahead(slot, me);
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
    // Hashing and making take milliseconds.
    QUEUE.hand_over(me);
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
