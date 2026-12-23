//! Light heap publishes (`VICTORY_HEAP_LIGHT_PUBLISH`, default on, `=0` = the old serial publish).
//!
//! w144-ab: a heap-sized import (`0xf4700000`, 185 MB) is retired and replaced 26-43 times a run (a coalesced
//! import, a tile demotion: `on_import_retired` zeroes `FAST_DEV_ADDR`). With the address 0, every [`super::word`]
//! caller (the record thread and the five Subrender job threads, once per draw/dispatch) fell into
//! `publish_once(true)`, which takes `PUBLISH`, and the worker held `PUBLISH` through gather, import *and the whole
//! stamp phase* (`stamp_jobs`: thousands of slots on `heap-scan-N`), setting `FAST_DEV_ADDR` only at its very end. One
//! heap-scan job that blocked for seconds (w144 side 4: `heap-scan-2` 7.08 s of wall on 16 ms of CPU a frame) held the
//! publish, so the title's job threads queued behind it and `title-main` waited 10.2 s (side 1: 11.8 s). `PUBLISH` is
//! not in `lock.*`, so the wait never showed in a counter.
//!
//! The device address of the heap is known as soon as the import is made; the stamps of the slots are not needed to
//! hand it out (in the steady state `word` already returns the cached address while the worker stamps what the
//! title wrote since). So, once the first publish has stamped the whole heap:
//!
//! - the worker publishes the address right after its import and gather (end of phase 1) and releases `PUBLISH`
//!   before the stamp phase, so a stuck stamp job holds nothing the title waits for;
//! - a title thread that finds the address 0 ([`publish_light`]) imports the heap if the worker has not yet,
//!   publishes the address, wakes the worker and returns, without gathering or stamping anything. A slot whose
//!   buffer's import was retired is restamped by `heap_stamp::flush_urgent_ready`, which every caller runs first, or, if that
//!   would wait, before the submission that reads it (`heap_urgent`).
//!
//! The first publish stays serial (the title never sees an unstamped heap), and `=0` keeps the old behaviour.

use super::*;

static PUBLISHED_ONCE: AtomicBool = AtomicBool::new(false);
static LIGHT_CALLER: AtomicU64 = AtomicU64::new(0);
static EARLY: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Tests and benches: `Some(on)` overrides the switch on this thread.
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

static ENABLED: AtomicU8 = AtomicU8::new(0);

#[cold]
fn init_enabled() -> bool {
    let on = std::env::var_os("VICTORY_HEAP_LIGHT_PUBLISH").is_none_or(|v| v != "0");
    ENABLED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    match ENABLED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(),
    }
}

/// The light path applies: on, and the first publish stamped the heap.
pub(super) fn active() -> bool {
    enabled() && PUBLISHED_ONCE.load(Ordering::Acquire)
}

/// Called when a publish stored the heap's device address at its end.
pub(super) fn mark_published() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    PUBLISHED_ONCE.store(true, Ordering::Release);
}

/// Tests: the first publish has not happened.
#[cfg(test)]
pub(super) fn reset() {
    PUBLISHED_ONCE.store(false, Ordering::Release);
}

#[cfg(test)]
pub(super) fn test_mark(on: bool) {
    PUBLISHED_ONCE.store(on, Ordering::Release);
}

/// The worker, before its stamp phase: publishes the address and gives `PUBLISH` back. `serial` is the guard
/// of [`super::publish_once`]; only the worker (`allow_cached == false`) lets go of it.
pub(super) fn early(serial: &mut Option<parking_lot::MutexGuard<'static, ()>>, start: u64, allow_cached: bool) {
    if allow_cached || !active() || !fast_scan() {
        return;
    }
    let dev = crate::resource::device_address_of(start);
    if dev == 0 {
        return;
    }
    FAST_NEXT_SWEEP_MS.store(fast_now_ms().saturating_add(SWEEP_INTERVAL.as_millis() as u64), Ordering::Relaxed);
    FAST_DEV_ADDR.store(dev, Ordering::Release);
    EARLY.fetch_add(1, Ordering::Relaxed);
    *serial = None;
}

/// A title thread that found the heap's address 0: the import and the address, no stamping.
pub(super) fn publish_light() -> Option<(u32, u64)> {
    heap_stamp::flush_urgent_ready();
    let _serial = PUBLISH.lock();
    let dev = FAST_DEV_ADDR.load(Ordering::Acquire);
    if dev != 0 {
        return Some((RESOURCE_HEAP_SLOT, dev));
    }
    let mut tried_import_for: Option<(u64, u32)> = None;
    let start = loop {
        let heap = HEAP_LOCK.lock(&HEAP);
        if heap.start == 0 || heap.count == 0 {
            return None;
        }
        let already = IMPORTED_START.load(Ordering::Acquire) == heap.start
            && IMPORTED_COUNT.load(Ordering::Acquire) == heap.count;
        let key = (heap.start, heap.count);
        if !already && tried_import_for != Some(key) {
            let step = heap.step;
            let epoch = *IMPORT_EPOCH_LOCK.lock();
            drop(heap);
            tried_import_for = Some(key);
            let _ = ensure_imported(key.0, key.1, step, epoch);
            continue;
        }
        break heap.start;
    };
    let dev = crate::resource::device_address_of(start);
    LIGHT_CALLER.fetch_add(1, Ordering::Relaxed);
    if dev != 0 {
        FAST_NEEDS_WORK.store(true, Ordering::Release);
        FAST_NEXT_SWEEP_MS.store(fast_now_ms(), Ordering::Relaxed);
        FAST_DEV_ADDR.store(dev, Ordering::Release);
        worker_wake();
    }
    Some((RESOURCE_HEAP_SLOT, dev))
}

/// The `info` line of a publish (the first four, every power of two, and any that took 20 ms).
pub(super) fn log_publish(began: std::time::Instant, f: [u64; 8]) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() || began.elapsed().as_millis() >= 20 {
        let [count, looked, stamped, jobs, owed, deferred, gather_us, imported] = f;
        let imported = imported != 0;
        tracing::info!(
            n, count, looked, stamped, jobs, owed, deferred, us = began.elapsed().as_micros() as u64, gather_us, imported,
            "the resource heap's descriptors stamped"
        );
    }
}

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("heap_light.early".into(), EARLY.load(Ordering::Relaxed)));
    out.push(("heap_light.caller".into(), LIGHT_CALLER.load(Ordering::Relaxed)));
}
