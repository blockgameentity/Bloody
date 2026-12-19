//! Stamp-time tile lookups: the publish generation thread caches validate against, a batched
//! fast-hit counter, and the span lookup (with lazy promotion) that `import_cache` asks.

use std::sync::atomic::{AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};

use victory_devmem::GRANULE;

use super::{FAST_HITS, MAX_ENSURE_SPAN, PUBLISHED, batch, enabled, fast, promote, promotion_off, written};

static TILES_GEN: AtomicU64 = AtomicU64::new(0);
thread_local! {
    static FAST_HIT_BATCH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Even while no snapshot is being published; bumped twice per `publish()`.
#[inline]
pub(crate) fn generation() -> u64 {
    TILES_GEN.load(Acquire)
}

#[inline]
fn record_fast_hit() {
    let n = FAST_HIT_BATCH.get() + 1;
    if n < 256 {
        FAST_HIT_BATCH.set(n);
    } else {
        FAST_HIT_BATCH.set(0);
        FAST_HITS.fetch_add(u64::from(n), Relaxed);
    }
}

/// Odd while a snapshot is being published (cached spans are then not trusted).
pub(super) fn begin_publish() {
    TILES_GEN.fetch_add(1, AcqRel);
}

pub(super) fn end_publish() {
    TILES_GEN.fetch_add(1, Release);
}

/// True when the per-thread negative cache says `[address, address + want)` is not promotable now.
fn skip_cached(address: u64, want: u64) -> bool {
    if !fast::fast_enabled() {
        return false;
    }
    let start_page = address & !(GRANULE - 1);
    let end_page = address.saturating_add(want.min(MAX_ENSURE_SPAN)).saturating_add(GRANULE - 1) & !(GRANULE - 1);
    fast::skip_cache_hit(start_page, end_page)
}

/// Records one fast tile BDA hit into this thread's local batch.
#[inline]
pub(crate) fn count_fast_hit() {
    record_fast_hit();
}

/// Requests async promotion for a known host-resident span without touching `PUBLISHED`.
#[inline]
pub(crate) fn maybe_request_promote(address: u64, byte_size: u64) {
    if (byte_size == 0 && !written::allowed()) || promotion_off() || !promote::enabled() {
        return;
    }
    let want = byte_size.max(1);
    if skip_cached(address, want) {
        return;
    }
    promote::request(address, want);
}

/// Single-lookup tile span `(lo, end, base_device)` covering `[address, address + byte_size)`.
pub(crate) fn stamp_device_span(address: u64, byte_size: u64) -> Option<(u64, u64, u64)> {
    if !enabled() || (byte_size == 0 && !written::allowed()) {
        return None;
    }
    let want = byte_size.max(1);
    let snap = PUBLISHED.load();
    if let Some(span) = snap.device_span(address, want) {
        record_fast_hit();
        return Some(span);
    }
    drop(snap);
    if skip_cached(address, want) {
        return None;
    }
    if promotion_off() {
        return None;
    }
    if promote::enabled() {
        promote::request(address, want);
        return None;
    }
    batch::ensure_span(address, want);
    let snap = PUBLISHED.load();
    snap.device_span(address, want)
}

/// Fast-path BDA lookup + lazy promotion for `[address, address + byte_size)` across any eligible
/// `< 512 GiB` physical run. Returns `Some` only when the entire requested span is covered.
pub(crate) fn stamp_device_address(address: u64, byte_size: u64) -> Option<u64> {
    stamp_device_span(address, byte_size).map(|(lo, _, base_dev)| base_dev + (address - lo))
}

