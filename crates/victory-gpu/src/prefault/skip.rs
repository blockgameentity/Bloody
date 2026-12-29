//! Leave out of the prefault what a live import already covers (`VICTORY_PREFAULT_SKIP_LIVE`, default on, `=0` old).
//!
//! An import that grows or swallows another one (`resource`'s `span_grow`, `stamp_fill`) pins ranges that are
//! pinned right now: w245 `import.phase.reimported_bytes` 1.54 GB of 4.15 GB. A pinned page is there, so
//! populating it again only walks its PTEs (~30 us/MiB on a fresh machine, against ~600 us/MiB for a first touch),
//! taking `mmap_lock` once a slice. **The saving is that walk and those lock turns, not the first touches.**
//!
//! Skipping is never unsafe: the populate only shortens the driver's pin, which faults in whatever is missing.
//! A range the table holds through another mapping (a `phys` chunk window) may lack PTEs at the title's address;
//! the pin then makes them (~80 us/MiB, the page itself being resident).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static CALLS: AtomicU64 = AtomicU64::new(0);
static WHOLE: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("VICTORY_PREFAULT_SKIP_LIVE").ok().as_deref(), Some("0" | "off")))
}

pub(super) fn fields() -> [(&'static str, u64); 3] {
    [
        ("import.prefault_skip_calls", CALLS.load(Relaxed)),
        ("import.prefault_skip_whole", WHOLE.load(Relaxed)),
        ("import.prefault_skip_bytes", BYTES.load(Relaxed)),
    ]
}

/// The parts of `base..end` outside `covered` (sorted by start, not overlapping).
pub(super) fn gaps(base: u64, end: u64, covered: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    gaps_into(base, end, covered, &mut out);
    out
}

/// Fills `out` with the parts of `base..end` outside `covered` (sorted by start, not overlapping).
pub(super) fn gaps_into(base: u64, end: u64, covered: &[(u64, u64)], out: &mut Vec<(u64, u64)>) {
    out.clear();
    let mut at = base;
    for &(start, stop) in covered {
        if start > at {
            out.push((at, start.min(end)));
        }
        at = at.max(stop);
        if at >= end {
            return;
        }
    }
    if at < end {
        out.push((at, end));
    }
}

/// Counts bytes skipped for `base..base+len` given uncovered `out`.
pub(super) fn record_skipped(len: u64, out: &[(u64, u64)]) {
    let skipped = len - out.iter().map(|&(a, b)| b - a).sum::<u64>();
    if skipped > 0 {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(skipped, Relaxed);
        if out.is_empty() {
            WHOLE.fetch_add(1, Relaxed);
        }
    }
}

/// The parts of `[base, base + len)` to populate, counting what is left out.
pub(super) fn plan(base: u64, len: u64, covered: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let out = gaps(base, base + len, covered);
    record_skipped(len, &out);
    out
}
