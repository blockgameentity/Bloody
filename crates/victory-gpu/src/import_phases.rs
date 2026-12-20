//! Where one host-pointer import spends its time (`import.phase.*` in `counters-*.json`).
//!
//! w215 (`docs/status/mmap-lock-r2-2026-12-20.md`): `t.import_vulkan.all` was 3,257 imports, 11.0 s, p50 1.4 ms,
//! max 209 ms, but that timer wraps all of `resource::import_host_memory`: the `vram_tiles` pin and demotion
//! (`REG`, mprotects), the `MADV_POPULATE_WRITE` prefault, and `vkAllocateMemory` (the driver's page pin, a
//! read of `mmap_lock` for the whole range). Only the last is the long reader a queued writer waits for.
//! These cells split them, with the bytes of each phase and the count of imports over 5 / 20 ms:
//! `pin_us` (pin + demote), `prefault_us`, `alloc_us` (+ `alloc_max_us`), `bytes`, `alloc_over_5ms`,
//! `alloc_over_20ms`, `reimported_bytes` (bytes of a new import that another import held already: the same
//! pages pinned twice), and `alloc_us_big` (time in imports of 32 MiB or more) against `bytes_big`.
//! `VICTORY_IMPORT_PHASES=0` leaves the clocks out (the import is then exactly as before).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

static PIN_US: AtomicU64 = AtomicU64::new(0);
static PREFAULT_US: AtomicU64 = AtomicU64::new(0);
static ALLOC_US: AtomicU64 = AtomicU64::new(0);
static ALLOC_MAX_US: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static COUNT: AtomicU64 = AtomicU64::new(0);
static OVER_5MS: AtomicU64 = AtomicU64::new(0);
static OVER_20MS: AtomicU64 = AtomicU64::new(0);
static ALLOC_US_BIG: AtomicU64 = AtomicU64::new(0);
static BYTES_BIG: AtomicU64 = AtomicU64::new(0);
static COUNT_BIG: AtomicU64 = AtomicU64::new(0);
static REIMPORTED: AtomicU64 = AtomicU64::new(0);

/// Imports of at least this many bytes count as big.
const BIG: u64 = 32 << 20;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("VICTORY_IMPORT_PHASES").is_ok_and(|v| v.trim() == "0");
        if on {
            crate::counters::register_provider(fields);
        }
        on
    })
}

/// A started clock, or `None` with the phases off.
pub(crate) fn start() -> Option<Instant> {
    enabled().then(Instant::now)
}

fn us(t: Option<Instant>) -> u64 {
    t.map_or(0, |t| t.elapsed().as_micros() as u64)
}

pub(crate) fn pinned(t: Option<Instant>) {
    PIN_US.fetch_add(us(t), Relaxed);
}

pub(crate) fn prefaulted(t: Option<Instant>) {
    PREFAULT_US.fetch_add(us(t), Relaxed);
}

/// The driver's allocation (the page pin) of `bytes` took since `t`.
pub(crate) fn allocated(t: Option<Instant>, bytes: u64) {
    if t.is_none() {
        return;
    }
    let took = us(t);
    ALLOC_US.fetch_add(took, Relaxed);
    ALLOC_MAX_US.fetch_max(took, Relaxed);
    BYTES.fetch_add(bytes, Relaxed);
    COUNT.fetch_add(1, Relaxed);
    if took > 5_000 {
        OVER_5MS.fetch_add(1, Relaxed);
    }
    if took > 20_000 {
        OVER_20MS.fetch_add(1, Relaxed);
    }
    if bytes >= BIG {
        ALLOC_US_BIG.fetch_add(took, Relaxed);
        BYTES_BIG.fetch_add(bytes, Relaxed);
        COUNT_BIG.fetch_add(1, Relaxed);
    }
}

/// A new import of `bytes` lies over ranges another import already holds (each of those pages is pinned again).
pub(crate) fn reimported(bytes: u64) {
    if bytes > 0 && enabled() {
        REIMPORTED.fetch_add(bytes, Relaxed);
    }
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (n, v) in [
        ("pin_us", &PIN_US),
        ("prefault_us", &PREFAULT_US),
        ("alloc_us", &ALLOC_US),
        ("alloc_max_us", &ALLOC_MAX_US),
        ("bytes", &BYTES),
        ("count", &COUNT),
        ("alloc_over_5ms", &OVER_5MS),
        ("alloc_over_20ms", &OVER_20MS),
        ("alloc_us_big", &ALLOC_US_BIG),
        ("bytes_big", &BYTES_BIG),
        ("count_big", &COUNT_BIG),
        ("reimported_bytes", &REIMPORTED),
    ] {
        out.push((format!("import.phase.{n}"), v.load(Relaxed)));
    }
}
