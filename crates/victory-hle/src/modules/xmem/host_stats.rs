//! The writers of the address-space lock that the title's physical-page calls make, counted
//! (`xmem.mmap.*` in `counters-*.json`).
//!
//! w215 (`docs/status/mmap-lock-r2-2026-12-20.md`): the title's own threads slept 12 times for ~2.0 s in
//! `vm_mmap_pgoff` (and once 0.9 s in `vma_prepare`), but nothing counted how many `mmap`s those calls
//! make or how long each waits. Each `host_linux` mapping call is timed here: calls, wall microseconds,
//! the longest, the calls over 5 ms, and the pages mapped. `window` is a `PageWindow`'s reservation plus
//! its runs (the DirectStorage decoders), `map_shared` / `map_zero` / `map_none` the title's own
//! `XMemMapPhysicalPages*`. `VICTORY_XMEM_MMAP_STATS=0` leaves the clocks out.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Shared,
    Zero,
    None,
    #[allow(dead_code)]
    Window,
    /// `PROCMAP_QUERY` asks (the no-op and in-place-zero checks).
    Probe,
    /// `MADV_DONTNEED` standing in for a zero `mmap`.
    ZeroInPlace,
}

impl Kind {
    /// The census tag of the call (`VICTORY_MMAP_CENSUS`).
    fn op(self) -> victory_core::mmap_census::Op {
        use victory_core::mmap_census::Op;
        match self {
            Kind::Shared => Op::XmemMap,
            Kind::Zero | Kind::ZeroInPlace => Op::XmemZero,
            Kind::None => Op::XmemUnmap,
            Kind::Window => Op::XmemWindow,
            Kind::Probe => Op::XmemProbe,
        }
    }
}

const NAMES: [&str; 6] = ["map_shared", "map_zero", "map_none", "window", "probe", "zero_madvise"];

struct Cells {
    calls: AtomicU64,
    us: AtomicU64,
    max_us: AtomicU64,
    over_5ms: AtomicU64,
    pages: AtomicU64,
}

impl Cells {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
            over_5ms: AtomicU64::new(0),
            pages: AtomicU64::new(0),
        }
    }
}
static CELLS: [Cells; 6] = [const { Cells::new() }; 6];

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("VICTORY_XMEM_MMAP_STATS").is_ok_and(|v| v.trim() == "0");
        if on {
            victory_gpu::counters::register_provider(fields);
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    static TEST_CALLS: [std::cell::Cell<u64>; 6] = const { [const { std::cell::Cell::new(0) }; 6] };
}

#[cfg(test)]
pub(super) fn thread_calls(kind: Kind) -> u64 {
    TEST_CALLS.with(|cells| cells[kind as usize].get())
}

/// Runs `f` (a call that maps `pages` pages) and counts it under `kind`.
pub(super) fn timed<T>(kind: Kind, pages: usize, f: impl FnOnce() -> T) -> T {
    #[cfg(test)]
    TEST_CALLS.with(|cells| {
        let c = &cells[kind as usize];
        c.set(c.get() + 1);
    });
    let _census = victory_core::mmap_census::enter_if_none(kind.op());
    if !on() {
        return f();
    }
    let t = Instant::now();
    let out = f();
    let us = t.elapsed().as_micros() as u64;
    let c = &CELLS[kind as usize];
    c.calls.fetch_add(1, Relaxed);
    c.us.fetch_add(us, Relaxed);
    c.max_us.fetch_max(us, Relaxed);
    c.pages.fetch_add(pages as u64, Relaxed);
    if us > 5_000 {
        c.over_5ms.fetch_add(1, Relaxed);
    }
    out
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, c) in NAMES.iter().zip(&CELLS) {
        for (k, v) in [("calls", &c.calls), ("us", &c.us), ("max_us", &c.max_us), ("over_5ms", &c.over_5ms), ("pages", &c.pages)] {
            out.push((format!("xmem.mmap.{name}.{k}"), v.load(Relaxed)));
        }
    }
}
