//! `t.ch.*`: where the compute dispatch hook chain spends its time, by phase (`VICTORY_CH_PHASES`, `=0` off, `=all` every call).
//!
//! The chain is `compute_hooks::run`: the audit, the device-memory ledger (direct `Dispatch` only), `taint::on_dispatch` (the table
//! walks, the tile / shadow notes, the book lookup, the drop path or the clear path), the placement census and the skin alloc watch. It
//! runs for every direct `Dispatch` (`list_record.dispatch`) and every indirect dispatch kind (`t.ei.compute_hooks`, 36 % of
//! `execute_indirect`, ~8 us a call live). One call in [`SAMPLE`] per thread is timed phase by phase (`mark` charges the time since the
//! previous mark to the phase it names); `count` and `sum_us` are scaled by [`SAMPLE`], `max_us` is the largest sampled segment.
//!
//! Rows (`t.ch.<name>.{count,sum_us,max_us}`), in the chain's order: `audit`, `devmem`, `walk_roots` (`taint::roots`: the table walk),
//! `walk_extra` (`extra_compute_uavs`: slots past 16), `ledger`, `shadow` (`scratch::note` + `note_ranges`), `written` (tile demotion
//! notes), `book` (the book lock: drop lookup, `any`, `clears`), `dropped` (the drop path), `clear` (a ready dispatch's clear / keep
//! path), `handoff`, `placement`, `skin`, and `total` (the whole call: read `sum_us / count` as the live ns per call).
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// One call in this many is timed phase by phase.
pub(crate) const SAMPLE: u32 = 16;
/// Sampled calls a thread batches before adding them to the shared rows.
const FLUSH_EVERY: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Phase {
    Audit,
    Devmem,
    WalkRoots,
    WalkExtra,
    Ledger,
    Shadow,
    Written,
    Book,
    Dropped,
    Clear,
    Handoff,
    Placement,
    Skin,
    Total,
}

const PHASES: usize = 14;
const NAMES: [&str; PHASES] = [
    "audit", "devmem", "walk_roots", "walk_extra", "ledger", "shadow", "written", "book", "dropped", "clear", "handoff", "placement", "skin",
    "total",
];

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Mode {
    Off = 1,
    Sampled = 2,
    All = 3,
}

static MODE: AtomicU8 = AtomicU8::new(0);

#[cold]
fn init_mode() -> Mode {
    let m = match std::env::var("VICTORY_CH_PHASES").ok().as_deref().map(str::trim) {
        Some("0" | "off" | "false" | "no") => Mode::Off,
        Some("all") => Mode::All,
        _ => Mode::Sampled,
    };
    MODE.store(m as u8, Relaxed);
    m
}

#[inline]
fn mode() -> Mode {
    match MODE.load(Relaxed) {
        1 => Mode::Off,
        2 => Mode::Sampled,
        3 => Mode::All,
        _ => init_mode(),
    }
}

#[derive(Default)]
struct Row {
    count: AtomicU64,
    sum_ns: AtomicU64,
    max_ns: AtomicU64,
}

fn shared() -> &'static [Row; PHASES] {
    static S: OnceLock<[Row; PHASES]> = OnceLock::new();
    S.get_or_init(|| {
        crate::counters::register_provider(fields);
        Default::default()
    })
}

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, r) in NAMES.iter().zip(shared()) {
        out.push((format!("t.ch.{name}.count"), r.count.load(Relaxed)));
        out.push((format!("t.ch.{name}.sum_us"), r.sum_ns.load(Relaxed) / 1000));
        out.push((format!("t.ch.{name}.max_us"), r.max_ns.load(Relaxed) / 1000));
    }
}

struct Local {
    n: Cell<u32>,
    sampled: Cell<bool>,
    batched: Cell<u32>,
    last: Cell<Option<Instant>>,
    count: [Cell<u64>; PHASES],
    sum_ns: [Cell<u64>; PHASES],
    max_ns: [Cell<u64>; PHASES],
}

impl Local {
    const fn new() -> Self {
        Self {
            n: Cell::new(0),
            sampled: Cell::new(false),
            batched: Cell::new(0),
            last: Cell::new(None),
            count: [const { Cell::new(0) }; PHASES],
            sum_ns: [const { Cell::new(0) }; PHASES],
            max_ns: [const { Cell::new(0) }; PHASES],
        }
    }

    fn charge(&self, phase: Phase, ns: u64) {
        let i = phase as usize;
        self.count[i].set(self.count[i].get() + 1);
        self.sum_ns[i].set(self.sum_ns[i].get() + ns);
        if ns > self.max_ns[i].get() {
            self.max_ns[i].set(ns);
        }
    }

    fn flush(&self, weight: u64) {
        for (i, r) in shared().iter().enumerate() {
            let c = self.count[i].replace(0);
            if c != 0 {
                r.count.fetch_add(c * weight, Relaxed);
                r.sum_ns.fetch_add(self.sum_ns[i].replace(0) * weight, Relaxed);
                r.max_ns.fetch_max(self.max_ns[i].replace(0), Relaxed);
            }
        }
        self.batched.set(0);
    }
}

thread_local! {
    static LOCAL: Local = const { Local::new() };
}

/// Adds this thread's batch to the shared rows now (a bench ends its threads with it).
#[cfg(test)]
pub(crate) fn flush_local() {
    let weight = if mode() == Mode::All { 1 } else { u64::from(SAMPLE) };
    let _ = LOCAL.try_with(|l| l.flush(weight));
}

/// The shared rows as `(name, sum_us, count)`.
#[cfg(test)]
pub(crate) fn snapshot() -> Vec<(&'static str, u64, u64)> {
    NAMES.iter().zip(shared()).map(|(n, r)| (*n, r.sum_ns.load(Relaxed), r.count.load(Relaxed))).collect()
}

/// One hook chain call, timed until the guard drops.
pub(crate) struct Call {
    began: Option<Instant>,
}

/// Starts one call (nothing at all under `VICTORY_CH_PHASES=0`; a thread-local bump on an unsampled call).
#[inline]
pub(crate) fn begin() -> Call {
    let mode = mode();
    if mode == Mode::Off {
        return Call { began: None };
    }
    LOCAL.with(|l| {
        let n = l.n.get().wrapping_add(1);
        l.n.set(n);
        if mode == Mode::All || n % SAMPLE == 0 {
            let now = Instant::now();
            l.sampled.set(true);
            l.last.set(Some(now));
            Call { began: Some(now) }
        } else {
            if l.sampled.get() {
                l.sampled.set(false);
            }
            Call { began: None }
        }
    })
}

/// Charges the time since the previous mark (or the start of the call) to `phase`, on a sampled call.
#[inline]
pub(crate) fn mark(phase: Phase) {
    if mode() == Mode::Off {
        return;
    }
    let _ = LOCAL.try_with(|l| {
        if !l.sampled.get() {
            return;
        }
        let now = Instant::now();
        if let Some(prev) = l.last.replace(Some(now)) {
            l.charge(phase, now.saturating_duration_since(prev).as_nanos() as u64);
        }
    });
}

impl Drop for Call {
    fn drop(&mut self) {
        let Some(began) = self.began else { return };
        let ns = began.elapsed().as_nanos() as u64;
        let weight = if mode() == Mode::All { 1 } else { u64::from(SAMPLE) };
        let _ = LOCAL.try_with(|l| {
            l.sampled.set(false);
            l.last.set(None);
            l.charge(Phase::Total, ns);
            let b = l.batched.get() + 1;
            l.batched.set(b);
            if b >= FLUSH_EVERY {
                l.flush(weight);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sampled_call_charges_its_marks_and_a_total() {
        std::thread::spawn(|| {
            for _ in 0..SAMPLE * 3 {
                let _c = begin();
                mark(Phase::Audit);
                mark(Phase::Skin);
            }
            LOCAL.with(|l| {
                let t = l.count[Phase::Total as usize].get();
                assert_eq!(t, 3, "one call in {SAMPLE} is timed");
                assert_eq!(l.count[Phase::Audit as usize].get(), 3);
                assert_eq!(l.count[Phase::Skin as usize].get(), 3);
                assert_eq!(l.count[Phase::Book as usize].get(), 0);
                l.flush(u64::from(SAMPLE));
            });
        })
        .join()
        .unwrap();
        assert!(shared()[Phase::Total as usize].count.load(Relaxed) >= 3 * u64::from(SAMPLE));
    }
}
