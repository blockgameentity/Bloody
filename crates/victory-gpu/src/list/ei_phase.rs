//! `t.ei.*`: where the title's `ExecuteIndirect` hook spends its time, by phase (`VICTORY_EI_PHASES`).
//!
//! w218 (`list_record.execute_indirect` 9.9 ms/frame on the critical path, ~3,900 calls a frame over five job threads, 11 stalls of
//! 0.9 s and 4 of 0.7 s in `__futex_wait`): the critical-path trace names the hook, never what inside it. Nothing timed the hook's
//! own steps, and its locks (the taint book, the mirror map, `REG`) had no wait timer.
//!
//! * `t.ei.hook.{calls,sum_us,max_us,over_1ms,over_10ms,over_100ms}`: **every** call, two clock reads, batched in the thread and
//!   added to the shared row every 256 calls. `over_*` count calls longer than 1 / 10 / 100 ms: the stalls.
//! * `t.ei.<phase>.{count,sum_us,max_us,over_1ms}`: one call in [`SAMPLE`] per thread is timed phase by phase (`mark` charges the time
//!   since the previous mark to the phase it names); `count` and `sum_us` are scaled by [`SAMPLE`], `max_us` is the largest sampled
//!   segment. `VICTORY_EI_PHASES=all` times every call (a clock per mark: a diagnostic), `=0` turns all of it off.
//!
//! The phases, in the hook's order: `sig` (signature layout, argument and count buffer addresses), `notes` (written / indirect-argument
//! page notes), `stats` (`indirect_stats::note`), `compute_hooks` (audit, taint, placement, skin hooks of a dispatch kind, the texture
//! trace of a draw kind), `skip` (`taint::skip_indirect` and `skip_draw`), `keep_whole`, `spans` (`device_span_for` of the arguments and
//! the count), `flush` (`flush_roots`), `record` (the dispatch hint and the stream command), `after` (everything past the record).
//!
//! `flush` is cut into four more rows, charged by marks inside `flush_roots` (the remainder, after the last of them, stays in `flush`):
//! `flush_lists` (urgent heap flush, the list's shard lock, the due owed stamps, the roots snapshot: up to the end of `owed::pay`),
//! `flush_words` (`device_words`: root addresses, stamps, heap index), `flush_slice` (`write_compute_parameters` / `write_parameters`:
//! claiming a ring slice, which can wait for the GPU, and writing it), `flush_bind` (the carry note, the push-descriptor command and the
//! per-list record). w219: `flush` 11.7 s with a tail to 84 ms and no phase named inside it; a run with these rows names it.
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// One call in this many is timed phase by phase.
pub(crate) const SAMPLE: u32 = 16;
/// Calls between two additions of a thread's batch to the shared rows.
const FLUSH_EVERY: u32 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Phase {
    Sig,
    Notes,
    Stats,
    ComputeHooks,
    Skip,
    KeepWhole,
    Spans,
    Flush,
    Record,
    After,
    /// Inside `flush`: `flush_roots` up to the publish (urgent heap restamps, the list's entry, owed tables).
    FlushLists,
    /// Inside `flush`: the root words of the slice (`device_words`).
    FlushWords,
    /// Inside `flush`: the slice written into the ring (`write_slice`, claim, carry, entry update).
    FlushSlice,
    /// Inside `flush`: the bind command built and recorded.
    FlushBind,
}

const PHASES: usize = 14;
const NAMES: [&str; PHASES] = [
    "sig", "notes", "stats", "compute_hooks", "skip", "keep_whole", "spans", "flush", "record", "after",
    "flush_lists", "flush_words", "flush_slice", "flush_bind",
];

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Mode {
    Off = 1,
    Sampled = 2,
    All = 3,
}

/// Encodes `VICTORY_EI_PHASES` while distinguishing unset default (`2`) from explicit modes
/// so `VICTORY_HOOKS_SLIM_V2=1` defaults `ei_phase` to `Off` without overriding explicit requests.
const MODE_OFF: u8 = 1;
const MODE_DEFAULT: u8 = 2;
const MODE_SAMPLED: u8 = 3;
const MODE_ALL: u8 = 4;

static MODE: AtomicU8 = AtomicU8::new(0);

#[cold]
fn init_mode() -> Mode {
    let raw = match std::env::var("VICTORY_EI_PHASES").ok().as_deref().map(str::trim) {
        None | Some("") => MODE_DEFAULT,
        Some("0" | "off" | "false" | "no") => MODE_OFF,
        Some("all") => MODE_ALL,
        Some(_) => MODE_SAMPLED,
    };
    MODE.store(raw, Relaxed);
    resolve_mode(raw, super::dispatch_lean::hooks_slim_v2::enabled())
}

#[inline]
fn resolve_mode(raw: u8, slim: bool) -> Mode {
    match raw {
        MODE_OFF => Mode::Off,
        MODE_DEFAULT => if slim { Mode::Off } else { Mode::Sampled },
        MODE_SAMPLED => Mode::Sampled,
        MODE_ALL => Mode::All,
        _ => Mode::Sampled,
    }
}

#[inline]
fn mode() -> Mode {
    match MODE.load(Relaxed) {
        MODE_OFF => Mode::Off,
        MODE_DEFAULT => {
            if super::dispatch_lean::hooks_slim_v2::enabled() {
                Mode::Off
            } else {
                Mode::Sampled
            }
        }
        MODE_SAMPLED => Mode::Sampled,
        MODE_ALL => Mode::All,
        _ => init_mode(),
    }
}

fn parse(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        Some("0" | "off" | "false" | "no") => Mode::Off,
        Some("all") => Mode::All,
        _ => Mode::Sampled,
    }
}

#[cfg(test)]
pub(crate) fn mode_for_test(v: Option<&str>, slim: bool) -> bool {
    let raw = match v.map(str::trim) {
        None | Some("") => MODE_DEFAULT,
        Some("0" | "off" | "false" | "no") => MODE_OFF,
        Some("all") => MODE_ALL,
        Some(_) => MODE_SAMPLED,
    };
    resolve_mode(raw, slim) != Mode::Off
}

#[derive(Default)]
struct Row {
    count: AtomicU64,
    sum_ns: AtomicU64,
    max_ns: AtomicU64,
    over_1ms: AtomicU64,
}

#[derive(Default)]
struct Hook {
    calls: AtomicU64,
    sum_ns: AtomicU64,
    max_ns: AtomicU64,
    over_1ms: AtomicU64,
    over_10ms: AtomicU64,
    over_100ms: AtomicU64,
}

#[derive(Default)]
struct Shared {
    phases: [Row; PHASES],
    hook: Hook,
}

fn shared() -> &'static Shared {
    static S: OnceLock<Shared> = OnceLock::new();
    S.get_or_init(|| {
        crate::counters::register_provider(fields);
        Shared::default()
    })
}

fn fields(out: &mut Vec<(String, u64)>) {
    let s = shared();
    let h = &s.hook;
    for (what, v) in [
        ("calls", h.calls.load(Relaxed)),
        ("sum_us", h.sum_ns.load(Relaxed) / 1000),
        ("max_us", h.max_ns.load(Relaxed) / 1000),
        ("over_1ms", h.over_1ms.load(Relaxed)),
        ("over_10ms", h.over_10ms.load(Relaxed)),
        ("over_100ms", h.over_100ms.load(Relaxed)),
    ] {
        out.push((format!("t.ei.hook.{what}"), v));
    }
    for (name, r) in NAMES.iter().zip(&s.phases) {
        for (what, v) in [
            ("count", r.count.load(Relaxed)),
            ("sum_us", r.sum_ns.load(Relaxed) / 1000),
            ("max_us", r.max_ns.load(Relaxed) / 1000),
            ("over_1ms", r.over_1ms.load(Relaxed)),
        ] {
            out.push((format!("t.ei.{name}.{what}"), v));
        }
    }
}

/// A thread's unflushed batch.
struct Local {
    n: Cell<u32>,
    sampled: Cell<bool>,
    last: Cell<Option<Instant>>,
    count: [Cell<u64>; PHASES],
    sum_ns: [Cell<u64>; PHASES],
    max_ns: [Cell<u64>; PHASES],
    over_1ms: [Cell<u64>; PHASES],
    calls: Cell<u64>,
    hook_ns: Cell<u64>,
    hook_max: Cell<u64>,
    over: [Cell<u64>; 3],
}

impl Local {
    const fn new() -> Self {
        Self {
            n: Cell::new(0),
            sampled: Cell::new(false),
            last: Cell::new(None),
            count: [const { Cell::new(0) }; PHASES],
            sum_ns: [const { Cell::new(0) }; PHASES],
            max_ns: [const { Cell::new(0) }; PHASES],
            over_1ms: [const { Cell::new(0) }; PHASES],
            calls: Cell::new(0),
            hook_ns: Cell::new(0),
            hook_max: Cell::new(0),
            over: [const { Cell::new(0) }; 3],
        }
    }

    fn flush(&self, weight: u64) {
        let s = shared();
        for (i, r) in s.phases.iter().enumerate() {
            let c = self.count[i].replace(0);
            if c != 0 {
                r.count.fetch_add(c * weight, Relaxed);
                r.sum_ns.fetch_add(self.sum_ns[i].replace(0) * weight, Relaxed);
                r.max_ns.fetch_max(self.max_ns[i].replace(0), Relaxed);
                r.over_1ms.fetch_add(self.over_1ms[i].replace(0) * weight, Relaxed);
            }
        }
        let h = &s.hook;
        h.calls.fetch_add(self.calls.replace(0), Relaxed);
        let hook_ns = self.hook_ns.replace(0);
        if hook_ns != 0 {
            h.sum_ns.fetch_add(hook_ns * weight, Relaxed);
        }
        h.max_ns.fetch_max(self.hook_max.replace(0), Relaxed);
        for (cell, shared) in self.over.iter().zip([&h.over_1ms, &h.over_10ms, &h.over_100ms]) {
            let v = cell.replace(0);
            if v != 0 {
                shared.fetch_add(v * weight, Relaxed);
            }
        }
    }

    fn charge(&self, phase: Phase, ns: u64) {
        let i = phase as usize;
        self.count[i].set(self.count[i].get() + 1);
        self.sum_ns[i].set(self.sum_ns[i].get() + ns);
        if ns > self.max_ns[i].get() {
            self.max_ns[i].set(ns);
        }
        if ns >= 1_000_000 {
            self.over_1ms[i].set(self.over_1ms[i].get() + 1);
        }
    }
}

thread_local! {
    static LOCAL: Local = const { Local::new() };
    #[cfg(test)]
    static CLOCK_READS: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn now() -> Instant {
    #[cfg(test)]
    CLOCK_READS.with(|c| c.set(c.get() + 1));
    Instant::now()
}

#[derive(Clone, Copy)]
enum CallState {
    Off,
    Unsampled,
    Sampled(Instant),
}

/// The whole hook call, timed until the guard drops.
pub(crate) struct Call {
    state: CallState,
}

/// Starts timing one hook call (nothing at all under `VICTORY_EI_PHASES=0`).
/// Under `Sampled`, only one call in [`SAMPLE`] reads the clock; unsampled calls still count in `calls`.
#[inline]
pub(crate) fn begin() -> Call {
    let mode = mode();
    if mode == Mode::Off {
        return Call { state: CallState::Off };
    }
    let state = LOCAL.with(|l| {
        let n = l.n.get().wrapping_add(1);
        l.n.set(n);
        let sampled = mode == Mode::All || n % SAMPLE == 0;
        l.sampled.set(sampled);
        if sampled {
            let t = now();
            l.last.set(Some(t));
            CallState::Sampled(t)
        } else {
            CallState::Unsampled
        }
    });
    Call { state }
}

/// Charges the time since the previous mark (or the start of the call) to `phase`, on a sampled call.
#[inline]
pub(crate) fn mark(phase: Phase) {
    // Under `VICTORY_HOOKS_SLIM_V2=1` with `ei_phase` off, skip `LOCAL.try_with` completely
    // (saves TLS destructor-guard traffic across all 13 EI marks and unrelated `flush_roots` marks).
    if super::dispatch_lean::hooks_slim_v2::enabled() && mode() == Mode::Off {
        return;
    }
    // Only begin() can set sampled, and only for an active, timed call.
    // Avoid reloading the global switch at every mark, including unrelated root flushes.
    let _ = LOCAL.try_with(|l| {
        if !l.sampled.get() {
            return;
        }
        let t = now();
        if let Some(prev) = l.last.replace(Some(t)) {
            l.charge(phase, t.saturating_duration_since(prev).as_nanos() as u64);
        }
    });
}

impl Drop for Call {
    fn drop(&mut self) {
        match self.state {
            CallState::Off => {}
            CallState::Unsampled => {
                let _ = LOCAL.try_with(|l| {
                    l.calls.set(l.calls.get() + 1);
                    if l.n.get() % FLUSH_EVERY == 0 {
                        l.flush(if mode() == Mode::All { 1 } else { u64::from(SAMPLE) });
                    }
                });
            }
            CallState::Sampled(began) => {
                let end = now();
                let ns = end.saturating_duration_since(began).as_nanos() as u64;
                let _ = LOCAL.try_with(|l| {
                    if l.sampled.get()
                        && let Some(prev) = l.last.replace(None)
                    {
                        l.charge(Phase::After, end.saturating_duration_since(prev).as_nanos() as u64);
                    }
                    l.sampled.set(false);
                    l.calls.set(l.calls.get() + 1);
                    l.hook_ns.set(l.hook_ns.get() + ns);
                    if ns > l.hook_max.get() {
                        l.hook_max.set(ns);
                    }
                    for (cell, floor) in l.over.iter().zip([1_000_000u64, 10_000_000, 100_000_000]) {
                        if ns >= floor {
                            cell.set(cell.get() + 1);
                        }
                    }
                    if l.n.get() % FLUSH_EVERY == 0 {
                        l.flush(if mode() == Mode::All { 1 } else { u64::from(SAMPLE) });
                    }
                });
            }
        }
    }
}

/// Adds this thread's batch to the shared rows now (tests, and a thread about to idle).
#[cfg(test)]
pub(crate) fn flush_here() {
    LOCAL.with(|l| l.flush(if mode() == Mode::All { 1 } else { u64::from(SAMPLE) }));
}

#[cfg(test)]
#[path = "ei_phase_tests.rs"]
mod tests;
