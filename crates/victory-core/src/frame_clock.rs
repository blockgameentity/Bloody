//! A title clock locked to presents (`VICTORY_FRAME_STEP=<ms>`, PLAN §24 R1).
//!
//! Every capture of a free-running title is a different moment: an animated
//! panel is pink in one run and black in the next, and TAA, auto-exposure and
//! denoisers read history, so two runs' frame N cannot be compared. With a
//! frame step, the title's clock (QPC, `GetTickCount64`) advances by exactly
//! `step` per present, so frame N carries the same game time in every run.
//!
//! - **Within a frame** each thread sees `floor + k * TICK` on its k-th query,
//!   capped below the next frame's floor: spin loops terminate and a thread
//!   that queries the same number of times per frame sees the same values.
//!   Different threads may see values up to one step apart (Windows' QPC is
//!   consistent across threads; this one is only per thread).
//! - **Breaking lock:** a title that waits on *time* before it presents (a
//!   frame limiter, a boot timer) would wait forever on a clock that only moves
//!   with presents. After [`break_after`] of real time without a present the
//!   clock free-runs at real speed from the next floor, and re-locks at the next
//!   present above anything it has returned. Each break is counted
//!   ([`breaks`]): frames reached through a break are not deterministic.
//! - The clock stays monotonic per thread through all of it.
//!
//! Inert (one `OnceLock` check) when the variable is unset.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// The step between two queries of one thread inside a frame.
pub const TICK_NS: u64 = 1_000;

struct Clock {
    step: u64,
    /// The current frame's floor, virtual ns.
    floor: AtomicU64,
    /// The largest value any query returned.
    high: AtomicU64,
    /// Real ns (caller's clock) of the last present.
    last_present: AtomicU64,
    presents: AtomicU64,
    breaks: AtomicU64,
    /// The frame (present count) the last break was counted in, plus one.
    broken_in: AtomicU64,
    /// The title time the last `VICTORY_TRACE_DT` line ended at.
    reported: AtomicU64,
}

thread_local! {
    /// (present count this thread last saw, queries since).
    static LOCAL: Cell<(u64, u64)> = const { Cell::new((u64::MAX, 0)) };
}

/// 0 unset, 1 off, 2 on.
static CLOCK_STATE: AtomicU8 = AtomicU8::new(0);
static CLOCK: OnceLock<Option<Clock>> = OnceLock::new();

#[inline]
fn clock() -> Option<&'static Clock> {
    match CLOCK_STATE.load(Ordering::Relaxed) {
        1 => None,
        2 => CLOCK.get().and_then(Option::as_ref),
        _ => clock_init(),
    }
}

#[cold]
fn clock_init() -> Option<&'static Clock> {
    let c = CLOCK
        .get_or_init(|| {
            let ms = parse_step(std::env::var("VICTORY_FRAME_STEP").ok().as_deref())?;
            tracing::info!(
                ms,
                "the title's clock advances one step per present (VICTORY_FRAME_STEP)"
            );
            Some(Clock::new((ms * 1.0e6) as u64))
        })
        .as_ref();
    CLOCK_STATE.store(if c.is_some() { 2 } else { 1 }, Ordering::Release);
    c
}

/// `"16.667"` -> 16.667; anything not a positive finite number is off.
pub fn parse_step(text: Option<&str>) -> Option<f64> {
    text?
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.01)
}

/// Whether the frame clock is on.
#[inline]
pub fn enabled() -> bool {
    clock().is_some()
}

/// Real ns since the first use: the one clock presents and queries share.
fn real_ns() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_nanos() as u64
}

/// Called once per title present.
#[inline]
pub fn note_present() {
    if let Some(c) = clock() {
        note_present_on(c);
    }
}

fn note_present_on(c: &Clock) {
    c.present(real_ns());
    // Lock breaks, logged at 1, 2, 4, 8...: frames after one are not deterministic.
    let breaks = c.breaks.load(Ordering::Acquire);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if breaks.is_power_of_two() && LOGGED.fetch_max(breaks, Ordering::AcqRel) < breaks {
        tracing::warn!(
            breaks,
            presents = c.presents.load(Ordering::Acquire),
            "frame clock: the title waited on time with no present, the clock ran on real time"
        );
    }
}

/// The title's time in ns, or `None` when the frame clock is off.
#[inline]
pub fn now() -> Option<u64> {
    clock().map(|c| c.now(real_ns()))
}

/// The wall-clock instant (ns since the Unix epoch) the run started from,
/// pinned once when the frame clock is enabled so date readers (`FILETIME`,
/// `SYSTEMTIME`, `_time64`, `_ftime64`) advance strictly with the frame clock.
pub fn wall_start() -> Option<u64> {
    clock().map(|_| {
        static WALL: OnceLock<u64> = OnceLock::new();
        *WALL.get_or_init(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos() as u64)
        })
    })
}

/// The current title frame: presents seen so far (`0` before the first), or
/// `None` when the frame clock is off, because frame numbers do not exist
/// without a locked clock. Input scripts key on this (`VICTORY_PAD`'s `f<N>:`).
#[inline]
pub fn frame() -> Option<u64> {
    clock().map(|c| c.presents.load(Ordering::Acquire))
}

/// Presents seen, and lock breaks (frames reached by real time).
#[inline]
pub fn presents() -> u64 {
    clock().map_or(0, |c| c.presents.load(Ordering::Acquire))
}

#[inline]
pub fn breaks() -> u64 {
    clock().map_or(0, |c| c.breaks.load(Ordering::Acquire))
}

/// Real time without a present after which the clock free-runs.
pub fn break_after(step: u64) -> u64 {
    (step * 6).max(100_000_000)
}

/// `VICTORY_TRACE_DT=<path>`: one `<frame> <dt_ns>` line per present, the
/// delta the *title's own* clock advanced since the previous one.
///
/// That is the number an integrator sees: a locked clock advances exactly one
/// step per present, and a break (a title that waited on time) shows up as a
/// spike, which is the thing this exists to find -- a varied or zero delta
/// breaks a physics step, and a report of min/median/max asks this file.
/// Unset, nothing opens and nothing is written.
pub fn trace_dt(text: Option<&str>) -> Option<std::path::PathBuf> {
    text.filter(|t| !t.trim().is_empty())
        .map(std::path::PathBuf::from)
}

/// The trace's file, opened once and appended to from the presenting thread.
struct Sink(parking_lot::Mutex<std::fs::File>);

impl Sink {
    /// The file at `path`, created or replaced: a second run into the same
    /// path is that run's trace, not the two runs'.
    fn open(path: &std::path::Path) -> Option<Sink> {
        std::fs::File::create(path)
            .ok()
            .map(|f| Sink(parking_lot::Mutex::new(f)))
    }

    fn write(&self, line: &str) {
        use std::io::Write;
        // A full disk loses the trace, never the frame.
        let _ = self.0.lock().write_all(line.as_bytes());
    }
}

/// One line of the delta trace: the frame it ends, and how far the title's
/// clock moved since the previous present.
pub fn trace_line(frame: u64, dt_ns: u64) -> String {
    format!("{frame} {dt_ns}\n")
}

impl Clock {
    fn new(step: u64) -> Clock {
        Clock {
            step: step.max(2 * TICK_NS),
            floor: AtomicU64::new(0),
            high: AtomicU64::new(0),
            last_present: AtomicU64::new(0),
            presents: AtomicU64::new(0),
            breaks: AtomicU64::new(0),
            broken_in: AtomicU64::new(0),
            reported: AtomicU64::new(0),
        }
    }

    fn present(&self, real_ns: u64) {
        let high = self.high.load(Ordering::Acquire);
        let floor = self.floor.load(Ordering::Acquire);
        // `VICTORY_TRACE_DT`: the title's own clock's delta for this frame,
        // written before the floor moves so it is this frame's step.
        self.note_delta(high);
        // Above anything returned, so no thread sees time go back.
        self.floor
            .store((floor + self.step).max(high + TICK_NS), Ordering::Release);
        self.last_present.store(real_ns, Ordering::Release);
        self.presents.fetch_add(1, Ordering::AcqRel);
    }

    /// Appends one `VICTORY_TRACE_DT` line for the frame ending at title time
    /// `at`, and remembers `at` for the next one. Nothing happens unset.
    fn note_delta(&self, at: u64) {
        static SINK: OnceLock<Option<Sink>> = OnceLock::new();
        let sink = SINK.get_or_init(|| {
            let path = trace_dt(std::env::var("VICTORY_TRACE_DT").ok().as_deref())?;
            Sink::open(&path)
        });
        let Some(sink) = sink else { return };
        let previous = self.reported.swap(at, Ordering::AcqRel);
        let frame = self.presents.load(Ordering::Acquire);
        sink.write(&trace_line(frame, at.saturating_sub(previous)));
    }

    fn now(&self, real_ns: u64) -> u64 {
        let presents = self.presents.load(Ordering::Acquire);
        let floor = self.floor.load(Ordering::Acquire);
        let since = real_ns.saturating_sub(self.last_present.load(Ordering::Acquire));
        let wait = break_after(self.step);
        let value = if since > wait {
            if self.broken_in.swap(presents + 1, Ordering::AcqRel) != presents + 1 {
                self.breaks.fetch_add(1, Ordering::AcqRel);
            }
            floor + self.step + (since - wait)
        } else {
            let k = LOCAL.with(|l| {
                let (seen, k) = l.get();
                let k = if seen == presents { k } else { 0 };
                l.set((presents, k + 1));
                k
            });
            floor + (k * TICK_NS).min(self.step - TICK_NS)
        };
        self.high.fetch_max(value, Ordering::AcqRel);
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    #[test]
    fn the_step_parses() {
        assert_eq!(parse_step(Some("16.667")), Some(16.667));
        assert_eq!(parse_step(Some(" 33 ")), Some(33.0));
        for bad in ["0", "-1", "nan", "inf", "x", ""] {
            assert_eq!(parse_step(Some(bad)), None, "{bad}");
        }
        assert_eq!(parse_step(None), None);
    }

    #[test]
    fn each_present_is_one_step_whatever_the_real_time() {
        for gap in [1, 7, 40] {
            let c = Clock::new(16 * MS);
            let mut real = 0;
            let mut seen = Vec::new();
            for _ in 0..4 {
                real += gap * MS;
                c.present(real);
                seen.push(c.now(real));
            }
            assert_eq!(
                seen,
                vec![16 * MS, 32 * MS, 48 * MS, 64 * MS],
                "gap {gap} ms"
            );
        }
    }

    #[test]
    fn queries_tick_inside_a_frame_and_stop_below_the_next() {
        let c = Clock::new(16 * MS);
        c.present(MS);
        let first = c.now(MS);
        let second = c.now(MS);
        assert_eq!(second - first, TICK_NS);
        let mut last = second;
        for _ in 0..100_000 {
            last = c.now(MS);
        }
        assert_eq!(last, 32 * MS - TICK_NS);
        c.present(2 * MS);
        assert_eq!(c.now(2 * MS), 32 * MS);
    }

    #[test]
    fn a_title_waiting_on_time_breaks_the_lock_and_stays_monotonic() {
        let c = Clock::new(16 * MS);
        c.present(0);
        let locked = c.now(10 * MS);
        let wait = break_after(16 * MS);
        let free = c.now(wait + 50 * MS);
        assert!(free > locked);
        assert_eq!(free, 16 * MS + 16 * MS + 50 * MS);
        assert_eq!(c.breaks.load(Ordering::Acquire), 1);
        assert_eq!(c.now(wait + 60 * MS), free + 10 * MS);
        assert_eq!(c.breaks.load(Ordering::Acquire), 1, "one break per frame");
        c.present(wait + 61 * MS);
        let relocked = c.now(wait + 61 * MS);
        assert!(relocked > free + 10 * MS, "{relocked}");
    }

    /// `VICTORY_TRACE_DT` is the switch, and an unset or blank value opens no
    /// file: the trace must cost a run nothing it did not ask for.
    #[test]
    fn the_delta_trace_is_off_unless_a_path_is_named() {
        assert_eq!(trace_dt(None), None);
        assert_eq!(trace_dt(Some("")), None);
        assert_eq!(trace_dt(Some("   ")), None);
        assert_eq!(
            trace_dt(Some("/tmp/trace-dt.txt")),
            Some(std::path::PathBuf::from("/tmp/trace-dt.txt"))
        );
    }

    /// The line a report's parser reads: the frame, a space, the delta.
    #[test]
    fn a_trace_line_is_the_frame_and_the_delta() {
        assert_eq!(trace_line(7, 16_000_000), "7 16000000\n");
        assert_eq!(trace_line(0, 0), "0 0\n");
    }

    #[test]
    fn a_boot_with_no_present_runs_on_real_time() {
        let c = Clock::new(16 * MS);
        let wait = break_after(16 * MS);
        assert_eq!(c.now(wait + 2_000 * MS), 16 * MS + 2_000 * MS);
    }
}
