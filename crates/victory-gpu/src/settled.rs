//! "Settled" frames: `--capture settled` (`VICTORY_CAPTURE_SETTLED=1`) and `--dump-at settled`
//! (`VICTORY_DUMP_AT=settled`) wait for the first frame after the compile queue has drained, instead
//! of the first world frame (lw2 took one with 2,727 binds pending and 5,657 `pipe:0x0`).
//!
//! A present is *settled* once all of this held for `VICTORY_SETTLED_HOLD_S` (default 2) seconds:
//! every compile lane is empty, no bind waited on a worker, null binds (binds of no pipeline) are at
//! most `VICTORY_SETTLED_MAX_NULL` (default 10) per 10 s, and the frame's size (draws + dispatches
//! since the last present) stays within 10 % of the last one (the cheap stand-in for a stable lit
//! score; the harness holds the real one). `pending_line` logs what was pending at the frame a
//! capture or dump took, whichever latch took it, for the report's "pending at capture" line.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use parking_lot::Mutex;

/// What one present looked like.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Sample {
    pub at_s: f64,
    pub queued: u64,
    pub pending_binds: u64,
    pub null_binds: u64,
    pub work: u64,
}

#[derive(Debug, Default)]
pub(crate) struct Tracker {
    hold_s: f64,
    max_null_per_10s: f64,
    /// Since when every condition held.
    since: Option<f64>,
    last: Option<Sample>,
    /// `(time, null total)` at the start of the window.
    null_base: Option<(f64, u64)>,
}

impl Tracker {
    pub(crate) fn new(hold_s: f64, max_null_per_10s: f64) -> Tracker {
        Tracker { hold_s, max_null_per_10s, ..Tracker::default() }
    }

    /// Feeds one present; true when the frame is settled.
    pub(crate) fn observe(&mut self, s: Sample) -> bool {
        let prev = self.last.replace(s);
        let (t0, n0) = *self.null_base.get_or_insert((s.at_s, s.null_binds));
        let span = (s.at_s - t0).max(1.0);
        let null_rate = (s.null_binds.saturating_sub(n0)) as f64 * 10.0 / span;
        // Slide the null window once it is older than 10 s.
        if s.at_s - t0 >= 10.0 {
            self.null_base = Some((s.at_s, s.null_binds));
        }
        let steady = prev.is_some_and(|p| p.work > 0 && s.work.abs_diff(p.work) * 10 <= p.work);
        let quiet = s.queued == 0 && s.pending_binds == prev.map_or(s.pending_binds, |p| p.pending_binds) && null_rate <= self.max_null_per_10s && s.work > 0;
        if quiet && steady {
            let since = *self.since.get_or_insert(s.at_s);
            s.at_s - since >= self.hold_s
        } else {
            self.since = None;
            false
        }
    }
}

struct State {
    tracker: Tracker,
    prev_work: u64,
    dumped: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static SETTLED: AtomicBool = AtomicBool::new(false);

static START_CELL: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

fn start() -> Instant {
    *START_CELL.get_or_init(Instant::now)
}

/// Seconds since the first present (`None` before it): the clock `VICTORY_DUMP_AT=t:..` counts.
pub(crate) fn since_first_present() -> Option<f64> {
    START_CELL.get().map(|t| t.elapsed().as_secs_f64())
}

fn env_f(key: &str, default: f64) -> f64 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// `VICTORY_CAPTURE_SETTLED=1` or `VICTORY_DUMP_AT=settled`.
pub(crate) fn wanted() -> (bool, bool) {
    let on = |k: &str| std::env::var(k).ok().is_some_and(|v| !v.is_empty() && v != "0");
    (on("VICTORY_CAPTURE_SETTLED"), std::env::var("VICTORY_DUMP_AT").is_ok_and(|v| v == "settled" || v == "world"))
}

/// The live counters, as a sample.
pub(crate) fn sample() -> Sample {
    let work = victory_vulkan::command::issued::draws().0 + victory_vulkan::command::issued::dispatches().0;
    Sample {
        at_s: start().elapsed().as_secs_f64(),
        queued: crate::pipeline::queue_total(),
        pending_binds: crate::pipeline::pending_binds(),
        null_binds: crate::pipeline::null_bind_total(),
        work,
    }
}

/// Whether the last present was settled (what `Latch::Settled` asks).
pub(crate) fn is_settled() -> bool {
    SETTLED.load(Ordering::Relaxed)
}

/// The log line a reader gets as "pending at capture".
pub(crate) fn pending_line(what: &str, frame: u64) {
    let s = sample();
    // Of the queued: jobs a bind waits for, and deferred-tier ones (ray tracing,
    // screen probes: of dl1's 254 bound computes never made in 111 s, 195 were
    // `CS_RaytracingResolve`, deferred by design).
    let (wanted, deferred) = crate::pipeline::async_make::pending_split();
    tracing::info!(
        frame,
        queued = s.queued,
        pending_binds = s.pending_binds,
        null_binds = s.null_binds,
        "pending at {what}: frame={frame} queued={} pending_binds={} null_binds={} wanted={wanted} deferred={deferred}",
        s.queued,
        s.pending_binds,
        s.null_binds
    );
}

/// The settled dump also needs a world-sized frame: a loading screen or menu is "settled" too
/// (lw4: the dump fired at 12.7 s on the loading screen, frame 2318). `min_work` draws+dispatches in
/// this frame (`VICTORY_SETTLED_MIN_WORK`, default the lit capture's `LIT_WORK`).
fn dump_ready(settled: bool, frame_work: u64, min_work: u64) -> bool {
    settled && frame_work >= min_work
}

/// `VICTORY_DUMP_AT=t:60,90,120`: pass targets at these seconds after the first present, each into
/// `<VICTORY_SCREENSHOT_DIR>/at-<s>/` (the run goes on; `--dump-at 60,90` in the soak). One load
/// then shows how the passes evolve, without a capture or a needle that latches an early frame.
pub(crate) fn timed() -> &'static [f64] {
    static AT: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    AT.get_or_init(|| {
        let v = std::env::var("VICTORY_DUMP_AT").unwrap_or_default();
        if v.starts_with("w:") {
            return victory_core::shots::parse_world_times(&v).unwrap_or_else(|| {
                tracing::error!(v, "VICTORY_DUMP_AT=w: wants seconds like w:0.4,4.2: no dump");
                Vec::new()
            });
        }
        let mut at: Vec<f64> = v.strip_prefix("t:").map_or_else(Vec::new, |l| l.split(',').filter_map(|s| s.trim().parse().ok()).collect());
        at.sort_by(f64::total_cmp);
        at
    })
}

/// `VICTORY_DUMP_AT=w:0.4,4.2`: the times of [`timed`] count from the first world frame (`victory_core::world_clock`: title time with
/// `VICTORY_FRAME_CLOCK`, real time without), into `at-w<s>/`.
fn world_times() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("VICTORY_DUMP_AT").is_ok_and(|v| v.starts_with("w:")))
}

/// The clock the times of [`timed`] are read on; `None` before it runs.
pub(crate) fn dump_clock() -> Option<f64> {
    if world_times() { victory_core::world_clock::since_world() } else { since_first_present() }
}

/// The folder of the dump at `due`.
pub(crate) fn dump_dir(due: f64) -> String {
    if world_times() { victory_core::shots::world_dir(due) } else { format!("at-{due:.0}") }
}

/// The next `VICTORY_DUMP_AT=t:..` time not yet dumped (an index into [`timed`]).
static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Seconds before a timed dump from which submissions are recorded for it (`VICTORY_DUMP_AT_LEAD_S`, default 8; `0` = always).
fn lead_s() -> f64 {
    static L: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *L.get_or_init(|| env_f("VICTORY_DUMP_AT_LEAD_S", 8.0))
}

/// [`timed_window_open`] for a clock reading: a dump at `at[next]` is no more than `lead` s away (or past).
pub(crate) fn window_open_for(now: f64, at: &[f64], next: usize, lead: f64) -> bool {
    lead <= 0.0 || at.get(next).is_some_and(|&due| now + lead >= due)
}

/// Whether a submission is recorded into the frame dump now. `--dump-at 60,90` sets `VICTORY_PASS_TARGETS`, and every
/// submission of the whole run was then walked on the issue path before the lane turn (w131-w134 plain sides: 0.8-1.1 ms mean,
/// 15 ms for 5 % of submissions, ~16 ms/frame, half of the "prep before the turn" idle); only the frames next to a dump time
/// need it. Always true without a `t:` list (`settled`, `world`, `VICTORY_FRAME_DUMP`, a bare `VICTORY_PASS_TARGETS=1`).
pub(crate) fn timed_window_open() -> bool {
    let at = timed();
    if at.is_empty() {
        return true;
    }
    // Before the world the first time after it is as near as it says.
    let now = if world_times() { Some(dump_clock().unwrap_or(0.0)) } else { since_first_present() };
    now.is_some_and(|now| window_open_for(now, at, NEXT.load(Ordering::Relaxed), lead_s()))
}

fn on_present_timed(frame: u64, shown: Option<usize>, movie: bool) {
    let at = timed();
    let i = NEXT.load(Ordering::Relaxed);
    let world = world_times();
    let now = if world {
        // The time of the frame shown, not of the title's latest: this may run after its present returned.
        let Some(at) = victory_core::world_clock::at_frame(frame) else { return };
        at + 1e-6
    } else {
        start().elapsed().as_secs_f64()
    };
    let Some(&due) = at.get(i) else { return };
    if now < due {
        return;
    }
    // A Bink movie frame holds no world: wait for the next frame (up to the cap past `due`).
    if !crate::settled_movie::timed_may_dump(movie, due, now, crate::settled_movie::movie_cap_s()) {
        return;
    }
    // Every time already passed is one dump: the next present is not 30 s late.
    let next = at.iter().position(|&t| t > now).unwrap_or(at.len());
    if NEXT.compare_exchange(i, next, Ordering::AcqRel, Ordering::Relaxed).is_err() {
        return;
    }
    let Some(queue) = crate::record::shared() else { return };
    let base = std::env::var_os("VICTORY_SCREENSHOT_DIR").map_or_else(|| std::path::PathBuf::from("."), std::path::PathBuf::from);
    let dir = base.join(dump_dir(due));
    let _held = victory_core::world_clock::hold();
    if world && victory_core::world_clock::locks() {
        // The moment is the point of such a dump: the frame waits for the dump before it, with the clock held.
        crate::screenshot::dump_async::dumper().wait_idle(std::time::Duration::from_secs(10));
    }
    let _ = std::fs::create_dir_all(&dir);
    let shown_dir = dir.clone();
    let started = crate::screenshot::dump_pass_targets_then(queue.device(), &dir, frame, shown, move || {
        tracing::info!(frame, at_s = format_args!("{now:.1}"), dir = %shown_dir.display(), "VICTORY_DUMP_AT: pass targets written");
    });
    if started {
        pending_line("dump", frame);
    } else {
        // The dump worker was busy (b20: a periodic screenshot's readback ate both rounds):
        // the round is not consumed, the next present asks again.
        let _ = NEXT.compare_exchange(next, i, Ordering::AcqRel, Ordering::Relaxed);
    }
}

/// Called at every present, before the capture latch. Cheap when nothing asked for "settled".
pub(crate) fn on_present(frame: u64, shown: Option<usize>) {
    let _ = start();
    let (movie, deferred) = crate::settled_movie::take_frame_kind();
    if crate::out_witness::enabled() {
        let due = timed().get(NEXT.load(Ordering::Relaxed)).copied();
        crate::out_witness::on_present(frame, due.filter(|&d| dump_clock().is_some_and(|now| now >= d)));
    }
    if !timed().is_empty() {
        on_present_timed(frame, shown, movie);
    }
    let (capture, dump) = wanted();
    if !capture && !dump {
        return;
    }
    let mut guard = STATE.lock();
    let st = guard.get_or_insert_with(|| State {
        tracker: Tracker::new(env_f("VICTORY_SETTLED_HOLD_S", 2.0), env_f("VICTORY_SETTLED_MAX_NULL", 10.0)),
        prev_work: 0,
        dumped: false,
    });
    let mut s = sample();
    let total = s.work;
    s.work = total.saturating_sub(st.prev_work);
    st.prev_work = total;
    let frame_work = s.work;
    let settled = st.tracker.observe(s);
    SETTLED.store(settled, Ordering::Relaxed);
    let min_work = env_f("VICTORY_SETTLED_MIN_WORK", crate::framecap::LIT_WORK as f64) as u64;
    // `VICTORY_DUMP_AT=world`: the first world-sized non-movie frame whose G-buffer ran, settled or not.
    let world_mode = std::env::var("VICTORY_DUMP_AT").is_ok_and(|v| v == "world");
    let ready = if world_mode {
        crate::settled_movie::world_ready(frame_work, min_work, movie, deferred)
    } else {
        dump_ready(settled, frame_work, min_work)
    };
    if dump && !st.dumped && ready {
        st.dumped = true;
        drop(guard);
        if let Some(queue) = crate::record::shared() {
            let dir = std::env::var_os("VICTORY_SCREENSHOT_DIR").map_or_else(|| std::path::PathBuf::from("."), std::path::PathBuf::from);
            let started = crate::screenshot::dump_pass_targets_then(queue.device(), &dir, frame, shown, move || {
                tracing::info!(frame, "VICTORY_DUMP_AT=settled: pass targets written");
            });
            if started {
                pending_line("dump", frame);
            } else if let Some(st) = STATE.lock().as_mut() {
                st.dumped = false; // worker busy: ask again at the next present
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(at_s: f64, queued: u64, nulls: u64, work: u64) -> Sample {
        Sample { at_s, queued, pending_binds: 0, null_binds: nulls, work }
    }

    #[test]
    fn a_timed_dump_records_submissions_only_in_its_lead_window() {
        let at = [60.0, 90.0];
        // 8 s of lead: frames before 52 s are not walked, those up to the dump and past it (a movie frame
        // deferring it) are; once the first dump is done the window is the next one.
        assert!(!window_open_for(10.0, &at, 0, 8.0));
        assert!(!window_open_for(51.9, &at, 0, 8.0));
        assert!(window_open_for(52.0, &at, 0, 8.0));
        assert!(window_open_for(75.0, &at, 0, 8.0), "still due: the dump has not happened");
        assert!(!window_open_for(75.0, &at, 1, 8.0));
        assert!(window_open_for(83.0, &at, 1, 8.0));
        assert!(!window_open_for(200.0, &at, 2, 8.0), "no dump left");
        // `VICTORY_DUMP_AT_LEAD_S=0` is the old behaviour: always.
        assert!(window_open_for(10.0, &at, 0, 0.0) && window_open_for(200.0, &at, 2, 0.0));
    }

    #[test]
    fn a_busy_queue_is_never_settled() {
        let _serial = crate::test_serial::lock();
        let mut t = Tracker::new(2.0, 10.0);
        for i in 0..20 {
            assert!(!t.observe(s(i as f64, 5, 0, 1000)));
        }
    }

    #[test]
    fn settles_after_the_hold_once_the_queue_drains() {
        let _serial = crate::test_serial::lock();
        let mut t = Tracker::new(2.0, 10.0);
        assert!(!t.observe(s(0.0, 9, 0, 1000)));
        assert!(!t.observe(s(1.0, 0, 0, 1000))); // steady needs a previous frame, hold starts
        assert!(!t.observe(s(2.0, 0, 0, 1000)));
        assert!(t.observe(s(3.0, 0, 0, 1000)));
    }

    #[test]
    fn null_binds_over_the_rate_or_a_size_jump_reset_the_hold() {
        let _serial = crate::test_serial::lock();
        let mut t = Tracker::new(1.0, 10.0);
        t.observe(s(0.0, 0, 0, 1000));
        t.observe(s(1.0, 0, 0, 1000));
        assert!(t.observe(s(2.0, 0, 0, 1000)));
        assert!(!t.observe(s(3.0, 0, 0, 1500)), "size jumped 50 %");
        assert!(!t.observe(s(4.0, 0, 500, 1500)), "500 nulls in 4 s");
    }

    #[test]
    fn a_settled_loading_screen_is_not_dumped() {
        let _serial = crate::test_serial::lock();
        assert!(!dump_ready(true, 40, 200), "a menu or loading screen settles too");
        assert!(!dump_ready(false, 5000, 200), "a busy world frame that is not settled");
        assert!(dump_ready(true, 5000, 200));
    }
}
