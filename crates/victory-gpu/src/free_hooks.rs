//! `VICTORY_FREE_HOOKS=t:<seconds>[:<length>]` (default off): a diagnostic, never a way to play. It asks
//! how fast the title's own CPU code runs when recording and submitting cost nothing.
//!
//! The run is normal until the first Present at least `<seconds>` after the first one whose last frame
//! drew something (`VICTORY_FREE_HOOKS_MIN_DRAWS` draws and indirect calls, default 200: the world is
//! up). From that Present on:
//! - lists Reset from then on get the *free* method table (`list::free_hooks`): every draw, dispatch,
//!   set, barrier, clear and copy returns at once. A list open at the flip keeps its normal table, so
//!   the switch never lands inside a list.
//! - every submission carries no command of any list ([`submit`]), only the lists' value waits and
//!   label writes, in recorded order, and the queue's fences. So a list recorded normally and submitted
//!   after the flip is dropped whole, never half: nothing reaches the GPU that reads a descriptor or an
//!   argument that was not stamped.
//! - Present stops dumping, capturing and blitting; the window keeps the last picture.
//!
//! The window lasts `<length>` seconds (to the end of the run when not given) and never ends back in
//! normal rendering: after it the harness stops the run on the `free hooks: window done` line.
//! `docs/status/free-hooks-2026-12-22.md`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

mod submit;
pub(crate) use submit::submit;
#[cfg(test)]
mod tests;

/// No switch: every list has the original table.
pub(crate) const OFF: u8 = 0;
/// Set, not flipped yet: lists count their calls and are otherwise normal.
pub(crate) const WAITING: u8 = 1;
/// The measured window.
pub(crate) const WINDOW: u8 = 2;
/// Past the window: still free (rendering does not resume).
pub(crate) const DONE: u8 = 3;

/// Seconds of the normal run before the flip that its stats are of.
const NORMAL_SPAN_S: f64 = 10.0;
/// Seconds after the flip left out of the window's stats (queued normal work drains).
const SETTLE_S: f64 = 2.0;
/// The window's stats are printed this often.
const REPORT_S: f64 = 2.0;

/// What is counted per frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Draw,
    Dispatch,
    Indirect,
    Pipeline,
    State,
    Barrier,
    Copy,
    Lists,
    Submits,
    Submitted,
}

pub(crate) const KINDS: usize = 10;
const NAMES: [&str; KINDS] = ["draws", "dispatches", "indirect", "pipelines", "state", "barriers", "copies", "lists", "submits", "submitted_lists"];

pub(crate) type Counts = [u64; KINDS];

static MODE: AtomicU8 = AtomicU8::new(OFF);
static TOTALS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

thread_local! {
    /// Calls of this thread not added to [`TOTALS`] yet (added when a list is closed).
    static PENDING: [std::cell::Cell<u64>; KINDS] = const { [const { std::cell::Cell::new(0) }; KINDS] };
}

#[inline]
pub(crate) fn note(kind: Kind) {
    PENDING.with(|p| p[kind as usize].set(p[kind as usize].get() + 1));
}

/// Adds this thread's counts to the run's.
pub(crate) fn flush_counts() {
    PENDING.with(|p| {
        for (mine, total) in p.iter().zip(&TOTALS) {
            let n = mine.replace(0);
            if n != 0 {
                total.fetch_add(n, Ordering::Relaxed);
            }
        }
    });
}

/// One `ExecuteCommandLists` of `lists` lists.
pub(crate) fn note_submit(lists: usize) {
    if mode() != OFF {
        TOTALS[Kind::Submits as usize].fetch_add(1, Ordering::Relaxed);
        TOTALS[Kind::Submitted as usize].fetch_add(lists as u64, Ordering::Relaxed);
    }
}

fn totals() -> Counts {
    std::array::from_fn(|i| TOTALS[i].load(Ordering::Relaxed))
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Config {
    /// Seconds after the first present at which the window may begin.
    pub after_s: f64,
    /// Window length; to the end of the run when unset.
    pub length_s: Option<f64>,
    /// The flip waits for a frame with at least this many draws and indirect calls.
    pub min_draws: u64,
}

/// `t:<seconds>[:<length>]`.
pub(crate) fn parse(spec: &str) -> Option<(f64, Option<f64>)> {
    let mut parts = spec.trim().strip_prefix("t:")?.split(':');
    let secs = |v: &str| v.trim().parse::<f64>().ok().filter(|s| s.is_finite() && *s >= 0.0);
    let after = secs(parts.next()?)?;
    let length = match parts.next() {
        Some(v) => Some(secs(v).filter(|&l| l > 0.0)?),
        None => None,
    };
    parts.next().is_none().then_some((after, length))
}

fn config() -> Option<Config> {
    static CONFIG: std::sync::OnceLock<Option<Config>> = std::sync::OnceLock::new();
    *CONFIG.get_or_init(|| {
        let spec = std::env::var("VICTORY_FREE_HOOKS").ok().filter(|v| !v.is_empty() && v != "0")?;
        let Some((after_s, length_s)) = parse(&spec) else {
            tracing::error!(spec, "VICTORY_FREE_HOOKS is not t:<seconds>[:<length>]: ignored");
            return None;
        };
        let min_draws = std::env::var("VICTORY_FREE_HOOKS_MIN_DRAWS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
        MODE.store(WAITING, Ordering::Release);
        tracing::info!("free hooks: configured after={after_s}s length={length_s:?} min_draws={min_draws}");
        Some(Config { after_s, length_s, min_draws })
    })
}

/// [`OFF`], [`WAITING`], [`WINDOW`] or [`DONE`].
#[inline]
pub(crate) fn mode() -> u8 {
    static READ: std::sync::Once = std::sync::Once::new();
    READ.call_once(|| {
        config();
    });
    MODE.load(Ordering::Relaxed)
}

/// The window has begun: record and submit nothing. A list Reset while this holds is executed after
/// it (happens-before), so its submission reads it as holding too.
#[inline]
pub(crate) fn free_now() -> bool {
    mode() >= WINDOW
}

#[cfg(test)]
pub(crate) fn force_mode(m: u8) {
    mode();
    MODE.store(m, Ordering::Release);
}

/// One present's frame: its length (s) and what was called in it.
type Frame = (f64, Counts);

/// The run of the switch, advanced at each present. Pure: time and counts come in.
pub(crate) struct Phases {
    cfg: Config,
    pub(crate) mode: u8,
    present: u64,
    last: Option<(f64, Counts)>,
    /// The last frames of the normal run, newest last.
    recent: VecDeque<(f64, Frame)>,
    flip_s: f64,
    window: Vec<Frame>,
    reported_s: f64,
    said_waiting: bool,
}

impl Phases {
    pub(crate) fn new(cfg: Config) -> Phases {
        Phases { cfg, mode: WAITING, present: 0, last: None, recent: VecDeque::new(), flip_s: 0.0, window: Vec::new(), reported_s: 0.0, said_waiting: false }
    }

    fn settle_s(&self) -> f64 {
        self.cfg.length_s.map_or(SETTLE_S, |l| SETTLE_S.min(l / 4.0))
    }

    /// A present `now_s` after the first, with the run's call totals: the lines to log. `unix_s` stamps
    /// the lines the harness cuts the run by.
    pub(crate) fn present(&mut self, now_s: f64, unix_s: f64, totals: Counts) -> Vec<String> {
        self.present += 1;
        let Some((then, before)) = self.last.replace((now_s, totals)) else { return Vec::new() };
        let frame: Frame = (now_s - then, std::array::from_fn(|i| totals[i].saturating_sub(before[i])));
        let mut lines = Vec::new();
        match self.mode {
            WAITING => {
                self.recent.push_back((now_s, frame));
                while self.recent.front().is_some_and(|&(t, _)| now_s - t > NORMAL_SPAN_S) {
                    self.recent.pop_front();
                }
                if now_s < self.cfg.after_s {
                    return lines;
                }
                let drawn = frame.1[Kind::Draw as usize] + frame.1[Kind::Indirect as usize];
                if drawn < self.cfg.min_draws {
                    if !std::mem::replace(&mut self.said_waiting, true) {
                        lines.push(format!("free hooks: the time has come but the last frame drew {drawn} (< {}): waiting for the world", self.cfg.min_draws));
                    }
                    return lines;
                }
                self.mode = WINDOW;
                self.flip_s = now_s;
                self.reported_s = now_s;
                lines.push(format!("free hooks: window begins unix={unix_s:.6} present={} after={now_s:.1}s", self.present));
                let normal: Vec<Frame> = self.recent.drain(..).map(|(_, f)| f).collect();
                lines.push(format!("free hooks: normal {}", stats(&normal)));
            }
            WINDOW => {
                let since = now_s - self.flip_s;
                if since - frame.0 >= self.settle_s() {
                    self.window.push(frame);
                }
                let done = self.cfg.length_s.is_some_and(|l| since >= l);
                if done || now_s - self.reported_s >= REPORT_S {
                    self.reported_s = now_s;
                    lines.push(format!("free hooks: window {}", stats(&self.window)));
                }
                if done {
                    self.mode = DONE;
                    lines.push(format!("free hooks: window done unix={unix_s:.6} present={}", self.present));
                }
            }
            _ => {}
        }
        lines
    }
}

/// `frames=.. span_s=.. fps=.. frame_ms mean=.. p50=.. p90=.. p99=.. max=.. per_frame draws=..`.
pub(crate) fn stats(frames: &[Frame]) -> String {
    let n = frames.len();
    if n == 0 {
        return "frames=0".to_owned();
    }
    let mut ms: Vec<f64> = frames.iter().map(|f| f.0 * 1e3).collect();
    ms.sort_by(f64::total_cmp);
    let span: f64 = frames.iter().map(|f| f.0).sum();
    let at = |q: f64| ms[((q * n as f64) as usize).min(n - 1)];
    let mut out = format!(
        "frames={n} span_s={span:.2} fps={:.2} frame_ms mean={:.2} p50={:.2} p90={:.2} p99={:.2} max={:.2} per_frame",
        n as f64 / span.max(1e-9),
        span * 1e3 / n as f64,
        at(0.5),
        at(0.9),
        at(0.99),
        ms[n - 1],
    );
    for (k, name) in NAMES.iter().enumerate() {
        let total: u64 = frames.iter().map(|f| f.1[k]).sum();
        out.push_str(&format!(" {name}={:.1}", total as f64 / n as f64));
    }
    out
}

/// The title presented: the one place the switch flips.
pub(crate) fn on_present() {
    if mode() == OFF {
        return;
    }
    let Some(cfg) = config() else { return };
    static STATE: parking_lot::Mutex<Option<(std::time::Instant, Phases)>> = parking_lot::Mutex::new(None);
    let mut state = STATE.lock();
    let (first, phases) = state.get_or_insert_with(|| (std::time::Instant::now(), Phases::new(cfg)));
    let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
    let before = phases.mode;
    let lines = phases.present(first.elapsed().as_secs_f64(), unix, totals());
    MODE.store(phases.mode, Ordering::Release);
    if phases.mode == DONE && before != DONE {
        // The harness stops the run on the line below: the window's events go to the file first.
        victory_core::critpath::flush();
    }
    for line in lines {
        tracing::info!("{line}");
    }
}
