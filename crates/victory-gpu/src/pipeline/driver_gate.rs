//! How many graphics pipeline builds are inside the driver at once, and a
//! "storm" mode while the driver keeps answering `VK_ERROR_UNKNOWN`.
//!
//! The refusal bursts of `target/loop/b5`..`b11` (2026-12-12) come in
//! clusters: in `b11` five creates were refused within 20 ms at 18:01:01.84
//! and four more within 20 ms at :03.03; in `b9` four `depth_copy` creates on
//! the recording thread were refused within 1 ms; slow creates that succeed
//! also return together (`b6` 14:54:05.729: three creates of 3.5-6.9 s; `b4`
//! 11:39:59.056: four of ~680 ms). The driver is in one state that fails or
//! stalls everything for 1.6-9 s, and every worker that enters it meanwhile
//! spends its time there for nothing (`b11`: the 2 lighting workers sat in
//! refused creates while 159 `TL_PS_*` waited behind them).
//!
//! So: once a create is refused with `VK_ERROR_UNKNOWN` (`driver_retry::note`)
//! the gate is in a storm for `VICTORY_DRIVER_STORM_MS` (default 2000) after
//! the *last* such refusal, and admits one graphics build at a time; every
//! other build waits here (and is retried by its own backoff if it is refused
//! too). Outside a storm the gate admits `VICTORY_DRIVER_CREATES` builds at
//! once (default 0 = no cap). `VICTORY_DRIVER_GATE=0` turns both off.
//!
//! Each storm is logged when it begins and ends, with this process's cgroup
//! memory state (`memory.current`/`memory.max` and the `max`/`oom_kill` counts
//! of `memory.events` of every limited level): the candidate cause not ruled
//! out by the logs is direct reclaim at `victory-heavy.slice`'s 24 GiB limit
//! (its `memory.events` showed `max 313202`, swap `fail 45994` on 2026-12-12).
//! Lines: `driver storm begins ...`, `driver storm ended ...`. Counters:
//! `driver_gate.storms`, `driver_gate.waits`, `driver_gate.wait_ms`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

/// The gate's state, driven by explicit instants so tests can step it.
#[derive(Default, Debug)]
pub(crate) struct Storm {
    /// The storm lasts until this instant (pushed on by each refusal).
    until: Option<Instant>,
    began: Option<Instant>,
    refusals: u64,
    /// Builds admitted and not yet finished.
    inflight: usize,
}

impl Storm {
    pub(crate) fn active(&self, now: Instant) -> bool {
        self.until.is_some_and(|until| now < until)
    }

    /// Whether one more build may enter now, `cap` builds at once outside a
    /// storm (0 = no cap) and one inside one.
    pub(crate) fn admits(&self, now: Instant, cap: usize) -> bool {
        let cap = if self.active(now) { 1 } else { cap };
        cap == 0 || self.inflight < cap
    }

    /// A `VK_ERROR_UNKNOWN` refusal at `now`: the storm lasts `hold` past it.
    /// `true` when this refusal began a storm.
    pub(crate) fn refused(&mut self, now: Instant, hold: Duration) -> bool {
        let began = !self.active(now) && self.began.is_none();
        if began {
            self.began = Some(now);
            self.refusals = 0;
        }
        self.refusals += 1;
        self.until = Some(now + hold);
        began
    }

    /// The storm that is over at `now`: `(how long it lasted, refusals)`, once.
    pub(crate) fn ended(&mut self, now: Instant) -> Option<(Duration, u64)> {
        if self.active(now) {
            return None;
        }
        let began = self.began.take()?;
        let until = self.until.take().unwrap_or(now);
        Some((
            until.saturating_duration_since(began),
            std::mem::take(&mut self.refusals),
        ))
    }

    /// When a waiter should look again: the storm's end, or soon.
    fn next_look(&self, now: Instant) -> Instant {
        let soon = now + Duration::from_millis(50);
        self.until
            .filter(|&until| until > now)
            .map_or(soon, |until| until.min(soon))
    }
}

static STATE: Mutex<Storm> = Mutex::new(Storm {
    until: None,
    began: None,
    refusals: 0,
    inflight: 0,
});
static CHANGED: Condvar = Condvar::new();
static STORMS: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);
static WAIT_MS: AtomicU64 = AtomicU64::new(0);

fn fields(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("driver_gate.storms", &STORMS),
        ("driver_gate.waits", &WAITS),
        ("driver_gate.wait_ms", &WAIT_MS),
    ] {
        out.push((name.to_owned(), v.load(Relaxed)));
    }
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// `VICTORY_DRIVER_GATE=0` turns the gate off (no storm mode, no cap).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_DRIVER_GATE").is_some_and(|v| v == "0"))
}

fn cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| env_u64("VICTORY_DRIVER_CREATES").unwrap_or(0) as usize)
}

fn hold() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| env_u64("VICTORY_DRIVER_STORM_MS").unwrap_or(2000)))
}

/// A build admitted by [`enter`]; leaving lets the next one in.
pub(crate) struct Pass(());

impl Drop for Pass {
    fn drop(&mut self) {
        STATE.lock().inflight -= 1;
        CHANGED.notify_all();
    }
}

/// Waits until a graphics build may enter the driver (`None` with the gate off).
pub(crate) fn enter() -> Option<Pass> {
    if !enabled() {
        return None;
    }
    let cap = cap();
    let started = Instant::now();
    let mut waited = false;
    let mut state = STATE.lock();
    loop {
        let now = Instant::now();
        if let Some((lasted, refusals)) = state.ended(now) {
            tracing::warn!(
                lasted_ms = lasted.as_millis() as u64,
                refusals,
                memcg = %memcg_line(),
                "driver storm ended: graphics builds enter the driver {} again",
                if cap == 0 { "without a cap".to_owned() } else { format!("{cap} at a time") }
            );
        }
        if state.admits(now, cap) {
            state.inflight += 1;
            if waited {
                WAITS.fetch_add(1, Relaxed);
                WAIT_MS.fetch_add(started.elapsed().as_millis() as u64, Relaxed);
            }
            return Some(Pass(()));
        }
        waited = true;
        let look = state.next_look(now);
        CHANGED.wait_until(&mut state, look);
    }
}

/// A create was refused with `VK_ERROR_UNKNOWN` (`driver_retry::note`).
pub(crate) fn refused_unknown() {
    if !enabled() {
        return;
    }
    let now = Instant::now();
    let (over, began, inflight) = {
        let mut state = STATE.lock();
        // A storm that ran out with no build entering since is reported first.
        let over = state.ended(now);
        (over, state.refused(now, hold()), state.inflight)
    };
    if let Some((lasted, refusals)) = over {
        tracing::warn!(
            lasted_ms = lasted.as_millis() as u64,
            refusals,
            "driver storm ended"
        );
    }
    if began {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::counters::register_provider(fields));
        let n = STORMS.fetch_add(1, Relaxed) + 1;
        tracing::warn!(
            storm = n,
            inflight,
            hold_ms = hold().as_millis() as u64,
            memcg = %memcg_line(),
            "driver storm begins: a create was refused with VK_ERROR_UNKNOWN; graphics builds enter one at a time"
        );
    }
}

/// `max` and `oom_kill` of a `memory.events` file.
pub(crate) fn events(text: &str) -> (u64, u64) {
    let field = |key: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(key)?.strip_prefix(' ')?.trim().parse().ok())
            .unwrap_or(0)
    };
    (field("max"), field("oom_kill"))
}

/// This process's cgroup levels that have a `memory.max`, as one line.
fn memcg_line() -> String {
    #[cfg(target_os = "linux")]
    {
        const ROOT: &str = "/sys/fs/cgroup";
        let Some(own) = std::fs::read_to_string("/proc/self/cgroup").ok() else {
            return "?".into();
        };
        let Some(path) = own.lines().find_map(|l| l.strip_prefix("0::")) else {
            return "?".into();
        };
        let mut dir = std::path::Path::new(ROOT).join(path.trim().trim_start_matches('/'));
        let mut out = Vec::new();
        while dir != std::path::Path::new(ROOT) && dir.starts_with(ROOT) {
            let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok();
            if let Some(max) = read("memory.max").and_then(|m| super::giant_permit::parse_limit(&m))
            {
                let current: u64 = read("memory.current")
                    .and_then(|c| c.trim().parse().ok())
                    .unwrap_or(0);
                let (hits, kills) = read("memory.events").map_or((0, 0), |e| events(&e));
                let name = dir
                    .file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                out.push(format!(
                    "{name} {}/{} MiB max_events={hits} oom_kill={kills}",
                    current >> 20,
                    max >> 20
                ));
            }
            if !dir.pop() {
                break;
            }
        }
        if out.is_empty() {
            "no limited level".into()
        } else {
            out.join("; ")
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        "n/a".into()
    }
}

#[cfg(test)]
pub(crate) fn reset_for_tests() {
    let mut state = STATE.lock();
    state.until = None;
    state.began = None;
    state.refusals = 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outside_a_storm_the_cap_holds_and_zero_means_none() {
        let now = Instant::now();
        let mut s = Storm::default();
        assert!(s.admits(now, 0));
        s.inflight = 7;
        assert!(s.admits(now, 0), "no cap by default");
        assert!(!s.admits(now, 7));
        assert!(s.admits(now, 8));
    }

    #[test]
    fn a_storm_admits_one_build_until_hold_after_the_last_refusal_then_reports_once() {
        let t0 = Instant::now();
        let hold = Duration::from_millis(2000);
        let mut s = Storm::default();
        assert!(s.refused(t0, hold), "the first refusal begins a storm");
        assert!(s.admits(t0, 0), "nothing inside: one may enter");
        s.inflight = 1;
        assert!(!s.admits(t0, 0), "one at a time during a storm");
        let t1 = t0 + Duration::from_millis(1500);
        assert!(
            !s.refused(t1, hold),
            "a refusal inside the storm extends it"
        );
        assert!(
            !s.admits(t0 + Duration::from_millis(3000), 0),
            "still within hold of the last refusal"
        );
        assert_eq!(s.ended(t0 + Duration::from_millis(3000)), None);
        let after = t1 + hold;
        assert!(
            s.admits(after, 0),
            "over: the cap is the configured one again"
        );
        assert_eq!(s.ended(after), Some((Duration::from_millis(3500), 2)));
        assert_eq!(s.ended(after), None, "reported once");
        assert!(
            s.refused(after + Duration::from_secs(1), hold),
            "a later refusal is a new storm"
        );
    }

    #[test]
    fn a_waiter_looks_again_at_the_storms_end_or_within_50_ms() {
        let t0 = Instant::now();
        let mut s = Storm::default();
        assert_eq!(s.next_look(t0), t0 + Duration::from_millis(50));
        s.refused(t0, Duration::from_millis(20));
        assert_eq!(s.next_look(t0), t0 + Duration::from_millis(20));
    }

    #[test]
    fn memory_events_give_the_limit_hits_and_kills() {
        let text = "low 10\nhigh 0\nmax 313202\noom 1\noom_kill 1\noom_group_kill 0\n";
        assert_eq!(events(text), (313_202, 1));
        assert_eq!(events(""), (0, 0));
    }

    #[test]
    fn a_pass_is_counted_while_held() {
        let _serial = crate::test_serial::lock();
        reset_for_tests();
        let before = STATE.lock().inflight;
        let pass = enter();
        if enabled() {
            assert_eq!(STATE.lock().inflight, before + 1);
        }
        drop(pass);
        assert_eq!(STATE.lock().inflight, before);
    }
}
