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

mod relief;

/// The gate's state, driven by explicit instants so tests can step it.
#[derive(Default, Debug)]
pub(crate) struct Storm {
    /// The storm lasts until this instant (pushed on by each refusal).
    until: Option<Instant>,
    began: Option<Instant>,
    refusals: u64,
    /// Builds admitted and not yet finished.
    inflight: usize,
    /// Known store hits admitted and not yet finished (their own small gate in a storm).
    inflight_cheap: usize,
    /// When the last storm ended: admission ramps 1, 2, 4 from here.
    ramp_from: Option<Instant>,
}

impl Storm {
    pub(crate) fn active(&self, now: Instant) -> bool {
        self.until.is_some_and(|until| now < until)
    }

    /// Whether one more build may enter now, `cap` builds at once outside a
    /// storm (0 = no cap) and one inside one.
    pub(crate) fn admits(&self, now: Instant, cap: usize) -> bool {
        let cap = self.cold_cap(now, cap, ramp_step());
        cap == 0 || self.inflight < cap
    }

    /// The cap on cold builds at `now`: 1 in a storm, then 1, 2, 4 (one doubling
    /// per `step`) until [`RAMP_TOP`], then `cap` (0 = none).
    pub(crate) fn cold_cap(&self, now: Instant, cap: usize, step: Duration) -> usize {
        if self.active(now) {
            return 1;
        }
        let Some(from) = self.ramp_from.filter(|_| !step.is_zero()) else {
            return cap;
        };
        let steps = (now.saturating_duration_since(from).as_millis() / step.as_millis().max(1)).min(6) as u32;
        let ramp = 1usize << steps;
        if ramp >= RAMP_TOP {
            cap
        } else if cap == 0 {
            ramp
        } else {
            ramp.min(cap)
        }
    }

    /// Whether a known store hit may enter: in a storm `storm_cheap` at once
    /// (their own small gate, so ms-long imports never queue behind a cold
    /// compile that is itself waiting out the driver), else as a cold build
    /// would outside a storm (no ramp: a hit costs the driver nothing to refuse).
    pub(crate) fn admits_cheap(&self, now: Instant, cap: usize, storm_cheap: usize) -> bool {
        if self.active(now) {
            return self.inflight_cheap < storm_cheap;
        }
        cap == 0 || self.inflight + self.inflight_cheap < cap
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
        self.ramp_from = None;
        began
    }

    /// The storm that is over at `now`: `(how long it lasted, refusals)`, once.
    pub(crate) fn ended(&mut self, now: Instant) -> Option<(Duration, u64)> {
        if self.active(now) {
            return None;
        }
        let began = self.began.take()?;
        let until = self.until.take().unwrap_or(now);
        self.ramp_from = Some(until);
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
    inflight_cheap: 0,
    ramp_from: None,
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
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

#[cold]
fn init_enabled(cell: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_DRIVER_GATE").is_some_and(|v| v == "0");
    cell.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// Whether the driver is refusing builds now: nothing may enter it on a thread of the title then.
pub(crate) fn storming() -> bool {
    enabled() && STATE.lock().active(Instant::now())
}

fn cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| env_u64("VICTORY_DRIVER_CREATES").unwrap_or(0) as usize)
}

fn hold() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| env_u64("VICTORY_DRIVER_STORM_MS").unwrap_or(2000)))
}

/// Cold builds admitted at once by the ramp stop being a ramp at this count.
const RAMP_TOP: usize = 8;

/// `VICTORY_DRIVER_RAMP_MS` (default 400, 0 = release at once as before): one
/// doubling of the cold-build cap per this long after a storm ends.
fn ramp_step() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| env_u64("VICTORY_DRIVER_RAMP_MS").unwrap_or(400)))
}

/// `VICTORY_DRIVER_STORM_CHEAP` (default 2, 0 = hits wait like cold builds):
/// known store hits admitted at once during a storm.
fn storm_cheap() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| env_u64("VICTORY_DRIVER_STORM_CHEAP").unwrap_or(2) as usize)
}

/// A cold build about to enter the driver with the cgroup within `VICTORY_RELIEVE_HEADROOM_MIB` (3072) of
/// its limit first asks the kernel to shed file cache (b15: the driver's allocations failed at 23.9-24.5 of
/// 24.6 GiB). One look per 100 ms (`pagecache::memcg` reads three small files), one reclaim per 500 ms
/// (`relief`: how much is asked).
fn relieve() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    {
        let mut last = LAST.lock();
        if last.is_some_and(|t| t.elapsed() < Duration::from_millis(100)) {
            return;
        }
        *last = Some(Instant::now());
    }
    let floor = env_u64("VICTORY_RELIEVE_HEADROOM_MIB").unwrap_or(3072) << 20;
    if floor > 0
        && let Some(m) = victory_core::pagecache::memcg()
        && m.headroom() < floor
    {
        relief::shed(Some(m));
    }
}

/// A build admitted by [`enter`]; leaving lets the next one in.
pub(crate) struct Pass(bool);

impl Drop for Pass {
    fn drop(&mut self) {
        let mut state = STATE.lock();
        if self.0 {
            state.inflight_cheap -= 1;
        } else {
            state.inflight -= 1;
        }
        drop(state);
        CHANGED.notify_all();
    }
}

/// Waits until a graphics build may enter the driver (`None` with the gate off).
/// `cheap` = a known store hit (`known_hot`, not on the slow list).
pub(crate) fn enter(cheap: bool) -> Option<Pass> {
    if !enabled() {
        return None;
    }
    let cheap = cheap && storm_cheap() > 0;
    let cap = cap();
    if !cheap {
        relieve();
    }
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
        let admitted = if cheap {
            state.admits_cheap(now, cap, storm_cheap())
        } else {
            state.admits(now, cap)
        };
        if admitted {
            if cheap {
                state.inflight_cheap += 1;
            } else {
                state.inflight += 1;
            }
            if waited {
                WAITS.fetch_add(1, Relaxed);
                WAIT_MS.fetch_add(started.elapsed().as_millis() as u64, Relaxed);
            }
            return Some(Pass(cheap));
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
        // The cgroup near its limit is the candidate cause: ask the kernel to shed file cache now.
        let reclaimed = relief::shed(None);
        tracing::warn!(
            storm = n,
            inflight,
            hold_ms = hold().as_millis() as u64,
            reclaimed,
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
                let mut stat = victory_core::pagecache::Memcg::default();
                if let Some(t) = read("memory.stat") {
                    victory_core::pagecache::parse_stat(&t, &mut stat);
                }
                let (hits, kills) = read("memory.events").map_or((0, 0), |e| events(&e));
                let name = dir
                    .file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                out.push(format!(
                    "{name} {}/{} MiB (anon {} file {} shmem {}) max_events={hits} oom_kill={kills}",
                    current >> 20,
                    max >> 20,
                    stat.anon >> 20,
                    stat.file >> 20,
                    stat.shmem >> 20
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
    state.ramp_from = None;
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
    fn a_storm_admits_known_hits_through_their_own_small_gate() {
        let t0 = Instant::now();
        let mut s = Storm::default();
        s.refused(t0, Duration::from_millis(2000));
        s.inflight = 1; // a cold build is in
        assert!(!s.admits(t0, 0), "cold waits");
        assert!(s.admits_cheap(t0, 0, 2), "a hit does not wait behind it");
        s.inflight_cheap = 2;
        assert!(!s.admits_cheap(t0, 0, 2), "the small gate is full");
        let after = t0 + Duration::from_secs(3);
        s.inflight_cheap = 5;
        assert!(s.admits_cheap(after, 0, 2), "outside a storm hits are not capped");
    }

    #[test]
    fn after_a_storm_cold_admission_ramps_1_2_4_then_opens() {
        let t0 = Instant::now();
        let step = Duration::from_millis(400);
        let mut s = Storm::default();
        s.refused(t0, Duration::from_millis(100));
        let end = t0 + Duration::from_millis(100);
        assert_eq!(s.cold_cap(t0, 0, step), 1);
        assert!(s.ended(end).is_some());
        let at = |ms: u64| end + Duration::from_millis(ms);
        assert_eq!(s.cold_cap(at(0), 0, step), 1);
        assert_eq!(s.cold_cap(at(450), 0, step), 2);
        assert_eq!(s.cold_cap(at(850), 0, step), 4);
        assert_eq!(s.cold_cap(at(1300), 0, step), 0, "8 or more = the configured cap (none)");
        assert_eq!(s.cold_cap(at(450), 1, step), 1, "never above the configured cap");
        assert_eq!(s.cold_cap(at(0), 0, Duration::ZERO), 0, "ramp off = old");
        s.refused(at(500), Duration::from_millis(100));
        assert_eq!(s.cold_cap(at(550), 0, step), 1, "a new refusal restarts it");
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
        let pass = enter(false);
        if enabled() {
            assert_eq!(STATE.lock().inflight, before + 1);
        }
        drop(pass);
        assert_eq!(STATE.lock().inflight, before);
    }
}
