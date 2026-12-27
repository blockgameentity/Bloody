//! The title's clock locked to presents from the first world frame on (`VICTORY_FRAME_CLOCK=<ms>`, off by default).
//!
//! The test scene is a cutscene on the title's clock, so a run slowed by dumps shows another shot at "43 s". With this switch:
//!
//! - **Until the world** the title's clocks run as ever (`VICTORY_SPEED` included): boot is not locked.
//! - **From the first world frame on** (the first present whose frame recorded at least [`WORLD_DRAWS`] draws) every clock the title
//!   reads moves by exactly the step per present. Present `n` after the first world frame is at title time `n * step` in every run.
//! - **Between presents** a query moves the clock by [`CREEP_NS`] (by [`SPIN_CREEP_NS`] once a thread asked [`SPIN_AFTER`] times in one
//!   frame), so a loop that spins on the clock ends. All threads share one value, so an interval taken across threads is never
//!   negative. The creep stays below the next present's time and is not carried over it.
//! - **Nothing hangs on it.** Without a present for [`STALL_NS`] of real time the clock runs on at 1/[`STALL_RATE`] of real time until
//!   the next one. Each such stretch is counted ([`Status::stalls`]): title time after it is no longer `n * step`. Time inside our own
//!   present (a dump, a picture) is held and does not count ([`hold`]).
//! - **A present waits for the sound** of the frame before it ([`sound_due`]): the title renders sound in real time, and its cutscenes
//!   follow the sound it really rendered. So a locked run is no faster than `VICTORY_FRAME_CLOCK_SOUND_MS` allows (30 fps at 10).
//! - **Waits** ([`Deadline`]): a timeout or `Sleep` up to one step long ends after that much real or title time, whichever is first; a
//!   longer one is title time.
//!
//! `VICTORY_DUMP_AT=w:..` and `VICTORY_SHOTS` without the clock only *observe*: the first world frame is found in the same way and the
//! time after it is real time.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst}};
use std::time::{Duration, Instant};

/// Draws and indirect calls of one frame from which it is a world frame (menus and loading screens make 3 to 17, the world thousands).
pub const WORLD_DRAWS: u64 = 200;
/// How far one query moves the clock.
pub const CREEP_NS: u64 = 1;
/// How far a query moves it once its thread asked [`SPIN_AFTER`] times since the last present.
pub const SPIN_CREEP_NS: u64 = 50;
pub const SPIN_AFTER: u32 = 1_000;
/// The creep ends this far below the next present's time.
const MARGIN_NS: u64 = 1_000;
/// Real time without a present after which the clock runs on.
pub const STALL_NS: u64 = 1_000_000_000;
pub const STALL_RATE: u64 = 4;
/// Longest a present waits for the sound of the frame before it ([`sound_due`]).
const SOUND_WAIT: Duration = Duration::from_millis(250);
/// Longest nap of a wait before it looks at the clock again.
const SLICE: Duration = Duration::from_millis(4);
/// Presents whose title time is kept for work done after the present returned.
const RING: usize = 1024;

const WAITING: u8 = 0;
const ENGAGING: u8 = 1;
const ENGAGED: u8 = 2;

struct Clock {
    /// Ns a present; `None` = observe only.
    step: Option<u64>,
    phase: AtomicU8,
    /// Title ns at the first world frame, and Unix ns there.
    base: AtomicU64,
    wall: AtomicU64,
    /// Title ns of the last present, and what the clock shows now.
    floor: AtomicU64,
    now: AtomicU64,
    /// Real ns of the last present's end.
    last: AtomicU64,
    /// Real ns of the first world frame, and its number.
    world_real: AtomicU64,
    world_frame: AtomicU64,
    presents: AtomicU64,
    holds: AtomicU32,
    stalls: AtomicU64,
    /// The present count (plus one) the last stall was counted in.
    stalled_in: AtomicU64,
    draws: AtomicU64,
    ring: [(AtomicU64, AtomicU64); RING],
}

thread_local! {
    /// `(presents seen, queries since)`.
    static ASKED: Cell<(u64, u32)> = const { Cell::new((u64::MAX, 0)) };
}

/// What a present did to the clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Boot,
    First,
    World,
}

impl Clock {
    fn new(step: Option<u64>) -> Clock {
        let zero = || AtomicU64::new(0);
        Clock {
            step: step.map(|s| s.max(10 * MARGIN_NS)),
            phase: AtomicU8::new(WAITING),
            base: zero(),
            wall: zero(),
            floor: zero(),
            now: zero(),
            last: zero(),
            world_real: zero(),
            world_frame: zero(),
            presents: zero(),
            holds: AtomicU32::new(0),
            stalls: zero(),
            stalled_in: zero(),
            draws: zero(),
            ring: [const { (AtomicU64::new(u64::MAX), AtomicU64::new(0)) }; RING],
        }
    }

    fn engaged(&self) -> bool {
        self.phase.load(Acquire) == ENGAGED
    }

    /// The step once the clock is locked.
    fn locked(&self) -> Option<u64> {
        self.step.filter(|_| self.engaged())
    }

    /// Present `frame`, which ends a frame of `draws_total - (the last total)` draws. `host` = the title's clock before the lock.
    fn present(&self, frame: u64, draws_total: u64, real: u64, host: impl Fn() -> u64, wall: u64) -> Step {
        let drawn = draws_total.saturating_sub(self.draws.swap(draws_total, AcqRel));
        let step = if self.engaged() {
            self.presents.fetch_add(1, AcqRel);
            if let Some(step) = self.step {
                // Past a stall the clock may be ahead already: it never goes back.
                let floor = (self.floor.load(Acquire) + step).max(self.now.load(Acquire));
                self.floor.store(floor, Release);
                self.now.fetch_max(floor, AcqRel);
            }
            Step::World
        } else if drawn >= WORLD_DRAWS {
            self.phase.store(ENGAGING, SeqCst);
            // Above every value a reader took from the host's clock before it saw ENGAGING.
            let base = host() + MARGIN_NS;
            self.base.store(base, Release);
            self.floor.store(base, Release);
            self.now.store(base, Release);
            self.wall.store(wall, Release);
            self.last.store(real, Release);
            self.world_real.store(real, Release);
            self.world_frame.store(frame, Release);
            self.phase.store(ENGAGED, SeqCst);
            Step::First
        } else {
            return Step::Boot;
        };
        self.last.store(real, Release);
        let slot = &self.ring[frame as usize % RING];
        slot.0.store(u64::MAX, Release);
        slot.1.store(self.since_world(real), Release);
        slot.0.store(frame, Release);
        step
    }

    /// Ns after the first world frame at the last present: title time, or real time when only observing.
    fn since_world(&self, real: u64) -> u64 {
        match self.step {
            Some(_) => self.floor.load(Acquire) - self.base.load(Acquire),
            None => real.saturating_sub(self.world_real.load(Acquire)),
        }
    }

    fn at_frame(&self, frame: u64) -> Option<u64> {
        let slot = &self.ring[frame as usize % RING];
        let ns = slot.1.load(Acquire);
        (slot.0.load(Acquire) == frame).then_some(ns)
    }

    /// The locked clock; `asks` = a query of the title, which creeps, and not a look of ours.
    fn read(&self, step: u64, real: u64, asks: bool) -> u64 {
        let floor = self.floor.load(Acquire);
        let limit = floor + step - MARGIN_NS;
        let since = real.saturating_sub(self.last.load(Acquire));
        if since > STALL_NS && self.holds.load(Acquire) == 0 {
            let present = self.presents.load(Acquire) + 1;
            if self.stalled_in.swap(present, AcqRel) != present {
                self.stalls.fetch_add(1, AcqRel);
            }
            let at = limit + (since - STALL_NS) / STALL_RATE;
            return self.now.fetch_max(at, AcqRel).max(at);
        }
        let now = self.now.load(Acquire);
        if !asks || now >= limit {
            return now;
        }
        let presents = self.presents.load(Relaxed);
        let creep = ASKED.with(|a| {
            let (seen, n) = a.get();
            let n = if seen == presents { n.saturating_add(1) } else { 0 };
            a.set((presents, n));
            if n < SPIN_AFTER { CREEP_NS } else { SPIN_CREEP_NS }
        });
        self.now.fetch_add(creep, AcqRel) + creep
    }

    /// The title's time: the locked clock, or `host` before it. No thread sees it go back at the lock.
    fn title(&self, host: impl Fn() -> u64, real: impl Fn() -> u64, asks: bool) -> u64 {
        loop {
            match self.phase.load(SeqCst) {
                ENGAGED => {
                    return match self.step {
                        Some(step) => self.read(step, real(), asks),
                        None => host(),
                    };
                }
                WAITING => {
                    let at = host();
                    if self.phase.load(SeqCst) == WAITING {
                        return at;
                    }
                }
                _ => std::thread::yield_now(),
            }
        }
    }
}

/// 0 unread, 1 off, 2 on.
static STATE: AtomicU8 = AtomicU8::new(0);
static CLOCK: OnceLock<Option<Clock>> = OnceLock::new();
/// The title's clock before the lock, ns (`w32_base::clock::now_ns` on Linux).
static HOST: OnceLock<fn() -> u64> = OnceLock::new();

#[inline]
fn clock() -> Option<&'static Clock> {
    match STATE.load(Relaxed) {
        1 => None,
        2 => CLOCK.get().and_then(Option::as_ref),
        _ => init(),
    }
}

#[cold]
fn init() -> Option<&'static Clock> {
    let made = CLOCK.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
        let asked = var("VICTORY_FRAME_CLOCK").filter(|v| v.trim() != "0");
        let step = parse_step(asked.as_deref());
        if let (Some(asked), None) = (&asked, step) {
            tracing::error!(asked, "VICTORY_FRAME_CLOCK wants 0.1 to 1000 milliseconds a present: ignored");
        }
        if step.is_some() && crate::frame_clock::enabled() {
            tracing::error!("VICTORY_FRAME_STEP locks the clock from the boot on: VICTORY_FRAME_CLOCK is ignored");
            return None;
        }
        let watched = var("VICTORY_SHOTS").is_some() || var("VICTORY_DUMP_AT").is_some_and(|v| v.starts_with("w:"));
        if let Some(ns) = step {
            tracing::info!(step_ms = ns as f64 / 1e6, "VICTORY_FRAME_CLOCK: the title's clocks move by one step a present from the first world frame on");
        } else if !watched {
            return None;
        }
        Some(Clock::new(step))
    });
    STATE.store(if made.is_some() { 2 } else { 1 }, Release);
    made.as_ref()
}

/// `"33.333"` (ms) in ns; `None` for anything but 0.1 to 1000.
pub fn parse_step(text: Option<&str>) -> Option<u64> {
    let ms: f64 = text?.trim().parse().ok()?;
    (0.1..=1000.0).contains(&ms).then(|| (ms * 1e6).round() as u64)
}

fn real_ns() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

fn wall_ns() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

fn host_ns() -> u64 {
    HOST.get().map_or_else(real_ns, |f| f())
}

/// Whether `VICTORY_FRAME_CLOCK` will lock, or has locked, the clock.
#[inline]
pub fn locks() -> bool {
    clock().is_some_and(|c| c.step.is_some())
}

/// Whether the clock is locked now.
#[inline]
pub fn locked() -> bool {
    clock().is_some_and(|c| c.locked().is_some())
}

/// The title's time for one of its own queries; `None` = the switch is off, ask `host` yourself. `host` is the title's clock without us.
#[inline]
pub fn query(host: fn() -> u64) -> Option<u64> {
    let c = clock().filter(|c| c.step.is_some())?;
    let host = *HOST.get_or_init(|| host);
    Some(c.title(host, real_ns, true))
}

/// The title's time for our own use (audio, waits): moves nothing. `None` = the switch is off.
#[inline]
pub fn peek() -> Option<u64> {
    let c = clock().filter(|c| c.step.is_some())?;
    Some(c.title(host_ns, real_ns, false))
}

/// Unix ns of the title's date while the clock is locked.
#[inline]
pub fn wall() -> Option<u64> {
    let c = clock()?;
    let step = c.locked()?;
    Some(c.wall.load(Acquire) + c.read(step, real_ns(), true).saturating_sub(c.base.load(Acquire)))
}

/// Title ns at which the sound clock takes its next period; `u64::MAX` = nothing to wait for.
static SOUND_DUE: AtomicU64 = AtomicU64::new(u64::MAX);
static SOUND_WAITERS: AtomicUsize = AtomicUsize::new(0);
static SOUND_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
static SOUND_CV: parking_lot::Condvar = parking_lot::Condvar::new();

/// `VICTORY_WORLD_CLOCK_SOUND_CONDVAR` (default on; `=0|off|false` disables): wake `wait_sound` via
/// a `parking_lot::Condvar` when `sound_due` advances instead of sleeping in 250 us polling slices.
#[inline]
fn sound_condvar_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("VICTORY_WORLD_CLOCK_SOUND_CONDVAR")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"))
    })
}

/// The sound clock (`audio_title_clock`) says when its next period is due; `None` = presents do not wait for it.
pub fn sound_due(at: Option<u64>) {
    SOUND_DUE.store(at.unwrap_or(u64::MAX), SeqCst);
    if sound_condvar_on() && SOUND_WAITERS.load(SeqCst) > 0 {
        let _g = SOUND_LOCK.lock();
        SOUND_CV.notify_all();
    }
}

/// Waits until every period due by `floor` was taken; `false` = `limit` ran out first.
fn wait_sound(due: &AtomicU64, floor: u64, limit: Duration) -> bool {
    let cv = sound_condvar_on().then_some((&SOUND_LOCK, &SOUND_CV, &SOUND_WAITERS));
    wait_sound_with(due, floor, limit, cv)
}

fn wait_sound_with(
    due: &AtomicU64,
    floor: u64,
    limit: Duration,
    cv: Option<(&parking_lot::Mutex<()>, &parking_lot::Condvar, &AtomicUsize)>,
) -> bool {
    if due.load(Acquire) > floor {
        return true;
    }
    let until = Instant::now() + limit;
    if let Some((lock, condvar, waiters)) = cv {
        let mut g = lock.lock();
        waiters.fetch_add(1, SeqCst);
        let mut ok = true;
        while due.load(SeqCst) <= floor {
            if condvar.wait_until(&mut g, until).timed_out() && due.load(SeqCst) <= floor {
                ok = false;
                break;
            }
        }
        waiters.fetch_sub(1, AcqRel);
        return ok;
    }
    while due.load(Acquire) <= floor {
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_micros(250));
    }
    true
}

/// Present `frame`; `draws_total` = the draws and indirect calls the title recorded so far.
#[inline]
pub fn on_present(frame: u64, draws_total: impl Fn() -> u64) {
    if let Some(c) = clock() {
        on_present_of(c, frame, draws_total());
    }
}

fn on_present_of(c: &Clock, frame: u64, draws_total: u64) {
    if c.locked().is_some() && !wait_sound(&SOUND_DUE, c.floor.load(Acquire), SOUND_WAIT) {
        static LATE: AtomicU64 = AtomicU64::new(0);
        let late = LATE.fetch_add(1, Relaxed) + 1;
        if late.is_power_of_two() {
            tracing::warn!(late, "world clock: a present went on before the sound of the last frame was taken");
        }
    }
    let real = real_ns();
    match c.present(frame, draws_total, real, host_ns, wall_ns()) {
        Step::Boot => return,
        Step::First => {
            tracing::info!("world clock: first world frame={frame} title_s={:.3} locked={}", c.base.load(Acquire) as f64 / 1e9, c.step.is_some());
        }
        Step::World => {}
    }
    // A line a second, and at each new stall: what the soak reports is the last one.
    static SAID: AtomicU64 = AtomicU64::new(0);
    static STALLS: AtomicU64 = AtomicU64::new(0);
    let stalls = c.stalls.load(Acquire);
    let due = real >= SAID.load(Acquire) + 1_000_000_000;
    if due || STALLS.swap(stalls, AcqRel) != stalls {
        SAID.store(real, Release);
        let s = status_of(c, real);
        tracing::info!("world clock: title_s={:.3} real_s={:.3} presents={} stalls={}", s.title_s, s.real_s, s.presents, s.stalls);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Status {
    /// Title and real seconds since the first world frame.
    pub title_s: f64,
    pub real_s: f64,
    pub presents: u64,
    pub stalls: u64,
}

fn status_of(c: &Clock, real: u64) -> Status {
    Status {
        title_s: c.since_world(real) as f64 / 1e9,
        real_s: real.saturating_sub(c.world_real.load(Acquire)) as f64 / 1e9,
        presents: c.presents.load(Acquire),
        stalls: c.stalls.load(Acquire),
    }
}

/// Seconds after the first world frame at the last present; `None` before it, or with nothing that watches for it.
pub fn since_world() -> Option<f64> {
    let c = clock().filter(|c| c.engaged())?;
    Some(c.since_world(real_ns()) as f64 / 1e9)
}

/// Seconds after the first world frame at present `frame` (one of the last 1,024).
pub fn at_frame(frame: u64) -> Option<f64> {
    clock().filter(|c| c.engaged())?.at_frame(frame).map(|ns| ns as f64 / 1e9)
}

/// Keeps the stall rule from running the clock on while our own work holds the title up.
pub struct Hold(Option<&'static Clock>);

/// Held while the guard lives; the next second without a present counts from its end.
#[inline]
pub fn hold() -> Hold {
    let c = clock().filter(|c| c.step.is_some());
    if let Some(c) = c {
        c.holds.fetch_add(1, AcqRel);
    }
    Hold(c)
}

impl Drop for Hold {
    fn drop(&mut self) {
        if let Some(c) = self.0 {
            c.last.fetch_max(real_ns(), AcqRel);
            c.holds.fetch_sub(1, AcqRel);
        }
    }
}

/// The end of a timed wait that began while the clock was locked.
#[derive(Clone, Copy, Debug)]
pub struct Deadline {
    title: u64,
    /// Only a wait of at most one step: real time may end it too.
    real: Option<Instant>,
}

impl Deadline {
    /// `None` = the clock is not locked: the wait is real time.
    pub fn after(wait: Duration) -> Option<Deadline> {
        let step = clock()?.locked()?;
        let ns = wait.as_nanos().min(u128::from(u64::MAX / 4)) as u64;
        Some(Deadline { title: peek()? + ns, real: (ns <= step).then(|| Instant::now() + wait) })
    }

    /// How long to wait before looking again (a few ms at most), `None` once it is over.
    pub fn left(&self) -> Option<Duration> {
        let now = peek()?;
        if now >= self.title {
            return None;
        }
        match self.real {
            Some(until) => until.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()).map(|d| d.min(SLICE)),
            None => Some(SLICE),
        }
    }
}

/// Sleeps `wait` of the title's time; real time while the clock is not locked.
pub fn sleep(wait: Duration) {
    match Deadline::after(wait) {
        None => std::thread::sleep(wait),
        Some(until) => {
            while let Some(left) = until.left() {
                std::thread::sleep(left);
            }
        }
    }
}

#[cfg(test)]
#[path = "world_clock_tests.rs"]
mod tests;
