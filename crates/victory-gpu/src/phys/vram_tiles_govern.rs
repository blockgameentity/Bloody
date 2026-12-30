//! The price of a promoted tile (`VICTORY_PROMOTE_GOVERN`, default on, `=0` = the flat price from before 2026-12-24).
//!
//! **Why (w240, 16.6 fps).** The promote worker slept 101 s of the run's ~115 s: `pace_owed_us` is `VICTORY_SEEK_PACE_US` (2 ms) times the
//! 50.5k tiles it uploaded, the emulated cost of the old `SEEK_HOLE` walk (`vram_seek_lock`), against 13.7 s of work. It was no different in
//! w238 (98 s, 49.0k tiles): the worker ran at its ~440 tiles/s cap in both, and what w240 released from bans and cooldowns queued behind it
//! (`not_promoted` read 41 -> 191 MB a frame, `pending` + `in_flight` 178 of them). The sleep is not there for `mprotect`. It is there because
//! promoting *everything* fast loses: w122 8.0 -> 4.5 fps, w138 8.5 -> 5.6 (`VICTORY_HOLE_PROBE=1`, 11k CPU-fault demotions). Most of
//! what the title stamps is never read by the GPU from host memory (77 % of w135's tiles), but the CPU may write it.
//!
//! **The rules.**
//! * A tile of a *cold* piece (no census frame saw a view of it read or written over PCIe, `vram_tiles_hot_order`) keeps the old price.
//! * A tile of a *hot* piece costs [`FLOOR_US`] (`VICTORY_PROMOTE_HOT_US`), and only while the title does not pay for it: more than
//!   [`FAULTS_S`] CPU-fault demotions a second (`VICTORY_PROMOTE_FAULTS_S`) double the price every [`WINDOW`], up to the old one; under half of
//!   that it halves again.
//! * The price is a rate, not a surcharge: the time a batch took counts towards it.
//! * A batch whose `mprotect` waited (> [`RELIEF_US`]) stood in line for the address-space lock, and a writer in that line holds up every page
//!   fault behind it. The worker then stays away as long as it waited (at most [`RELIEF_MAX_US`]) before it queues the next one. w240's slow
//!   batches (99 over 20 ms, 148 ms at most) look like that: `protect_wall_us` was 9.0 s of all batches' 13.7 s, with 0.7 s of CPU, while others
//!   held the lock. A smaller batch would stand in the same line more often; `slow_batches_{protect,other}` count which it was.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

/// Microseconds a hot tile costs at least: 2,000 tiles (125 MB) a second at most, four times the flat price's rate.
const FLOOR_US: u64 = 500;
/// Adaptive hot-tile floor under `VICTORY_TILES_QUIET_V2` / `VICTORY_PROMOTE_V4` when `VICTORY_PROMOTE_HOT_US`
/// is unset: 10,000 tiles/s (625 MB/s) ceiling while fault rate stays healthy (doubles back to `ceil` on storms).
const HOT_FLOOR_V2_US: u64 = 100;
/// Adaptive cold-tile starting price (500 us = 2,000 tiles/s), floor when backlog is deep (250 us = 4,000 tiles/s),
/// and idle floor when backlog is light (500 us).
const COLD_START_US: u64 = 500;
const COLD_FLOOR_V2_US: u64 = 250;
const COLD_IDLE_FLOOR_US: u64 = 500;
/// Cold backlog threshold (16 MiB = 256 tiles) above which the cold governor may drop to [`COLD_FLOOR_V2_US`].
const COLD_BACKLOG_ACCEL_TILES: u64 = 256;
/// CPU-fault demotions a second past which hot tiles get dearer (w240: 55 on average, 0.3 ms/frame of its critical path; w138's loss: ~140).
const FAULTS_S: u64 = 100;
/// How often the price is looked at.
const WINDOW: Duration = Duration::from_millis(500);
#[cfg(test)]
const RELIEF_US: u64 = 2_000;
#[cfg(test)]
const RELIEF_MAX_US: u64 = 20_000;

static PRICE_US: AtomicU64 = AtomicU64::new(0);
static PRICE_MAX_US: AtomicU64 = AtomicU64::new(0);
static RAISED: AtomicU64 = AtomicU64::new(0);
static LOWERED: AtomicU64 = AtomicU64::new(0);
static COLD_PRICE_US: AtomicU64 = AtomicU64::new(0);
static COLD_PRICE_MAX_US: AtomicU64 = AtomicU64::new(0);
static COLD_RAISED: AtomicU64 = AtomicU64::new(0);
static COLD_LOWERED: AtomicU64 = AtomicU64::new(0);
static COLD_OWED_US: AtomicU64 = AtomicU64::new(0);
static COLD_SAVED_US: AtomicU64 = AtomicU64::new(0);
static CREDIT_US: AtomicU64 = AtomicU64::new(0);
static RELIEF_SLEPT_US: AtomicU64 = AtomicU64::new(0);
static HOT_OWED_US: AtomicU64 = AtomicU64::new(0);
/// Worker batches over 20 ms (`reg.promoter.batch_over_20ms`) that spent most of it in `mprotect`, and the others.
static SLOW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(in super::super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PROMOTE_GOVERN").map_or(true, |v| v.trim() != "0"))
}

#[cfg(test)]
thread_local! {
    static TEST_ADAPTIVE: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
fn set_test_adaptive(val: Option<bool>) {
    TEST_ADAPTIVE.set(val);
}

/// Whether adaptive hot/cold governing is active (`VICTORY_TILES_QUIET_V2=1` or `VICTORY_PROMOTE_V4=1`).
/// When off, cold tiles keep the legacy flat price (`VICTORY_SEEK_PACE_US`) and hot tiles keep `FLOOR_US`.
fn adaptive_mode() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_ADAPTIVE.get() {
        return v;
    }
    static PROMOTE_V4_ON: OnceLock<bool> = OnceLock::new();
    let v4 = *PROMOTE_V4_ON.get_or_init(|| {
        super::super::hot::quiet::parse_enabled(std::env::var("VICTORY_PROMOTE_V4").ok().as_deref())
    });
    super::super::hot::quiet::enabled() || v4
}

#[derive(Clone, Copy, Debug)]
pub(in super::super) struct Limits {
    pub floor: u64,
    /// The old price (`VICTORY_SEEK_PACE_US`): no tile costs more.
    pub ceil: u64,
    pub faults_s: u64,
}

fn base_limits() -> (Limits, bool) {
    static L: OnceLock<(Limits, bool)> = OnceLock::new();
    *L.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse().ok());
        let ceil = crate::phys::vram_seek_lock::pace_us_per_tile();
        let explicit_hot = var("VICTORY_PROMOTE_HOT_US");
        let floor = explicit_hot.unwrap_or(FLOOR_US).min(ceil);
        let faults_s = var("VICTORY_PROMOTE_FAULTS_S").unwrap_or(FAULTS_S);
        (Limits { floor, ceil, faults_s }, explicit_hot.is_some())
    })
}

fn hot_limits(adaptive: bool) -> Limits {
    let (mut l, explicit_hot) = base_limits();
    if adaptive && !explicit_hot {
        l.floor = HOT_FLOOR_V2_US.min(l.ceil);
    }
    l
}

/// Fault-guarded cold-tile limits under adaptive mode: backs off at 80% of `FAULTS_S` (before hot tiles
/// get throttled) and drops to [`COLD_FLOOR_V2_US`] only while cold backlog >= [`COLD_BACKLOG_ACCEL_TILES`].
fn cold_limits(base: Limits, cold_backlog_tiles: u64) -> Limits {
    let floor = if cold_backlog_tiles >= COLD_BACKLOG_ACCEL_TILES {
        COLD_FLOOR_V2_US
    } else {
        COLD_IDLE_FLOOR_US
    }
    .min(base.ceil);
    let faults_s = (base.faults_s.saturating_mul(4) / 5).max(1);
    Limits { floor, ceil: base.ceil, faults_s }
}

/// The hot tile's price and what it was last decided on.
#[derive(Default)]
pub(in super::super) struct Governor {
    pub price: u64,
    seen: Option<(Instant, u64)>,
}

impl Governor {
    pub(in super::super) const fn new() -> Self {
        Self::with_start(0)
    }

    pub(in super::super) const fn with_start(price: u64) -> Self {
        Self { price, seen: None }
    }

    /// Looks at the price once a [`WINDOW`]; `faults` = CPU-fault demotions of the run so far.
    pub(in super::super) fn step(&mut self, now: Instant, faults: u64, l: Limits) {
        self.price = self.price.clamp(l.floor, l.ceil.max(l.floor));
        let Some((at, before)) = self.seen else {
            self.seen = Some((now, faults));
            return;
        };
        let dt = now.saturating_duration_since(at);
        if dt < WINDOW {
            return;
        }
        let rate = faults.saturating_sub(before) * 1000 / (dt.as_millis() as u64).max(1);
        if rate > l.faults_s {
            // From zero (a floor of 0) the price has to start somewhere.
            self.price = (self.price * 2).max(l.ceil / 16).clamp(l.floor, l.ceil.max(l.floor));
        } else if rate * 2 <= l.faults_s {
            let windows = (dt.as_millis() / WINDOW.as_millis()).min(16) as u32;
            self.price = (self.price >> windows).max(l.floor);
        }
        self.seen = Some((now, faults));
    }
}

static GOVERNOR: Mutex<Governor> = Mutex::new(Governor::new());
static COLD_GOVERNOR: Mutex<Governor> = Mutex::new(Governor::with_start(COLD_START_US));

thread_local! {
    /// The worker is walking a hot piece.
    static HOT: Cell<bool> = const { Cell::new(false) };
    /// What this thread's last `mprotect` batch took.
    static PROTECT_US: Cell<u64> = const { Cell::new(0) };
}

pub(in super::super) fn set_hot(hot: bool) {
    HOT.set(hot);
}

/// This thread's batch waited `us` in its `mprotect`s.
pub(in super::super) fn note_protect(us: u64) {
    PROTECT_US.set(PROTECT_US.get().saturating_add(us));
}

/// `pace` (tiles at the old price) at the price of the piece the worker is walking.
pub(in super::super) fn charge(pace: Duration) -> Duration {
    if !enabled() {
        return pace;
    }
    let adaptive = adaptive_mode();
    let now = Instant::now();
    let faults = super::super::hot::fault_demotions();
    if !HOT.get() {
        if !adaptive {
            return pace;
        }
        let (base, _) = base_limits();
        let (_, cold_backlog) = super::super::hot::order::backlog_tiles();
        let l = cold_limits(base, cold_backlog);
        let price = {
            let mut g = COLD_GOVERNOR.lock();
            let was = g.price;
            g.step(now, faults, l);
            if was != 0 && g.price != was {
                if g.price > was { &COLD_RAISED } else { &COLD_LOWERED }.fetch_add(1, Relaxed);
            }
            g.price
        };
        COLD_PRICE_US.store(price, Relaxed);
        COLD_PRICE_MAX_US.fetch_max(price, Relaxed);
        let owed = priced(pace, price, l.ceil);
        COLD_OWED_US.fetch_add(owed.as_micros() as u64, Relaxed);
        COLD_SAVED_US.fetch_add(pace.saturating_sub(owed).as_micros() as u64, Relaxed);
        return owed;
    }
    let l = hot_limits(adaptive);
    let price = {
        let mut g = GOVERNOR.lock();
        let was = g.price;
        g.step(now, faults, l);
        if was != 0 && g.price != was {
            if g.price > was { &RAISED } else { &LOWERED }.fetch_add(1, Relaxed);
        }
        g.price
    };
    PRICE_US.store(price, Relaxed);
    PRICE_MAX_US.fetch_max(price, Relaxed);
    let owed = priced(pace, price, l.ceil);
    HOT_OWED_US.fetch_add(owed.as_micros() as u64, Relaxed);
    owed
}

fn priced(pace: Duration, price: u64, ceil: u64) -> Duration {
    Duration::from_micros((pace.as_micros() * u128::from(price) / u128::from(ceil.max(1))) as u64)
}

/// What the worker sleeps after a batch it owes `owed` for and that took `work`.
pub(in super::super) fn settle(owed: Duration, work: Duration) -> Duration {
    let protect_us = PROTECT_US.replace(0);
    if work > Duration::from_millis(20) {
        SLOW[usize::from(u128::from(protect_us) * 2 < work.as_micros())].fetch_add(1, Relaxed);
    }
    if !enabled() {
        return owed;
    }
    let (sleep, relief) = settled_with(owed, work, super::super::smooth::relief(protect_us));
    CREDIT_US.fetch_add(owed.min(work).as_micros() as u64, Relaxed);
    RELIEF_SLEPT_US.fetch_add(relief.as_micros() as u64, Relaxed);
    sleep + relief
}

/// `(the debt left after the work, what the lock wait adds to it)`.
fn settled_with(owed: Duration, work: Duration, relief: Duration) -> (Duration, Duration) {
    let rest = owed.saturating_sub(work);
    (rest, relief.saturating_sub(rest))
}

#[cfg(test)]
fn settled(owed: Duration, work: Duration, protect_us: u64) -> (Duration, Duration) {
    let relief = if protect_us > RELIEF_US { Duration::from_micros(protect_us.min(RELIEF_MAX_US)) } else { Duration::ZERO };
    settled_with(owed, work, relief)
}

pub(in super::super) fn push(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("on", u64::from(enabled())),
        ("adaptive_on", u64::from(adaptive_mode())),
        ("price_us", PRICE_US.load(Relaxed)),
        ("price_max_us", PRICE_MAX_US.load(Relaxed)),
        ("raised", RAISED.load(Relaxed)),
        ("lowered", LOWERED.load(Relaxed)),
        ("cold_price_us", COLD_PRICE_US.load(Relaxed)),
        ("cold_price_max_us", COLD_PRICE_MAX_US.load(Relaxed)),
        ("cold_raised", COLD_RAISED.load(Relaxed)),
        ("cold_lowered", COLD_LOWERED.load(Relaxed)),
        ("cold_owed_us", COLD_OWED_US.load(Relaxed)),
        ("cold_saved_us", COLD_SAVED_US.load(Relaxed)),
        ("hot_owed_us", HOT_OWED_US.load(Relaxed)),
        ("credit_us", CREDIT_US.load(Relaxed)),
        ("relief_us", RELIEF_SLEPT_US.load(Relaxed)),
        ("slow_batches_protect", SLOW[0].load(Relaxed)),
        ("slow_batches_other", SLOW[1].load(Relaxed)),
    ] {
        out.push((format!("vram_tiles.govern.{name}"), v));
    }
}

#[cfg(test)]
#[path = "vram_tiles_govern_tests.rs"]
mod tests;
