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
static CREDIT_US: AtomicU64 = AtomicU64::new(0);
static RELIEF_SLEPT_US: AtomicU64 = AtomicU64::new(0);
static HOT_OWED_US: AtomicU64 = AtomicU64::new(0);
/// Worker batches over 20 ms (`reg.promoter.batch_over_20ms`) that spent most of it in `mprotect`, and the others.
static SLOW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(in super::super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PROMOTE_GOVERN").map_or(true, |v| v.trim() != "0"))
}

#[derive(Clone, Copy, Debug)]
pub(in super::super) struct Limits {
    pub floor: u64,
    /// The old price (`VICTORY_SEEK_PACE_US`): no tile costs more.
    pub ceil: u64,
    pub faults_s: u64,
}

fn limits() -> Limits {
    static L: OnceLock<Limits> = OnceLock::new();
    *L.get_or_init(|| {
        let var = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(d);
        let ceil = crate::phys::vram_seek_lock::pace_us_per_tile();
        Limits { floor: var("VICTORY_PROMOTE_HOT_US", FLOOR_US).min(ceil), ceil, faults_s: var("VICTORY_PROMOTE_FAULTS_S", FAULTS_S) }
    })
}

/// The hot tile's price and what it was last decided on.
#[derive(Default)]
pub(in super::super) struct Governor {
    pub price: u64,
    seen: Option<(Instant, u64)>,
}

impl Governor {
    pub(in super::super) const fn new() -> Self {
        Self { price: 0, seen: None }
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
    if !enabled() || !HOT.get() {
        return pace;
    }
    let l = limits();
    let price = {
        let mut g = GOVERNOR.lock();
        let was = g.price;
        g.step(Instant::now(), super::super::hot::fault_demotions(), l);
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
        ("price_us", PRICE_US.load(Relaxed)),
        ("price_max_us", PRICE_MAX_US.load(Relaxed)),
        ("raised", RAISED.load(Relaxed)),
        ("lowered", LOWERED.load(Relaxed)),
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
