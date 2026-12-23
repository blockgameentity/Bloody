//! The title's scaled clock (`VICTORY_SPEED`) and its load-time boost.
//!
//! `VICTORY_SPEED=N` runs the title's clock N times faster for the whole run.
//! `VICTORY_SPEED_BOOST=N` runs it N times faster only until the first world
//! draw (a mesh-shader pipeline's first bind, `victory_gpu::world_drawn`) or
//! `VICTORY_SPEED_BOOST_MAX_S` of real time (default 60), then at the
//! `VICTORY_SPEED` rate (default 1). The title's own timers (screen
//! transitions, minimum display times, retry backoffs) then elapse faster
//! while host-side work (disk, compiles) keeps its real duration. Off by
//! default: its watchdog counts 1 s `Sleep` ticks, so a boost of N shrinks its
//! 30 s window to 30/N s of real time.

use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use parking_lot::RwLock;

/// A piecewise-linear clock: virtual time is `virt0 + (real - real0) * scale`,
/// re-based at every scale change so it never jumps or runs backwards.
#[derive(Clone, Copy, Debug)]
pub struct Clock {
    real0: Duration,
    virt0: f64,
    scale: f64,
}

impl Clock {
    pub fn new(scale: f64) -> Clock {
        Clock { real0: Duration::ZERO, virt0: 0.0, scale }
    }

    /// The title's time, seconds, at `real` since the run's origin.
    pub fn at(&self, real: Duration) -> f64 {
        self.virt0 + real.saturating_sub(self.real0).as_secs_f64() * self.scale
    }

    /// Continues from the same virtual instant at a new rate.
    pub fn rescale(&mut self, real: Duration, scale: f64) {
        self.virt0 = self.at(real);
        self.real0 = real;
        self.scale = scale;
    }
}

fn positive(name: &str) -> Option<f64> {
    std::env::var(name).ok()?.trim().parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0)
}

struct State {
    start: Instant,
    clock: RwLock<Clock>,
}

/// 0 = uninitialized, 1 = permanently unscaled (`scale == 1.0`, zero offset), 2 = scaled or boosted.
static MODE: AtomicU8 = AtomicU8::new(0);
static STATE: std::sync::OnceLock<State> = std::sync::OnceLock::new();

#[cold]
fn init_state() -> &'static State {
    let s = STATE.get_or_init(|| {
        let base = positive("VICTORY_SPEED").unwrap_or(1.0);
        if base != 1.0 {
            tracing::info!(speed = base, "the title's clock runs faster than the host's");
        }
        let boost = positive("VICTORY_SPEED_BOOST").filter(|b| *b != base);
        let state = State { start: Instant::now(), clock: RwLock::new(Clock::new(boost.unwrap_or(base))) };
        if let Some(boost) = boost {
            let cap = positive("VICTORY_SPEED_BOOST_MAX_S").unwrap_or(60.0);
            tracing::info!(boost, base, cap_s = cap, "the title's clock is boosted until the first world draw");
            std::thread::Builder::new()
                .name("clock-boost".into())
                .spawn(move || {
                    let s = self::state();
                    loop {
                        std::thread::sleep(Duration::from_millis(20));
                        let real = s.start.elapsed();
                        if victory_gpu::world_drawn() || real.as_secs_f64() >= cap {
                            s.clock.write().rescale(real, base);
                            tracing::info!(real_s = real.as_secs_f64(), base, "the clock boost ends");
                            return;
                        }
                    }
                })
                .ok();
        }
        state
    });
    // Only publish `MODE` after `STATE` is fully initialized.
    if MODE.load(Ordering::Acquire) == 0 {
        let c = s.clock.read();
        let mode = if c.scale == 1.0 && c.virt0 == 0.0 && c.real0.is_zero() { 1 } else { 2 };
        MODE.store(mode, Ordering::Release);
    }
    s
}

#[inline]
fn state() -> &'static State {
    match STATE.get() {
        Some(s) => s,
        None => init_state(),
    }
}

/// The title's time since the run began, in nanoseconds.
#[inline]
pub fn now_ns() -> u64 {
    let mode = MODE.load(Ordering::Relaxed);
    if mode == 1 {
        // SAFETY/contract: `MODE == 1` is only stored after `STATE` is initialized (Release/Acquire).
        if let Some(s) = STATE.get() {
            return s.start.elapsed().as_nanos().min(1_000_000_000_000_000_000) as u64;
        }
    }
    let s = state();
    if MODE.load(Ordering::Acquire) == 1 {
        return s.start.elapsed().as_nanos().min(1_000_000_000_000_000_000) as u64;
    }
    let virt = s.clock.read().at(s.start.elapsed());
    (virt.clamp(0.0, 1.0e9) * 1.0e9) as u64
}

/// The title's time since the run began.
#[inline]
pub fn now() -> Duration {
    let mode = MODE.load(Ordering::Relaxed);
    if mode == 1
        && let Some(s) = STATE.get()
    {
        return s.start.elapsed();
    }
    let s = state();
    if MODE.load(Ordering::Acquire) == 1 {
        return s.start.elapsed();
    }
    let virt = s.clock.read().at(s.start.elapsed());
    // Nanoseconds through `f64` lose precision far past any soak; saturate.
    Duration::from_secs_f64(virt.clamp(0.0, 1.0e9))
}

/// The current rate.
#[inline]
pub fn scale() -> f64 {
    if MODE.load(Ordering::Relaxed) == 1 {
        return 1.0;
    }
    state().clock.read().scale
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(x: f64) -> Duration {
        Duration::from_secs_f64(x)
    }

    #[test]
    fn rescale_continues_from_the_same_instant() {
        let mut c = Clock::new(4.0);
        assert_eq!(c.at(s(2.0)), 8.0);
        c.rescale(s(2.0), 1.0);
        assert_eq!(c.at(s(2.0)), 8.0, "no jump");
        assert_eq!(c.at(s(5.0)), 11.0, "one second per second after");
    }

    #[test]
    fn rescaling_twice_stays_monotonic() {
        let mut c = Clock::new(3.0);
        c.rescale(s(1.0), 0.5);
        c.rescale(s(3.0), 2.0);
        let mut last = 0.0;
        for i in 0..100 {
            let v = c.at(s(f64::from(i) * 0.1));
            assert!(v >= last);
            last = v;
        }
        assert_eq!(c.at(s(3.0)), 3.0 + 1.0);
    }
}
