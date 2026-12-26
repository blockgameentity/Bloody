//! The discard clock of a run with `VICTORY_FRAME_CLOCK`: the title's sound is drained in the title's time.
//!
//! Real time until the first world frame. From then on one 10 ms period is mixed for every 10 ms of title time, so a present of
//! 33.3 ms takes three or four of them at once. The title renders a period when its stream's event is set, and events set twice are
//! one event, so between two periods the clock waits until the title has filled the next one ([`REFILL`] at most, and hardly at all
//! for a title that did not fill the last one: a paused engine must not hold the sound of the others back).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_core::world_clock;

use super::audio_out::CallbackState;

const PERIOD_NS: u64 = 10_000_000;
const NAP: Duration = Duration::from_micros(500);
/// Longest wait for the title to fill the next period, and the wait after one that ran out.
const REFILL: Duration = Duration::from_millis(50);
const REFILL_AFTER_LATE: Duration = Duration::from_millis(2);

/// Periods taken before the title had filled them (after the first world frame).
static LATE: AtomicU64 = AtomicU64::new(0);

/// Waits for `ready` for at most `limit`.
fn wait_for(limit: Duration, ready: impl Fn() -> bool) -> bool {
    let until = Instant::now() + limit;
    while !ready() {
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(NAP);
    }
    true
}

/// Mixes one period of `frames` for every 10 ms of `title` time from `from` on, until `quit`.
fn follow(from: u64, quit: &AtomicBool, title: impl Fn() -> u64, filled: impl Fn() -> bool, mut mix: impl FnMut()) {
    let mut next = from + PERIOD_NS;
    let mut limit = REFILL;
    while !quit.load(Ordering::Acquire) {
        if title() < next {
            std::thread::sleep(NAP);
            continue;
        }
        if wait_for(limit, &filled) {
            limit = REFILL;
        } else {
            limit = REFILL_AFTER_LATE;
            let late = LATE.fetch_add(1, Ordering::Relaxed) + 1;
            if late.is_power_of_two() {
                tracing::info!(late, "world clock: a sound period was taken before the title had filled it");
            }
        }
        mix();
        next += PERIOD_NS;
    }
}

pub(super) fn spawn(cb: Arc<Mutex<CallbackState>>, rate: u32) -> Arc<AtomicBool> {
    let quit = Arc::new(AtomicBool::new(false));
    let q = Arc::clone(&quit);
    let frames = (rate / 100).max(1) as usize;
    let _ = std::thread::Builder::new().name("audio-discard".into()).spawn(move || {
        let period = Duration::from_nanos(PERIOD_NS);
        let mut next = Instant::now() + period;
        while !world_clock::locked() {
            if q.load(Ordering::Acquire) {
                return;
            }
            let now = Instant::now();
            if next > now {
                std::thread::sleep(next - now);
            } else if now - next > period * 20 {
                next = now;
            }
            next += period;
            cb.lock().mix_into(frames);
        }
        let title = || world_clock::peek().unwrap_or(0);
        follow(title(), &q, title, || cb.lock().filled(frames), || {
            cb.lock().mix_into(frames);
        });
    });
    quit
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Title time in presents of 33.3 ms: the periods taken are those of the time passed, whatever the real time.
    #[test]
    fn periods_follow_the_titles_time() {
        let (title, taken, quit) = (AtomicU64::new(1_000), AtomicU64::new(0), AtomicBool::new(false));
        std::thread::scope(|s| {
            s.spawn(|| {
                follow(1_000, &quit, || title.load(Ordering::Acquire), || true, || {
                    taken.fetch_add(1, Ordering::AcqRel);
                })
            });
            for n in 1..=30u64 {
                title.fetch_add(33_333_333, Ordering::AcqRel);
                let due = n * 33_333_333 / PERIOD_NS;
                assert!(wait_for(Duration::from_secs(10), || taken.load(Ordering::Acquire) == due), "present {n}");
            }
            std::thread::sleep(Duration::from_millis(30));
            assert_eq!(taken.load(Ordering::Acquire), 99, "it stands while the title's time stands");
            quit.store(true, Ordering::Release);
        });
    }

    #[test]
    fn a_title_that_does_not_fill_is_waited_for_once() {
        let (taken, quit) = (AtomicU64::new(0), AtomicBool::new(false));
        let began = Instant::now();
        follow(0, &quit, || 20 * PERIOD_NS, || false, || {
            if taken.fetch_add(1, Ordering::AcqRel) + 1 == 20 {
                quit.store(true, Ordering::Release);
            }
        });
        assert_eq!(taken.load(Ordering::Acquire), 20);
        assert!(began.elapsed() >= REFILL && began.elapsed() < REFILL * 20, "{:?}", began.elapsed());
    }
}
