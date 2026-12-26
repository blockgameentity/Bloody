//! The discard clock of a run with `VICTORY_FRAME_CLOCK`: the title's sound is drained in the title's time.
//!
//! Real time until the first world frame. From then on one 10 ms period is mixed for every 10 ms of title time, so a present of
//! 33.3 ms takes three or four of them at once. The title renders a period when its stream's event is set, and events set twice are
//! one event, so between two periods the clock waits until the title has filled the next one ([`REFILL`] at most, and hardly at all
//! for a title that did not fill the last one: a paused engine must not hold the sound of the others back).
//!
//! **Filled is not rendered.** The title answers the event at once, with silence when its engine has no new block yet, and the engine
//! needs real time for one. Three periods in a row got one block and two silences: in w400, w401 and w403 64 % of the sound after the
//! first world frame was silent (real-time runs: about 0), and the cutscene, which follows the sound rendered, ran at 0.36 of its speed
//! (its 4.0 s and 7.4 s sky shots took 11 s and 21 s). So periods are at least `VICTORY_FRAME_CLOCK_SOUND_MS` of real time apart
//! (default 10, a real device's pace, the one known to work; `0` = as before) and a present waits for the periods of the frame before
//! it ([`world_clock::sound_due`]). Check: `silent=` of the `audio stats:` lines, which the soak reports as `scene clock ... silent`.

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

/// `VICTORY_FRAME_CLOCK_SOUND_MS`: 0 to 10 ms, else the default.
fn parse_gap(text: Option<&str>) -> Duration {
    let ms = text.and_then(|t| t.trim().parse::<f64>().ok()).filter(|ms| (0.0..=10.0).contains(ms));
    Duration::from_secs_f64(ms.unwrap_or(10.0) / 1e3)
}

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

/// Mixes one period for every 10 ms of `title` time from `from` on, two of them at least `gap` of real time apart, until `quit`.
/// `due` is told the title time of the next period.
fn follow(
    from: u64,
    gap: Duration,
    quit: &AtomicBool,
    title: impl Fn() -> u64,
    filled: impl Fn() -> bool,
    mut mix: impl FnMut(),
    due: impl Fn(u64),
) {
    let mut next = from + PERIOD_NS;
    let mut free = Instant::now();
    due(next);
    let mut limit = REFILL;
    while !quit.load(Ordering::Acquire) {
        if title() < next {
            std::thread::sleep(NAP);
            continue;
        }
        if let Some(left) = free.checked_duration_since(Instant::now()) {
            std::thread::sleep(left);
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
        free = Instant::now() + gap;
        mix();
        next += PERIOD_NS;
        due(next);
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
        let gap = parse_gap(std::env::var("VICTORY_FRAME_CLOCK_SOUND_MS").ok().as_deref());
        tracing::info!(gap_ms = gap.as_secs_f64() * 1e3, "world clock: the title's sound follows its time");
        let due = |at| {
            if !gap.is_zero() {
                world_clock::sound_due(Some(at));
            }
        };
        follow(title(), gap, &q, title, || cb.lock().filled(frames), || {
            cb.lock().mix_into(frames);
        }, due);
        world_clock::sound_due(None);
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
                follow(1_000, Duration::ZERO, &quit, || title.load(Ordering::Acquire), || true, || {
                    taken.fetch_add(1, Ordering::AcqRel);
                }, |_| ())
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
        follow(0, Duration::ZERO, &quit, || 20 * PERIOD_NS, || false, || {
            if taken.fetch_add(1, Ordering::AcqRel) + 1 == 20 {
                quit.store(true, Ordering::Release);
            }
        }, |_| ());
        assert_eq!(taken.load(Ordering::Acquire), 20);
        assert!(began.elapsed() >= REFILL && began.elapsed() < REFILL * 20, "{:?}", began.elapsed());
    }

    #[test]
    fn the_gap_is_zero_to_ten_ms() {
        for (text, ms) in [(None, 10), (Some("0"), 0), (Some(" 4 "), 4), (Some("11"), 10), (Some("-1"), 10), (Some("x"), 10)] {
            assert_eq!(parse_gap(text), Duration::from_millis(ms), "{text:?}");
        }
    }

    /// An engine that needs 4 ms of real time for a block and answers with silence until then, asked for `n` periods that are all due.
    fn silent_of(n: u64, gap: Duration) -> u64 {
        let (quit, silent, taken) = (AtomicBool::new(false), AtomicU64::new(0), AtomicU64::new(0));
        let ready = Mutex::new(Instant::now());
        let last_due = AtomicU64::new(0);
        follow(0, gap, &quit, || n * PERIOD_NS, || true, || {
            let mut ready = ready.lock();
            if Instant::now() >= *ready {
                *ready = Instant::now() + Duration::from_millis(4);
            } else {
                silent.fetch_add(1, Ordering::AcqRel);
            }
            if taken.fetch_add(1, Ordering::AcqRel) + 1 == n {
                quit.store(true, Ordering::Release);
            }
        }, |at| last_due.store(at, Ordering::Release));
        assert_eq!(last_due.load(Ordering::Acquire), (n + 1) * PERIOD_NS, "a present past the last period waits for no more");
        silent.load(Ordering::Acquire)
    }

    /// The defect of w400 to w403 and its cure.
    #[test]
    fn periods_in_a_row_get_silence_and_periods_apart_get_sound() {
        assert!(silent_of(12, Duration::ZERO) >= 6);
        assert_eq!(silent_of(12, Duration::from_millis(10)), 0);
    }
}
