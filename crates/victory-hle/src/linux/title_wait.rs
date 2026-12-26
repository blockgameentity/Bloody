//! When a timed wait of the title's ends: `Sleep`'s, a wait function's and a condition variable's timeouts share this.
//!
//! The clocks have different epochs (the host's `Instant`, the locked clocks' own ns), so a deadline keeps the kind it was made with.

use std::time::{Duration, Instant};

use victory_core::{frame_clock, world_clock};

pub(crate) enum Deadline {
    Real(Instant),
    /// `VICTORY_FRAME_STEP`: ns of the clock that is locked from the boot on.
    Locked(u64),
    /// `VICTORY_FRAME_CLOCK`, after the first world frame.
    World(world_clock::Deadline),
}

impl Deadline {
    /// A deadline `milliseconds` of the title's time from now.
    pub(crate) fn after(milliseconds: u32) -> Deadline {
        Deadline::after_from(milliseconds, None)
    }

    /// [`Deadline::after`] with a host reading the caller already has.
    pub(crate) fn after_from(milliseconds: u32, now: Option<Instant>) -> Deadline {
        let wait = Duration::from_millis(u64::from(milliseconds));
        if let Some(at) = frame_clock::now() {
            return Deadline::Locked(at + wait.as_nanos() as u64);
        }
        match world_clock::Deadline::after(wait) {
            Some(until) => Deadline::World(until),
            None => Deadline::Real(now.unwrap_or_else(Instant::now) + wait),
        }
    }

    /// How long is left of it (of the world clock: until the next look), or `None` once it has passed.
    pub(crate) fn left(&self) -> Option<Duration> {
        match self {
            Deadline::Real(until) => until.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()),
            Deadline::Locked(until) => {
                let now = frame_clock::now().unwrap_or(u64::MAX);
                (now < *until).then(|| Duration::from_nanos(until - now))
            }
            Deadline::World(until) => until.left(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linux::{w32_base, w32_synch};

    fn qpc() -> i64 {
        let mut at = 0i64;
        // SAFETY: a local of the size it writes.
        unsafe { w32_base::QueryPerformanceCounter(&mut at) };
        at
    }

    /// The hooks the title calls, with `VICTORY_FRAME_CLOCK=20`. nextest gives the test a process of its own.
    #[test]
    fn the_titles_clocks_and_waits_follow_the_presents() {
        const STEP: i64 = 20_000_000;
        // SAFETY: set before anything in this process reads it, on its only thread.
        unsafe { std::env::set_var("VICTORY_FRAME_CLOCK", "20") };
        if !world_clock::locks() {
            return eprintln!("skipped: another test of this process read the switch");
        }
        // Boot: the host's clock.
        let boot = qpc();
        std::thread::sleep(Duration::from_millis(5));
        assert!(qpc() - boot >= 5_000_000);
        let before = qpc();
        world_clock::on_present(1, || world_clock::WORLD_DRAWS);
        let (first, date) = (qpc(), w32_base::filetime_now());
        assert!(first >= before && first - before < 1_000_000_000, "no jump: {before} {first}");

        // Real time moves nothing; a present moves every clock by the step.
        std::thread::sleep(Duration::from_millis(30));
        assert!(qpc() - first < 1_000);
        for n in 2..=51 {
            world_clock::on_present(n, || 0);
        }
        assert!((qpc() - first - 50 * STEP).abs() < 1_000);
        assert_eq!((w32_base::filetime_now() - date).div_ceil(10_000), 1_000, "50 presents are one second");

        // A short timeout ends in real time though the clock stands, and so does a short Sleep.
        let event = w32_synch::CreateEventW(std::ptr::null_mut(), 0, 0, std::ptr::null());
        let real = Instant::now();
        assert_eq!(w32_synch::WaitForSingleObject(event, 10), 258);
        w32_base::Sleep(10);
        assert!(real.elapsed() >= Duration::from_millis(19) && real.elapsed() < Duration::from_millis(900), "{:?}", real.elapsed());

        // A long one ends with the presents, before its real length.
        let real = Instant::now();
        std::thread::scope(|s| {
            let waiter = s.spawn(|| w32_synch::WaitForSingleObject(event, 5_000));
            let mut n = 52;
            while !waiter.is_finished() {
                world_clock::on_present(n, || 0);
                n += 1;
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(waiter.join().unwrap(), 258);
            assert!(n >= 52 + 250, "5 s are 250 presents: {n}");
        });
        assert!(real.elapsed() < Duration::from_secs(4), "{:?}", real.elapsed());
    }
}
