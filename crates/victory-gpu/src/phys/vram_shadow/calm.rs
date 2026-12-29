//! A batch waits for a moment in which its seal is short, before it holds anybody.
//!
//! What a sealed move costs the title is the time from the seal to its opening: the submissions already past the seal are issued, the GPU finishes what
//! it has, the copy. w407: 39 batches held submissions 42 ms on average and 169 at most, and one closed its seal beside a submission that took over 250 ms to
//! issue: it held the others that long and gave up. All of that can be seen beforehand, with no page trapped and nobody held: [`wait`] waits for the
//! backlog, for the submissions between their repair and their issue, and for the GPU, and says how long the GPU needed. Under [`CALM`] the batch goes on; else it
//! looks again, until [`MOST`] is over (a GPU that is always that deep in work is no reason never to move what makes it slow).
//!
//! Counters `vram_shadow.calm.{waits,us,given_up}`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::args::split;
use super::{gpu_wait, seal};

/// A GPU that finishes what it has within this is not deep in work.
const CALM: Duration = Duration::from_millis(35);
/// The longest search for a calm moment.
const MOST: Duration = Duration::from_millis(100);

static WAITS: AtomicU64 = AtomicU64::new(0);
static US: AtomicU64 = AtomicU64::new(0);
static GIVEN_UP: AtomicU64 = AtomicU64::new(0);

/// `false`: a submission is still between its repair and its issue; a seal would only hold the others for it.
pub(super) fn wait() -> bool {
    let began = Instant::now();
    let use_split = split::enabled();
    let (calm_limit, most_limit) = if use_split {
        let (c, m, _) = split::current_calm_budget();
        (Duration::from_millis(c), Duration::from_millis(m))
    } else {
        (CALM, MOST)
    };
    let (clear, calm) = search(calm_limit, most_limit, seal::passed, gpu_wait::issued_done);
    if use_split {
        split::record_calm_outcome(clear, calm);
    }
    WAITS.fetch_add(1, Relaxed);
    US.fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    GIVEN_UP.fetch_add(u64::from(!calm), Relaxed);
    clear
}

/// `passed(limit)`: the submissions on their way were issued in time; `gpu(limit)`: how long the GPU took. Whether nothing is on its way, and whether it was calm.
fn search(calm: Duration, most: Duration, mut passed: impl FnMut(Duration) -> bool, mut gpu: impl FnMut(Duration) -> Duration) -> (bool, bool) {
    let began = Instant::now();
    loop {
        let left = most.saturating_sub(began.elapsed());
        if !passed(left) {
            return (false, false);
        }
        // At the end of the search the wait is cut short, however busy the GPU is.
        if gpu(left) <= calm && began.elapsed() < most {
            return (true, true);
        }
        if began.elapsed() >= most {
            return (true, false);
        }
    }
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("waits", &WAITS), ("us", &US), ("given_up", &GIVEN_UP)] {
        out.push((format!("vram_shadow.calm.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: fn(u64) -> Duration = Duration::from_millis;

    #[test]
    fn a_batch_goes_on_at_the_first_calm_moment() {
        let mut took = [90, 60, 20, 5].into_iter();
        assert_eq!(search(MS(35), MS(5_000), |_| true, |_| MS(took.next().unwrap())), (true, true));
        assert_eq!(took.next(), Some(5), "not looked at again");
    }

    #[test]
    fn a_gpu_that_is_always_busy_is_not_waited_for_forever() {
        let began = Instant::now();
        let gpu = |_| {
            std::thread::sleep(MS(4));
            MS(90)
        };
        assert_eq!(search(MS(35), MS(20), |_| true, gpu), (true, false));
        assert!(began.elapsed() >= MS(20));
    }

    /// The last wait ends with the search, not with the GPU's work: how short it was says nothing.
    #[test]
    fn a_wait_cut_short_is_no_calm_moment() {
        let gpu = |limit: Duration| {
            let took = limit.min(MS(60));
            std::thread::sleep(took);
            took
        };
        assert_eq!(search(MS(35), MS(80), |_| true, gpu), (true, false));
    }

    #[test]
    fn a_submission_that_is_not_issued_puts_the_batch_off() {
        assert_eq!(search(MS(35), MS(20), |_| false, |_| panic!("not asked")), (false, false));
    }
}
