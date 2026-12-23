//! `VICTORY_QUEUE_OVERLAP=auto`: the ring grows its effective depth while it is what runs the GPU dry.
//!
//! A fixed depth is a guess: w123 (GPU-bound, 3 banks) had the queue empty before 19 % of 32
//! submissions a frame, 12.8 ms a frame of idle that was our record + submit, and a replay with 8
//! in flight reads 99 ms against 109. Where the title or a hold is late, a deeper ring buys nothing
//! (w116: depth 6 and 8 left the frame as it was). So the depth follows the evidence: all
//! [`MAX_DEPTH`](crate::overlap::MAX_DEPTH) banks are allocated, [`START`] are used, and the
//! effective depth goes up by one when, in a window of [`WINDOW`] submissions, [`TRIGGER`] of them
//!
//! 1. had to wait for their slot (the ring was the limit, not the title: with the wait done the GPU
//!    had caught up with everything that was in flight), and
//! 2. found nothing queued once the wait was over (the GPU ran dry while the record + submit that
//!    follows ran: idle time that one more bank would have covered).
//!
//! It never goes down: a deeper ring costs nothing but command buffers, and every safety rule
//! (honest fences, held writes, the slot values, the guard table and retire margins) is already
//! sized for [`MAX_DEPTH`](crate::overlap::MAX_DEPTH). Counters: `ring.eff_depth`, `ring.grown`.

/// The depth `auto` starts at.
pub(crate) const START: usize = 3;
/// Submissions looked at before a decision.
const WINDOW: u32 = 64;
/// Ring-caused dry submissions in a window that add a bank.
const TRIGGER: u32 = 3;

/// The adaptive depth of one recorder.
#[derive(Debug)]
pub(crate) struct Adapt {
    eff: usize,
    max: usize,
    seen: u32,
    dry: u32,
}

impl Adapt {
    /// Starts at `start` banks of at most `max`.
    pub(crate) fn new(start: usize, max: usize) -> Adapt {
        Adapt {
            eff: start.clamp(1, max.max(1)),
            max: max.max(1),
            seen: 0,
            dry: 0,
        }
    }

    /// The banks in use.
    pub(crate) fn eff(&self) -> usize {
        self.eff
    }

    /// One submission about to record: `blocked` = it waited for its ring slot, `in_flight` = the
    /// submissions the GPU still held once that wait was over. Returns the new depth when it grew.
    pub(crate) fn note(&mut self, blocked: bool, in_flight: u64) -> Option<usize> {
        self.seen += 1;
        self.dry += u32::from(blocked && in_flight == 0);
        if self.seen < WINDOW {
            return None;
        }
        let grow = self.dry >= TRIGGER && self.eff < self.max;
        (self.seen, self.dry) = (0, 0);
        if grow {
            self.eff += 1;
        }
        grow.then_some(self.eff)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlap::MAX_DEPTH;

    fn run(a: &mut Adapt, subs: u32, mut f: impl FnMut(u32) -> (bool, u64)) -> Vec<usize> {
        (0..subs)
            .filter_map(|i| {
                let (b, n) = f(i);
                a.note(b, n)
            })
            .collect()
    }

    #[test]
    fn a_ring_that_runs_the_gpu_dry_grows_one_bank_a_window_up_to_the_maximum() {
        let mut a = Adapt::new(START, MAX_DEPTH);
        let grown = run(&mut a, WINDOW * MAX_DEPTH as u32, |_| (true, 0));
        assert_eq!(
            grown,
            (START + 1..=MAX_DEPTH).collect::<Vec<_>>(),
            "one bank per window, then it stops"
        );
        assert_eq!(a.eff(), MAX_DEPTH);
    }

    #[test]
    fn a_late_title_never_grows_it() {
        // Dry but never blocked: nothing waited for a slot, so the ring was not the limit.
        let mut a = Adapt::new(START, MAX_DEPTH);
        assert!(run(&mut a, WINDOW * 20, |_| (false, 0)).is_empty());
        // Blocked but the GPU still has work queued: the ring is doing its job.
        assert!(run(&mut a, WINDOW * 20, |_| (true, 2)).is_empty());
        assert_eq!(a.eff(), START);
    }

    #[test]
    fn a_few_dry_submissions_are_noise() {
        let mut a = Adapt::new(START, MAX_DEPTH);
        assert!(
            run(&mut a, WINDOW * 20, |i| (
                true,
                u64::from(i % (WINDOW / 2) != 0)
            ))
            .is_empty(),
            "2 a window < trigger"
        );
        assert!(
            !run(&mut a, WINDOW, |i| (true, u64::from(i % 16 != 0))).is_empty(),
            "4 a window grows"
        );
    }

    #[test]
    fn start_and_maximum_are_clamped() {
        assert_eq!(Adapt::new(0, 8).eff(), 1);
        assert_eq!(Adapt::new(12, 8).eff(), 8);
        let mut a = Adapt::new(8, 8);
        assert!(run(&mut a, WINDOW * 3, |_| (true, 0)).is_empty());
    }
}
