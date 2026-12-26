//! The wait of a submission for the pipeline of a draw made once (`super::super::once_draw`).

use std::sync::atomic::Ordering;
use std::time::Duration;

use super::super::{async_queue, bind_wait};
use super::made::Slot;

impl Slot {
    /// Waits for a started make up to `limit`, in the warm book or not; whether it ended. `false`: the caller waits as for any draw.
    pub(super) fn wait_once(&self, hash: &str, limit: Duration) -> bool {
        self.wait_started(|| bind_wait::wait_drawn(hash, limit, &self.bind_waited, || self.ended()))
    }

    /// [`Slot::wait_once`] for a bake known by name (`bind_wait::drawn_once`), in whatever pass and however its bind waited.
    pub(super) fn wait_baked(&self, hash: &str, limit: Duration) -> bool {
        self.wait_started(|| bind_wait::wait_baked(hash, limit, || self.ended()))
    }

    fn ended(&self) -> bool {
        self.is_finished() || !self.started.load(Ordering::Acquire)
    }

    fn wait_started(&self, wait: impl FnOnce() -> bool) -> bool {
        if !self.started.load(Ordering::Acquire) {
            return false;
        }
        // A worker takes the job with the most dropped draws first.
        self.blocked.fetch_max(async_queue::MAX_URGENCY, Ordering::Relaxed);
        let _budget = crate::counters::time(crate::counters::Stage::PipeWait);
        // A refusal that is asked again later is "not started": nothing to wait for now.
        wait();
        self.is_finished()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn a_make_past_the_frames_share_is_waited_for() {
        let _serial = crate::test_serial::lock();
        let slot = Arc::new(Slot::default());
        assert!(!slot.wait_once("aa", Duration::from_secs(20)), "not started: no wait");
        slot.started.store(true, Ordering::Release);
        let made = Arc::clone(&slot);
        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(80));
            made.set_refused_if_empty();
        });
        // Not in the warm book (`known`), and longer than the 50 ms of a frame.
        assert!(slot.wait_once("aa", Duration::from_secs(20)));
        assert!(slot.blocked.load(Ordering::Relaxed) >= async_queue::MAX_URGENCY);
        worker.join().unwrap();
    }

    #[test]
    fn a_bake_is_waited_for_after_its_bind_gave_up() {
        let _serial = crate::test_serial::lock();
        let slot = Arc::new(Slot::default());
        slot.started.store(true, Ordering::Release);
        slot.bind_waited.store(true, Ordering::Release);
        let made = Arc::clone(&slot);
        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(80));
            made.set_refused_if_empty();
        });
        assert!(!slot.wait_once("aa", Duration::from_secs(20)), "lost before");
        assert!(slot.wait_baked("aa", Duration::from_secs(20)));
        worker.join().unwrap();
    }

    #[test]
    fn one_that_does_not_come_is_waited_for_once() {
        let _serial = crate::test_serial::lock();
        let slot = Slot::default();
        slot.started.store(true, Ordering::Release);
        assert!(!slot.wait_once("aa", Duration::from_millis(5)));
        let again = std::time::Instant::now();
        assert!(!slot.wait_once("aa", Duration::from_secs(20)));
        assert!(again.elapsed() < Duration::from_secs(5));
    }
}
