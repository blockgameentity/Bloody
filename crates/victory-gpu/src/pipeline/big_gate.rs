//! Counting gates for big driver compiles (one per class: giant compute and LTO
//! relinks, giant graphics, giant lighting). In a run each admits one compile
//! at a time, as the mutexes they replace did, so `libnvidia-glcore` never holds
//! several multi-hundred-MiB IR graphs beside the title. An offline warm
//! (`hot_pipelines::build`) raises them to its thread count with [`set_max`]:
//! with single-slot locks a 16-thread `translate --warm-pipelines` ran 3 threads
//! (one per lock) and the machine sat at 13 % CPU. Past the first holder a gate
//! still waits while memory is under pressure (`giant_permit::under_pressure`).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

pub(crate) struct Gate {
    held: Mutex<usize>,
    freed: Condvar,
}

static MAX: AtomicUsize = AtomicUsize::new(1);

pub(crate) static COMPUTE: Gate = Gate::new();
pub(crate) static GRAPHICS: Gate = Gate::new();
pub(crate) static LIGHTING: Gate = Gate::new();

/// How many compiles each gate admits at once (at least 1).
pub(crate) fn set_max(n: usize) {
    MAX.store(n.max(1), Ordering::Relaxed);
    for g in [&COMPUTE, &GRAPHICS, &LIGHTING] {
        g.freed.notify_all();
    }
}

pub(crate) struct Guard(&'static Gate);

impl Drop for Guard {
    fn drop(&mut self) {
        *self.0.held.lock() -= 1;
        self.0.freed.notify_one();
    }
}

/// Whether one more compile may start with `held` running.
fn admits(held: usize, max: usize, pressure: impl FnOnce() -> bool) -> bool {
    held == 0 || (held < max && !pressure())
}

impl Gate {
    const fn new() -> Gate {
        Gate { held: Mutex::new(0), freed: Condvar::new() }
    }

    pub(crate) fn enter(&'static self) -> Guard {
        let mut held = self.held.lock();
        while !admits(*held, MAX.load(Ordering::Relaxed), super::giant_permit::under_pressure) {
            // Re-check pressure now and then even if nobody leaves.
            self.freed.wait_for(&mut held, Duration::from_millis(500));
        }
        *held += 1;
        Guard(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_always_enters_others_need_a_slot_and_no_pressure() {
        let _serial = crate::test_serial::lock();
        assert!(admits(0, 1, || true));
        assert!(!admits(1, 1, || false));
        assert!(admits(1, 4, || false));
        assert!(!admits(1, 4, || true));
        assert!(!admits(4, 4, || false));
    }
}
