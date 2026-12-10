//! Retract epochs: closes the window "a list recorded before a retract, submitted after it".
//!
//! A command list stamps device addresses while it is recorded. If a granule comes home
//! (retract) in between, that list still names the VRAM slot. So:
//! * a list registers the epoch current at the start of its recording ([`Epochs::begin`]) and
//!   unregisters when it is reset or dropped ([`Epochs::end`]) -- *not* at submit, because a
//!   title submits a list again without re-recording it;
//! * a retract bumps the epoch ([`Epochs::retract`]) and gets its number `r`;
//! * the slot may be reused only when [`Epochs::drained`]`(r)`: no list that began before `r`
//!   is still alive. (The caller then also waits for the GPU timeline values those lists were
//!   submitted with: it takes the issued values at the moment `drained` first holds.)

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::*};

use parking_lot::Mutex;

pub struct Epochs {
    current: AtomicU64,
    live: Mutex<BTreeMap<u64, u32>>,
}

impl Epochs {
    pub const fn new() -> Epochs {
        Epochs { current: AtomicU64::new(0), live: Mutex::new(BTreeMap::new()) }
    }

    /// A list starts recording: its epoch, to hand back to [`Epochs::end`].
    pub fn begin(&self) -> u64 {
        let mut l = self.live.lock();
        // Read under the lock: a retract that bumps first is not seen by a list that begins after.
        let e = self.current.load(Acquire);
        *l.entry(e).or_insert(0) += 1;
        e
    }

    pub fn end(&self, epoch: u64) {
        let mut l = self.live.lock();
        if let Some(n) = l.get_mut(&epoch) {
            *n -= 1;
            if *n == 0 {
                l.remove(&epoch);
            }
        }
    }

    /// A retract happened: the number to ask [`Epochs::drained`] about.
    pub fn retract(&self) -> u64 {
        let _l = self.live.lock();
        self.current.fetch_add(1, AcqRel) + 1
    }

    /// No list that began before retract `r` is alive any more.
    pub fn drained(&self, r: u64) -> bool {
        self.live.lock().keys().next().is_none_or(|&m| m >= r)
    }

    /// Lists alive that began before retract `r` (counters, tests).
    pub fn older_than(&self, r: u64) -> u32 {
        self.live.lock().range(..r).map(|(_, n)| n).sum()
    }
}

impl Default for Epochs {
    fn default() -> Self {
        Epochs::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_that_began_before_a_retract_blocks_it_until_it_ends() {
        let e = Epochs::new();
        let old = e.begin();
        let r = e.retract();
        assert!(!e.drained(r));
        let newer = e.begin(); // began after: does not hold r back
        assert!(newer >= r);
        e.end(old);
        assert!(e.drained(r));
        assert_eq!(e.older_than(r), 0);
        e.end(newer);
    }

    #[test]
    fn two_lists_in_one_epoch_both_have_to_end() {
        let e = Epochs::new();
        let (a, b) = (e.begin(), e.begin());
        let r = e.retract();
        e.end(a);
        assert!(!e.drained(r));
        e.end(b);
        assert!(e.drained(r));
    }
}
