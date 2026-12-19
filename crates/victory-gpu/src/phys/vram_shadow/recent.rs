//! Ranges that went home a moment ago.
//!
//! A thread that touches a trapped page parks until a service thread answers. If the shadow went home
//! (another thread's fault, the worker's tick) after the fault and before the answer, the page is plain
//! memory again, the shadow is gone from the book and nobody owns the address: the answer was "not ours",
//! the fault passed on as a real SIGSEGV. w106 side 2 (`VICTORY_VRAM_SHADOW=1`): `a shadow went home
//! start=0xf5200000 len=182452224` and, 0.04 s later, `signal 11 ... (address 0xf545fa20): a fault in our own
//! code` inside that range, a run killed 26 s in. A recent home makes the answer "retry the access": on plain
//! memory it succeeds, on a page somebody else protects it faults again and that owner answers.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

/// How long a range stays remembered.
const KEEP: Duration = Duration::from_secs(5);
/// Most ranges remembered.
const MAX: usize = 256;

static BOOK: Mutex<VecDeque<(u64, u64, Instant)>> = Mutex::new(VecDeque::new());
static ANY: AtomicU64 = AtomicU64::new(0);
static RETRIED: AtomicU64 = AtomicU64::new(0);

/// `[start, end)` is being given back (call before its pages are unprotected).
pub(super) fn note(start: u64, end: u64) {
    let mut b = BOOK.lock();
    drop_old(&mut b, Instant::now());
    if b.len() >= MAX {
        b.pop_front();
    }
    b.push_back((start, end, Instant::now()));
    ANY.store(b.len() as u64, Relaxed);
}

fn drop_old(b: &mut VecDeque<(u64, u64, Instant)>, now: Instant) {
    while b.front().is_some_and(|&(.., t)| now.saturating_duration_since(t) > KEEP) {
        b.pop_front();
    }
}

fn covers(b: &VecDeque<(u64, u64, Instant)>, addr: u64, now: Instant) -> bool {
    b.iter().any(|&(s, e, t)| s <= addr && addr < e && now.saturating_duration_since(t) <= KEEP)
}

/// The answer for a fault nothing owns: `Some(true)` (retry) when a shadow over `addr` went home within
/// [`KEEP`], else `None` (not ours).
pub(super) fn retry(addr: u64) -> Option<bool> {
    if ANY.load(Relaxed) == 0 {
        return None;
    }
    let hit = covers(&BOOK.lock(), addr, Instant::now());
    if hit {
        RETRIED.fetch_add(1, Relaxed);
    }
    hit.then_some(true)
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("vram_shadow.faults_retried_after_home".into(), RETRIED.load(Relaxed)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_in_a_recent_home_is_retried_and_an_old_or_foreign_one_is_not() {
        let t0 = Instant::now();
        let mut b = VecDeque::new();
        b.push_back((0x1000u64, 0x9000u64, t0));
        assert!(covers(&b, 0x1000, t0 + Duration::from_secs(1)));
        assert!(covers(&b, 0x8fff, t0 + Duration::from_secs(1)));
        assert!(!covers(&b, 0x9000, t0 + Duration::from_secs(1)), "the end is outside");
        assert!(!covers(&b, 0x2000, t0 + Duration::from_secs(6)), "forgotten after KEEP");
        drop_old(&mut b, t0 + Duration::from_secs(6));
        assert!(b.is_empty());
    }

    #[test]
    fn the_public_answer_is_none_until_something_went_home() {
        // An address no other test uses.
        let a = 0x7b10_0000_0000u64;
        assert_eq!(retry(a + 0x10), None);
        note(a, a + 0x1000);
        assert_eq!(retry(a + 0x10), Some(true));
        assert_eq!(retry(a + 0x2000), None);
    }
}
