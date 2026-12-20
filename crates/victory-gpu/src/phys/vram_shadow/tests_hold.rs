use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Barrier};

use victory_devmem::GRANULE;
use victory_devmem::park::Trap;

use super::Hold;

/// `vram_host::protect`/`unprotect` on a real [`Trap`]'s counts (the mprotect itself is not needed to see the counts).
fn each_granule(lo: u64, n: u64, mut f: impl FnMut(u64)) {
    for g in lo / GRANULE..(lo + n).div_ceil(GRANULE) {
        f(g * GRANULE);
    }
}

struct Pages {
    trap: Trap,
    protects: AtomicU64,
    unprotects: AtomicU64,
}

impl Pages {
    fn new() -> Arc<Pages> {
        Arc::new(Pages { trap: Trap::new().expect("eventfd"), protects: AtomicU64::new(0), unprotects: AtomicU64::new(0) })
    }
    fn protect(&self, lo: u64, n: u64) -> Result<(), String> {
        self.protects.fetch_add(1, SeqCst);
        each_granule(lo, n, |g| self.trap.protected(g));
        Ok(())
    }
    fn unprotect(&self, lo: u64, n: u64) {
        self.unprotects.fetch_add(1, SeqCst);
        each_granule(lo, n, |g| self.trap.unprotected(g));
    }
}

// The w143 run 2-plain geometry: a 2 MiB range at 0x7342eaf600 whose head shares the 2 MiB bucket
// [0x7342e00000, 0x7343000000) with a VRAM tile's trapped granule that a title write later hits
// (0x7342e740c0 in the report).
const SHADOW_LO: u64 = 0x7342_eb00_00;
const SHADOW_N: u64 = (2 << 20) - 0x1000;
const TILE_GRANULE: u64 = 0x7342_e70000;

#[test]
fn hold_releases_once_whoever_asks_and_never_before_arming() {
    let h = Hold::default();
    let ran = AtomicU64::new(0);
    assert!(!h.release_with(true, || { ran.fetch_add(1, SeqCst); }), "nothing held yet: nothing to give back");
    assert!(h.arm(|| Ok(())).is_ok() && h.is_held());
    assert!(h.release_with(true, || { ran.fetch_add(1, SeqCst); }));
    assert!(!h.release_with(true, || { ran.fetch_add(1, SeqCst); }), "the second release is a no-op");
    assert!(!h.release_with(true, || { ran.fetch_add(1, SeqCst); }));
    assert_eq!(ran.load(SeqCst), 1);
    assert!(!h.is_held());
}

#[test]
fn a_failed_protect_holds_nothing() {
    let h = Hold::default();
    assert!(h.arm(|| Err("mprotect".into())).is_err());
    assert!(!h.is_held());
    assert!(!h.release_with(true, || panic!("nothing was held")));
}

#[test]
fn the_old_switch_releases_every_time() {
    let h = Hold::default();
    let ran = AtomicU64::new(0);
    h.arm(|| Ok(())).unwrap();
    for _ in 0..4 {
        assert!(h.release_with(false, || { ran.fetch_add(1, SeqCst); }));
    }
    assert_eq!(ran.load(SeqCst), 4);
}

/// The abort of w140+: one creation overtaken by `touchers` faulting threads, then the creator's own cleanup.
fn aborted_creation(p: &Arc<Pages>, once: bool, touchers: usize) {
    let h = Hold::default();
    h.arm(|| p.protect(SHADOW_LO, SHADOW_N)).unwrap();
    for _ in 0..touchers {
        h.release_with(once, || p.unprotect(SHADOW_LO, SHADOW_N)); // `abort_creation`, first or not
    }
    h.release_with(once, || p.unprotect(SHADOW_LO, SHADOW_N)); // `finish_aborted`
}

#[test]
fn the_old_abort_zeroed_the_bucket_of_a_tile_and_its_fault_was_not_ours() {
    let p = Pages::new();
    p.trap.protected(TILE_GRANULE); // a VRAM tile's PROT_NONE granule in the same 2 MiB bucket
    assert!(p.trap.is_watched(TILE_GRANULE));
    aborted_creation(&p, false, 2);
    assert!(
        !p.trap.is_watched(TILE_GRANULE),
        "the reproduction: three releases for one protect took the tile's count, a write there is `filter next`"
    );
}

#[test]
fn one_release_per_arm_leaves_other_holders_of_the_bucket_alone() {
    for touchers in [0, 1, 2, 5, 31] {
        let p = Pages::new();
        p.trap.protected(TILE_GRANULE);
        aborted_creation(&p, true, touchers);
        assert!(p.trap.is_watched(TILE_GRANULE), "{touchers} touchers: the tile's trap count survives the aborted shadow");
        assert_eq!(p.protects.load(SeqCst), 1);
        assert_eq!(p.unprotects.load(SeqCst), 1);
        p.trap.unprotected(TILE_GRANULE);
        assert!(!p.trap.is_watched(TILE_GRANULE), "and the tile's own release still brings the bucket to 0");
    }
}

#[test]
fn a_neighbour_shadow_in_the_same_bucket_keeps_its_counts_through_the_abort_of_the_next() {
    // The two 2 MiB shadows of the w143 logs, 2 MiB apart, share the bucket [0x7343000000, 0x7343200000).
    let p = Pages::new();
    let (a_lo, b_lo) = (SHADOW_LO, SHADOW_LO + (2 << 20));
    let live = Hold::default();
    live.arm(|| p.protect(b_lo, SHADOW_N)).unwrap();
    let doomed = Hold::default();
    doomed.arm(|| p.protect(a_lo, SHADOW_N)).unwrap();
    for _ in 0..4 {
        doomed.release_with(true, || p.unprotect(a_lo, SHADOW_N));
    }
    // The live shadow's first trapped page still faults into the service.
    assert!(p.trap.is_watched(b_lo + 0x1000));
    assert!(p.trap.is_watched(b_lo + 0x100000));
}

/// Every faulting thread and the creator race to release one armed hold; with the lock around `arm`, a
/// release that comes while `arm` protects waits for it, so the net is exactly zero counts and no page trapped.
#[test]
fn racing_releases_against_a_creator_net_to_zero() {
    for round in 0..200 {
        let p = Pages::new();
        p.trap.protected(TILE_GRANULE);
        let h = Arc::new(Hold::default());
        let go = Arc::new(Barrier::new(6));
        let mut ts = Vec::new();
        for i in 0..5 {
            let (p, h, go) = (p.clone(), h.clone(), go.clone());
            ts.push(std::thread::spawn(move || {
                go.wait();
                if i % 2 == 0 {
                    std::thread::yield_now();
                }
                h.release_with(true, || p.unprotect(SHADOW_LO, SHADOW_N));
            }));
        }
        go.wait();
        h.arm(|| p.protect(SHADOW_LO, SHADOW_N)).unwrap();
        for t in ts {
            t.join().unwrap();
        }
        // A release that ran before the arm found nothing; the creator's `bail` is the last one.
        h.release_with(true, || p.unprotect(SHADOW_LO, SHADOW_N));
        assert!(!h.is_held(), "round {round}");
        assert_eq!(p.protects.load(SeqCst), p.unprotects.load(SeqCst), "round {round}: one release per protect");
        assert!(p.trap.is_watched(TILE_GRANULE), "round {round}: the tile's count is intact");
        assert!(!p.trap.is_watched(SHADOW_LO + 0x1000 + (1 << 21)), "round {round}: no stray count past the shadow");
    }
}
