//! What a shorter hold could buy when the CPU really writes a page between two GPU views, and what it costs in churn
//! (`docs/status/vram-tiles-cooling-recovery-2026-12-24.md`). `Rule::CauseOnly` is `VICTORY_MIXED_QUARANTINE=0`: a mixed view's tiles hold
//! only as long as the cause's own cooldown (240 frames for a ban), the upper bound of every "release the hold early" policy.

use super::*;

/// `chains` groups of four views, each sharing its last page with the next. In one chain of four the CPU writes the page views 1 and 2
/// share: every `period` frames from frame 100 on, or once (`period` 0).
fn seam_world(seed: u64, frames: u64, chains: u64, period: u64) -> Vec<V> {
    let mut r = Rng(seed);
    let mut out: Vec<V> = Vec::new();
    let mut at = 0;
    for c in 0..chains {
        for i in 0..4 {
            let n = 4 + r.below(24);
            let writes = if i == 1 && c % 4 == 0 {
                let seam = at + n - 1;
                match period {
                    0 => vec![(100, seam)],
                    p => (100..frames).step_by(p as usize).map(|t| (t, seam)).collect(),
                }
            } else {
                Vec::new()
            };
            out.push(V { pages: at..at + n, used: 0..frames, turns: (1, 1, 0), writes, seen: None });
            at += n - 1;
        }
        at += 9;
    }
    out
}

#[test]
fn a_cpu_written_seam_page_churns_a_bounded_amount_and_bounds_what_shorter_holds_could_buy() {
    const FRAMES: u64 = 3600;
    // Every frame, the two sides of one frame apart, slower than the cooldowns, slower than the forgiveness, once.
    for period in [1, 2, 100, 900, 0] {
        let o = [Rule::LeaseJoin(180), Rule::CauseOnly].map(|r| (r, run(seam_world(1, FRAMES, 24, period), FRAMES, r, Signal::Runtime)));
        say(&format!("seam written every {period} (0 = once)"), &o);
        let [(_, now), (_, cause)] = o;
        // No storm: a page goes to the host and back a bounded number of times, whatever the CPU does.
        assert!(now.worst_page <= 8 && cause.worst_page <= 24, "{now:?} / {cause:?}");
        // The quarantine never falls back more often than the shorter hold.
        assert!(now.fallbacks <= cause.fallbacks, "{now:?} / {cause:?}");
    }
}

/// The same bound over the other made-up worlds: how much of the host reads our own holds are responsible for.
#[test]
fn the_holds_share_of_host_reads_in_the_other_worlds() {
    for (what, kind) in [
        ("world views only", World::Quiet),
        ("streamed views over world views", World::Streamed),
        ("relapsing world views", World::Relapsing),
        ("views used in turns", World::Returning),
    ] {
        let o = [Rule::LeaseJoin(180), Rule::CauseOnly].map(|r| (r, sum(r, Signal::Runtime, 24, kind)));
        say(what, &o);
        let [(_, now), (_, cause)] = o;
        assert!(now.fallbacks <= cause.fallbacks && cause.host <= now.host, "{now:?} / {cause:?}");
    }
}
