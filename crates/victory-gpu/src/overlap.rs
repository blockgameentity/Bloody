//! `VICTORY_QUEUE_OVERLAP=<n>|auto` (default 16, `=8` restores the previous depth, `auto` grows from 3 to 16):
//! the title's CPU work and the GPU overlap, because the queue keeps `n`
//! submissions in flight instead of one.
//!
//! b13 (`perf queue`): the submitting thread sat 674 ms/frame in the ring's slot
//! wait (one submission in flight: it cannot record k+1 until k *finished*), and
//! then the GPU idled 331 ms/frame ("starved") while the title did its own work
//! before handing k+1 over. CPU time and GPU time add up (1216 ms wall = 711 GPU
//! + 504 idle) where they could overlap.
//!
//! What lets the title run ahead is only honest if the title is never told the
//! GPU is done before it is: the one-in-flight slot wait was the only thing that
//! kept it off memory an in-flight submission still reads. So this switch is one
//! policy, not three: more than one bank implies
//! - queue `Signal`s told when the GPU passed them (`crate::fence_async`), also
//!   against an explicit `VICTORY_FENCE_ASYNC=0` (refused, with a warning), and
//! - a list's bottom-of-pipe writes (`list::defer_write`: timestamps, values the
//!   title polls) held until the GPU passed their submission, in order with the
//!   fences, instead of written when the title records them.
//!
//! `VICTORY_RING_DEPTH=<n>` alone gets the same coupling (it was unsafe alone).
//! When either or both are explicitly set, the highest of the set switches wins
//! (clamped to `1..=MAX_DEPTH` = 16, so `VICTORY_QUEUE_OVERLAP=1` or `=0` rolls back to
//! single-submission behaviour); when both are unset, default is `16` (w135: depth 8 9.55 fps vs plain 7.75/8.50, GPU idle 35 -> 21 ms/frame; the w132 collapse was the fault-path backlog stall, cut by `VICTORY_DEVMEM_BACKLOG_STALL_MS`).

use std::sync::OnceLock;

/// Use the full fixed ring unless a switch selects a smaller or adaptive one.
pub(crate) const DEFAULT_DEPTH: usize = MAX_DEPTH;

/// The deepest ring a switch may ask for. The rings sized by it: the guard table's generations
/// (`sanitize_publish::GENERATIONS` >= 8 per bank) and the retire margin (`remap::MARGIN` >= 32 per
/// bank) are exactly full at 16, and `banks::tests` fails if either stops covering it. Counted in
/// *submissions*: w108 had 29 a frame, 15 of them one list, so 3 banks cover little GPU time and the
/// title's thread stands in the slot wait while the GPU is not yet dry (replay: K=3 208 ms, K=8 181).
pub(crate) const MAX_DEPTH: usize = 16;

const _: () = {
    assert!(victory_vulkan::sanitize_publish::GENERATIONS >= 8 * MAX_DEPTH);
    assert!(crate::remap::MARGIN >= 32 * MAX_DEPTH as u64);
    // What `victory-soak --ab-switches` checks an arm against.
    assert!(victory_core::ab::live::RING_DEPTH as usize == MAX_DEPTH && DEFAULT_DEPTH == MAX_DEPTH);
};

/// What the queue does, decided once from the environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Policy {
    /// Ring banks (submissions in flight), 1..=[`MAX_DEPTH`].
    pub depth: usize,
    /// Signals are told after the GPU (forced on when `depth > 1`).
    pub fence_async: bool,
    /// Bottom-of-pipe writes are held until their submission completed.
    pub hold_writes: bool,
    /// `VICTORY_QUEUE_OVERLAP=auto`: `depth` banks are allocated, [`crate::record`] starts at 3 and grows them.
    pub auto: bool,
}

/// The policy for the three switches (`None` = unset), clamped to `1..=MAX_DEPTH`.
pub(crate) fn decide(ring_depth: Option<usize>, overlap: Option<usize>, fence_async: Option<bool>) -> Policy {
    decide_with_cap(ring_depth, overlap, fence_async, MAX_DEPTH)
}

/// The policy for the three switches (`None` = unset), with `cap` as the ceiling and default depth
/// (`VICTORY_RING_DEEP` raises `cap` from 16 to 32..=64).
pub(crate) fn decide_with_cap(ring_depth: Option<usize>, overlap: Option<usize>, fence_async: Option<bool>, cap: usize) -> Policy {
    let cap = cap.max(1);
    let depth = match (ring_depth, overlap) {
        (None, None) => cap,
        (Some(r), None) => r,
        (None, Some(o)) => o,
        (Some(r), Some(o)) => r.max(o),
    }
    .clamp(1, cap);
    let deep = depth > 1;
    Policy { depth, fence_async: deep || fence_async == Some(true), hold_writes: deep, auto: false }
}

/// `VICTORY_QUEUE_OVERLAP=auto`: every bank allocated, honest fences and writes as for any deep ring;
/// [`crate::record`] decides how many are used ([`crate::record::adapt`]).
#[cfg(test)]
pub(crate) fn auto_policy(fence_async: Option<bool>) -> Policy {
    auto_policy_with_cap(fence_async, MAX_DEPTH)
}

fn auto_policy_with_cap(fence_async: Option<bool>, cap: usize) -> Policy {
    Policy { auto: true, ..decide_with_cap(Some(cap), None, fence_async, cap) }
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// The process's policy.
pub(crate) fn policy() -> Policy {
    static P: OnceLock<Policy> = OnceLock::new();
    *P.get_or_init(|| {
        let cap = victory_vulkan::sanitize_publish::ring_deep_cap(
            std::env::var("VICTORY_RING_DEEP").ok().as_deref(),
        );
        let fa = std::env::var("VICTORY_FENCE_ASYNC").ok().and_then(|v| match v.trim() {
            "1" => Some(true),
            "0" => Some(false),
            _ => None,
        });
        let mut p = decide_with_cap(number("VICTORY_RING_DEPTH"), number("VICTORY_QUEUE_OVERLAP"), fa, cap);
        if std::env::var("VICTORY_QUEUE_OVERLAP").is_ok_and(|v| v.trim() == "auto") {
            p = auto_policy_with_cap(fa, cap);
        }
        if p.depth > 1 {
            if fa == Some(false) {
                tracing::warn!("VICTORY_FENCE_ASYNC=0 ignored: {} submissions in flight need fences told after the GPU", p.depth);
            }
            let what = if p.auto { "auto: up to" } else { "" };
            tracing::info!(depth = p.depth, cap, auto = p.auto, "queue overlap: {what} {} submissions in flight, Signals and bottom-of-pipe writes told after the GPU", p.depth);
        }
        p
    })
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_DEPTH, MAX_DEPTH, auto_policy, decide};
    use crate::record::xqueue::model::{Admit, Model};

    #[test]
    fn default_enables_sixteen_bank_overlap_with_honest_fences() {
        let p = decide(None, None, None);
        assert_eq!((p.depth, p.fence_async, p.hold_writes), (DEFAULT_DEPTH, true, true));
        assert_eq!(p.depth, 16);
    }

    #[test]
    fn auto_allocates_every_bank_with_honest_fences_and_plain_settings_are_not_auto() {
        let p = auto_policy(Some(false));
        assert_eq!((p.depth, p.fence_async, p.hold_writes, p.auto), (MAX_DEPTH, true, true, true));
        for (ring, ov) in [(None, None), (Some(6), None), (None, Some(8)), (None, Some(1))] {
            assert!(!decide(ring, ov, None).auto);
        }
    }

    #[test]
    fn rollback_switches_restore_single_submission_ring() {
        for (ring, ov) in [
            (None, Some(0)),
            (None, Some(1)),
            (Some(0), None),
            (Some(1), None),
            (Some(1), Some(0)),
            (Some(1), Some(1)),
        ] {
            let p = decide(ring, ov, None);
            assert_eq!((p.depth, p.fence_async, p.hold_writes), (1, false, false), "failed for {ring:?}/{ov:?}");
        }
        // Standalone fence_async=1 still works at depth=1.
        let fa_only = decide(None, Some(1), Some(true));
        assert_eq!((fa_only.depth, fa_only.fence_async, fa_only.hold_writes), (1, true, false));
    }

    #[test]
    fn more_than_one_bank_always_brings_honest_fences_and_writes() {
        for ring in [None, Some(0), Some(1), Some(2), Some(3), Some(9)] {
            for ov in [None, Some(0), Some(1), Some(2), Some(4)] {
                for fa in [None, Some(false), Some(true)] {
                    let p = decide(ring, ov, fa);
                    assert!((1..=super::MAX_DEPTH).contains(&p.depth));
                    if p.depth > 1 {
                        assert!(p.fence_async, "depth {} told fences early ({ring:?} {ov:?} {fa:?})", p.depth);
                        assert!(p.hold_writes);
                    } else {
                        assert!(!p.hold_writes);
                    }
                }
            }
        }
    }

    #[test]
    fn highest_explicit_switch_wins_up_to_the_maximum() {
        assert_eq!(decide(None, Some(2), None).depth, 2);
        assert_eq!(decide(Some(3), Some(1), None).depth, 3);
        assert_eq!(decide(Some(1), Some(4), None).depth, 4);
        assert_eq!(decide(Some(1), Some(6), None).depth, 6);
        assert_eq!(decide(Some(9), Some(2), None).depth, 9);
        for n in 1..=17 {
            assert_eq!(decide(Some(n), None, None).depth, n.min(16));
            assert_eq!(decide(None, Some(n), None).depth, n.min(16));
        }
        assert_eq!(decide(None, None, None).depth, DEFAULT_DEPTH, "the default is unchanged");
    }

    #[test]
    fn a_queue_position_is_known_only_when_nothing_is_in_issue() {
        let mut m = Model::<()>::new();
        assert_eq!(m.position(1), Some([0, 0]));
        let Admit::Now(t) = m.submit(1, crate::record::QueueLane::Graphics, false, ()) else { panic!("admitted") };
        // Between the call and its issue the submission has no value yet.
        assert_eq!(m.position(1), None);
        m.issued(1, t.lane, t.epoch, t.waits, Some(7));
        assert_eq!(m.position(1), Some([7, 0]));
    }

    #[test]
    fn ring_deep_cap_raises_default_and_forces_honest_fences() {
        use super::decide_with_cap;
        let p32 = decide_with_cap(None, None, Some(false), 32);
        assert_eq!((p32.depth, p32.fence_async, p32.hold_writes), (32, true, true));
        let p64 = decide_with_cap(Some(99), None, None, 64);
        assert_eq!((p64.depth, p64.fence_async, p64.hold_writes), (64, true, true));
        let p8 = decide_with_cap(Some(8), None, None, 32);
        assert_eq!((p8.depth, p8.fence_async, p8.hold_writes), (8, true, true));
        assert!(victory_vulkan::sanitize_publish::generations_for_cap(32) >= 8 * 32);
        assert!(victory_vulkan::sanitize_publish::generations_for_cap(64) >= 8 * 64);
    }
}
