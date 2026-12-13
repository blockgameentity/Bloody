//! `VICTORY_QUEUE_OVERLAP=<n>` (off by default): the title's CPU work and the
//! GPU overlap, because the queue keeps `n` submissions in flight instead of one.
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
//! The highest of the two wins; both unset or 1 = today's behaviour.

use std::sync::OnceLock;

/// What the queue does, decided once from the environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Policy {
    /// Ring banks (submissions in flight), 1..=4.
    pub depth: usize,
    /// Signals are told after the GPU (forced on when `depth > 1`).
    pub fence_async: bool,
    /// Bottom-of-pipe writes are held until their submission completed.
    pub hold_writes: bool,
}

/// The policy for the three switches (`None` = unset).
pub(crate) fn decide(ring_depth: Option<usize>, overlap: Option<usize>, fence_async: Option<bool>) -> Policy {
    let from_overlap = match overlap {
        None | Some(0) => 1,
        Some(n) => n.max(2),
    };
    let depth = ring_depth.unwrap_or(1).max(from_overlap).clamp(1, 4);
    let deep = depth > 1;
    Policy { depth, fence_async: deep || fence_async == Some(true), hold_writes: deep }
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// The process's policy.
pub(crate) fn policy() -> Policy {
    static P: OnceLock<Policy> = OnceLock::new();
    *P.get_or_init(|| {
        let fa = std::env::var("VICTORY_FENCE_ASYNC").ok().and_then(|v| match v.trim() {
            "1" => Some(true),
            "0" => Some(false),
            _ => None,
        });
        let p = decide(number("VICTORY_RING_DEPTH"), number("VICTORY_QUEUE_OVERLAP"), fa);
        if p.depth > 1 {
            if fa == Some(false) {
                tracing::warn!("VICTORY_FENCE_ASYNC=0 ignored: {} submissions in flight need fences told after the GPU", p.depth);
            }
            tracing::warn!(depth = p.depth, "queue overlap: {} submissions in flight, Signals and bottom-of-pipe writes told after the GPU", p.depth);
        }
        p
    })
}

#[cfg(test)]
mod tests {
    use super::decide;
    use crate::record::xqueue::model::{Admit, Model};

    #[test]
    fn default_is_todays_single_submission_ring() {
        let p = decide(None, None, None);
        assert_eq!((p.depth, p.fence_async, p.hold_writes), (1, false, false));
        assert_eq!(decide(Some(1), Some(0), None), p);
    }

    #[test]
    fn more_than_one_bank_always_brings_honest_fences_and_writes() {
        for ring in [None, Some(2), Some(3), Some(9)] {
            for ov in [None, Some(1), Some(2), Some(4)] {
                for fa in [None, Some(false), Some(true)] {
                    let p = decide(ring, ov, fa);
                    assert!((1..=4).contains(&p.depth));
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
    fn overlap_one_means_two_banks_and_the_highest_switch_wins() {
        assert_eq!(decide(None, Some(1), None).depth, 2);
        assert_eq!(decide(Some(3), Some(1), None).depth, 3);
        assert_eq!(decide(Some(1), Some(4), None).depth, 4);
        assert_eq!(decide(None, None, Some(true)).depth, 1);
        assert!(decide(None, None, Some(true)).fence_async);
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
}
