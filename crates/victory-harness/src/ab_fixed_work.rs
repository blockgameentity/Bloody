//! "At equal work": a live A/B's GPU ms/frame is not comparable when the sides
//! ran different frames (b22: `VICTORY_QUEUE_OVERLAP=1` 340 -> 594 ms/frame, but
//! its frame also ran BVH-trace, skinning and trail kernels the plain side never
//! dispatched, and half of the shared kernels cost the same per bind).
//!
//! The baseline's own work is re-priced at the side's cost per bind: for every
//! pipeline in both sides' top lists, `base binds/frame x side ms/bind`, against
//! the baseline's `ms/frame` of the same pipelines. Pipelines in only one top
//! list are left out of both sums (their count is printed), so the ratio says
//! "the same kernels, run the same number of times, cost X x as much per bind".
//! `VICTORY_AB_FIXED_WORK=0` leaves the line out.

use crate::perf::PipeCost;

#[derive(Clone, Debug, PartialEq)]
pub struct FixedWork {
    pub shared: usize,
    pub only_base: usize,
    pub only_side: usize,
    /// Baseline ms/frame of the shared pipelines.
    pub base_ms: f64,
    /// The same binds at the side's ms/bind.
    pub side_ms: f64,
    /// Shared pipelines whose ms/bind moved by more than 15 %.
    pub moved: usize,
}

pub fn compare(base: &[PipeCost], side: &[PipeCost]) -> Option<FixedWork> {
    let mut w = FixedWork { shared: 0, only_base: 0, only_side: 0, base_ms: 0.0, side_ms: 0.0, moved: 0 };
    for b in base {
        match side.iter().find(|s| s.key == b.key) {
            Some(s) if b.binds_frame.is_finite() && b.ms_bind > 0.0 => {
                w.shared += 1;
                w.base_ms += b.ms_frame;
                w.side_ms += b.binds_frame * s.ms_bind;
                if (s.ms_bind / b.ms_bind - 1.0).abs() > 0.15 {
                    w.moved += 1;
                }
            }
            Some(_) => {}
            None => w.only_base += 1,
        }
    }
    w.only_side = side.iter().filter(|s| !base.iter().any(|b| b.key == s.key)).count();
    (w.shared > 0 && w.base_ms > 0.0).then_some(w)
}

impl FixedWork {
    pub fn line(&self, side: &str, base: &str) -> String {
        format!(
            "equal work {side} vs {base}: {} shared pipelines {:.1} -> {:.1} ms/frame ({:+.1}%), {} of them moved > 15% per bind; {} only in {base}'s top list, {} only in {side}'s",
            self.shared,
            self.base_ms,
            self.side_ms,
            100.0 * (self.side_ms / self.base_ms - 1.0),
            self.moved,
            self.only_base,
            self.only_side
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(key: &str, ms_frame: f64, ms_bind: f64, binds: f64) -> PipeCost {
        PipeCost { key: key.into(), label: key.into(), ms_frame, ms_bind, binds_frame: binds }
    }

    #[test]
    fn extra_kernels_do_not_count_and_equal_cost_per_bind_is_zero_change() {
        let base = [p("a", 10.0, 2.0, 5.0), p("b", 6.0, 6.0, 1.0)];
        // `a` ran twice as often (more work), `b` costs the same; `c` is new.
        let side = [p("a", 20.0, 2.0, 10.0), p("b", 6.0, 6.0, 1.0), p("c", 40.0, 40.0, 1.0)];
        let w = compare(&base, &side).unwrap();
        assert_eq!((w.shared, w.only_base, w.only_side, w.moved), (2, 0, 1, 0));
        assert!((w.base_ms - 16.0).abs() < 1e-9 && (w.side_ms - 16.0).abs() < 1e-9);
    }

    #[test]
    fn a_kernel_that_got_slower_per_bind_shows() {
        let base = [p("a", 10.0, 2.0, 5.0), p("b", 6.0, 6.0, 1.0)];
        let side = [p("a", 15.0, 3.0, 5.0), p("b", 6.0, 6.0, 1.0)];
        let w = compare(&base, &side).unwrap();
        assert_eq!(w.moved, 1);
        assert!((w.side_ms - 21.0).abs() < 1e-9);
        assert!(w.line("s", "b").contains("+31.2%"), "{}", w.line("s", "b"));
        assert!(compare(&[], &side).is_none());
    }
}
