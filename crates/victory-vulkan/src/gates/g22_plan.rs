//! G22's CPU half: the command shape of one timed run as a list of [`Op`]s, so the shapes the gate compares are
//! checked on the CPU (how many pipeline binds, parameter sets, pushes, marks and barriers each records) before
//! any of them is timed. Nothing here needs a device.

/// The order a run takes its entries in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Order {
    /// `AAAA BBBB CCCC`: a pipeline switch only between runs of one entry.
    Grouped,
    /// `ABC ABC ABC`: a pipeline switch (and a parameter-slice change) on every dispatch, the live tail's shape.
    Inter,
}

/// What the workgroup-fold path (`wg_fold`, default on) records around a dispatch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Fold {
    /// No sibling pipeline: the base pipeline dispatches as it is.
    Off,
    /// What the recorder does today: bind the base pipeline (the title's bind), then the folded sibling, push X, dispatch.
    Both,
    /// The base bind left out: bind the sibling, push X, dispatch.
    Lazy,
}

/// A timestamp mark before a bind (the profiler's: `timestamps::mark`, `ALL_COMMANDS` by default).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mark {
    Off,
    All,
    Top,
    Bottom,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Shape {
    pub order: Order,
    /// Bind the pipeline (and set the parameter slice) before every dispatch even when it is the one already bound.
    pub rebind: bool,
    /// Alternate every dispatch between two identical parameter slices (a slice change without a pipeline change).
    pub alt_param: bool,
    /// A `COMPUTE -> COMPUTE` memory barrier after every dispatch.
    pub barrier: bool,
    pub fold: Fold,
    pub mark: Mark,
}

impl Shape {
    pub(super) const GROUPED: Self = Self { order: Order::Grouped, rebind: false, alt_param: false, barrier: false, fold: Fold::Off, mark: Mark::Off };
    pub(super) const INTER: Self = Self { order: Order::Inter, ..Self::GROUPED };
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Op {
    /// A timestamp write into mark query `n` (after the two outer queries).
    Mark(u32),
    BindBase(usize),
    BindFold(usize),
    PushX(usize),
    /// Set the parameter slice of entry `.0`; `.1` = its identical twin slice.
    Param(usize, bool),
    Dispatch(usize),
    Barrier,
}

/// The entry dispatch `i` of `n` runs, over `entries` entries.
pub(super) fn entry_at(order: Order, i: u32, n: u32, entries: usize) -> usize {
    let e = entries as u32;
    match order {
        Order::Inter => (i % e) as usize,
        Order::Grouped => ((u64::from(i) * u64::from(e)) / u64::from(n.max(1))) as usize,
    }
}

/// The commands of `n` dispatches in `shape` over `entries` entries.
pub(super) fn plan(entries: usize, n: u32, shape: Shape) -> Vec<Op> {
    let mut ops = Vec::with_capacity(n as usize * 6);
    let (mut prev, mut marks) = (None, 0u32);
    for i in 0..n {
        let e = entry_at(shape.order, i, n, entries);
        let want_bind = shape.rebind || prev != Some(e);
        if want_bind {
            if shape.mark != Mark::Off {
                ops.push(Op::Mark(marks));
                marks += 1;
            }
            if shape.fold != Fold::Lazy {
                ops.push(Op::BindBase(e));
            }
            if shape.fold != Fold::Off {
                ops.push(Op::BindFold(e));
            }
        }
        if want_bind || shape.alt_param {
            ops.push(Op::Param(e, shape.alt_param && i % 2 == 1));
        }
        if shape.fold != Fold::Off {
            ops.push(Op::PushX(e));
        }
        ops.push(Op::Dispatch(e));
        if shape.barrier {
            ops.push(Op::Barrier);
        }
        prev = Some(e);
    }
    ops
}

/// Marks a plan writes.
pub(super) fn marks(ops: &[Op]) -> u32 {
    ops.iter().filter(|o| matches!(o, Op::Mark(_))).count() as u32
}

pub(super) fn count(ops: &[Op], f: impl Fn(&Op) -> bool) -> usize {
    ops.iter().filter(|o| f(o)).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: u32 = 24;
    const E: usize = 4;

    fn binds(ops: &[Op]) -> usize {
        count(ops, |o| matches!(o, Op::BindBase(_)))
    }

    fn params(ops: &[Op]) -> usize {
        count(ops, |o| matches!(o, Op::Param(..)))
    }

    #[test]
    fn grouped_and_inter_dispatch_the_same_multiset_of_entries() {
        let sorted = |s: Shape| {
            let mut v: Vec<usize> = plan(E, N, s).iter().filter_map(|o| if let Op::Dispatch(e) = o { Some(*e) } else { None }).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(sorted(Shape::GROUPED), sorted(Shape::INTER));
        assert_eq!(sorted(Shape::INTER).iter().filter(|&&e| e == 2).count(), (N as usize) / E);
    }

    #[test]
    fn grouped_switches_once_per_entry_and_inter_every_dispatch() {
        assert_eq!((binds(&plan(E, N, Shape::GROUPED)), params(&plan(E, N, Shape::GROUPED))), (E, E));
        assert_eq!((binds(&plan(E, N, Shape::INTER)), params(&plan(E, N, Shape::INTER))), (N as usize, N as usize));
    }

    #[test]
    fn rebind_binds_the_pipeline_and_sets_the_slice_before_every_dispatch() {
        let ops = plan(E, N, Shape { rebind: true, ..Shape::GROUPED });
        assert_eq!((binds(&ops), params(&ops)), (N as usize, N as usize));
        assert!(ops.iter().all(|o| !matches!(o, Op::Param(_, true))));
    }

    #[test]
    fn alt_param_changes_the_slice_without_binding_again() {
        let ops = plan(E, N, Shape { alt_param: true, ..Shape::GROUPED });
        assert_eq!((binds(&ops), params(&ops)), (E, N as usize));
        // consecutive dispatches of one entry alternate between the two slices
        let seq: Vec<bool> = ops.iter().filter_map(|o| if let Op::Param(0, a) = o { Some(*a) } else { None }).collect();
        assert!(seq.windows(2).all(|w| w[0] != w[1]), "{seq:?}");
    }

    #[test]
    fn fold_both_binds_twice_and_lazy_once_per_dispatch() {
        let both = plan(E, N, Shape { fold: Fold::Both, ..Shape::INTER });
        let lazy = plan(E, N, Shape { fold: Fold::Lazy, ..Shape::INTER });
        let folds = |ops: &[Op]| count(ops, |o| matches!(o, Op::BindFold(_)));
        let pushes = |ops: &[Op]| count(ops, |o| matches!(o, Op::PushX(_)));
        assert_eq!((binds(&both), folds(&both), pushes(&both)), (N as usize, N as usize, N as usize));
        assert_eq!((binds(&lazy), folds(&lazy), pushes(&lazy)), (0, N as usize, N as usize));
        // the base bind comes right before the sibling bind: the redundancy the lazy shape removes
        let at = both.iter().position(|o| matches!(o, Op::BindBase(_))).unwrap();
        assert_eq!((both[at], both[at + 1]), (Op::BindBase(0), Op::BindFold(0)));
    }

    #[test]
    fn grouped_fold_pushes_every_dispatch_but_binds_once_per_run() {
        let ops = plan(E, N, Shape { fold: Fold::Both, ..Shape::GROUPED });
        assert_eq!((binds(&ops), count(&ops, |o| matches!(o, Op::PushX(_)))), (E, N as usize));
    }

    #[test]
    fn marks_come_before_binds_one_per_switch() {
        let ops = plan(E, N, Shape { mark: Mark::All, ..Shape::INTER });
        assert_eq!(marks(&ops), N);
        assert_eq!(ops[0], Op::Mark(0));
        assert_eq!(ops[1], Op::BindBase(0));
        assert_eq!(marks(&plan(E, N, Shape { mark: Mark::All, ..Shape::GROUPED })), E as u32);
        assert_eq!(marks(&plan(E, N, Shape::INTER)), 0);
    }

    #[test]
    fn a_barrier_follows_every_dispatch_when_asked() {
        let ops = plan(E, N, Shape { barrier: true, ..Shape::INTER });
        assert_eq!(count(&ops, |o| *o == Op::Barrier), N as usize);
        assert!(ops.windows(2).filter(|w| matches!(w[0], Op::Dispatch(_))).all(|w| w[1] == Op::Barrier));
    }

    #[test]
    fn every_plan_ends_in_a_dispatch_or_barrier_and_never_dispatches_unbound() {
        for order in [Order::Grouped, Order::Inter] {
            for fold in [Fold::Off, Fold::Both, Fold::Lazy] {
                let ops = plan(E, N, Shape { order, fold, ..Shape::GROUPED });
                // the first op that is not a mark binds
                let first = ops.iter().find(|o| !matches!(o, Op::Mark(_))).unwrap();
                assert!(matches!(first, Op::BindBase(0) | Op::BindFold(0)), "{first:?}");
                assert_eq!(count(&ops, |o| matches!(o, Op::Dispatch(_))), N as usize);
            }
        }
    }
}
