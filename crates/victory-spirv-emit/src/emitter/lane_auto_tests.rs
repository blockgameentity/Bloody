//! `lane_auto.rs` on hand-made modules: which arrangements of one wave mask's exchanges count as the shape.

use super::tests::{base_module, emit_ex, i};
use super::super::lane_auto::{MIN_REUSED, heaviest_path, holds, matched, on, reused, undecided};
use super::*;

const INDEX: u32 = 100;
const COND: u32 = 102;
const STORE_AT: u32 = 103;
const LOAD_AT: u32 = 104;

/// A module under construction: the entry block has exchanged the mask of [`COND`] once.
struct Build {
    insts: Vec<Inst>,
    next: u32,
}

impl Build {
    fn new() -> Self {
        let mut insts = base_module();
        insts.extend([
            i(OP_FUNCTION, vec![1, 40, 0, 6]),
            i(OP_LABEL, vec![41]),
            i(OP_LOAD, vec![3, INDEX, 35]),
            i(OP_BITWISE_XOR, vec![3, 101, INDEX, 24]),
            i(OP_IEQUAL, vec![2, COND, INDEX, 20]),
            i(OP_ACCESS_CHAIN, vec![9, STORE_AT, 36, INDEX]),
            i(OP_ACCESS_CHAIN, vec![9, LOAD_AT, 36, 101]),
        ]);
        let mut b = Self { insts, next: 105 };
        b.exchange();
        b
    }

    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    fn exchange(&mut self) {
        let (ballot, own, peer) = (self.id(), self.id(), self.id());
        self.insts.push(i(OP_GROUP_BALLOT, vec![5, ballot, 23, COND]));
        self.insts.push(i(OP_COMPOSITE_EXTRACT, vec![3, own, ballot, 0]));
        emit_ex(&mut self.insts, peer, STORE_AT, LOAD_AT, own);
    }

    fn op(&mut self, op: u32, ops: Vec<u32>) {
        self.insts.push(i(op, ops));
    }

    fn finish(mut self) -> Vec<u8> {
        self.op(OP_RETURN, vec![]);
        self.op(OP_FUNCTION_END, vec![]);
        encode_module([victory_spirv::MAGIC, victory_spirv::VERSION, 0, self.next, 0], &self.insts, self.next)
    }
}

/// `n` blocks one after the other, each asking for the mask again.
fn chain(n: usize) -> Vec<u8> {
    let mut b = Build::new();
    for _ in 0..n {
        let next = b.id();
        b.op(OP_BRANCH, vec![next]);
        b.op(OP_LABEL, vec![next]);
        b.exchange();
    }
    b.finish()
}

/// `n` arms of which a run takes one, each asking for the mask again.
fn arms(n: usize) -> Vec<u8> {
    let mut b = Build::new();
    let end = b.id();
    for _ in 0..n {
        let (arm, other) = (b.id(), b.id());
        b.op(OP_BRANCH_CONDITIONAL, vec![COND, arm, other]);
        b.op(OP_LABEL, vec![arm]);
        b.exchange();
        b.op(OP_BRANCH, vec![end]);
        b.op(OP_LABEL, vec![other]);
    }
    b.op(OP_BRANCH, vec![end]);
    b.op(OP_LABEL, vec![end]);
    b.finish()
}

#[test]
fn a_mask_asked_again_block_after_block_is_the_shape() {
    assert_eq!(reused(&chain(4)), 4);
    assert!(holds(&chain(MIN_REUSED)));
    assert!(!holds(&chain(MIN_REUSED - 1)));
}

#[test]
fn arms_of_which_one_runs_are_not_the_shape() {
    let (_, stats) = run(&arms(5)).expect("the arms reuse the mask");
    assert_eq!((stats.dup_ballots, stats.on_one_path), (5, 1));
    assert!(!holds(&arms(5)));
}

#[test]
fn repeats_inside_one_block_are_left_to_lane_batch() {
    let mut b = Build::new();
    for _ in 0..4 {
        b.exchange();
    }
    assert_eq!(reused(&b.finish()), 0);
    let mut b = Build::new();
    let next = b.id();
    b.op(OP_BRANCH, vec![next]);
    b.op(OP_LABEL, vec![next]);
    for _ in 0..4 {
        b.exchange();
    }
    assert_eq!(reused(&b.finish()), 1);
}

#[test]
fn the_heaviest_path_ends_at_a_back_edge() {
    // 0 -> 1 -> {2, 3} -> 4 -> {1, 5}
    let succs = vec![vec![1], vec![2, 3], vec![4], vec![4], vec![1, 5], vec![]];
    assert_eq!(heaviest_path(&succs, 0, &[0, 1, 1, 2, 0, 1]), 4);
    // Repeated calls reuse thread-local scratch without leaking prior stamps or weights.
    assert_eq!(heaviest_path(&succs, 1, &[9, 2, 3, 1, 5, 0]), 10);
    assert_eq!(heaviest_path(&[vec![]], 0, &[7]), 7);
}

#[test]
fn replay_picks_earliest_auto_switch() {
    use super::super::lane_auto::{Replay, replay};
    let set = |k: &str, v: Option<&str>| unsafe {
        match v {
            Some(v) => std::env::set_var(k, v),
            None => std::env::remove_var(k),
        }
    };
    let clear = || {
        for k in ["VICTORY_INLOOP_RESOLVE_LCA", "VICTORY_LANE_UNIFORM", "VICTORY_LANE_FF1_REUSE"] {
            set(k, None);
        }
    };
    clear();
    assert_eq!(replay(), Replay::None);
    set("VICTORY_LANE_FF1_REUSE", Some("auto"));
    assert_eq!(replay(), Replay::TailOnly);
    assert_eq!(matched(replay), Replay::None);
    set("VICTORY_LANE_UNIFORM", Some("auto"));
    assert_eq!(replay(), Replay::FromLaneBatch);
    assert_eq!(matched(replay), Replay::None);
    set("VICTORY_INLOOP_RESOLVE_LCA", Some("auto"));
    assert_eq!(replay(), Replay::FromInloopLca);
    assert_eq!(matched(replay), Replay::None);
    clear();
}

/// `0`, `1` and unset mean what they did; `auto` is on only for a program judged to have the shape.
#[test]
fn auto_is_on_only_inside_a_matched_program() {
    #[allow(clippy::type_complexity)] let all: [(&str, fn() -> bool); 3] = [
        ("VICTORY_LANE_UNIFORM", crate::emitter::lane_uniform::enabled),
        ("VICTORY_INLOOP_RESOLVE_LCA", crate::emitter::inloop_lca::enabled),
        ("VICTORY_LANE_FF1_REUSE", crate::emitter::lane_ff1_reuse::enabled),
    ];
    for (name, enabled) in all {
        // SAFETY: nextest runs each test in its own process.
        let set = |v: Option<&str>| unsafe {
            match v {
                Some(v) => std::env::set_var(name, v),
                None => std::env::remove_var(name),
            }
        };
        for (value, plain, inside) in
            [(None, false, false), (Some("0"), false, false), (Some("1"), true, true), (Some("auto"), false, true)]
        {
            set(value);
            assert_eq!(enabled(), plain, "{name}={value:?}");
            assert_eq!(matched(enabled), inside, "{name}={value:?} in a matched program");
            assert_eq!(undecided(), value == Some("auto"), "{name}={value:?}");
            assert_eq!(matched(|| on(name)), value == Some("auto"));
            assert!(!matched(undecided), "a matched program is not judged again");
        }
        set(None);
    }
}
