//! Tests of the register-pressure gate (`hoist_gate.rs`): what a merge adds and frees, block by block.

use victory_spirv::ops::Op;

use super::*;
use crate::emitter::guard_spv::to_words;

const U32: u32 = 1;
const K: u32 = 3;
const VEC4: u32 = 4;
const U64: u32 = 5;

fn op(op: Op, o: &[u32]) -> Vec<u32> {
    let mut v = vec![((o.len() as u32 + 1) << 16) | op as u32];
    v.extend_from_slice(o);
    v
}

fn widths() -> Widths {
    let mut w = vec![0x0723_0203, 0x0001_0400, 0, 100, 0];
    for i in [
        op(Op::TypeInt, &[U32, 32, 0]),
        op(Op::TypeVector, &[VEC4, U32, 4]),
        op(Op::TypeInt, &[U64, 64, 0]),
        op(Op::Constant, &[U32, K, 7]),
        op(Op::Function, &[90, 91, 0, 92]),
        op(Op::FunctionEnd, &[]),
    ] {
        w.extend(i);
    }
    let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let (w, insts) = to_words(&bytes).expect("words");
    Widths::of(&w, &insts)
}

/// `0 -> {1, 2} -> 3`. Block 0 makes `a` (10) and, for the last block, `keeps` vectors that are live across both arms;
/// each arm makes `a + 7` (20, 30) and reads it once.
fn diamond(keeps: u32, a_lives_on: bool) -> Vec<(u32, Vec<Vec<u32>>)> {
    let mut head = vec![op(Op::IAdd, &[U32, 10, K, K])];
    head.extend((0..keeps).map(|k| op(Op::CompositeConstruct, &[VEC4, 40 + k, K, K, K, K])));
    head.extend([op(Op::SelectionMerge, &[103, 0]), op(Op::BranchConditional, &[80, 101, 102])]);
    let arm = |id: u32| {
        vec![op(Op::IAdd, &[U32, id, 10, K]), op(Op::Not, &[U32, id + 1, id]), op(Op::Branch, &[103])]
    };
    let mut tail: Vec<Vec<u32>> = (0..keeps).map(|k| op(Op::CompositeExtract, &[U32, 60 + k, 40 + k, 0])).collect();
    if a_lives_on {
        tail.push(op(Op::Not, &[U32, 70, 10]));
    }
    tail.push(op(Op::Return, &[]));
    vec![(100, head), (101, arm(20)), (102, arm(30)), (103, tail)]
}

fn gate(blocks: &[(u32, Vec<Vec<u32>>)], preds: Vec<Vec<usize>>, cap: Option<u32>) -> Gate {
    let views: Vec<_> = blocks.iter().map(|(l, i)| (*l, i.iter().map(Vec::as_slice))).collect();
    Gate::new(&widths(), &views, preds, cap)
}

fn diamond_preds() -> Vec<Vec<usize>> {
    vec![vec![], vec![0], vec![0], vec![1, 2]]
}

const ARMS: [(usize, usize, u32); 2] = [(1, 0, 20), (2, 0, 30)];

#[test]
fn types_cost_their_dwords() {
    let w = widths();
    assert_eq!([U32, VEC4, U64].map(|t| w.words[&t]), [1, 4, 2]);
    assert!(w.cheap_address(Op::IAdd as u32, U64, &[10, K]));
    assert!(!w.cheap_address(Op::IAdd as u32, U64, &[10, 11]), "no constant");
    assert!(!w.cheap_address(Op::IAdd as u32, U32, &[10, K]), "not an address");
}

#[test]
fn the_cap_is_the_worst_the_function_already_had() {
    let g = gate(&diamond(2, false), diamond_preds(), None);
    assert_eq!(g.cap(), 9, "two vectors and a");
    assert_eq!((g.top()[1], g.end()[1], g.top()[3]), (9, 8, 8));
}

/// `a` dies in the arms, so the sum takes its place: nothing is added.
#[test]
fn a_merge_that_frees_its_operand_is_taken_at_the_cap() {
    let mut g = gate(&diamond(2, false), diamond_preds(), None);
    assert!(g.admit(0, None, &ARMS, &[10, K]));
    assert_eq!((g.end()[0], g.top()[1], g.top()[2]), (9, 9, 9), "one dword in, one out");
}

/// `a` is read after the arms, so both stay live through them.
#[test]
fn a_merge_that_only_adds_is_refused_at_the_cap() {
    let blocks = diamond(2, true);
    let mut g = gate(&blocks, diamond_preds(), None);
    let peak = g.cap();
    let mut tight = gate(&blocks, diamond_preds(), Some(9));
    assert!(!tight.admit(0, None, &ARMS, &[10, K]));
    assert_eq!((tight.end()[0], tight.top()[1]), (9, 9), "a refused merge books nothing");
    assert_eq!(peak, 10, "a, its sum and the vectors meet inside an arm already");
    assert!(g.admit(0, None, &ARMS, &[10, K]));
    assert_eq!((g.end()[0], g.top()[1]), (10, 10));
}

/// Two merges fit one at a time, not together: the first is booked.
#[test]
fn an_admitted_merge_counts_against_the_next() {
    let mut blocks = diamond(1, true);
    for (b, id) in [(1, 25), (2, 35)] {
        blocks[b].1.splice(2..2, [op(Op::Not, &[U32, id, 10]), op(Op::Not, &[U32, id + 1, id])]);
    }
    let mut g = gate(&blocks, diamond_preds(), None);
    assert_eq!(g.cap(), 6);
    assert!(g.admit(0, None, &ARMS, &[10, K]));
    assert!(!g.admit(0, None, &[(1, 2, 25), (2, 2, 35)], &[10]), "seven dwords at the end of the head");
}

/// A value from before a loop is live in all of it, the back edge included.
#[test]
fn a_value_read_in_a_loop_is_live_around_it() {
    let blocks = vec![
        (100, vec![op(Op::IAdd, &[U32, 10, K, K]), op(Op::Branch, &[101])]),
        (101, vec![op(Op::LoopMerge, &[103, 102, 0]), op(Op::BranchConditional, &[80, 102, 103])]),
        (102, vec![op(Op::Not, &[U32, 20, 10]), op(Op::Branch, &[101])]),
        (103, vec![op(Op::Return, &[])]),
    ];
    let g = gate(&blocks, vec![vec![], vec![0, 2], vec![1], vec![1]], None);
    assert_eq!((g.top(), g.end()), (&[0, 1, 1, 0][..], &[1, 1, 1, 0][..]));
}

/// A phi reads at the end of the block it names, not at the top of its own.
#[test]
fn a_phi_reads_at_the_end_of_its_predecessor() {
    let mut blocks = diamond(0, false);
    blocks[3].1.insert(0, op(Op::Phi, &[U32, 75, 21, 101, 31, 102]));
    let g = gate(&blocks, diamond_preds(), None);
    assert_eq!((g.end()[1], g.end()[2], g.top()[3]), (1, 1, 0));
}
