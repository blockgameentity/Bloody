//! `lds_barrier/loops.rs` on the tile loop of `tests_lds_barrier`, and what an SGPR nothing sets starts as (`unset_words`).

use std::collections::HashMap;

use victory_shader::ir::Reg;
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::sim::{Val, group, mem, with_poison};
use super::tests_lds_barrier::{make_cs, tile_barriers, tiled_loop, with_host_wave};
use super::tests_lds_no_skip::missed;

/// The shapes the tile rule refuses, with `VICTORY_LDS_LOOP_BARRIERS` at its default: a barrier only in a loop the
/// whole workgroup goes round together. s26 is a word nothing sets: one a console wave, so two waves may disagree on it.
#[test]
fn other_loops_get_barriers_every_lane_meets() {
    let unknown = |at: usize| {
        let mut words = tiled_loop();
        words[at] = (words[at] & !0xff00) | 0x1a00;
        words
    };
    assert_eq!(tile_barriers(&unknown(11), [8, 8, 1], 32), 2, "one wave: both halves hold its word");
    assert_eq!(tile_barriers(&unknown(11), [8, 16, 1], 32), 0, "two waves: the outer loop's trips differ");
    assert_eq!(tile_barriers(&tiled_loop(), [8, 16, 1], 32), 2, "two waves, trips known");
    // The inner loop's trips differ: the barriers are the outer loop's, around it.
    let program = make_cs(&unknown(8), [8, 8, 1], true);
    let t = with_host_wave(32, || crate::driver::translate_program(&program).unwrap());
    let insts = parse(&t.spirv).unwrap();
    let positions = |op: Op| (0..insts.len()).filter(|&i| insts[i].op == op as u32).collect::<Vec<_>>();
    let (barriers, loops) = (positions(Op::ControlBarrier), positions(Op::LoopMerge));
    let merge = |at: usize| positions(Op::Label).into_iter().find(|&l| insts[l].operands[0] == insts[at].operands[0]).unwrap();
    assert_eq!((barriers.len(), loops.len()), (2, 2));
    assert!(barriers.iter().all(|&b| !(loops[1]..merge(loops[1])).contains(&b)), "{barriers:?} {loops:?}");
}

/// The outer loop's bound is a word nothing sets (`s8 = s26 & 3`): with registers full of other bits in each host
/// subgroup, as on a card, both halves still go round equally often and meet at every barrier.
#[test]
fn halves_agree_on_a_word_nothing_sets() {
    let mut words = tiled_loop();
    words[11] = 0xBF0A_0804; // s_cmp_lt_u32 s4, s8
    words.insert(0, 0x8708_831A); // s_and_b32 s8, s26, 3
    let program = make_cs(&words, [8, 8, 1], true);
    let t = with_host_wave(32, || crate::driver::translate_program(&program).unwrap());
    let inv: Vec<_> = (0..64).map(|i| group::builtins(i, [8, 8, 1], [0, 0, 0], 32)).collect();
    for seed in 1..=8 {
        let run = with_poison(seed, || group::run_group(&t.spirv, &inv, 32, 32, &mut mem::NoMemory));
        assert!(missed(&run.notes).is_empty(), "seed {seed}: {:?}", run.notes);
    }
}

/// `v_readlane_b32` of a VGPR only lanes 0..3 wrote (`unset_words`, `VICTORY_UNSET_VGPR`): lane 5's word is one the
/// console could have held, and the same whatever the host's registers were full of.
#[test]
fn a_lane_that_never_wrote_a_register_is_read_as_zero() {
    let words = [
        0x7D88_0083, // v_cmp_gt_u32 vcc, 3, v0
        0xBE82_246A, // s_and_saveexec_b64 s[2:3], vcc
        0x7E0E_0282, // v_mov_b32 v7, 2
        0xBEFE_0402, // s_mov_b64 exec, s[2:3]
        0xD760_0004, 0x0001_0B07, // v_readlane_b32 s4, v7, 5
        0x7E10_0204, // v_mov_b32 v8, s4
        0xBF81_0000,
    ];
    let program = make_cs(&words, [8, 8, 1], true);
    let (spirv, registers) = with_host_wave(32, || crate::driver::translate_with_registers(&program).unwrap());
    let v8 = registers.iter().find(|(r, _)| *r == Reg::V(8)).expect("v8").1;
    let inv: Vec<_> = (0..64).map(|i| group::builtins(i, [8, 8, 1], [0, 0, 0], 32)).collect();
    for seed in 1..=8 {
        let run = with_poison(seed, || group::run_group(&spirv, &inv, 32, 32, &mut mem::NoMemory));
        let zero = |v: &HashMap<u32, Val>| matches!(v.get(&v8), Some(Val::Int(0)));
        assert!(run.vars.iter().all(zero), "seed {seed}: {:?}", run.vars.iter().map(|v| v.get(&v8)).collect::<Vec<_>>());
    }
}
