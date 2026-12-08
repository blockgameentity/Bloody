//! Replay: a whole program over one wave, checked against hand-computed lane
//! values.
//!
//! The single-op tests cover what one instruction does. These cover what a
//! *sequence* does — an instruction reading a register the one before wrote, and
//! a `v_cmpx_*` narrowing EXEC so the next vector write lands only where it
//! allows. That is the shape a differential test against the emitter needs.

use crate::op::Op::{self, *};
use crate::program::{Inst, Program, Reg};
use crate::reg::{Mask, Wave};

const LANES: u32 = 32;

fn inst(op: Op, dst: Reg, src: &[Reg]) -> Inst {
    Inst::new(op, dst, src)
}

/// A wave whose first lane of V0..V3 hold `(lane, lane * 4, 0xff, 0)`.
fn seeded() -> Wave {
    let mut wave = Wave::new();
    wave.exec = (1u64 << LANES) - 1;
    for lane in 0..LANES as usize {
        wave.vgpr[0][lane] = lane as u32;
        wave.vgpr[1][lane] = lane as u32 * 4;
    }
    wave
}

/// The fixture: a bit extract, a shift-add, a compare into VCC, a cndmask, a
/// min, a scalar compare into SCC and a scalar select reading it.
fn fixture() -> Program {
    Program::new(
        vec![
            // low byte of V1: `v_bfe_u32(src0, offset, width)`.
            inst(
                VBfeU32,
                Reg::Vgpr(2),
                &[Reg::Vgpr(1), Reg::Imm(0), Reg::Imm(8)],
            ),
            // (V0 << 1) + V2
            inst(
                VLshlAddU32,
                Reg::Vgpr(3),
                &[Reg::Vgpr(0), Reg::Imm(1), Reg::Vgpr(2)],
            ),
            // VCC = V2 == 0x20
            inst(VCmpEqU32, Reg::Vcc, &[Reg::Vgpr(2), Reg::Imm(0x20)]),
            // V3 = VCC ? V3 : 0x100
            inst(VCndmaskB32, Reg::Vgpr(3), &[Reg::Vgpr(3), Reg::Imm(0x100)]),
            // V4 = min(V3, 0x40), unsigned
            inst(VMinU32, Reg::Vgpr(4), &[Reg::Vgpr(3), Reg::Imm(0x40)]),
            // SCC = S0 == 6 (s_cmpk_eq_i32)
            inst(SCmpkEqI32, Reg::Scc, &[Reg::Sgpr(0)]).literal(6),
            // S1 = SCC ? S0 : 0xdead (`s_cselect_b32 sdst, src0, src1`)
            inst(SCselectB32, Reg::Sgpr(1), &[Reg::Sgpr(0), Reg::Imm(0xdead)]),
            // V5 = V5 + S1 (only VCC-selected lanes carry nothing; every lane adds)
            inst(VAddNcU32, Reg::Vgpr(5), &[Reg::Vgpr(5), Reg::Sgpr(1)]),
        ],
        LANES,
    )
}

#[test]
fn a_replay_lands_the_hand_computed_lane_values() {
    let mut wave = seeded();
    wave.sgpr[0] = 6;
    let mut program = fixture();
    program.run(&mut wave);
    assert!(program.done());

    // V2 = bits [7:0] of V1: 4 * lane is below 256 for every lane here.
    assert_eq!(wave.vgpr[2][0], 0);
    assert_eq!(wave.vgpr[2][1], 4);
    assert_eq!(wave.vgpr[2][7], 28);
    assert_eq!(wave.vgpr[2][8], 0x20);
    assert_eq!(wave.vgpr[2][31], 0x7c);

    // VCC: only lane 8 has 4 * lane == 0x20.
    assert_eq!(wave.vcc, 1 << 8);

    // V3 before the cndmask is (lane << 1) + 4 * lane = 6 * lane.
    // `v_cndmask_b32 v3, v3, 0x100, vcc`: VCC set picks src1 (0x100), clear keeps src0 (6 * lane).
    assert_eq!(wave.vgpr[3][8], 0x100, "VCC set picks src1");
    assert_eq!(wave.vgpr[3][0], 0, "VCC clear keeps src0");
    assert_eq!(wave.vgpr[3][1], 6);
    assert_eq!(wave.vgpr[3][31], 186);

    // V4 = min(V3, 0x40): 0x100 and 186 min to 64, 0 stays 0.
    assert_eq!(wave.vgpr[4][8], 0x40);
    assert_eq!(wave.vgpr[4][0], 0);
    assert_eq!(wave.vgpr[4][31], 0x40);

    // SCC was set, so s_cselect took its second source.
    assert!(wave.scc);
    assert_eq!(wave.sgpr[1], 6);
    assert_eq!(wave.vgpr[5][3], 6, "V5 was zero everywhere");
    assert_eq!(wave.vgpr[5][63], 0, "lane 63 is outside a wave32");
}

#[test]
fn a_scalar_compare_clear_picks_the_other_source() {
    let mut wave = seeded();
    wave.sgpr[0] = 7;
    fixture().run(&mut wave);
    assert!(!wave.scc);
    assert_eq!(wave.sgpr[1], 0xdead);
}

#[test]
fn a_vcmpx_narrows_exec_so_the_next_add_lands_only_where_it_allows() {
    // V0 = lane, V1 = 0. `v_cmpx_lt_u32 V0, 3` leaves the low three lanes
    // executing; the add that follows must write only those, and VCC (which a
    // v_cmpx does not write) keeps its old bits.
    let mut wave = seeded();
    wave.vcc = 1 << 20;
    let mut program = Program::new(
        vec![
            inst(VCmpxLtU32, Reg::Exec, &[Reg::Vgpr(0), Reg::Imm(3)]),
            inst(VAddNcU32, Reg::Vgpr(1), &[Reg::Vgpr(1), Reg::Imm(100)]),
            inst(VMovB32, Reg::Vgpr(2), &[Reg::Imm(0xabc)]),
        ],
        LANES,
    );
    assert!(program.step(&mut wave), "the compare did not run");
    assert_eq!(wave.exec, 0b111, "EXEC is the compare's own mask");

    program.run(&mut wave);

    // Only lanes 0..=2 executed the add: each adds 100 to its seed of 4 * lane,
    // and V1's seed survives everywhere else.
    assert_eq!(wave.vgpr[1][0], 100);
    assert_eq!(wave.vgpr[1][2], 108);
    assert_eq!(wave.vgpr[1][3], 12, "lane 3 is no longer executing");
    assert_eq!(wave.vgpr[1][31], 124);
    assert_eq!(wave.vgpr[2][2], 0xabc);
    assert_eq!(wave.vgpr[2][3], 0, "the mov is masked too");
    assert_eq!(wave.vcc, 1 << 20, "a v_cmpx writes EXEC, not VCC");
}

#[test]
fn an_empty_program_and_a_closed_exec_mask_do_nothing() {
    let mut wave = seeded();
    let before = wave.clone();
    let mut empty = Program::new(Vec::new(), LANES);
    assert!(!empty.step(&mut wave));
    assert_eq!(wave, before);

    let mut closed = Program::new(
        vec![inst(VAddNcU32, Reg::Vgpr(1), &[Reg::Vgpr(1), Reg::Imm(1)])],
        LANES,
    );
    wave.exec = 0;
    let mut flat = wave.clone();
    closed.run(&mut flat);
    assert_eq!(flat, wave, "EXEC clear executes no lane");
}

#[test]
fn reset_replays_over_the_state_the_first_run_left() {
    let mut wave = seeded();
    let mut program = Program::new(
        vec![inst(VAddNcU32, Reg::Vgpr(1), &[Reg::Vgpr(1), Reg::Imm(1)])],
        LANES,
    );
    program.run(&mut wave);
    assert_eq!(wave.vgpr[1][0], 1);
    program.reset();
    program.run(&mut wave);
    assert_eq!(wave.vgpr[1][0], 2, "the second replay adds to the first");
}

#[test]
fn a_wave32_program_never_looks_above_lane_31() {
    let mut wave = Wave::new();
    wave.exec = Mask::MAX;
    let mut program = Program::new(
        vec![
            inst(VMovB32, Reg::Vgpr(0), &[Reg::Imm(9)]),
            inst(VCmpEqU32, Reg::Vcc, &[Reg::Imm(9), Reg::Imm(9)]),
        ],
        32,
    );
    program.run(&mut wave);
    assert_eq!(wave.vgpr[0][31], 9);
    assert_eq!(wave.vgpr[0][32], 0, "a wave32 has no lane 32");
    assert_eq!(wave.vcc, 0xffff_ffff);
}
