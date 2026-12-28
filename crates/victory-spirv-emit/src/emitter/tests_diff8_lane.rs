//! Wave32 multi-lane evaluator and differential fuzzer for Batch 8 DPP16,
//! DPP8, and cross-lane ops (`v_permlanex16_b32`, `v_readlane_b32`,
//! `v_readfirstlane_b32`, `v_writelane_b32`, `v_mbcnt_{lo,hi}_u32_b32`).

use std::collections::HashMap;

use victory_shader::ir::Reg;
use victory_spirv::enums::BuiltIn;
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::tests_diff8::{DST, build_program, run_reg};
use super::tests_valu::{V0, V1, V2, mov, smov, vop1, vop2, vop3};

fn try_translate(parts: &[Vec<u32>]) -> Result<(), crate::Error> {
    crate::driver::translate_with_registers(&build_program(parts)).map(|_| ())
}

fn eval_wave32(parts: &[Vec<u32>], target: Reg) -> [u32; 32] {
    let (module, registers) =
        crate::driver::translate_with_registers(&build_program(parts)).expect("it translates");
    let insts = parse(&module).expect("valid SPIR-V");
    let mut consts: HashMap<u32, [u32; 32]> = HashMap::new();
    let mut vars: HashMap<u32, [u32; 32]> = HashMap::new();
    let mut preset: Vec<(u32, u32)> = Vec::new();
    let lanes: [u32; 32] = std::array::from_fn(|i| i as u32);
    let mut body_start = None;
    for (idx, i) in insts.iter().enumerate() {
        let o = &i.operands;
        match i.op {
            op if op == Op::Decorate as u32 && o.get(1) == Some(&11) => {
                if o.get(2) == Some(&(BuiltIn::SubgroupLocalInvocationId as u32))
                    || o.get(2) == Some(&(BuiltIn::LocalInvocationIndex as u32))
                    || o.get(2) == Some(&(BuiltIn::LocalInvocationId as u32))
                {
                    preset.push((o[0], 0));
                }
            }
            op if op == Op::ConstantTrue as u32 => _ = consts.insert(o[1], [1; 32]),
            op if op == Op::ConstantFalse as u32 || op == Op::ConstantNull as u32 => {
                _ = consts.insert(o[1], [0; 32])
            }
            op if op == Op::Constant as u32 => _ = consts.insert(o[1], [o[2]; 32]),
            op if body_start.is_none() && op == Op::Variable as u32 => {
                let val = if preset.iter().any(|(id, _)| *id == o[1]) {
                    lanes
                } else {
                    [0; 32]
                };
                vars.insert(o[1], val);
            }
            op if op == Op::Function as u32 => {
                body_start = Some(idx + 1);
                break;
            }
            _ => {}
        }
    }
    let start = body_start.expect("function body");
    let mut labels: HashMap<u32, usize> = HashMap::new();
    for (idx, i) in insts[start..].iter().enumerate() {
        if i.op == Op::Label as u32 {
            labels.insert(i.operands[0], start + idx + 1);
        }
    }
    let mut pc = start;
    while pc < insts.len() {
        let i = &insts[pc];
        pc += 1;
        let o = &i.operands;
        match i.op {
            op if op == Op::Variable as u32 => _ = vars.insert(o[1], [0; 32]),
            op if op == Op::Load as u32 => {
                _ = consts.insert(o[1], vars.get(&o[2]).copied().unwrap_or([0; 32]))
            }
            op if op == Op::Store as u32 => _ = vars.insert(o[0], consts[&o[1]]),
            op if op == Op::Bitcast as u32 => _ = consts.insert(o[1], consts[&o[2]]),
            op if op == Op::CompositeExtract as u32 => {
                let v = if o[3] == 0 {
                    consts.get(&o[2]).copied().unwrap_or([0; 32])
                } else {
                    [0; 32]
                };
                consts.insert(o[1], v);
            }
            249 => pc = labels[&o[0]],
            250 => pc = labels[&if consts[&o[0]][0] != 0 { o[1] } else { o[2] }],
            56 | 253 => break,
            246..=248 => continue,
            _ => {
                let bin = |f: fn(u32, u32) -> u32| -> [u32; 32] {
                    let (a, b) = (consts[&o[2]], consts[&o[3]]);
                    std::array::from_fn(|l| f(a[l], b[l]))
                };
                let res = match i.op {
                    op if op == Op::IAdd as u32 => bin(|a, b| a.wrapping_add(b)),
                    op if op == Op::ISub as u32 => bin(|a, b| a.wrapping_sub(b)),
                    op if op == Op::IMul as u32 => bin(|a, b| a.wrapping_mul(b)),
                    op if op == Op::BitwiseAnd as u32 => bin(|a, b| a & b),
                    op if op == Op::BitwiseOr as u32 => bin(|a, b| a | b),
                    op if op == Op::BitwiseXor as u32 => bin(|a, b| a ^ b),
                    op if op == Op::Not as u32 => {
                        let a = consts[&o[2]];
                        std::array::from_fn(|l| !a[l])
                    }
                    op if op == Op::ShiftRightLogical as u32 => {
                        bin(|a, b| if b >= 32 { 0 } else { a >> b })
                    }
                    op if op == Op::ShiftLeftLogical as u32 => {
                        bin(|a, b| if b >= 32 { 0 } else { a << b })
                    }
                    op if op == Op::IEqual as u32 => bin(|a, b| u32::from(a == b)),
                    op if op == Op::INotEqual as u32 => bin(|a, b| u32::from(a != b)),
                    op if op == Op::ULessThan as u32 => bin(|a, b| u32::from(a < b)),
                    op if op == Op::UGreaterThanEqual as u32 => bin(|a, b| u32::from(a >= b)),
                    op if op == Op::LogicalAnd as u32 => bin(|a, b| u32::from(a != 0 && b != 0)),
                    op if op == Op::LogicalNot as u32 => {
                        let a = consts[&o[2]];
                        std::array::from_fn(|l| u32::from(a[l] == 0))
                    }
                    op if op == Op::Select as u32 => {
                        let (c, t, f) = (consts[&o[2]], consts[&o[3]], consts[&o[4]]);
                        std::array::from_fn(|l| if c[l] != 0 { t[l] } else { f[l] })
                    }
                    op if op == Op::BitFieldUExtract as u32 => {
                        let (v, at, n) = (consts[&o[2]], consts[&o[3]], consts[&o[4]]);
                        std::array::from_fn(|l| ((u64::from(v[l]) >> at[l]) & ((1u64 << n[l]) - 1)) as u32)
                    }
                    op if op == Op::GroupNonUniformShuffle as u32 => {
                        let (val, idx) = (consts[&o[3]], consts[&o[4]]);
                        std::array::from_fn(|l| val[(idx[l] & 31) as usize])
                    }
                    op if op == Op::GroupNonUniformShuffleXor as u32 => {
                        let (val, m) = (consts[&o[3]], consts[&o[4]]);
                        std::array::from_fn(|l| val[(l as u32 ^ m[l]) as usize & 31])
                    }
                    op if op == Op::GroupNonUniformQuadBroadcast as u32 => {
                        let (val, k) = (consts[&o[3]], consts[&o[4]]);
                        std::array::from_fn(|l| val[(l as u32 & !3 | k[l] & 3) as usize])
                    }
                    op if op == Op::GroupNonUniformBroadcastFirst as u32 => [consts[&o[3]][0]; 32],
                    other => panic!("eval_wave32 unsupported SPIR-V op {other}"),
                };
                consts.insert(o[1], res);
            }
        }
    }
    let id = registers.iter().find(|(r, _)| *r == target).unwrap().1;
    vars[&id]
}

#[allow(clippy::too_many_arguments)] fn vop2_dpp16(
    op: u32, vdst: u32, vsrc0: u32, vsrc1: u32,
    ctrl: u32, row_mask: u32, bank_mask: u32, bound_ctrl: bool,
) -> Vec<u32> {
    vec![
        (op << 25) | (vdst << 17) | ((vsrc1 - 256) << 9) | 0xFA,
        (vsrc0 - 256)
            | (ctrl << 8)
            | (u32::from(bound_ctrl) << 19)
            | (bank_mask << 24)
            | (row_mask << 28),
    ]
}

fn ref_dpp16_src(ctrl: u32, lane: u32) -> (u32, bool) {
    let row = lane & 0x30;
    let within = lane & 0xF;
    match ctrl {
        0x000..=0x0FF => ((lane & !3) | ((ctrl >> ((lane & 3) * 2)) & 3), false),
        0x101..=0x10F => {
            let s = ctrl & 0xF;
            if within + s >= 16 { (row | 15, true) } else { (lane + s, false) }
        }
        0x111..=0x11F => {
            let s = ctrl & 0xF;
            if within < s { (row, true) } else { (lane - s, false) }
        }
        0x121..=0x12F => (row | (within.wrapping_sub(ctrl & 0xF) & 0xF), false),
        0x140 => (row | (15 - within), false),
        0x141 => ((lane & 0x38) | (7 - (lane & 7)), false),
        0x142 => (row | 15, false),
        0x143 => (31, false),
        0x150..=0x15F => (row | (ctrl & 0xF), false),
        0x160..=0x16F => (row | (within ^ (ctrl & 0xF)), false),
        _ => unreachable!(),
    }
}

#[test]
fn fuzz_dpp_and_cross_lane_wave32() {
    // Seed v0 = 0x100 + lane, v1 = 100 + lane, v3 (old dst) = 0xDEAD_0000 + lane.
    let seed = vec![
        vop3(0x365, 0, [193, 128, 0]),       // v_mbcnt_lo v0, -1, 0
        vop2(0x25, 1, 255, V0),              // v_add_nc_u32 v1, 100, v0
        vec![100],
        vop2(0x25, 0, 255, V0),              // v_add_nc_u32 v0, 0x100, v0
        vec![0x100],
        vop2(0x25, DST, 255, V0),            // v_add_nc_u32 v3, 0xDEAD_0000 - 0x100, v0
        vec![0xDEAD_0000u32.wrapping_sub(0x100)],
    ];
    let ctrls = [
        0x0b1u32, 0x01b,
        0x101, 0x104, 0x10f,
        0x111, 0x113,
        0x121, 0x125,
        0x140, 0x141, 0x142, 0x143,
        0x155, 0x16a,
    ];
    for &ctrl in &ctrls {
        for &(row_mask, bank_mask, bound_ctrl) in &[
            (0xFu32, 0xFu32, false),
            (0x3, 0x5, false),
            (0x2, 0xa, true),
        ] {
            let mut p = seed.clone();
            p.push(vop2_dpp16(0x25, DST, V0, V1, ctrl, row_mask, bank_mask, bound_ctrl));
            let got = eval_wave32(&p, Reg::V(DST as u8));
            for lane in 0..32u32 {
                let (src_idx, oob) = ref_dpp16_src(ctrl, lane);
                let masked_write = ((row_mask >> (lane >> 4)) & 1 != 0)
                    && ((bank_mask >> ((lane >> 2) & 3)) & 1 != 0);
                let old = 0xDEAD_0000u32 + lane;
                let want = if !masked_write || (oob && !bound_ctrl) {
                    old
                } else {
                    let s0 = if oob { 0 } else { 0x100 + src_idx };
                    s0.wrapping_add(100 + lane)
                };
                // The oracle crate's rule (every lane on) must say the same for RDNA2's controls.
                use victory_isa_ref::lane::{DppRead, dpp16_read};
                let oracle = dpp16_read(ctrl as u16, lane as usize, 0xffff_ffff, row_mask as u8, bank_mask as u8, bound_ctrl, false);
                let oracle = oracle.map(|r| match r {
                    DppRead::Keep => old,
                    DppRead::Zero => 100 + lane,
                    DppRead::Lane(from) => (0x100 + from as u32).wrapping_add(100 + lane),
                });
                assert!(oracle.is_none_or(|o| o == want), "isa-ref DPP16 ctrl={ctrl:#x} lane={lane}: {oracle:?} vs {want:#x}");
                assert_eq!(got[lane as usize], want, "DPP16 ctrl={ctrl:#x} rm={row_mask:#x} bm={bank_mask:#x} bc={bound_ctrl} lane={lane}");
            }
        }
    }
    // Unsupported wave_* DPP controls must be refused cleanly.
    for wave_ctrl in [0x130u32, 0x134, 0x138, 0x13c] {
        assert!(try_translate(&[vop2_dpp16(0x25, DST, V0, V1, wave_ctrl, 0xf, 0xf, false)]).is_err());
    }
    // DPP8 (0xE9): sel reverses 8-lane groups [7,6,5,4,3,2,1,0].
    let sel8: u32 = 7 | (6 << 3) | (5 << 6) | (4 << 9) | (3 << 12) | (2 << 15) | (1 << 18);
    let mut p_dpp8 = seed.clone();
    p_dpp8.push(vec![0x7E00_0000 | (DST << 17) | (1 << 9) | 0xE9, (V0 - 256) | (sel8 << 8)]);
    let got8 = eval_wave32(&p_dpp8, Reg::V(DST as u8));
    for lane in 0..32u32 {
        let want_src = (lane & !7) | ((sel8 >> ((lane & 7) * 3)) & 7);
        assert_eq!(got8[lane as usize], 0x100 + want_src, "DPP8 lane={lane}");
    }
    // `v_permlanex16_b32`: src0 = v0, src1 = 0x7654_3210 (lanes 0..7), src2 = 0xfedc_ba98 (lanes 8..15).
    let mut p_perm = seed.clone();
    p_perm.push(smov(4, 0x7654_3210));
    p_perm.push(smov(5, 0xfedc_ba98));
    p_perm.push(vop3(0x378, DST, [V0, 4, 5]));
    let got_perm = eval_wave32(&p_perm, Reg::V(DST as u8));
    for lane in 0..32u32 {
        let want_src = ((lane ^ 16) & !0xF) | (lane & 15);
        assert_eq!(got_perm[lane as usize], 0x100 + want_src, "permlanex16 lane={lane}");
    }
    // `v_readlane_b32`, `v_readfirstlane_b32`, `v_writelane_b32`, `v_mbcnt_{lo,hi}`.
    let mut p_lane = seed;
    p_lane.push(smov(4, 19));
    p_lane.push(vop3(0x360, 6, [V0, 4, 0]));
    p_lane.push(vop1(0x002, 7, V0));
    p_lane.push(vop3(0x361, DST, [6, 128 + 5, 0]));
    assert_eq!(eval_wave32(&p_lane, Reg::S(6))[0], 0x100 + 19);
    assert_eq!(eval_wave32(&p_lane, Reg::S(7))[0], 0x100);
    let got_v3 = eval_wave32(&p_lane, Reg::V(DST as u8));
    for lane in 0..32u32 {
        let want = if lane == 5 { 0x100 + 19 } else { 0xDEAD_0000 + lane };
        assert_eq!(got_v3[lane as usize], want, "writelane lane={lane}");
    }
    assert_eq!(run_reg(&[mov(2, 42), vop3(0x365, DST, [193, V2, 0])], Reg::V(DST as u8)), 42);
    assert_eq!(run_reg(&[mov(2, 42), vop3(0x366, DST, [193, V2, 0])], Reg::V(DST as u8)), 42);
}
