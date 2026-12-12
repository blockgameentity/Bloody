//! The reference side's 16-bit compares and one-source ops, M0-relative moves, computed jumps,
//! `s_flbit`, sub-dword global accesses and SDWA compares, on hand-assembled instructions with
//! every expected word worked out by hand.

use super::tests_ref_modifiers::{name_of, run, seeded};

const VCC_LO: usize = 106;

fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x3E << 25 | op << 17 | vsrc1 << 9 | src0
}

fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x3F << 25 | vdst << 17 | op << 9 | src0
}

fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0x17D << 23 | sdst << 16 | op << 8 | ssrc0
}

/// v0 low halves: lane l holds l - 2 as a half (-2, -1, 0, 1, ...), v1 low = 0.0, v1 high = NaN on
/// lane 3; v0 high half 0x7c00 (+inf) on every lane.
fn halves() -> victory_isa_ref::Wave {
    let mut w = seeded(0xffff_ffff);
    for l in 0..32 {
        let x = victory_isa_ref::half::to_f16_bits(l as f32 - 2.0, true);
        w.vgpr[0][l] = 0x7c00 << 16 | u32::from(x);
        w.vgpr[1][l] = if l == 3 { 0x7e00 << 16 } else { 0 };
    }
    w
}

#[test]
fn half_compares() {
    let lt = vopc(0xC9, 0x100, 1);
    assert_eq!(name_of(&[lt]), "v_cmp_lt_f16");
    // Lanes 0 and 1 hold -2 and -1: below 0.0.
    let w = run(&[lt], false, halves(), 0, true).unwrap();
    assert_eq!(w.vcc, 0b11);
    // One lane: only its own bit is meaningful.
    assert_eq!(run(&[lt], false, halves(), 1, false).unwrap().vcc & 2, 2);
    // VOP3 with op_sel[1]: v1's high half, NaN on lane 3 only: `nlt` holds there and where a >= 0.
    let nlt = [0x35 << 26 | 0xCE << 16 | 0b10 << 11 | VCC_LO as u32, 0x100 | 0x101 << 9];
    let name = name_of(&nlt);
    assert!(name.starts_with("v_cmp_") && name.ends_with("_f16"), "{name}");
    let w = run(&nlt, false, halves(), 0, true).unwrap();
    let expect = match name.as_str() {
        "v_cmp_ge_f16" => 0xffff_fffc & !(1 << 3),
        "v_cmp_nlt_f16" => 0xffff_fffc,
        other => panic!("{other}: work the expectation out"),
    };
    assert_eq!(w.vcc, expect, "{name}");
    // v_cmpx_gt_f16: EXEC keeps lanes 3.. (1.0 and up), i.e. above 0.0.
    let gtx = vopc(0xDC, 0x100, 1);
    assert_eq!(name_of(&[gtx]), "v_cmpx_gt_f16");
    assert_eq!(run(&[gtx], false, halves(), 0, true).unwrap().exec, 0xffff_fff8);
    // class: +normal (bit 8) and +inf (bit 9) from s4: lanes 3.. (positive normals).
    let class = [0x35 << 26 | 0x8F << 16 | VCC_LO as u32, 0x100 | 4 << 9];
    let name = name_of(&class);
    if name == "v_cmp_class_f16" {
        let mut w = halves();
        w.sgpr[4] = 1 << 8 | 1 << 9;
        assert_eq!(run(&class, false, w, 0, true).unwrap().vcc, 0xffff_fff8);
    }
}

#[test]
fn half_one_source() {
    // v_rcp_f16 v2, v0 at lane 4 (2.0): 0.5; v_sqrt_f16 at lane 6 (4.0): 2.0; v_fract_f16 of -1.0: 0.
    for (op, lane, want) in [(0x54, 4, 0x3800u32), (0x55, 6, 0x4000), (0x5F, 1, 0)] {
        let i = vop1(op, 2, 0x100);
        let n = name_of(&[i]);
        assert!(n.ends_with("_f16"), "{n}");
        assert_eq!(run(&[i], false, halves(), lane, false).unwrap().vgpr[2][lane], want, "{n}");
    }
}

#[test]
fn m0_relative_moves() {
    let mut w = seeded(1);
    w.sgpr[124] = 2; // M0
    w.vgpr[5][0] = 0x5555;
    // v_movrels_b32 v2, v3: v2 = v5. v_movreld_b32 v2, v0: v4 = v0.
    let rels = vop1(0x43, 2, 0x103);
    let reld = vop1(0x42, 2, 0x100);
    assert_eq!(name_of(&[rels]), "v_movrels_b32");
    assert_eq!(name_of(&[reld]), "v_movreld_b32");
    let out = run(&[rels, reld], false, w, 0, false).unwrap();
    assert_eq!(out.vgpr[2][0], 0x5555);
    assert_eq!(out.vgpr[4][0], 0x100);
}

#[test]
fn computed_jump_and_flbit() {
    // 0: s_getpc_b64 s[0:1] (s0 = base + 4); 4: s_add_u32 s0, s0, 16 (a literal: the far-jump
    // form the decoder follows); 12: s_setpc_b64 s[0:1]; 16: v_mov_b32 v5, 1 (jumped over);
    // 20: v_mov_b32 v6, 2.
    let code = [sop1(0x1f, 0, 0), 0x2 << 30 | 0xFF << 8, 16, sop1(0x20, 0, 0), vop1(1, 5, 129), vop1(1, 6, 130)];
    assert_eq!(name_of(&code[..1]), "s_getpc_b64");
    assert_eq!(name_of(&code[1..3]), "s_add_u32");
    let mut w = seeded(1);
    w.vgpr[5][0] = 7;
    let out = run(&code, false, w, 0, false).unwrap();
    assert_eq!((out.vgpr[5][0], out.vgpr[6][0]), (7, 2));
    // s_flbit_i32_b32 s2, s3: 0x0001_0000 -> 15; 0 -> -1.
    let fl = sop1(0x15, 2, 3);
    if name_of(&[fl]) == "s_flbit_i32_b32" {
        let mut w = seeded(1);
        w.sgpr[3] = 0x0001_0000;
        assert_eq!(run(&[fl], false, w.clone(), 0, false).unwrap().sgpr[2], 15);
        w.sgpr[3] = 0;
        assert_eq!(run(&[fl], false, w, 0, false).unwrap().sgpr[2], u32::MAX);
    }
}

/// `s_cmp_eq_u64` compares whole pairs (a difference in the high dword alone counts) and
/// `v_ffbh_i32` finds the first bit from the MSB that differs from the sign.
#[test]
fn cmp64_and_ffbh_i32() {
    let cmp = 0x17E << 23 | 0x12 << 16 | 4 << 8 | 2;
    assert_eq!(name_of(&[cmp]), "s_cmp_eq_u64");
    let mut w = seeded(1);
    (w.sgpr[2], w.sgpr[3], w.sgpr[4], w.sgpr[5]) = (7, 1, 7, 2);
    assert!(!run(&[cmp], false, w.clone(), 0, false).unwrap().scc);
    w.sgpr[5] = 1;
    assert!(run(&[cmp], false, w, 0, false).unwrap().scc);
    let ffbh = vop1(0x3b, 2, 0x100);
    assert_eq!(name_of(&[ffbh]), "v_ffbh_i32");
    for (x, want) in [(0x0000_1000u32, 19u32), (0xffff_efff, 19), (0, u32::MAX), (u32::MAX, u32::MAX), (0x4000_0000, 1)] {
        let mut w = seeded(1);
        w.vgpr[0][0] = x;
        assert_eq!(run(&[ffbh], false, w, 0, false).unwrap().vgpr[2][0], want, "{x:#x}");
    }
}

#[test]
fn global_sub_dword() {
    // global_store_short v[8:9], v0, off; global_load_sshort v2, v[8:9], off; global_load_ushort v3, ...
    let flat = |op: u32, vdst: u32, data: u32| [0x37 << 26 | op << 18 | 2 << 14, vdst << 24 | 0x7d << 16 | data << 8 | 8];
    let (st, ls, lu) = (flat(26, 0, 0), flat(11, 2, 0), flat(10, 3, 0));
    assert_eq!(name_of(&st), "global_store_short");
    assert_eq!(name_of(&ls), "global_load_sshort");
    let mut w = seeded(1);
    w.vgpr[0][0] = 0x1234_8001;
    (w.vgpr[8][0], w.vgpr[9][0]) = (0x1000, 0x10);
    let code: Vec<u32> = [st, ls, lu].concat();
    let out = run(&code, false, w, 0, false).unwrap();
    assert_eq!(out.vgpr[2][0], 0xffff_8001);
    assert_eq!(out.vgpr[3][0], 0x8001);
}

/// An SDWA compare picks its sources' words: `v_cmp_eq_u32` of v0's byte 0 with v1's byte 1.
#[test]
fn sdwa_compare() {
    // src0 = 0xF9 with the SDWA word: src0 v0, src0_sel BYTE_0 (0), src1_sel BYTE_1 (1).
    let i = [vopc(0xC2, 0xF9, 1), 1 << 24];
    assert_eq!(name_of(&i), "v_cmp_eq_u32");
    let mut w = seeded(0b11);
    (w.vgpr[0][0], w.vgpr[1][0]) = (0xaa_bb_cc_12, 0x00_00_12_00);
    (w.vgpr[0][1], w.vgpr[1][1]) = (0x12, 0x13_00);
    assert_eq!(run(&i, false, w, 0, true).unwrap().vcc, 0b01);
}
