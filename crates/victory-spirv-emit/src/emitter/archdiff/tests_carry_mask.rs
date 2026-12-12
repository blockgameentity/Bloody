//! A guarded carry-out writes its whole lane mask, 0 in the lanes EXEC leaves out
//! (`guard.rs::mask_carry`, `VICTORY_CARRY_MASK_ZERO`), against the whole-workgroup reference.
//!
//! Each program first fills the mask register with ones in every lane (a carry under full EXEC),
//! narrows EXEC to the lanes below `lanes` (`s_and_saveexec`), runs the carry under test into the
//! same register, restores EXEC, and then reads the mask in every lane three ways: `v_cndmask_b32
//! v3, 0, 1, mask`, `s_mov vcc, mask; s_cbranch_vccz` over `v_mov_b32 v5, 9`, and `s_and_saveexec
//! s12, mask` over `v_mov_b32 v4, 7`. On the console the lanes off at the carry read 0; the old
//! guarded form left them the ones (`v3` differs), and its later guards read the carry's lane-bit
//! variable in lanes that never stored it (an undefined value on the GPU; the simulator's `ub:`
//! note, so wave32 programs are compared with notes on: the new form leaves none).

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::wg::{self, WgVerdict};

const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
const V0: u32 = 256;
const MASK: u32 = 10;
const CARRY_IN: u32 = 14;

fn int(n: u32) -> u32 {
    128 + n
}
fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}
fn sop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | op << 23 | dst << 16 | b << 8 | a
}
fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op << 9 | src
}
/// VOP3 (VOP3b: `sdst` is the carry-out; a compare's mask is `vdst`).
fn vop3(op: u32, vdst: u32, sdst: u32, s0: u32, s1: u32, s2: u32) -> [u32; 2] {
    [0xD400_0000 | op << 16 | sdst << 8 | vdst, s0 | s1 << 9 | s2 << 18]
}

/// The carries under test: name, the mask they write, their words.
fn carries() -> Vec<(&'static str, u32, Vec<u32>)> {
    vec![
        ("v_add_co_u32 v0 + -2", MASK, vop3(0x30f, 2, MASK, V0, 194, 0).to_vec()),
        ("v_sub_co_u32 2 - v0", MASK, vop3(0x310, 2, MASK, int(2), V0, 0).to_vec()),
        ("v_subrev_co_u32 v0 - 2", MASK, vop3(0x319, 2, MASK, int(2), V0, 0).to_vec()),
        ("v_add_co_ci_u32 (VOP3)", MASK, vop3(0x128, 2, MASK, V0, 194, CARRY_IN).to_vec()),
        ("v_sub_co_ci_u32 (VOP3)", MASK, vop3(0x129, 2, MASK, int(2), V0, CARRY_IN).to_vec()),
        ("v_subrev_co_ci_u32 (VOP3)", MASK, vop3(0x12a, 2, MASK, int(2), V0, CARRY_IN).to_vec()),
        ("v_mad_u64_u32 v0 * 1 + -2", MASK, vop3(0x176, 6, MASK, V0, int(1), 256 + 8).to_vec()),
        // VOP2: carry in and out are VCC.
        ("v_add_co_ci_u32 vcc (VOP2)", VCC_LO, vec![0x28 << 25 | 2 << 17 | 1 << 9 | V0]),
    ]
}

fn program(wave64: bool, lanes: u32, mask: u32, carry: &[u32]) -> NativeProgram {
    let (mov, saveexec, or) = if wave64 { (0x04, 0x24, 0x11) } else { (0x03, 0x3C, 0x10) };
    let mut w = vec![
        vop1(0x01, 3, int(0)),
        vop1(0x01, 4, int(0)),
        vop1(0x01, 5, int(0)),
        vop1(0x01, 1, 193),      // v_mov_b32 v1, -1
        vop1(0x01, 8, 194),      // v[8:9] = -2 (the mad's addend)
        vop1(0x01, 9, 193),
        sop1(mov, CARRY_IN, 193), // carry in: every lane
    ];
    w.extend(vop3(0x30f, 2, mask, 256 + 1, int(1), 0)); // v_add_co_u32 v2, mask, v1, 1: ones everywhere
    w.extend(vop3(0x0c4, 16, 0, int(lanes), V0, 0)); // v_cmp_gt_u32 s16, lanes, v0
    w.push(sop1(saveexec, 8, 16)); // s_and_saveexec s8, s16
    w.extend_from_slice(carry);
    w.push(sop2(or, EXEC_LO, EXEC_LO, 8)); // EXEC back
    w.extend(vop3(0x101, 3, 0, int(0), int(1), mask)); // v_cndmask_b32 v3, 0, 1, mask
    w.push(sop1(mov, VCC_LO, mask)); // s_mov vcc, mask
    w.push(0xBF86_0001); // s_cbranch_vccz +1
    w.push(vop1(0x01, 5, int(9)));
    w.push(sop1(saveexec, 12, mask)); // s_and_saveexec s12, mask
    w.push(vop1(0x01, 4, int(7)));
    w.push(sop2(or, EXEC_LO, EXEC_LO, 12));
    w.push(0xBF81_0000);
    let threads = if wave64 { 64 } else { 32 };
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [threads, 1, 1] }),
        code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
        float_mode: None,
    }
}

fn set_switch(on: bool, wave64: bool) {
    // SAFETY: nextest runs each test in its own process; these tests are single-threaded.
    unsafe {
        // A wave64 per-lane bit is one dword; the high dwords stay unstored (`tests_sgpr_uniform`).
        // A wave32 program is also checked for reads of never-stored variables.
        if wave64 { std::env::set_var("ARCHDIFF_NO_UB", "1") } else { std::env::remove_var("ARCHDIFF_NO_UB") }
        if on {
            std::env::remove_var("VICTORY_CARRY_MASK_ZERO");
        } else {
            std::env::set_var("VICTORY_CARRY_MASK_ZERO", "0");
        }
    }
}

fn spirv_val(program: &NativeProgram, host: u32) {
    let m = victory_shader::emit::with_host_max_wave(host, || crate::driver::translate_program(program)).expect("translates");
    if let Some(reason) = crate::validate::validate(&m.spirv).reason() {
        panic!("host {host}: spirv-val: {reason}");
    }
}

#[test]
fn a_guarded_carry_writes_zero_in_the_lanes_exec_leaves_out() {
    let mut bad = Vec::new();
    for (name, mask, carry) in carries() {
        let mut old_differs = false;
        for (wave64, lanes) in [(false, 2), (false, 20), (true, 2), (true, 40)] {
            let p = program(wave64, lanes, mask, &carry);
            for host in [32u32, 64] {
                set_switch(true, wave64);
                spirv_val(&p, host);
                let v = wg::compare(&p, 7, host, None);
                if !matches!(v, WgVerdict::Match { .. }) {
                    bad.push(format!("{name} wave64 {wave64} lanes {lanes} host {host}: {v:?}"));
                }
                set_switch(false, wave64);
                let old = wg::compare(&p, 7, host, None);
                if let WgVerdict::Mismatch(m) = &old {
                    let classes: Vec<&String> = m.iter().map(|c| &c.0).collect();
                    println!("{name} wave64 {wave64} lanes {lanes} host {host}: old differs in {classes:?}");
                }
                old_differs |= matches!(old, WgVerdict::Mismatch(_));
            }
        }
        if !old_differs {
            bad.push(format!("{name}: the old guarded form matched everywhere (the test does not see the stale bit)"));
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}
