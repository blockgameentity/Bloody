//! Lane masks as the lane's own bit (`emitter/mask_bits.rs`, `emitter/masks.rs`), against the
//! whole-workgroup reference at host waves 32 and 64.
//!
//! * A scalar op on a lane mask works on the lanes' bits: `s_xor_b64 s[0:1], vcc, -1` gave
//!   `1 ^ -1 = 0xfffffffe` (still "set") in a lane whose VCC was set, so `v_cndmask_b32 v22, 0,
//!   -1, s[0:1]` picked -1 where the console has 0 (`MSTS_VS_TerrainTransformPassthrough`
//!   6fe1b7b5806b7b3a and 14 siblings, which then skipped their `buffer_atomic_add`).
//! * A wave32 program's `s_ff1_i32_b32 s, exec_lo` and `s_bcnt1_i32_b32` of a saved `exec_lo`
//!   are the wave's first lane and count (`IrradianceCache_Schedule` 9ca8a3e75e4cb80e).

use std::collections::BTreeSet;

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::archive;
use super::wg::{self, WgVerdict};

const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
const LITERAL: u32 = 255;

fn int(n: u32) -> u32 {
    128 + n
}
const MINUS_ONE: u32 = 193;
fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}
fn sop2(op: u32, dst: u32, a: u32, c: u32) -> u32 {
    0x8000_0000 | op << 23 | dst << 16 | c << 8 | a
}
fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
}
fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op << 9 | src
}
/// `v_cndmask_b32 v6, 0, -1, s[0:1]` (`s0` in a wave32 program).
const CNDMASK_V6: [u32; 2] = [0xD501_0006, 0x0001_8280];
const ENDPGM: u32 = 0xBF81_0000;

fn program(words: &[u32], wave64: bool) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [if wave64 { 64 } else { 32 }, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        float_mode: None,
    }
}

/// The verdict's differences, the simulator's `ub:` notes left out.
fn differences(program: &NativeProgram, host: u32, live: &[Reg]) -> Vec<String> {
    let live: BTreeSet<Reg> = live.iter().copied().collect();
    match wg::compare(program, 7, host, Some(&live)) {
        WgVerdict::Match { registers, .. } => {
            ensure(registers > 0, "nothing compared".into());
            Vec::new()
        }
        WgVerdict::Mismatch(m) => m.into_iter().filter(|c| !c.0.starts_with("ub:")).map(|c| format!("{} {}", c.0, c.1)).collect(),
        other => vec![format!("{other:?}")],
    }
}

/// Under EXEC = lanes 0..47 (`s_and_saveexec_b64`), VCC = lanes 21..47, then `op` into
/// `s[0:1]` and `v_cndmask_b32 v6, 0, -1, s[0:1]`: the 6fe1 shape (a mask op in a narrowed
/// region read as a lane condition).
fn wave64_case(op: &[u32]) -> NativeProgram {
    let mut words = vec![
        vopc(0xC4, int(48), 0),     // v_cmp_gt_u32 vcc, 48, v0
        sop1(0x24, 10, VCC_LO),     // s_and_saveexec_b64 s[10:11], vcc
        vopc(0xC1, int(20), 0),     // v_cmp_lt_u32 vcc, 20, v0
    ];
    words.extend_from_slice(op);
    words.extend_from_slice(&CNDMASK_V6);
    words.extend([sop1(0x04, EXEC_LO, 10), ENDPGM]); // s_mov_b64 exec, s[10:11]
    program(&words, true)
}

/// `(what, op words)`: every "not" form, constants (inline, negative, literal), EXEC as a source.
fn wave64_ops() -> Vec<(&'static str, Vec<u32>)> {
    vec![
        ("s_xor_b64 s[0:1], vcc, -1", vec![sop2(0x13, 0, VCC_LO, MINUS_ONE)]),
        ("s_not_b64 s[0:1], vcc", vec![sop1(0x08, 0, VCC_LO)]),
        ("s_nand_b64 s[0:1], vcc, -1", vec![sop2(0x19, 0, VCC_LO, MINUS_ONE)]),
        ("s_nor_b64 s[0:1], vcc, 0", vec![sop2(0x1B, 0, VCC_LO, int(0))]),
        ("s_xnor_b64 s[0:1], vcc, 0", vec![sop2(0x1D, 0, VCC_LO, int(0))]),
        ("s_orn2_b64 s[0:1], vcc, 0x0f0f0f0f", vec![sop2(0x17, 0, VCC_LO, LITERAL), 0x0F0F_0F0F]),
        ("s_and_b64 s[0:1], vcc, 0x00ffff00", vec![sop2(0x0F, 0, VCC_LO, LITERAL), 0x00FF_FF00]),
        ("s_or_b64 s[0:1], vcc, 6", vec![sop2(0x11, 0, VCC_LO, int(6))]),
        ("s_andn2_b64 s[0:1], exec, vcc", vec![sop2(0x15, 0, EXEC_LO, VCC_LO)]),
        ("s_mov_b64 s[0:1], vcc", vec![sop1(0x04, 0, VCC_LO)]),
        // Not covered: a constant mask written alone (`s_mov_b64 s[0:1], 0x8000ffff`) is no
        // lane mask to the structure pass, so its dword stays data (and is read as "set").
    ]
}

#[test]
fn a_lane_mask_op_is_on_the_lanes_bits() {
    for (what, op) in wave64_ops() {
        for host in [32u32, 64] {
            let bad = differences(&wave64_case(&op), host, &[Reg::V(6)]);
            ensure(bad.is_empty(), format!("{what}, host {host}: {bad:?}"));
        }
    }
    // The same in a wave32 program: `s_xor_b32 s0, vcc_lo, -1` under `v_cmp_lt_u32 vcc_lo, 20, v0`.
    let words = [vopc(0xC1, int(20), 0), sop2(0x12, 0, VCC_LO, MINUS_ONE), CNDMASK_V6[0], CNDMASK_V6[1], ENDPGM];
    for host in [32u32, 64] {
        let bad = differences(&program(&words, false), host, &[Reg::V(6)]);
        ensure(bad.is_empty(), format!("wave32 s_xor_b32, host {host}: {bad:?}"));
    }
}

/// `VICTORY_MASK_BITS=0` (the dwords as data) fails the xor case: the test sees the bug.
#[test]
fn the_old_data_form_differs() {
    // SAFETY: nextest runs each test in its own process; set before any translation.
    unsafe { std::env::set_var("VICTORY_MASK_BITS", "0") };
    let bad = differences(&wave64_case(&[sop2(0x13, 0, VCC_LO, MINUS_ONE)]), 32, &[Reg::V(6)]);
    ensure(bad.iter().any(|d| d.starts_with("reg:v_cndmask_b32 V(6)")), format!("{bad:?}"));
}

/// A wave32 "first lane does the wave's work" election with lane 0 off: `v_cmpx_lt_u32 exec_lo,
/// 5, v0` (lanes 6..31), `s_ff1_i32_b32 s2, exec_lo`, `s_mov_b32 s0, exec_lo`, `v_cmpx_eq_i32
/// exec_lo, s2, v0`, `s_bcnt1_i32_b32 s3, s0`: lane 6 holds s2 = 6 and s3 = 26. Then EXEC back
/// to lanes 6..31, where v7 = s2 and v5 = a second count of s0: every one of those lanes shows
/// both answers (the comparator cannot see a VGPR lane the translation never wrote, so the
/// elected lane alone would hide an election that picked nobody).
fn wave32_election() -> NativeProgram {
    let words = [
        vopc(0xD1, int(5), 0),  // v_cmpx_lt_u32 exec_lo, 5, v0
        sop1(0x13, 2, EXEC_LO), // s_ff1_i32_b32 s2, exec_lo
        sop1(0x03, 0, EXEC_LO), // s_mov_b32 s0, exec_lo
        vopc(0x92, 2, 0),       // v_cmpx_eq_i32 exec_lo, s2, v0
        sop1(0x0F, 3, 0),       // s_bcnt1_i32_b32 s3, s0
        vop1(0x01, 6, 3),       // v_mov_b32 v6, s3
        sop1(0x03, EXEC_LO, 0), // s_mov_b32 exec_lo, s0
        sop1(0x0F, 4, 0),       // s_bcnt1_i32_b32 s4, s0
        vop1(0x01, 5, 4),       // v_mov_b32 v5, s4
        vop1(0x01, 7, 2),       // v_mov_b32 v7, s2
        ENDPGM,
    ];
    program(&words, false)
}

const ELECTION_LIVE: [Reg; 3] = [Reg::V(5), Reg::V(6), Reg::V(7)];

#[test]
fn a_wave32_election_counts_the_wave() {
    for host in [32u32, 64] {
        let bad = differences(&wave32_election(), host, &ELECTION_LIVE);
        ensure(bad.is_empty(), format!("host {host}: {bad:?}"));
    }
}

#[test]
fn a_wave32_election_without_the_fix_differs() {
    // SAFETY: nextest runs each test in its own process; set before any translation.
    unsafe { std::env::set_var("VICTORY_BCNT32", "0") };
    let bad = differences(&wave32_election(), 32, &ELECTION_LIVE);
    ensure(!bad.is_empty(), "the old count and first lane matched".into());
}

/// The archive programs of the reference sweep's `mem:missing:buffer_atomic_add` class (seed 7,
/// host 32 and 64): 15 `MSTS_VS_TerrainTransformPassthrough` programs (the mask xor), the two
/// `meshlet_culling:CS_BatchCullMeshlets*` (the reference read an `s_buffer_load` at an
/// unaligned byte, `native_mem.rs`) and `CS_IrradianceCache_Schedule` (the wave32 election).
/// Memory and mesh outputs at seeds 7-10 (the two culling programs at 7 and 10: at 8 and 9 their
/// descriptor comes from a random table offset the fake memory holds no view at). Skips without
/// `shaders.rpf`.
#[test]
fn archive_programs_of_the_atomic_class_match() {
    let Some(data) = archive::open() else { return };
    let culling = ["05a5cd9cf95884a8", "0dcec482eb275eb7"];
    let hashes = [
        "05a5cd9cf95884a8,0dcec482eb275eb7,2c3a82024a80c6aa,2cc0400f682d5854,3fd4d641078d8e38,4c0df7cc9283fb27",
        "4f112d4ca553139b,6475a66b07ec4357,6fe1b7b5806b7b3a,77bf603f6d4771b4,82d7a3f6a6dfbd28,89ac17076eedd13b",
        "908536eb1dfcdd14,9ca8a3e75e4cb80e,9f0f9dec42649e5d,a1618f26c5169d51,ae09201cc1745eba,f1acff06dacd68e1",
    ];
    let none = BTreeSet::new();
    let mut seen = 0;
    for set in hashes {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("ARCHDIFF_HASH", set) };
        for e in archive::compute(&data, "", 16) {
            seen += 1;
            for seed in 7..=10u64 {
                if culling.contains(&e.hash.as_str()) && matches!(seed, 8 | 9) {
                    continue;
                }
                for host in [32u32, 64] {
                    let bad: Vec<String> = match wg::compare(&e.program, seed, host, Some(&none)) {
                        WgVerdict::Match { .. } => Vec::new(),
                        WgVerdict::Mismatch(m) => m.into_iter().filter(|c| !c.0.starts_with("ub:")).map(|c| c.0).collect(),
                        other => vec![format!("{other:?}")],
                    };
                    ensure(bad.is_empty(), format!("{} {} seed {seed} host {host}: {bad:?}", e.hash, e.name));
                }
            }
        }
    }
    ensure(seen == 18, format!("{seen} of 18 programs found"));
}

/// `assert!` that prints first: `wg::compare` silences the panic hook, so a failed assert's
/// message would not show.
fn ensure(ok: bool, what: String) {
    if !ok {
        println!("FAILED: {what}");
        panic!("{what}");
    }
}
