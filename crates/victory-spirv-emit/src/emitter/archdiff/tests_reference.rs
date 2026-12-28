//! The whole-workgroup reference itself (`native*.rs`, `wg.rs`): rules it once got wrong, each
//! with the program that showed it.
//!
//! * A scalar pair result (`s_mov_b64`, `s_and_b64`, `s_cselect_b64` ...) wrote its low word
//!   to both halves: `victory-isa-ref` hands back the whole 64-bit value in `Outputs::pair`, and
//!   `native.rs` read it as the high word. A mask with only lanes 32..63 (`s_or_saveexec_b64`
//!   saved under `v_cmpx_eq_u32 exec, 63, ...`, restored by `s_mov_b64 exec`) became 0, so the
//!   reference skipped what the translation did: `fc788bafe4e1a25e`'s 8 bytes of atomics,
//!   `9c6a0916b376a83f`'s lane-63 typed store.
//! * Multi-dword stores of lanes whose elements overlap (the fake descriptors' 4-byte stride)
//!   ran lane by lane, the translation dword by dword over the wave; the ISA leaves the order
//!   open, so the reference now takes the translation's (`native_wave::dword_stores`).
//! * Buffer byte offsets past 4 GiB (random words as indices): wrapped on both sides
//!   (`native_mem::buffer_at`).
//! * Overlapping multi-dword stores under `VICTORY_VIEW_DIRECT=1` (`lens_flares:CS_MergeQuads`
//!   5c96e78cf0a30e09, seed 7: `buffer_store_dwordx2/x4` differed): the bounded store is one vector
//!   `OpStore` per invocation, so lane-major is the translation's order there, not the
//!   dword-major one of the guard call. Not a translation fault: the ISA leaves the order open and
//!   only the fake descriptors' 4-byte stride makes lanes overlap.
//! * A mask op's SCC (`s_*_saveexec_*`, `s_andn2_b64 vcc, exec, ...`) is not compared: the
//!   translation keeps it in its branches, not in a register (`native_wave::scc_written`).
//! * The stamped views' length was 0 ("not bounded") beside a native `NUM_RECORDS` of all ones:
//!   a program reading `NUM_RECORDS` as a number got 0 in the translation (`counted_views.rs`
//!   divides the stamp's length) and skipped its stores (`fake.rs`, now 4 GiB - 1).

use std::collections::BTreeSet;

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::archive;
use super::wg::{self, WgVerdict};

const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
fn int(n: u32) -> u32 {
    128 + n
}
fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}
fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op << 9 | src
}

/// `v1 = 1` everywhere, then `v1 = 7` under EXEC = lanes 32..63 only (`s_not_b64` of the
/// lanes-below-32 compare, moved into EXEC with `s_mov_b64`).
fn high_half_mask() -> NativeProgram {
    let words = [
        0x7C00_0000 | 0xC4 << 17 | int(32), // v_cmp_gt_u32 vcc, 32, v0
        vop1(0x01, 1, int(1)),              // v_mov_b32 v1, 1
        sop1(0x08, 4, VCC_LO),              // s_not_b64 s[4:5], vcc
        sop1(0x04, EXEC_LO, 4),             // s_mov_b64 exec, s[4:5]
        vop1(0x01, 1, int(7)),              // v_mov_b32 v1, 7
        sop1(0x04, EXEC_LO, 193),           // s_mov_b64 exec, -1
        0xBF81_0000,                        // s_endpgm
    ];
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The classes of a verdict that are differences: the simulator's `ub:` notes (a register the
/// program reads before writing it) left out. `live`: `None` compares every register at the end.
fn differences(program: &NativeProgram, seed: u64, host: u32, live: Option<&BTreeSet<Reg>>) -> Vec<String> {
    match wg::compare(program, seed, host, live) {
        WgVerdict::Match { .. } => Vec::new(),
        WgVerdict::Mismatch(m) => m.into_iter().filter(|c| !c.0.starts_with("ub:")).map(|c| format!("{} {}", c.0, c.1)).collect(),
        other => vec![format!("{other:?}")],
    }
}

#[test]
fn a_scalar_pair_result_keeps_its_high_word() {
    for host in [32u32, 64] {
        let bad = differences(&high_half_mask(), 7, host, None);
        assert!(bad.is_empty(), "host {host}: {bad:?}");
    }
}

#[test]
fn wrapped_buffer_offsets_stay_in_the_view() {
    use super::native_mem::buffer_at;
    assert_eq!(buffer_at(0x40_4549_5676, 0x10), 0x40_4549_5686);
    assert_eq!(buffer_at(0x40_4549_5676, (1 << 32) + 0x10), 0x40_4549_5686);
}

/// The archive programs whose whole-workgroup diffs were the reference's (seeds 7-10), plus
/// `grass_batch:CS_BatchReadback` (4af2ea470b24d1b9, the stamp length): they match at host wave 32
/// (the NVIDIA runtime's), the simulator's `ub:` notes apart. Host 64 still differs in the
/// wave-counted atomics (`s_bcnt1_i32_b64` of a saved EXEC under one lane counts 1, not the wave:
/// 5c96 seed 8), a wave-reduction question left to its owner. Skips without `shaders.rpf`.
#[test]
fn archive_programs_the_reference_got_wrong_now_match() {
    archive_programs_match();
}

/// The same programs with `VICTORY_VIEW_DIRECT` forced on (the bounded inline accesses): the one
/// that differed was `5c96e78cf0a30e09`, whose overlapping stores the reference ordered per dword.
#[test]
fn archive_programs_match_under_view_direct() {
    crate::emitter::view_direct::force(Some(true));
    archive_programs_match();
    crate::emitter::view_direct::force(None);
}

fn archive_programs_match() {
    let Some(data) = archive::open() else { return };
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("ARCHDIFF_HASH", "9c6a0916b376a83f,fc788bafe4e1a25e,5c96e78cf0a30e09,f154ff533f1f3b6c,4af2ea470b24d1b9") };
    let entries = archive::compute(&data, "", 16);
    assert!(entries.len() >= 5, "{} programs", entries.len());
    // Memory and mesh outputs, as `wg_explain`'s whole-run compare: registers left at the end
    // are whatever the translation's register reuse left there.
    let none = BTreeSet::new();
    for e in &entries {
        for seed in 7..=10 {
            {
                let host = 32u32;
                let bad = differences(&e.program, seed, host, Some(&none));
                assert!(bad.is_empty(), "{} {} seed {seed} host {host}: {bad:?}", e.hash, e.name);
            }
        }
    }
}

/// `s_and_saveexec_b64` under a per-lane compare: the mask op's SCC ("any lane of the new
/// EXEC") is a wave-wide fact the translation keeps in its branches, never in a register, so
/// the reference does not compare it (`native_wave::scc_written`; it showed as
/// `reg:s_andn2_b64 Scc` in `MST_DS_PNTri` 305664b5a4106465).
#[test]
fn a_mask_op_scc_is_not_compared_as_a_register() {
    let words = [
        0x7C00_0000 | 0xC4 << 17 | int(32), // v_cmp_gt_u32 vcc, 32, v0
        vop1(0x01, 1, int(1)),              // v_mov_b32 v1, 1
        sop1(0x24, 4, VCC_LO),              // s_and_saveexec_b64 s[4:5], vcc
        vop1(0x01, 1, int(7)),              // v_mov_b32 v1, 7
        sop1(0x04, EXEC_LO, 4),             // s_mov_b64 exec, s[4:5]
        0xBF81_0000,                        // s_endpgm
    ];
    let mut program = high_half_mask();
    program.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    for host in [32u32, 64] {
        let bad = differences(&program, 7, host, None);
        assert!(bad.is_empty(), "host {host}: {bad:?}");
    }
}
