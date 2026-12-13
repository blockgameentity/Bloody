//! `scalar_uniform.rs` against the console reference: a lane read into an SGPR under a partial
//! EXEC gives every invocation the wave's word, so a scalar loop on it ends in the same
//! iteration everywhere (the wave32 case is `tests_first_lane_loop.rs`).
//!
//! `sgpr_uniform_archive_ab` runs archive programs whose guarded lane read feeds a scalar
//! branch (`scalar_census`) as whole workgroups against the native reference with the switch
//! off and on: `[SGPR_AB_HASHES=<hex,...>] [SGPR_AB_LIMIT=n] [ARCHDIFF_HOST=32|64]`.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::wg::{self, WgVerdict};

const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
const V1: u32 = 257;
fn int(n: u32) -> u32 {
    128 + n
}
fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}
fn sop2(op: u32, dst: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | op << 23 | dst << 16 | b << 8 | a
}
fn sopc(op: u32, a: u32, b: u32) -> u32 {
    0xBF00_0000 | op << 16 | b << 8 | a
}
fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op << 9 | src
}
fn vop2(op: u32, dst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | dst << 17 | vsrc1 << 9 | src0
}

/// The bit loop of `tests_first_lane_loop.rs` as a wave64 of 64 threads: lanes below `lanes` in
/// EXEC with the mask `0b1011`, the others holding `lane | 3`.
fn wave64_loop(lanes: u32) -> NativeProgram {
    let words = [
        0x7C00_0000 | 0xC4 << 17 | int(lanes), // v_cmp_gt_u32 vcc, lanes, v0
        vop2(0x1C, 1, int(3), 0),              // v_or_b32 v1, 3, v0
        sop1(0x03, 5, int(11)),                // s_mov_b32 s5, 0b1011
        sop1(0x24, 8, VCC_LO),                 // s_and_saveexec_b64 s[8:9], vcc
        vop1(0x01, 1, 5),                      // v_mov_b32 v1, s5
        // loop (word 5):
        vop1(0x02, 4, V1),                   // v_readfirstlane_b32 s4, v1
        sop1(0x13, 6, 4),                    // s_ff1_i32_b32 s6, s4
        sop2(0x1E, 7, int(1), 6),            // s_lshl_b32 s7, 1, s6
        sop2(0x12, 10, 7, 4),                // s_xor_b32 s10, s7, s4
        vop1(0x01, 1, 10),                   // v_mov_b32 v1, s10
        sopc(0x07, 4, 7),                    // s_cmp_lg_u32 s4, s7
        0xBF85_0000 | (-7i16 as u16 as u32), // s_cbranch_scc1 loop
        sop2(0x11, EXEC_LO, EXEC_LO, 8),     // s_or_b64 exec, exec, s[8:9]
        0xBF81_0000,                         // s_endpgm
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

/// A `v_readlane_b32` of lane 5 under a partial EXEC, its word the loop count of a scalar loop:
/// every invocation must count the same.
fn readlane_count() -> NativeProgram {
    let words = [
        0x7C00_0000 | 0xC4 << 17 | int(8), // v_cmp_gt_u32 vcc, 8, v0
        vop2(0x1C, 1, int(3), 0),          // v_or_b32 v1, 3, v0
        sop1(0x03, 5, int(0)),             // s_mov_b32 s5, 0
        sop1(0x3C, 8, VCC_LO),             // s_and_saveexec_b32 s8, vcc_lo
        0xD760_0004,                       // v_readlane_b32 s4, v1, 5
        V1 | int(5) << 9,
        // loop (word 6): s5 += 1 until s5 == s4 (lane 5's v1 = 7)
        sop2(0x00, 5, 5, int(1)),            // s_add_u32 s5, s5, 1
        sopc(0x07, 5, 4),                    // s_cmp_lg_u32 s5, s4
        0xBF85_0000 | (-3i16 as u16 as u32), // s_cbranch_scc1 loop
        sop2(0x10, EXEC_LO, EXEC_LO, 8),     // s_or_b32 exec_lo, exec_lo, s8
        0xBF81_0000,                         // s_endpgm
    ];
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn set_switch(on: bool) {
    // SAFETY: nextest runs each test in its own process; these tests are single-threaded.
    unsafe {
        if on {
            std::env::remove_var("VICTORY_SGPR_UNIFORM");
        } else {
            std::env::set_var("VICTORY_SGPR_UNIFORM", "0");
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
fn the_wave32_bit_loop_matches_the_console_and_the_old_form_does_not_stop() {
    let program = super::tests_first_lane_loop::program();
    for host in [32u32, 64] {
        set_switch(true);
        spirv_val(&program, host);
        let v = wg::compare(&program, 7, host, None);
        assert!(matches!(v, WgVerdict::Match { .. }), "host {host}: {v:?}");
        set_switch(false);
        let old = wg::compare(&program, 7, host, None);
        assert!(!matches!(old, WgVerdict::Match { .. }), "host {host}: the guarded read should not stop: {old:?}");
    }
}

/// The wave64 programs' compares leave the mask high dwords unstored (a per-lane bit is one
/// dword), which the simulator reports as undefined reads: registers and stores are compared.
fn no_ub() {
    // SAFETY: as `set_switch`.
    unsafe { std::env::set_var("ARCHDIFF_NO_UB", "1") };
}

#[test]
fn a_wave64_bit_loop_matches_on_a_64_lane_host() {
    no_ub();
    for lanes in [16u32, 40] {
        let program = wave64_loop(lanes);
        set_switch(true);
        spirv_val(&program, 64);
        let v = wg::compare(&program, 7, 64, None);
        assert!(matches!(v, WgVerdict::Match { .. }), "{lanes} lanes: {v:?}");
        set_switch(false);
        let old = wg::compare(&program, 7, 64, None);
        assert!(!matches!(old, WgVerdict::Match { .. }), "{lanes} lanes: the guarded read should not stop: {old:?}");
    }
}

/// A split wave64 (two host subgroups of 32): with EXEC lanes in both halves each half's first
/// active lane holds the wave's word here and the loop matches. A half with no EXEC lane has no
/// subgroup operation that reaches the other; outside the exact plan's uniform points only the
/// bounded rendezvous (`VICTORY_LANE_XCHG=rendezvous`, opt-in) answers it.
#[test]
fn a_split_wave64_bit_loop() {
    no_ub();
    // The old split plan: the narrow lane plan (default since 2026-12-14) covers this loop.
    // SAFETY: as `set_switch`.
    unsafe { std::env::set_var("VICTORY_LANE_EXACT_LOOPS", "0") };
    set_switch(true);
    let both = wave64_loop(40);
    spirv_val(&both, 32);
    let v = wg::compare(&both, 7, 32, None);
    assert!(matches!(v, WgVerdict::Match { .. }), "both halves: {v:?}");
    let lower = wave64_loop(16);
    let v = wg::compare(&lower, 7, 32, None);
    assert!(!matches!(v, WgVerdict::Match { .. }), "an empty upper half has no source: {v:?}");
    // SAFETY: as `set_switch`.
    unsafe { std::env::set_var("VICTORY_LANE_XCHG", "rendezvous") };
    for program in [both, lower] {
        spirv_val(&program, 32);
        let v = wg::compare(&program, 7, 32, None);
        assert!(matches!(v, WgVerdict::Match { .. }), "rendezvous: {v:?}");
    }
}

#[test]
fn a_readlane_loop_count_matches() {
    let program = readlane_count();
    for host in [32u32, 64] {
        set_switch(true);
        spirv_val(&program, host);
        let v = wg::compare(&program, 7, host, None);
        assert!(matches!(v, WgVerdict::Match { .. }), "host {host}: {v:?}");
        set_switch(false);
        let old = wg::compare(&program, 7, host, None);
        assert!(!matches!(old, WgVerdict::Match { .. }), "host {host}: the guarded read should not stop: {old:?}");
    }
}

#[test]
#[ignore = "reads shaders.rpf"]
fn sgpr_uniform_archive_ab() {
    use rayon::prelude::*;
    let Some(data) = super::archive::open() else { return };
    let host: u32 = std::env::var("ARCHDIFF_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let limit: usize = std::env::var("SGPR_AB_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let wanted: Option<Vec<String>> = std::env::var("SGPR_AB_HASHES").ok().map(|v| v.split(',').map(str::to_owned).collect());
    let max = std::env::var("ARCHDIFF_MAX_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(16000usize);
    let mut picked = Vec::new();
    for e in super::archive::compute(&data, "", usize::MAX) {
        let keep = match &wanted {
            Some(w) => w.iter().any(|h| e.hash.starts_with(h.as_str())),
            None => {
                e.program.code.len() <= max
                    && crate::emitter::scalar_census::scalar_census(&e.program).is_some_and(|c| c.branches > 0)
            }
        };
        if keep {
            picked.push(e);
            if picked.len() >= limit {
                break;
            }
        }
    }
    type Classes = std::collections::BTreeSet<String>;
    // SPIR-V ids move when a module gains instructions: `%123` is `%N` (with a count).
    let norm = |classes: &[(String, String)]| -> Classes {
        let mut counts = std::collections::BTreeMap::<String, usize>::new();
        for (c, _) in classes {
            let mut out = String::new();
            let mut digits = false;
            for ch in c.chars() {
                if digits && ch.is_ascii_digit() {
                    continue;
                }
                digits = ch == '%';
                out.push(ch);
                if digits {
                    out.push('N');
                }
            }
            *counts.entry(out).or_default() += 1;
        }
        counts.into_iter().map(|(c, n)| format!("{c} x{n}")).collect()
    };
    // A verdict as its kind and the set of difference classes against the console.
    let verdict = |v: &WgVerdict| -> (String, Classes) {
        match v {
            WgVerdict::Match { .. } => ("match".to_owned(), Classes::new()),
            WgVerdict::Mismatch(m) => ("mismatch".to_owned(), norm(m)),
            WgVerdict::Skip(s) => (format!("skip {}", s.chars().take(60).collect::<String>()), Classes::new()),
        }
    };
    // Each side in its own pass: the switch is a process environment variable.
    let side = |on: bool| -> Vec<(String, Classes)> {
        set_switch(on);
        picked.par_iter().map(|e| verdict(&wg::compare(&e.program, 7, host, None))).collect()
    };
    let (old, new) = (side(false), side(true));
    let mut tally = std::collections::BTreeMap::<&str, usize>::new();
    for (e, (o, n)) in picked.iter().zip(old.iter().zip(&new)) {
        let added: Vec<&String> = n.1.difference(&o.1).collect();
        let how = if o == n {
            "same"
        } else if added.is_empty() {
            "fewer differences"
        } else {
            "new differences"
        };
        println!(
            "{} {} wave64 {}: off {} ({}) | on {} ({}): {how} {added:?}",
            e.hash,
            e.name,
            e.program.wave64,
            o.0,
            o.1.len(),
            n.0,
            n.1.len()
        );
        *tally.entry(how).or_default() += 1;
    }
    println!("host {host}: {} programs", picked.len());
    for (k, n) in &tally {
        println!("  {k}: {n}");
    }
}
