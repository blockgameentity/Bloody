//! The exact lane plan on a workgroup of several console waves (`lane_exact::waves_wanted`),
//! against the console reference (`wg::compare`, host subgroups of 32).
//!
//! The idiom is `CS_ShadowRenderTiled*`'s (cascadeshadows_rendering, 8 x 16 / 16 x 16 threads,
//! vodka `by_hash/whole.rs` `LanePairs`): `v_cmp .. vcc; s_bcnt1_i32_b64 s, vcc;
//! s_cbranch_scc0 skip` takes a path for the whole console wave when any lane of it asks. Lane 40
//! (the upper host subgroup of console wave 0) is the only one asking: the console runs the path
//! in all 64 lanes of wave 0 and in none of wave 1. A host subgroup that counts only its own 32
//! lanes skips it in lanes 0-31.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

use super::wg::{self, WgVerdict};

const VCC_LO: u32 = 106;
fn int(n: u32) -> u32 {
    128 + n
}
fn sop1(op: u32, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | op << 8 | src
}
fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x7E00_0000 | dst << 17 | op << 9 | src
}
fn vop2(op: u32, dst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | dst << 17 | vsrc1 << 9 | src0
}

fn make(words: &[u32], threads: [u32; 3]) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Invocation 40 alone asks (`v_cmp_eq_u32 vcc, 40, v0`: wave 0's upper half), the count
/// branches, the path writes `v3 = 7`.
fn count_program(threads: [u32; 3]) -> NativeProgram {
    make(
        &[
            0x7C00_0000 | 0xC2 << 17 | int(40), // v_cmp_eq_u32 vcc, 40, v0
            sop1(0x10, 2, VCC_LO),              // s_bcnt1_i32_b64 s2, vcc
            0xBF84_0001,                        // s_cbranch_scc0 +1
            vop1(0x01, 3, int(7)),              // v_mov_b32 v3, 7
            0xBF81_0000,                        // s_endpgm
        ],
        threads,
    )
}

/// `v_readlane_b32 s3, v1, 40` in every console wave: its own lane 40, not wave 0's.
fn readlane_program(threads: [u32; 3]) -> NativeProgram {
    make(
        &[
            vop2(0x25, 1, int(1), 0), // v_add_nc_u32 v1, 1, v0
            0xD760_0003,
            0x0001_5101,              // v_readlane_b32 s3, v1, 40
            vop1(0x01, 3, 3),         // v_mov_b32 v3, s3
            0xBF81_0000,
        ],
        threads,
    )
}

fn validates(program: &NativeProgram) {
    let m = victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_program(program)).expect("translates");
    if let Some(reason) = crate::validate::validate(&m.spirv).reason() {
        panic!("spirv-val: {reason}");
    }
}

fn set_waves(on: bool) {
    // SAFETY: nextest runs each test in its own process; these tests are single-threaded.
    unsafe {
        if on {
            std::env::remove_var("VICTORY_LANE_EXACT_WAVES");
        } else {
            std::env::set_var("VICTORY_LANE_EXACT_WAVES", "0");
        }
        std::env::set_var("ARCHDIFF_NO_UB", "1");
    }
}

#[test]
fn a_wave_count_is_the_console_waves_in_a_workgroup_of_several() {
    for threads in [[128, 1, 1], [256, 1, 1]] {
        let program = count_program(threads);
        set_waves(true);
        validates(&program);
        for seed in [7u64, 8, 9] {
            let v = wg::compare(&program, seed, 32, None);
            println!("{threads:?} seed {seed}: {v:?}");
            assert!(matches!(v, WgVerdict::Match { .. }), "{threads:?} seed {seed}: {v:?}");
        }
        // The old plan: each host subgroup counts its own lanes (lanes 0-31 of wave 0 skip it).
        set_waves(false);
        let old = wg::compare(&program, 7, 32, None);
        println!("{threads:?} old: {old:?}");
        assert!(matches!(old, WgVerdict::Mismatch(_)), "{threads:?}: the half-wave count should differ: {old:?}");
    }
}

#[test]
fn a_readlane_of_the_upper_half_reads_its_own_console_wave() {
    for threads in [[128, 1, 1], [256, 1, 1]] {
        let program = readlane_program(threads);
        set_waves(true);
        validates(&program);
        for seed in [7u64, 8] {
            let v = wg::compare(&program, seed, 32, None);
            println!("{threads:?} seed {seed}: {v:?}");
            assert!(matches!(v, WgVerdict::Match { .. }), "{threads:?} seed {seed}: {v:?}");
        }
    }
}

/// [`count_program`] behind the form `CS_ShadowRenderTiledCascades{,Alpha}CBPPPC` (761c7957, 02765e48)
/// open with, an `s_cbranch_execz` to an end out of a branch's reach: `s_and_saveexec; s_cbranch_execnz
/// body; s_getpc / s_add / s_addc / s_setpc end`. `test`: the compare choosing the lanes that stay.
fn far_skip_program(test: u32) -> NativeProgram {
    make(
        &[
            test,
            sop1(0x24, 4, VCC_LO),              // s_and_saveexec_b64 s[4:5], vcc
            0xBF89_0005,                        // s_cbranch_execnz body
            sop1(0x1F, 6, 0),                   // s_getpc_b64 s[6:7] -> 16
            0x8006_FF06,                        // s_add_u32 s6, s6, 32 -> 48
            32,
            0x8207_8007,                        // s_addc_u32 s7, s7, 0
            sop1(0x20, 0, 6),                   // s_setpc_b64 s[6:7]
            0x7C00_0000 | 0xC2 << 17 | int(40), // 32, body: v_cmp_eq_u32 vcc, 40, v0
            sop1(0x10, 2, VCC_LO),              // s_bcnt1_i32_b64 s2, vcc
            0xBF84_0001,                        // s_cbranch_scc0 +1
            vop1(0x01, 3, int(7)),              // v_mov_b32 v3, 7
            0xBF81_0000,                        // 48: s_endpgm
        ],
        [128, 1, 1],
    )
}

#[test]
fn a_wave_count_behind_a_far_skip_is_the_console_waves() {
    // The count and what it decides (a lane that never writes v3 is not compared, so v3 alone shows no miss).
    let v3 = std::collections::BTreeSet::from([victory_shader::ir::Reg::S(2), victory_shader::ir::Reg::V(3)]);
    let far = |on: bool| {
        // SAFETY: nextest runs each test in its own process; these tests are single-threaded.
        unsafe { std::env::set_var("VICTORY_LANE_EXACT_FAR", if on { "1" } else { "0" }) }
    };
    set_waves(true);
    // Lane 3 stays out; then the whole of console wave 1, whose invocations must still meet every barrier.
    for test in [0x7C00_0000 | 0xC5 << 17 | int(3), 0x7C00_0000 | 0xC4 << 17 | int(64)] {
        let program = far_skip_program(test);
        far(true);
        validates(&program);
        for seed in [7u64, 8, 9] {
            let v = wg::compare(&program, seed, 32, Some(&v3));
            println!("{test:#x} seed {seed}: {v:?}");
            assert!(matches!(v, WgVerdict::Match { .. }), "{test:#x} seed {seed}: {v:?}");
        }
        far(false);
        let old = wg::compare(&program, 7, 32, Some(&v3));
        println!("{test:#x} old: {old:?}");
        assert!(matches!(old, WgVerdict::Mismatch(_)), "{test:#x}: lanes 0-31 should miss lane 40's vote: {old:?}");
    }
}

/// What a console wave with no lane in EXEC walks through once every wave enters the far region: the scalar code of the two
/// shadow writers, in small. Their light loop (0x5368..0x5510 of 761c7957: `s_ff1` over a word of bits, `s_andn2` of the
/// lanes still looking, `s_cbranch_scc0` out) must end there, no barrier may be left short, and the full wave's count
/// behind the loop must stand.
#[test]
fn a_wave_with_no_lane_walks_the_far_region_without_effect() {
    let words = |lit: u32| {
        vec![
            0x7C00_0000 | 0xC4 << 17 | int(64), // v_cmp_gt_u32 vcc, 64, v0: none of console wave 1
            sop1(0x24, 4, VCC_LO),              // s_and_saveexec_b64 s[4:5], vcc
            0xBF89_0005,                        // s_cbranch_execnz body
            sop1(0x1F, 6, 0),                   // s_getpc_b64 s[6:7] -> 16
            0x8006_FF06,                        // s_add_u32 s6, s6, lit
            lit,
            0x8207_8007,                        // s_addc_u32 s7, s7, 0
            sop1(0x20, 0, 6),                   // s_setpc_b64 s[6:7]
            sop1(0x04, 16, 126),                // body: s_mov_b64 s[16:17], exec
            sop1(0x04, 12, 126),                // s_mov_b64 s[12:13], exec
            sop1(0x03, 14, int(5)),             // s_mov_b32 s14, 5
            0xBF82_0001,                        // s_branch first
            0x890E_0E08,                        // next: s_xor_b32 s14, s8, s14
            sop1(0x13, 15, 14),                 // first: s_ff1_i32_b32 s15, s14
            sop1(0x04, 10, 126),                // s_mov_b64 s[10:11], exec
            0x7C00_0000 | 0xD2 << 17 | 15,      // v_cmpx_eq_u32 exec, s15, v0
            vop1(0x01, 4, int(9)),              // v_mov_b32 v4, 9
            0x8A8C_7E0C,                        // s_andn2_b64 s[12:13], s[12:13], exec
            0xBF84_0005,                        // s_cbranch_scc0 done
            0x87FE_0C0A,                        // s_and_b64 exec, s[10:11], s[12:13]
            0x8708_9F0F,                        // s_and_b32 s8, s15, 31
            0x8F08_0881,                        // s_lshl_b32 s8, 1, s8
            0xBF06_080E,                        // s_cmp_eq_u32 s14, s8
            0xBF84_FFF4,                        // s_cbranch_scc0 next
            sop1(0x04, 126, 16),                // done: s_mov_b64 exec, s[16:17]
            0x7C00_0000 | 0xC2 << 17 | int(40), // v_cmp_eq_u32 vcc, 40, v0
            sop1(0x10, 2, VCC_LO),              // s_bcnt1_i32_b64 s2, vcc
            0xBF84_0001,                        // s_cbranch_scc0 +1
            vop1(0x01, 3, int(7)),              // v_mov_b32 v3, 7
            0xBF81_0000,                        // s_endpgm
        ]
    };
    let end = (words(0).len() as u32 - 1) * 4;
    let program = make(&words(end - 16), [128, 1, 1]);
    use victory_shader::ir::Reg;
    let live = std::collections::BTreeSet::from([Reg::S(2), Reg::V(3), Reg::V(4)]);
    set_waves(true);
    let far = |on: &str| {
        // SAFETY: nextest runs each test in its own process; single-threaded.
        unsafe { std::env::set_var("VICTORY_LANE_EXACT_FAR", on) }
    };
    far("1");
    validates(&program);
    for seed in [7u64, 8, 9] {
        let v = wg::compare(&program, seed, 32, Some(&live));
        println!("seed {seed}: {v:?}");
        assert!(matches!(v, WgVerdict::Match { .. }), "seed {seed}: {v:?}");
    }
    far("0");
    let old = wg::compare(&program, 7, 32, Some(&live));
    assert!(matches!(old, WgVerdict::Mismatch(_)), "the far region is not what is tested: {old:?}");
}

/// The two archive programs of that form: the switch gives them the exchanges the other tiled shadow
/// writers have (3 barriers before, all in front of the far jump).
#[test]
#[ignore = "needs shaders.rpf (ARCHDIFF_ARCHIVE); translates two 100 KB programs twice"]
fn the_far_skip_shadow_writers_get_their_exchanges() {
    // SAFETY: nextest runs each test in its own process; single-threaded.
    unsafe { std::env::set_var("ARCHDIFF_HASH", "02765e480405d562,761c7957143f6f0b") };
    let data = super::archive::open().expect("shaders.rpf");
    let programs = super::archive::compute(&data, "CS_ShadowRenderTiled", 2);
    assert_eq!(programs.len(), 2);
    set_waves(true);
    let barriers = |program: &NativeProgram, on: &str| {
        // SAFETY: as above.
        unsafe { std::env::set_var("VICTORY_LANE_EXACT_FAR", on) };
        let m = victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_program(program)).expect("translates");
        if let Some(reason) = crate::validate::validate(&m.spirv).reason() {
            panic!("spirv-val: {reason}");
        }
        let words: Vec<u32> = m.spirv.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        let (mut at, mut n) = (5, 0);
        while at < words.len() {
            n += usize::from(words[at] & 0xFFFF == 224); // OpControlBarrier
            at += (words[at] >> 16).max(1) as usize;
        }
        (n, words.len())
    };
    for e in &programs {
        let (off, on) = (barriers(&e.program, "0"), barriers(&e.program, "1"));
        println!("{} {}: (barriers, words) {off:?} -> {on:?}", e.hash, e.name);
        assert!(on.0 > off.0, "{}: {off:?} -> {on:?}", e.hash);
    }
}

/// Which programs of the archive have a far skip at all: 12, all compute. The two shadow writers above
/// change with the switch; the modules of the other ten (sun-shadow ray traces, `ScreenProbes_ActivateProbes*`)
/// are the same bytes with it on and off at host wave 32 (`switch_census`, 2026-12-26, 46 minutes). A new hash
/// here needs that census.
#[test]
#[ignore = "needs shaders.rpf (ARCHDIFF_ARCHIVE); raises every program of the archive"]
fn twelve_programs_have_a_far_skip() {
    use rayon::prelude::*;
    let data = super::archive::open().expect("shaders.rpf");
    // SAFETY: nextest runs each test in its own process; nothing else runs yet.
    unsafe { std::env::set_var("VICTORY_LANE_EXACT_FAR", "1") };
    let mut found = Vec::new();
    for stage in ["cs", "ms", "ps"] {
        // SAFETY: as above; no thread of the pool is at work between the stages.
        unsafe { std::env::set_var("ARCHDIFF_STAGE", stage) };
        let programs = super::archive::compute(&data, "", usize::MAX);
        let refused = std::sync::atomic::AtomicUsize::new(0);
        let of_stage: Vec<String> = programs
            .par_iter()
            .filter(|e| {
                // Quick: a far jump needs an s_setpc_b64.
                let code = &e.program.patched_code();
                let Ok(list) = victory_shader::gfx10::decode(code) else { return false };
                if !list.iter().any(|i| i.name() == Some("s_setpc_b64")) {
                    return false;
                }
                let Ok(p) = victory_shader::ir::build(code, e.program.wave64, e.program.vgprs) else {
                    refused.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return false;
                };
                (0..p.blocks.len()).any(|b| victory_shader::structure::far_skip(&p, b))
            })
            .map(|e| format!("{} {}", e.hash, e.name))
            .collect();
        println!("{stage}: {} programs, {} with s_setpc_b64 not raised, far skips: {of_stage:#?}", programs.len(), refused.into_inner());
        found.extend(of_stage);
    }
    let mut hashes: Vec<&str> = found.iter().map(|f| &f[..16]).collect();
    hashes.sort_unstable();
    hashes.dedup();
    let known = [
        "01fbb3f4b811bd5a", "02765e480405d562", "219a73b6ce4f6867", "761c7957143f6f0b", "80bde45d873a79e8",
        "829515e749b6503e", "8475309fd8526dfe", "9165341cb537f107", "99cd92ef58f6455d", "9a3f5047a15d35db",
        "e11d3e414f4b6a6b", "f9d436d77e220f3f",
    ];
    assert_eq!(hashes, known);
}
