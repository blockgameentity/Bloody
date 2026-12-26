//! Multiple independent guest waves, with both wider and narrower hosts.
use super::wg::{self, WgVerdict};
use crate::emitter::tests_valu::{V0, vop1, vop3};
use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use victory_spirv::ops::Op;

pub(super) fn program(mut words: Vec<u32>, wide: bool) -> NativeProgram {
    let mut init: Vec<_> = (8..12).flat_map(|r| vop1(1, r, 128)).collect();
    init.extend([0xbf82_0001, 0xbf80_0000]);
    init.append(&mut words);
    let mut words = init;
    words.extend([0xbf82_0001, 0xbf80_0000, 0xbf81_0000]);
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: wide,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 7,
            threads: [128, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

pub(super) fn compare(p: &NativeProgram, regs: &[u8], host: u32) {
    let live = regs.iter().copied().map(Reg::V).collect();
    wg::WIDE_HOST.set(true);
    let result = wg::compare(p, 7, host, Some(&live));
    wg::WIDE_HOST.set(false);
    // The simulator silences panics: say the verdict before the assert.
    eprintln!("host {host}: {result:?}");
    assert!(
        matches!(result, WgVerdict::Match { registers, .. } if registers == regs.len() * 128),
        "host {host}: {result:?}"
    );
}

#[test]
fn first_words_share_one_meeting_per_wave() {
    for cutoff in [None, Some(4), Some(39)] {
        let mut words = vec![0x4a02_0081, 0x4a04_0082, 0x4a06_0083];
        if let Some(n) = cutoff {
            // In wave 0 the first lane is n+1. In wave 1 it is lane 0.
            words.extend([0x7c00_0000 | (0xc1 << 17) | (128 + n), 0xbe88_246a]);
        }
        for r in 0..4 {
            words.extend(vop1(2, 4 + r, V0 + r));
        }
        if cutoff.is_some() {
            words.push(0xbefe_0408);
        }
        for r in 0..4 {
            words.extend(vop1(1, 8 + r, 4 + r));
        }
        let p = program(words, true);
        let module =
            victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_program(&p))
                .unwrap();
        assert_eq!(crate::emitter::tests::validate(&module.spirv), None);
        let count = |op| crate::emitter::tests::count(&module.spirv, op);
        assert_eq!(
            count(Op::ControlBarrier),
            if crate::emitter::lane_exact::banks_enabled() {
                1
            } else {
                2
            }
        );
        assert!(count(Op::GroupNonUniformBallot) <= 1);
        compare(&p, &[8, 9, 10, 11], 32);
    }
}

#[test]
fn independent_wave32_lane_reads_and_writes() {
    let mut words = vop1(1, 2, V0);
    words.extend(vop3(0x360, 4, [V0, 135, 0]));
    words.extend(vop1(2, 5, V0));
    words.extend(vop3(0x361, 2, [193, 133, 0]));
    words.extend(vop1(1, 8, 4));
    words.extend(vop1(1, 9, 5));
    words.push(0x4a14_0481); // v10 = v2 + 1
    let p = program(words, false);
    for host in [32, 64] {
        compare(&p, &[8, 9, 10], host);
    }
}

#[test]
fn masked_rows_follow_guest_lane_numbers() {
    // v_add_nc_u32_dpp v8, v0, v1 row_mirror, row_mask:1, bank_mask:15.
    let words = vec![0x7e02_0281, 0x4a10_02fa, 0x1f09_4000];
    for wide in [false, true] {
        let p = program(words.clone(), wide);
        for host in [32, 64] {
            compare(&p, &[8], host);
        }
    }
}

#[test]
fn first_active_lane_is_local_to_each_guest_wave() {
    // The first wave starts at lane 5, all subsequent waves at lane 0.
    let mut words = vec![0x7c00_0000 | (0xc1 << 17) | 132, 0xbe88_3c6a];
    words.extend(vop1(2, 4, V0));
    words.push(0xbefe_0308);
    words.extend(vop1(1, 8, 4));
    let p = program(words, false);
    compare(&p, &[8], 64);
}

#[test]
fn tiled_light_minimum_stays_inside_its_wave32() {
    // Feed the tiled-lighting butterfly four distinct ranges starting at
    // 0, 32, 64 and 96. A physical subgroup minimum merges adjacent tiles.
    let mut words = vop1(1, 54, V0);
    words.extend(crate::emitter::tests_wave_reduce::MIN_RANGE);
    words.extend(vop1(1, 8, 1));
    let mut p = program(words, false);
    p.vgprs = 64;
    for host in [32, 64] {
        let module =
            victory_shader::emit::with_host_max_wave(host, || crate::driver::translate_program(&p))
                .unwrap();
        assert_eq!(crate::emitter::tests::validate(&module.spirv), None);
        assert_eq!(
            crate::emitter::tests::count(&module.spirv, Op::GroupNonUniformUMin),
            (host / 32) as usize
        );
        compare(&p, &[8], host);
    }
}

#[test]
fn adjacent_readlanes_share_one_exact_barrier_and_match_host() {
    let mut words = vec![0x4a00_0081, 0x4a02_0082, 0x4a04_0083]; // v0=v0+1, v1=v0+2, v2=v0+3
    words.extend(vop3(0x360, 4, [V0, 128 + 5, 0]));
    words.extend(vop3(0x360, 5, [V0 + 1, 128 + 32, 0]));
    words.extend(vop3(0x360, 6, [V0 + 2, 128 + 47, 0]));
    words.extend(vop1(1, 8, 4));
    words.extend(vop1(1, 9, 5));
    words.extend(vop1(1, 10, 6));
    let p = program(words, true);
    let module = victory_shader::emit::with_host_max_wave(32, || {
        crate::driver::translate_program(&p)
    })
    .unwrap();
    assert_eq!(crate::emitter::tests::validate(&module.spirv), None);
    let expected = if crate::emitter::lane_exact::banks_enabled() { 1 } else { 2 };
    assert_eq!(crate::emitter::tests::count(&module.spirv, Op::ControlBarrier), expected);
    for host in [32, 64] {
        compare(&p, &[8, 9, 10], host);
    }
}

#[test]
fn split_wave64_batched_reductions_match_host() {
    use crate::emitter::tests_wave_reduce::wave64_butterfly;
    let mut words = vec![
        0x4a14_0081, // v10 = v0 + 1
        0x4a16_0083, // v11 = v0 + 3
        0xBE82_25C1, // s_or_saveexec_b64 s[2:3], -1
    ];
    words.extend(vop3(0x101, 0, [128, V0 + 10, 2]));
    words.extend(wave64_butterfly(0x1c, 0x3800_0000, 0, 1));
    words.extend(vop3(0x360, 4, [V0, 128 + 32, 0]));
    words.extend([0x3800_0004]); // v_or_b32 v0, s4, v0
    words.extend(vop3(0x360, 6, [V0, 128, 0]));

    words.extend(vop3(0x101, 2, [193, V0 + 11, 2]));
    words.extend(wave64_butterfly(0x1b, 0x3600_0000, 2, 3));
    words.extend(vop3(0x360, 5, [V0 + 2, 128 + 32, 0]));
    words.extend([0x3604_0405]); // v_and_b32 v2, s5, v2
    words.extend(vop3(0x360, 7, [V0 + 2, 128, 0]));

    words.push(0xBEFE_0402); // s_mov_b64 exec, s[2:3]
    words.extend(vop1(1, 8, 6));
    words.extend(vop1(1, 9, 7));
    let mut p = program(words, true);
    p.vgprs = 16;
    let module = victory_shader::emit::with_host_max_wave(32, || {
        crate::driver::translate_program(&p)
    })
    .unwrap();
    assert_eq!(crate::emitter::tests::validate(&module.spirv), None);
    let count = |op| crate::emitter::tests::count(&module.spirv, op);
    assert_eq!(count(Op::GroupNonUniformBitwiseOr), 1);
    assert_eq!(count(Op::GroupNonUniformBitwiseAnd), 1);
    let expected = if crate::emitter::lane_exact::banks_enabled() { 1 } else { 2 };
    assert_eq!(count(Op::ControlBarrier), expected);
    for host in [32, 64] {
        compare(&p, &[8, 9], host);
    }
}

