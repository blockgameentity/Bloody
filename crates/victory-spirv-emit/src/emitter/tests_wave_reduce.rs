//! `wave_reduce.rs`: the console's whole-wave butterflies as one group Reduce.
//!
//! The words are `TL_PS_PBR_MATERIAL_STANDARD` (`70b2acafa6820847`) at
//! `0x22fc..0x2394`: the tile's light range, a `WaveActiveMin` and a
//! `WaveActiveMax` of the tile's packed light indices, inside an
//! `s_cbranch_execz` region, so lanes outside EXEC are in other control flow
//! on the host.

use victory_spirv::ops::Op;

use super::tests::{count, validate};

pub(super) const MIN_RANGE: [u32; 20] = [
    0x365C_6CFF, 0x0000_FFFF, // v_and_b32 v46, 0xffff, v54
    0x2C60_6C90, // v_lshrrev_b32 v48, 16, v54
    0xBE82_3DC1, // s_or_saveexec_b32 s2, -1
    0xD501_0000, 0x000A_5CC1, // v_cndmask_b32 v0, -1, v46, s2
    0x2600_00E9, 0xDE54_C100, // v_min_u32 v0, v0, v0 dpp8:[1,0,3,2,5,4,7,6]
    0x2600_00E9, 0x9360_1200, // v_min_u32 v0, v0, v0 dpp8:[2,2,0,0,6,6,4,4]
    0x2600_00E9, 0x0009_2400, // v_min_u32 v0, v0, v0 dpp8:[4,4,4,4,0,0,0,0]
    0x2600_00FA, 0xFF09_4000, // v_min_u32 v0, v0, v0 row_mirror bound_ctrl:1
    0xD778_0001, 0x0201_0100, // v_permlanex16_b32 v1, v0, 0, 0
    0x2600_0101, // v_min_u32 v0, v1, v0
    0xD760_0001, 0x0001_0100, // v_readlane_b32 s1, v0, 0
    0xBEFE_0302, // s_mov_b32 exec_lo, s2
];

const MAX_RANGE: [u32; 17] = [
    0xBE82_3DC1, // s_or_saveexec_b32 s2, -1
    0xD501_0000, 0x000A_6080, // v_cndmask_b32 v0, 0, v48, s2
    0x2800_00E9, 0xDE54_C100, // v_max_u32 dpp8:[1,0,3,2,5,4,7,6]
    0x2800_00E9, 0x9360_1200, // v_max_u32 dpp8:[2,2,0,0,6,6,4,4]
    0x2800_00E9, 0x0009_2400, // v_max_u32 dpp8:[4,4,4,4,0,0,0,0]
    0x2800_00FA, 0xFF09_4000, // v_max_u32 row_mirror bound_ctrl:1
    0xD778_0001, 0x0201_0100, // v_permlanex16_b32 v1, v0, 0, 0
    0x2800_0101, // v_max_u32 v0, v1, v0
    0xD760_000D, 0x0001_0100, // v_readlane_b32 s13, v0, 0
    0xBEFE_0302, // s_mov_b32 exec_lo, s2
];

/// The two reductions behind `v_cmpx_ne_u32 exec_lo, -1, v54` and an
/// `s_cbranch_execz` over them, as in the title.
fn program(min: &[u32], max: &[u32]) -> Vec<u32> {
    let body = min.len() + max.len();
    let mut words = vec![0x7DAA_6CC1, 0xBF88_0000 | body as u32];
    words.extend_from_slice(min);
    words.extend_from_slice(max);
    words.push(0xBF81_0000);
    words
}

/// A wave32 compute program of one wave: the same lanes and EXEC model as the
/// pixel shader, with no interpolants to set up.
fn wave32_module(words: &[u32]) -> Vec<u8> {
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 64,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let translation = crate::driver::translate_program(&program).expect("it translates");
    if let Some(error) = validate(&translation.spirv) {
        panic!("the module is not valid SPIR-V: {error}");
    }
    translation.spirv
}

#[test]
fn the_tiled_lighting_light_range_is_one_group_min_and_one_group_max() {
    let module = wave32_module(&program(&MIN_RANGE, &MAX_RANGE));
    assert_eq!(count(&module, Op::GroupNonUniformUMin), 1);
    assert_eq!(count(&module, Op::GroupNonUniformUMax), 1);
}

/// `-1` is not the identity of a maximum: the masked-off lanes would win, so
/// the butterfly is not a reduction of the active lanes and stays as it is.
#[test]
fn a_fill_that_is_not_the_identity_is_not_a_reduction() {
    let mut max = MAX_RANGE;
    max[2] = 0x000A_60C1; // v_cndmask_b32 v0, -1, v48, s2
    let module = wave32_module(&program(&MIN_RANGE, &max));
    assert_eq!(count(&module, Op::GroupNonUniformUMin), 1);
    assert_eq!(count(&module, Op::GroupNonUniformUMax), 0);
}

/// Without the `row_mirror` step lane 0 never sees lanes 8-15 or 24-31.
#[test]
fn an_incomplete_butterfly_is_not_a_reduction() {
    let mut min: Vec<u32> = MIN_RANGE.to_vec();
    min.drain(12..14);
    let module = wave32_module(&program(&min, &MAX_RANGE));
    assert_eq!(count(&module, Op::GroupNonUniformUMin), 0);
    assert_eq!(count(&module, Op::GroupNonUniformUMax), 1);
}

fn wave64_module(words: &[u32]) -> Vec<u8> {
    wave64_module_of(words, 64)
}

fn wave64_module_of(words: &[u32], threads: u32) -> Vec<u8> {
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 64,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [threads, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let translation = victory_shader::emit::with_host_max_wave(32, || {
        crate::driver::translate_program(&program)
    })
    .expect("it translates");
    if let Some(error) = validate(&translation.spirv) {
        panic!("the module is not valid SPIR-V: {error}");
    }
    translation.spirv
}

pub(super) fn wave64_butterfly(op: u32, dpp_op: u32, dst: u32, tmp: u32) -> Vec<u32> {
    vec![
        dpp_op | dst << 17 | dst << 9 | 0xE9,
        0xDE54_C100 | dst,
        dpp_op | dst << 17 | dst << 9 | 0xE9,
        0x9360_1200 | dst,
        dpp_op | dst << 17 | dst << 9 | 0xE9,
        0x0009_2400 | dst,
        dpp_op | dst << 17 | dst << 9 | 0xFA,
        0xFF09_4000 | dst,
        0xD778_0000 | tmp,
        0x0201_0000 | (256 + dst),
        op << 25 | dst << 17 | dst << 9 | (256 + tmp),
    ]
}

#[test]
fn split_wave64_exact_min_uses_one_group_reduce_and_one_barrier() {
    use super::tests_valu::{V0, vop2, vop3};
    let mut words = vec![0xBE82_25C1]; // s_or_saveexec_b64 s[2:3], -1
    words.extend(vop3(0x101, 0, [193, V0 + 46, 2])); // v_cndmask_b32 v0, -1, v46, s[2:3]
    words.extend(wave64_butterfly(0x13, 0x2600_0000, 0, 1));
    words.extend(vop3(0x360, 4, [V0, 128 + 32, 0])); // v_readlane_b32 s4, v0, 32
    words.extend(vop2(0x13, 0, 4, V0)); // v_min_u32 v0, s4, v0
    words.extend(vop3(0x360, 1, [V0, 128, 0])); // v_readlane_b32 s1, v0, 0
    words.push(0xBEFE_0402); // s_mov_b64 exec, s[2:3]
    words.push(0xBF81_0000);
    let module = wave64_module(&words);
    assert_eq!(count(&module, Op::GroupNonUniformUMin), 1);
    assert_eq!(count(&module, Op::ControlBarrier), 1);

    // `VICTORY_WAVE_REDUCE_SMALL`: a group of one host subgroup has no other half to ask. (The butterfly's own
    // shuffles stay for the VGPRs it leaves behind.)
    let small = |on: &str| {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_WAVE_REDUCE_SMALL", on) };
        let module = wave64_module_of(&words, 1);
        [Op::GroupNonUniformUMin, Op::ControlBarrier].map(|k| count(&module, k))
    };
    assert_eq!((small("1"), small("0")), ([1, 0], [0, 0]));
}

#[test]
fn split_wave64_batched_or_and_reductions_share_one_barrier() {
    use super::tests_valu::{V0, vop2, vop3};
    let mut words = vec![0xBE82_25C1]; // s_or_saveexec_b64 s[2:3], -1
    words.extend(vop3(0x101, 0, [128, V0 + 10, 2])); // v_cndmask_b32 v0, 0, v10, s[2:3]
    words.extend(wave64_butterfly(0x1c, 0x3800_0000, 0, 1));
    words.extend(vop3(0x360, 4, [V0, 128 + 32, 0]));
    words.extend(vop2(0x1c, 0, 4, V0));
    words.extend(vop3(0x360, 6, [V0, 128, 0]));

    words.extend(vop3(0x101, 2, [193, V0 + 11, 2])); // v_cndmask_b32 v2, -1, v11, s[2:3]
    words.extend(wave64_butterfly(0x1b, 0x3600_0000, 2, 3));
    words.extend(vop3(0x360, 5, [V0 + 2, 128 + 32, 0]));
    words.extend(vop2(0x1b, 2, 5, V0 + 2));
    words.extend(vop3(0x360, 7, [V0 + 2, 128, 0]));

    words.push(0xBEFE_0402); // s_mov_b64 exec, s[2:3]
    words.push(0xBF81_0000);
    let module = wave64_module(&words);
    assert_eq!(count(&module, Op::GroupNonUniformBitwiseOr), 1);
    assert_eq!(count(&module, Op::GroupNonUniformBitwiseAnd), 1);
    assert_eq!(count(&module, Op::ControlBarrier), 1);
}

#[test]
fn wqm_masked_wave32_or_and_add_reductions_lower_to_group_ops() {
    use super::tests_valu::{V0, vop3};
    // `CS_Primary_Shade` (`394150c6b4014d69`) & `CS_IrradianceCache_ShadeVerify` (`3f1976106a301b9e`).
    let mut words = vec![
        0xBED8_037E, // s_mov_b32 s88, exec_lo
        0xBEFE_097E, // s_wqm_b32 exec_lo, exec_lo
        0xBE8A_3DC1, // s_or_saveexec_b32 s10, -1
        0x7E00_0000, // v_nop
        0x870C_0A58, // s_and_b32 s12, s88, s10
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
    ];
    words.extend(vop3(0x101, 2, [128, V0 + 8, 12])); // v_cndmask_b32 v2, 0, v8, s12
    words.extend(wave64_butterfly(0x1c, 0x3800_0000, 2, 3));
    words.extend(vop3(0x360, 12, [V0 + 2, 128, 0])); // v_readlane_b32 s12, v2, 0
    words.push(0xBEFE_030A); // s_mov_b32 exec_lo, s10

    words.extend([
        0xBE80_3DC1, // s_or_saveexec_b32 s0, -1
        0x8701_0058, // s_and_b32 s1, s88, s0
        0xD501_0001, 0x0006_1080, // v_cndmask_b32 v1, 0, v8, s1
        0x4A02_02E9, 0xDE54_C101, // v_add_nc_u32 v1, v1, v1 dpp8:[1,0,3,2,5,4,7,6]
        0x4A02_02E9, 0x9360_1201, // v_add_nc_u32 v1, v1, v1 dpp8:[2,2,0,0,6,6,4,4]
        0x4A02_02E9, 0x0009_2401, // v_add_nc_u32 v1, v1, v1 dpp8:[4,4,4,4,0,0,0,0]
        0x4A02_02FA, 0xFF09_4001, // v_add_nc_u32 v1, v1, v1 row_mirror bound_ctrl:1
        0xD778_0002, 0x0201_0101, // v_permlanex16_b32 v2, v1, 0, 0
        0x4A02_0302, // v_add_nc_u32 v1, v2, v1
        0xD760_0006, 0x0001_0101, // v_readlane_b32 s6, v1, 0
        0xBEFE_0300, // s_mov_b32 exec_lo, s0
        0xBF81_0000, // s_endpgm
    ]);
    let module = wave32_module(&words);
    assert_eq!(count(&module, Op::GroupNonUniformBitwiseOr), 1);
    assert_eq!(count(&module, Op::GroupNonUniformIAdd), 1);
}

#[test]
fn split_wave64_wqm_masked_reduction_and_batch_boundary() {
    use super::tests_valu::{V0, vop2, vop3};
    let mut single = vec![
        0xBED8_047E, // s_mov_b64 s[88:89], exec
        0xBEFE_0A7E, // s_wqm_b64 exec, exec
        0xBE82_25C1, // s_or_saveexec_b64 s[2:3], -1
        0x7E00_0000, // v_nop
        0x8784_0258, // s_and_b64 s[4:5], s[88:89], s[2:3]
    ];
    single.extend(vop3(0x101, 0, [193, V0 + 10, 4])); // v_cndmask_b32 v0, -1, v10, s[4:5]
    single.extend(wave64_butterfly(0x13, 0x2600_0000, 0, 1));
    single.extend(vop3(0x360, 6, [V0, 128 + 32, 0]));
    single.extend(vop2(0x13, 0, 6, V0));
    single.extend(vop3(0x360, 7, [V0, 128, 0]));
    single.extend([0xBEFE_0402, 0xBF81_0000]);
    let mut alias = single.clone();
    // s_and_b64 s[8:9], s[6:7], s[2:3] observes the intermediate half-wave read.
    alias.insert(alias.len() - 5, 0x8788_0206);
    assert_eq!(count(&wave64_module(&alias), Op::GroupNonUniformUMin), 0);
    let m_single = wave64_module(&single);
    assert_eq!(count(&m_single, Op::GroupNonUniformUMin), 1);
    assert_eq!(count(&m_single, Op::ControlBarrier), 1);

    let build_pair = |second_cond: u32| {
        let mut w = vec![
            0xBED8_047E, // s_mov_b64 s[88:89], exec
            0xBEFE_0A7E, // s_wqm_b64 exec, exec
            0xBE82_25C1, // s_or_saveexec_b64 s[2:3], -1
            0x8784_0258, // s_and_b64 s[4:5], s[88:89], s[2:3]
        ];
        w.extend(vop3(0x101, 0, [128, V0 + 10, 4]));
        w.extend(wave64_butterfly(0x1c, 0x3800_0000, 0, 1));
        w.extend(vop3(0x360, 6, [V0, 128 + 32, 0]));
        w.extend(vop2(0x1c, 0, 6, V0));
        w.extend(vop3(0x360, 8, [V0, 128, 0]));
        w.extend(vop3(0x101, 2, [193, V0 + 11, second_cond]));
        w.extend(wave64_butterfly(0x1b, 0x3600_0000, 2, 3));
        w.extend(vop3(0x360, 7, [V0 + 2, 128 + 32, 0]));
        w.extend(vop2(0x1b, 2, 7, V0 + 2));
        w.extend(vop3(0x360, 9, [V0 + 2, 128, 0]));
        w.extend([0xBEFE_0402, 0xBF81_0000]);
        wave64_module(&w)
    };
    let m_split = build_pair(4);
    assert_eq!(count(&m_split, Op::GroupNonUniformBitwiseOr), 1);
    assert_eq!(count(&m_split, Op::GroupNonUniformBitwiseAnd), 1);
    assert_eq!(count(&m_split, Op::ControlBarrier), 2);
    let m_batched = build_pair(2);
    assert_eq!(count(&m_batched, Op::GroupNonUniformBitwiseOr), 1);
    assert_eq!(count(&m_batched, Op::GroupNonUniformBitwiseAnd), 1);
    assert_eq!(count(&m_batched, Op::ControlBarrier), 1);
}

#[test]
fn non_sgpr_or_clobbered_and_masks_are_not_reductions() {
    use super::tests_valu::{V0, vop3};
    let mut words = vec![
        0xBED8_037E, // s_mov_b32 s88, exec_lo
        0xBED9_037E, // s_mov_b32 s89, exec_lo
        0xBE82_3DC1, // s_or_saveexec_b32 s2, -1
        0x8703_FF02, 0x0000_FFFF, // s_and_b32 s3, s2, lit(0x0000ffff) (literal disallowed)
    ];
    words.extend(vop3(0x101, 0, [128, V0 + 10, 3]));
    words.extend(wave64_butterfly(0x1c, 0x3800_0000, 0, 1));
    words.extend(vop3(0x360, 4, [V0, 128, 0]));
    words.push(0xBEFE_0302);

    words.extend([0xBE82_3DC1, 0x8703_5958]); // s_and_b32 s3, s88, s89 (not derived from s2)
    words.extend(vop3(0x101, 0, [193, V0 + 10, 3]));
    words.extend(wave64_butterfly(0x1b, 0x3600_0000, 0, 1));
    words.extend(vop3(0x360, 4, [V0, 128, 0]));
    words.push(0xBEFE_0302);

    words.extend([0xBE82_3DC1, 0x8703_0258]); // s_and_b32 s3, s88, s2
    words.extend(vop3(0x101, 0, [128, V0 + 10, 3]));
    words.extend(wave64_butterfly(0x1c, 0x3800_0000, 0, 1));
    words.extend(vop3(0x360, 3, [V0, 128, 0])); // clobbers s3!
    words.extend(vop3(0x101, 2, [193, V0 + 11, 3])); // reuses clobbered s3
    words.extend(wave64_butterfly(0x1b, 0x3600_0000, 2, 4));
    words.extend(vop3(0x360, 5, [V0 + 2, 128, 0]));
    words.extend([0xBEFE_0302, 0xBF81_0000]);
    let module = wave32_module(&words);
    assert_eq!(count(&module, Op::GroupNonUniformBitwiseOr), 0);
    assert_eq!(count(&module, Op::GroupNonUniformBitwiseAnd), 0);
}

