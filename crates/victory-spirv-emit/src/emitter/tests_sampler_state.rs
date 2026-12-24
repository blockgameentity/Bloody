//! `VICTORY_SAMPLER_STATE=1`: an `image_sample*` samples through the sampler
//! its S# names (`sampler_pick`), and `image_sample_c*` compares.

use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::tests::validate;
use super::tests_image_sample::mimg_dim;

const S_ENDPGM: u32 = 0xBF81_0000;

/// Words of `s_mov_b32 s<sdst>, <value>` (an inline 0 or a literal).
fn mov(sdst: u32, value: u32) -> Vec<u32> {
    if value == 0 {
        vec![0xBE80_0380 | sdst << 16]
    } else {
        vec![0xBE80_03FF | sdst << 16, value]
    }
}

fn translate(body: &[u32], sharp: Option<[u32; 4]>) -> crate::driver::Translation {
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0202, // s_load_dwordx8 s[8:15], s[4:5], 0x0
        0xFA00_0000,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    for k in 0..6u32 {
        words.push(0x7E00_0280 + (k << 17) + k); // v_mov_b32 v<k>, <k>
    }
    if let Some(w) = sharp {
        for (k, w) in w.iter().enumerate() {
            words.extend(mov(16 + k as u32, *w));
        }
    }
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 24,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, cb_shader_mask: 0, patches: vec![] },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let _ = ComputeIo { threads: [1, 1, 1], rsrc2: 0 };
    let t = crate::driver::translate_program(&program).expect("shader translates");
    if let Some(error) = validate(&t.spirv) {
        panic!("shader failed spirv-val:\n{error}");
    }
    t
}

fn ops(module: &[u8]) -> Vec<u32> {
    parse(module).expect("valid module").iter().map(|i| i.op).collect()
}

/// One test body: the switch is process-wide, so the cases share a process.
#[test]
fn the_sampler_comes_from_the_s_sharp() {
    // Off: nothing changes (no sampler array, no OpSampledImage, no Dref).
    // SAFETY: this test owns its process (nextest).
    unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", "0") };
    let lz = mimg_dim(1, 0x27, 10, 0, 0xF, false, false);
    let c_lz = mimg_dim(1, 0x2f, 10, 0, 0x1, false, false);
    let off = ops(&translate(&lz, None).spirv);
    assert!(!off.contains(&(Op::TypeSampler as u32)));
    assert!(!off.contains(&(Op::SampledImage as u32)));
    assert!(!off.contains(&(Op::SpecConstant as u32)), "no specialization when off");
    assert!(!translate(&lz, None).spirv.windows(15).any(|w| w == b"victory.sampler"), "no sampler names when off");
    let off_c = ops(&translate(&c_lz, None).spirv);
    assert!(!off_c.contains(&(Op::ImageSampleDrefExplicitLod as u32)), "the compare is skipped when off");

    // SAFETY: this test owns its process (nextest).
    unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", "1") };
    let sharp = [0x92, 0x00c0_0000, 0x1450_0000, 0];
    let on = translate(&lz, Some(sharp));
    let o = ops(&on.spirv);
    assert!(o.contains(&(Op::TypeSampler as u32)));
    assert!(o.contains(&(Op::SampledImage as u32)));
    assert!(o.contains(&(Op::ImageSampleExplicitLod as u32)));
    assert!(!o.contains(&(Op::IMul as u32)), "a literal S# has a constant dense index, no hash");
    // The constant is specialized by the host: one entry naming the canonical words.
    assert!(o.contains(&(Op::SpecConstant as u32)));
    let words: Vec<u32> = on.spirv.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let entries = victory_shader::sampler_spec::entries(&words);
    assert_eq!(entries.len(), 1);
    assert!(!entries[0].compare);
    assert_eq!(entries[0].canonical, victory_shader::sampler_state::canonical(sharp, false));
    let at = victory_shader::sampler_spec::values(&entries)[0].1;
    assert!(at >= victory_shader::sampler_state::DENSE_BASE && at < victory_shader::sampler_state::COMPARE_HALF);
    assert_eq!(on.samplers, vec![sharp], "a literal S# is handed to the host");
    // Set 1, binding 1 carries the array.
    let insts = parse(&on.spirv).unwrap();
    assert!(insts.iter().any(|i| i.op == Op::Decorate as u32
        && i.operands.get(1) == Some(&(victory_spirv::enums::Decoration::Binding as u32))
        && i.operands.get(2) == Some(&1)));

    // A comparison sample compares, with the S#'s function in the key.
    let sharp_c = [0x92 | 3 << 12, 0x00c0_0000, 0x1450_0000, 0];
    let cmp = translate(&c_lz, Some(sharp_c));
    let o = ops(&cmp.spirv);
    assert!(o.contains(&(Op::ImageSampleDrefExplicitLod as u32)));
    // A non-depth image (the stand-in, a colour format) takes the plain
    // sampler and a comparison made in the shader: no Dref on it.
    // Each texel is compared and the results filtered, as the console does: a gather, not one
    // filtered sample.
    assert!(o.contains(&(Op::ImageGather as u32)), "the non-depth fallback gathers the footprint");
    assert!(!o.contains(&(Op::ImageSampleExplicitLod as u32)), "and takes no filtered texel");
    let words_c: Vec<u32> = cmp.spirv.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let ec = victory_shader::sampler_spec::entries(&words_c);
    // The comparison sample and the guard's plain fallback.
    assert_eq!(ec.len(), 2);
    let ci = ec.iter().position(|e| e.compare).expect("a comparison entry");
    assert!(victory_shader::sampler_spec::values(&ec)[ci].1 >= victory_shader::sampler_state::COMPARE_HALF);
    assert_eq!(cmp.samplers, vec![sharp_c]);

    // A sampler that is not a literal (the words come from memory) has no
    // entry for the host, but still picks at run time.
    let unknown = translate(&lz, None);
    assert!(unknown.samplers.is_empty());
    assert!(ops(&unknown.spirv).contains(&(Op::SampledImage as u32)));
    assert!(ops(&unknown.spirv).contains(&(Op::IMul as u32)), "the bucket of a runtime S# is hashed in the shader");
}

/// vodka's CHOSEN_SAMPLERS shape (PS_TexturedDeferred 006267451f43e7de at 0x23c):
/// a scalar branch sets the S#'s first word to 0x92 (clamp) in one arm and 0
/// (wrap) in the other, the sample after the join reads it. Both literals are
/// handed to the host and the index is the one whose words the SGPRs hold.
#[test]
fn a_sampler_the_branch_chose_among_literals_hands_both_to_the_host() {
    // SAFETY: this test owns its process (nextest).
    unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", "1") };
    let mut body = vec![
        0xBF06_8008, // s_cmp_eq_u32 s8, 0
        0xBF85_0003, // s_cbranch_scc1 -> the wrap arm
        0xBE90_03FF, // s_mov_b32 s16, 0x92 (clamp on x, y, z)
        0x92,
        0xBF82_0001, // s_branch -> the join
        0xBE90_0380, // s_mov_b32 s16, 0 (wrap)
    ];
    body.extend(mov(17, 0x00c0_0000));
    body.extend(mov(18, 0x1450_0000));
    body.extend(mov(19, 0));
    body.extend(mimg_dim(1, 0x27, 10, 0, 0xF, false, false));
    let t = translate(&body, None);
    let clamp = [0x92, 0x00c0_0000, 0x1450_0000, 0];
    let wrap = [0, 0x00c0_0000, 0x1450_0000, 0];
    assert!(t.samplers.contains(&clamp) && t.samplers.contains(&wrap), "{:x?}", t.samplers);
    let words: Vec<u32> = t.spirv.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert_eq!(victory_shader::sampler_spec::entries(&words).len(), 2, "one dense index per literal");
    let o = ops(&t.spirv);
    assert!(o.contains(&(Op::Select as u32)), "the index is picked by the words held");
    assert!(o.contains(&(Op::IMul as u32)), "with the run-time hash as the fallback");
}

/// The min/max shadow pyramid's S# (`CS_MinMaxGenerateMipMaps`): word 2 is `s_brev_b32 s18, 40`
/// (0x14000000: point, point mips) and word 1's `s_mov_b32`, word 0 `s_movk_i32`. All four words
/// are constants, so the host is handed the sampler.
#[test]
fn a_sharp_word_built_by_bit_reverse_is_a_literal() {
    // SAFETY: this test owns its process (nextest).
    unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", "1") };
    let mut body = vec![
        0xB010_0092, // s_movk_i32 s16, 0x92
        0xBE91_03FF, 0x00C0_0000, // s_mov_b32 s17, 0x00c00000
        0xBE92_0BA8, // s_brev_b32 s18, 40
        0xBE93_0380, // s_mov_b32 s19, 0
    ];
    body.extend(mimg_dim(1, 0x27, 10, 0, 0xF, false, false));
    let t = translate(&body, None);
    assert_eq!(t.samplers, vec![[0x92, 0x00c0_0000, 0x1400_0000, 0]]);
    assert!(!ops(&t.spirv).contains(&(Op::IMul as u32)), "no run-time hash");
}

/// Without the sampler switch, the pyramid's point S# still reads one texel: the coordinate is
/// moved to the texel centre from the image's size. A bilinear S# is left alone, and so is
/// everything with `VICTORY_POINT_SNAP=0`.
#[test]
fn a_point_sharp_samples_the_texel_centre_under_the_stand_in() {
    // SAFETY: this test owns its process (nextest).
    unsafe { std::env::set_var("VICTORY_SAMPLER_STATE", "0") };
    let lz = mimg_dim(1, 0x27, 10, 0, 0xF, false, false);
    let point = [0x92, 0x00c0_0000, 0x1400_0000, 0];
    let snapped = translate(&lz, Some(point));
    let o = ops(&snapped.spirv);
    assert!(o.contains(&(Op::ImageQuerySizeLod as u32)));
    assert!(o.contains(&(Op::ImageSampleExplicitLod as u32)));
    assert!(snapped.samplers.is_empty(), "no sampler array without the switch");
    let linear = translate(&lz, Some([0x92, 0x00c0_0000, 0x1450_0000, 0]));
    assert!(!ops(&linear.spirv).contains(&(Op::ImageQuerySizeLod as u32)));
    // SAFETY: as above.
    unsafe { std::env::set_var("VICTORY_POINT_SNAP", "0") };
    assert!(!ops(&translate(&lz, Some(point)).spirv).contains(&(Op::ImageQuerySizeLod as u32)));
}

#[test]
fn hw_pcf_drops_gather_fallback_under_sampler_state() {
    // SAFETY: this test owns its process (nextest).
    unsafe {
        std::env::set_var("VICTORY_SAMPLER_STATE", "1");
        std::env::set_var("VICTORY_HW_PCF", "1");
    }
    let c_lz = mimg_dim(1, 0x2f, 10, 0, 0x1, false, false);
    let sharp_c = [0x92 | 3 << 12, 0x00c0_0000, 0x1450_0000, 0];
    let o = ops(&translate(&c_lz, Some(sharp_c)).spirv);
    assert!(o.contains(&(Op::ImageSampleDrefExplicitLod as u32)), "depth arm uses hardware dref");
    assert!(!o.contains(&(Op::ImageGather as u32)), "non-depth fallback drops software gather PCF");
    assert!(!o.contains(&(Op::ImageQuerySizeLod as u32)), "no PCF size query left");
    assert!(o.contains(&(Op::ImageSampleExplicitLod as u32)), "non-depth fallback uses plain sample + compare");
}

#[test]
fn skip_own_bypasses_point_snap_under_sampler_state() {
    // SAFETY: this test owns its process (nextest).
    unsafe {
        std::env::set_var("VICTORY_SAMPLER_STATE", "1");
        std::env::set_var("VICTORY_POINT_SNAP_SKIP_OWN", "1");
    }
    let lz = mimg_dim(1, 0x27, 10, 0, 0xF, false, false);
    let point = [0x92, 0x00c0_0000, 0x1400_0000, 0];
    let o = ops(&translate(&lz, Some(point)).spirv);
    assert!(o.contains(&(Op::ImageSampleExplicitLod as u32)));
    assert!(!o.contains(&(Op::ImageQuerySizeLod as u32)), "skip-own bypasses snapping");
    assert!(!o.contains(&(Op::ImageQueryLevels as u32)));
}

#[test]
fn image_query_cse_skips_levels_for_lz_and_cse_repeats() {
    // SAFETY: this test owns its process (nextest).
    unsafe {
        std::env::set_var("VICTORY_SAMPLER_STATE", "0");
        std::env::remove_var("VICTORY_POINT_SNAP_SKIP_OWN");
        std::env::set_var("VICTORY_IMAGE_QUERY_CSE", "1");
    }
    let mut body = mimg_dim(1, 0x27, 10, 0, 0xF, false, false).to_vec();
    body.extend(mimg_dim(1, 0x27, 10, 0, 0xF, false, false));
    let point = [0x92, 0x00c0_0000, 0x1400_0000, 0];
    let t = translate(&body, Some(point));
    let o = ops(&t.spirv);
    assert!(!o.contains(&(Op::ImageQueryLevels as u32)), "image_sample_lz skips OpImageQueryLevels");
    // Two alias arms (2DArray + 2D) each query once across BOTH repeated samples.
    let size_queries = o.iter().filter(|&&op| op == Op::ImageQuerySizeLod as u32).count();
    assert!(size_queries <= 2, "expected <= 2 OpImageQuerySizeLod (one per alias arm), got {size_queries}");
    let fdivs = o.iter().filter(|&&op| op == Op::FDiv as u32).count();
    assert!(fdivs <= 4, "expected <= 4 OpFDiv (2 axes x 2 alias arms), got {fdivs}");
}

#[test]
fn point_snap_explicit_lod_clamps_before_convert_f_to_s() {
    // SAFETY: this test owns its process (nextest).
    unsafe {
        std::env::set_var("VICTORY_SAMPLER_STATE", "0");
        std::env::remove_var("VICTORY_POINT_SNAP_SKIP_OWN");
        std::env::remove_var("VICTORY_POINT_SNAP");
    }
    let sample_l = mimg_dim(1, 0x24, 10, 0, 0xF, false, false);
    let point = [0x92, 0x00c0_0000, 0x1400_0000, 0];
    let t = translate(&sample_l, Some(point));
    let insts = parse(&t.spirv).expect("parses");
    let first_f_to_s = insts.iter().position(|i| i.op == Op::ConvertFToS as u32).expect("ConvertFToS");
    // GLSL.std.450 NMin = opcode 79.
    let nmin = insts[..first_f_to_s].iter().any(|i| {
        i.op == Op::ExtInst as u32 && i.operands.get(3) == Some(&79)
    });
    assert!(nmin, "LOD must be clamped with NMin before OpConvertFToS");
}
