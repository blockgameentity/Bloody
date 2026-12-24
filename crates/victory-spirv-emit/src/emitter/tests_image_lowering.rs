//! Image-lowering fixes taken from the vodka audit (`image_cs_grad.rs`): quad gradients for a
//! compute program's implicit sample, the `a16` bias half, the cube face coordinate.

use victory_shader::native::HwStage;
use victory_spirv::ops::Op;
use victory_spirv::parse::{Instruction, parse};

use super::tests::count;
use super::tests_image_sample::{mimg_dim, translate_stage};

const SAMPLE: u8 = 0x20;
const SAMPLE_B: u8 = 0x25;
const SAMPLE_LZ: u8 = 0x27;
const DIM_2D: u8 = 1;
const DIM_CUBE: u8 = 3;

fn explicit<'a>(insts: &'a [Instruction<'a>]) -> Vec<&'a Instruction<'a>> {
    insts.iter().filter(|i| i.op == Op::ImageSampleExplicitLod as u32).collect()
}

fn unpacks(module: &[u8]) -> usize {
    parse(module)
        .expect("valid module")
        .iter()
        .filter(|i| i.op == Op::ExtInst as u32 && i.operands.get(3) == Some(&62))
        .count()
}

#[test]
fn a_compute_implicit_sample_takes_gradients_from_the_quad() {
    for (op, name) in [(SAMPLE, "image_sample"), (SAMPLE_B, "image_sample_b")] {
        let body = mimg_dim(DIM_2D, op, 10, 0, 0xF, false, false);
        let (module, _) = translate_stage(HwStage::Cs, &body);
        let insts = parse(&module).expect("valid module");
        let s = explicit(&insts);
        assert_eq!(s.len(), 1, "{name}");
        // operands: [ty, res, sampled, coord, mask, ddx, ddy]
        assert_eq!(s[0].operands[4], 0x4, "{name}: Grad, not Lod 0");
        // Lanes 0, 1 and 2 of the quad.
        assert_eq!(count(&module, Op::GroupNonUniformQuadBroadcast), 3, "{name}");
    }
}

#[test]
fn a_pixel_implicit_sample_keeps_hardware_derivatives() {
    let body = mimg_dim(DIM_2D, SAMPLE, 10, 0, 0xF, false, false);
    let (module, _) = translate_stage(HwStage::Ps, &body);
    assert_eq!(count(&module, Op::ImageSampleImplicitLod), 1);
    assert_eq!(count(&module, Op::GroupNonUniformQuadBroadcast), 0);
}

#[test]
fn an_explicit_level_in_compute_needs_no_quad() {
    let body = mimg_dim(DIM_2D, SAMPLE_LZ, 10, 0, 0xF, false, false);
    let (module, _) = translate_stage(HwStage::Cs, &body);
    assert_eq!(count(&module, Op::GroupNonUniformQuadBroadcast), 0);
}

#[test]
fn victory_cs_sample_grad_0_reads_level_zero() {
    // SAFETY: nextest runs one test per process; read once by `image_cs_grad::on`.
    unsafe { std::env::set_var("VICTORY_CS_SAMPLE_GRAD", "0") };
    let body = mimg_dim(DIM_2D, SAMPLE, 10, 0, 0xF, false, false);
    let (module, _) = translate_stage(HwStage::Cs, &body);
    let insts = parse(&module).expect("valid module");
    assert_eq!(explicit(&insts)[0].operands[4], 0x2, "Lod");
    assert_eq!(count(&module, Op::GroupNonUniformQuadBroadcast), 0);
}

#[test]
fn an_a16_bias_is_the_low_half_of_its_whole_dword() {
    // image_sample_b a16: [bias, (u, v) packed]: one unpack for the coordinates, one for the bias.
    let body = mimg_dim(DIM_2D, SAMPLE_B, 10, 0, 0xF, true, false);
    let (module, _) = translate_stage(HwStage::Ps, &body);
    assert_eq!(unpacks(&module), 2);
}

#[test]
fn victory_a16_bias_0_reads_the_whole_dword() {
    // SAFETY: one test per process; read once by `a16_bias_on`.
    unsafe { std::env::set_var("VICTORY_A16_BIAS", "0") };
    let body = mimg_dim(DIM_2D, SAMPLE_B, 10, 0, 0xF, true, false);
    let (module, _) = translate_stage(HwStage::Ps, &body);
    assert_eq!(unpacks(&module), 1);
}

#[test]
fn a_cube_sample_moves_its_face_coordinates_from_1_2_to_0_1() {
    let body = mimg_dim(DIM_CUBE, SAMPLE_LZ, 10, 0, 0x7, false, false);
    let (module, _) = translate_stage(HwStage::Ps, &body);
    // The layer arithmetic's one subtraction, plus `s - 1` and `t - 1`.
    assert_eq!(count(&module, Op::FSub), 3);
}

const SAMPLE_C_LZ: u8 = 0x2f;

#[test]
fn a_shadow_sample_without_a_comparison_sampler_compares_a_gathered_footprint() {
    super::switch::off_in_this_test("VICTORY_SAMPLER_STATE");
    for stage in [HwStage::Ps, HwStage::Cs] {
        let body = mimg_dim(DIM_2D, SAMPLE_C_LZ, 10, 0, 0x1, false, false);
        let (module, _) = translate_stage(stage, &body);
        assert_eq!(count(&module, Op::ImageGather), 1, "{stage:?}");
        assert_eq!(count(&module, Op::ImageSampleExplicitLod), 0, "{stage:?}");
        assert_eq!(count(&module, Op::ImageSampleDrefExplicitLod), 0, "{stage:?}");
        // Four texels compared by the S#'s function, the footprint's size asked once.
        // (`<=` in the old select chain, `<` of the lt/eq/gt mask form.)
        let less = count(&module, Op::FOrdLessThanEqual) + count(&module, Op::FOrdLessThan);
        assert!(less >= 4, "{stage:?}");
        assert_eq!(count(&module, Op::ImageQuerySizeLod), 1, "{stage:?}");
    }
}

#[test]
fn victory_sample_c_pcf_0_keeps_the_depth_sample() {
    // SAFETY: one test per process; read once by `pcf::on`.
    unsafe { std::env::set_var("VICTORY_SAMPLE_C_PCF", "0") };
    let body = mimg_dim(DIM_2D, SAMPLE_C_LZ, 10, 0, 0x1, false, false);
    let (module, _) = translate_stage(HwStage::Ps, &body);
    assert_eq!(count(&module, Op::ImageGather), 0);
    assert_eq!(count(&module, Op::ImageSampleExplicitLod), 1);
}

#[test]
fn victory_cube_face_coord_0_keeps_the_coordinates() {
    // SAFETY: one test per process; read once by `cube_face_on`.
    unsafe { std::env::set_var("VICTORY_CUBE_FACE_COORD", "0") };
    let body = mimg_dim(DIM_CUBE, SAMPLE_LZ, 10, 0, 0x7, false, false);
    let (module, _) = translate_stage(HwStage::Ps, &body);
    assert_eq!(count(&module, Op::FSub), 1);
}

/// Two image aliases (plain 2D and 2D-array) each gather their own footprint, and the compare and
/// blend tail runs once on the merged texels (`pcf_share`).
#[test]
fn a_two_armed_shadow_sample_shares_its_compare_and_blend_tail() {
    super::switch::off_in_this_test("VICTORY_SAMPLER_STATE");
    // SAFETY: one test per process; read once by `image_ext::array_as_2d`.
    unsafe { std::env::set_var("VICTORY_ARRAY_AS_2D", "1") };
    for (stage, d16) in [(HwStage::Ps, false), (HwStage::Cs, false), (HwStage::Cs, true)] {
        let body = mimg_dim(DIM_2D, SAMPLE_C_LZ, 10, 0, 0x1, false, d16);
        let (module, _) = translate_stage(stage, &body);
        assert_eq!(count(&module, Op::ImageGather), 2, "{stage:?} one footprint per alias");
        assert_eq!(count(&module, Op::ImageQuerySizeLod), 2, "{stage:?}");
        let less = count(&module, Op::FOrdLessThanEqual) + count(&module, Op::FOrdLessThan);
        assert_eq!(less, 4, "{stage:?} the compare of four texels, once");
    }
}

#[test]
fn victory_pcf_shared_tail_0_repeats_the_tail_in_each_arm() {
    // SAFETY: one test per process; read once by `pcf_share::on`.
    unsafe { std::env::set_var("VICTORY_ARRAY_AS_2D", "1") };
    unsafe { std::env::set_var("VICTORY_PCF_SHARED_TAIL", "0") };
    let body = mimg_dim(DIM_2D, SAMPLE_C_LZ, 10, 0, 0x1, false, false);
    let (module, _) = translate_stage(HwStage::Cs, &body);
    assert_eq!(count(&module, Op::ImageGather), 2);
    let less = count(&module, Op::FOrdLessThanEqual) + count(&module, Op::FOrdLessThan);
    assert_eq!(less, 8, "the compare of four texels in both arms");
}
