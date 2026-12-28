//! MIMG `image_gather4*` as `OpImageGather` (`gather.rs`), with the operand
//! shapes of the title's GPU texture compressor (`texturecompression:CS_Compress*`:
//! `image_gather4_lz` / `image_gather4_lz_o` with `dmask` 0x1, 0x2, 0x4).

use victory_shader::native::HwStage;
use victory_spirv::ops::Op;
use victory_spirv::parse::{Instruction, parse};

use super::tests::count;
use super::tests_image_sample::{mimg_dim, translate_stage};

const GATHER4: u8 = 0x40;
const GATHER4_LZ: u8 = 0x47;
const GATHER4_C_LZ: u8 = 0x4f;
const GATHER4_LZ_O: u8 = 0x57;

fn gathers<'a>(insts: &'a [Instruction<'a>]) -> Vec<&'a Instruction<'a>> {
    insts.iter().filter(|i| i.op == Op::ImageGather as u32).collect()
}

/// The value of the `OpConstant` with result `id`.
fn constant(insts: &[Instruction<'_>], id: u32) -> Option<u32> {
    insts
        .iter()
        .find(|i| i.op == Op::Constant as u32 && i.operands.get(1) == Some(&id))
        .and_then(|i| i.operands.get(2).copied())
}

fn samples(module: &[u8]) -> usize {
    count(module, Op::ImageSampleExplicitLod) + count(module, Op::ImageSampleImplicitLod)
}

#[test]
fn a_gather_reads_the_dmask_component_of_four_texels() {
    for (dmask, component) in [(0x1u8, 0u32), (0x2, 1), (0x4, 2), (0x8, 3)] {
        // image_gather4_lz v[10:13], v[1:2], s[8:15], s[16:19] dmask:<dmask> dim:2D
        let body = mimg_dim(1, GATHER4_LZ, 10, 1, dmask, false, false);
        let (module, _) = translate_stage(HwStage::Cs, &body);
        let insts = parse(&module).expect("valid module");
        let g = gathers(&insts);
        assert_eq!(g.len(), 1, "dmask {dmask:#x}");
        // operands: [ty, res, sampled, coordinate, component]
        assert_eq!(constant(&insts, g[0].operands[4]), Some(component), "dmask {dmask:#x}");
        assert_eq!(samples(&module), 0, "a gather is not a sample");
        // No offset: no size query.
        assert_eq!(count(&module, Op::ImageQuerySizeLod), 0);
    }
}

#[test]
fn a_gather_with_an_offset_moves_its_coordinate_by_texels() {
    super::switch::off_in_this_test("VICTORY_GUARD_COALESCE");
    // Its fold evaluates the test's constant offset word, and the shifts counted below with it.
    super::switch::off_in_this_test("VICTORY_RESOLVE_SPECULATE");
    super::switch::off_in_this_test("VICTORY_COMPUTE_SLIM");
    super::switch::off_in_this_test("VICTORY_CULL_MESH_SLIM");
    // image_gather4_lz_o v[10:13], v[0:2], s[8:15], s[16:19] dmask:0x4 dim:2D: offset in v0.
    let body = mimg_dim(1, GATHER4_LZ_O, 10, 0, 0x4, false, false);
    let (module, _) = translate_stage(HwStage::Cs, &body);
    let insts = parse(&module).expect("valid module");
    assert_eq!(gathers(&insts).len(), 1);
    assert_eq!(samples(&module), 0);
    // The base level's size, the two signed 6-bit fields, one step per axis.
    assert_eq!(count(&module, Op::ImageQuerySizeLod), 1);
    assert_eq!(count(&module, Op::ShiftRightArithmetic), 2);
    assert!(count(&module, Op::FAdd) >= 2);
}

#[test]
fn a_comparison_gather_compares_each_texel() {
    // image_gather4_c_lz v[10:13], v[0:2], s[8:15], s[16:19] dmask:0x1 dim:2D: z_compare in v0.
    let body = mimg_dim(1, GATHER4_C_LZ, 10, 0, 0x1, false, false);
    let (module, _) = translate_stage(HwStage::Ps, &body);
    let insts = parse(&module).expect("valid module");
    let g = gathers(&insts);
    assert_eq!(g.len(), 1);
    // The depth is gathered (component 0), then compared four times by the S#'s function.
    assert_eq!(constant(&insts, g[0].operands[4]), Some(0));
    assert_eq!(count(&module, Op::FOrdLessThan), 4);
    assert_eq!(samples(&module), 0);
}

#[test]
fn a_pixel_shader_gather_and_a_d16_gather_validate() {
    let body = mimg_dim(1, GATHER4, 10, 1, 0x2, false, false);
    let (module, _) = translate_stage(HwStage::Ps, &body);
    assert_eq!(count(&module, Op::ImageGather), 1);
    let body = mimg_dim(1, GATHER4_LZ, 10, 1, 0x1, false, true);
    let (module, _) = translate_stage(HwStage::Cs, &body);
    assert_eq!(count(&module, Op::ImageGather), 1);
}

#[test]
fn a_gather_of_a_3d_view_keeps_the_sample_path() {
    // Vulkan has no gather of a 3D image (neither has RDNA2); the old path stays.
    let body = mimg_dim(2, GATHER4_LZ, 10, 1, 0x1, false, false);
    let (module, _) = translate_stage(HwStage::Cs, &body);
    assert_eq!(count(&module, Op::ImageGather), 0);
}

#[test]
fn victory_gather_0_keeps_the_old_sample_path() {
    // SAFETY: nextest runs one test per process; read once by `gather::on`.
    unsafe { std::env::set_var("VICTORY_GATHER", "0") };
    let body = mimg_dim(1, GATHER4_LZ_O, 10, 0, 0x4, false, false);
    let (module, _) = translate_stage(HwStage::Cs, &body);
    assert_eq!(count(&module, Op::ImageGather), 0);
    assert_eq!(samples(&module), 1);
}

const GATHER4_L: u8 = 0x44;
const GATHER4_L_O: u8 = 0x54;

#[test]
fn a_gather_at_a_named_level_fetches_four_texels_of_that_level() {
    super::switch::off_in_this_test("VICTORY_GUARD_COALESCE");
    // Its fold evaluates the test's constant offset word, and the shifts counted below with it.
    super::switch::off_in_this_test("VICTORY_RESOLVE_SPECULATE");
    super::switch::off_in_this_test("VICTORY_COMPUTE_SLIM");
    super::switch::off_in_this_test("VICTORY_CULL_MESH_SLIM");
    // image_gather4_l v[10:13], v[0:2], ... dmask:0x1: u, v, level (`_o`: the offset word first).
    for (op, offset) in [(GATHER4_L, false), (GATHER4_L_O, true)] {
        let body = mimg_dim(1, op, 10, 0, 0x1, false, false);
        let (module, _) = translate_stage(HwStage::Cs, &body);
        assert_eq!(count(&module, Op::ImageGather), 0, "no base-level gather (offset {offset})");
        assert_eq!(count(&module, Op::ImageFetch), 4);
        assert_eq!(count(&module, Op::ImageQueryLevels), 1);
        assert_eq!(samples(&module), 0);
        // The offset's two signed 6-bit fields are decoded only with `_o`.
        assert_eq!(count(&module, Op::ShiftRightArithmetic), if offset { 2 } else { 0 });
    }
}

#[test]
fn a_gather_lz_still_reads_the_base_level_with_op_image_gather() {
    let body = mimg_dim(1, GATHER4_LZ, 10, 1, 0x1, false, false);
    let (module, _) = translate_stage(HwStage::Cs, &body);
    assert_eq!(count(&module, Op::ImageGather), 1);
    assert_eq!(count(&module, Op::ImageFetch), 0);
}

#[test]
fn victory_gather_level_0_keeps_the_base_level_gather() {
    // SAFETY: nextest runs one test per process; read once by `gather_level::on`.
    unsafe { std::env::set_var("VICTORY_GATHER_LEVEL", "0") };
    let body = mimg_dim(1, GATHER4_L, 10, 0, 0x1, false, false);
    let (module, _) = translate_stage(HwStage::Cs, &body);
    assert_eq!(count(&module, Op::ImageGather), 1);
    assert_eq!(count(&module, Op::ImageFetch), 0);
}
