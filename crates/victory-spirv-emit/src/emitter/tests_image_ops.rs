//! MIMG ops that used to fall into the sample path: `image_atomic_*`
//! (`image_atomic.rs`) and `image_get_lod` (`image_lod.rs`), in the operand
//! shapes the title uses (2D `umin`/`or`, 3D `umax`, the 64-bit 2D `umax`,
//! `image_get_lod` with `dmask` 0x1).

use victory_shader::native::HwStage;
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

use super::tests::count;
use super::tests_image_sample::{mimg_dim, translate_stage};

const ATOMIC_CMPSWAP: u8 = 0x10;
const ATOMIC_UMIN: u8 = 0x15;
const ATOMIC_UMAX: u8 = 0x17;
const ATOMIC_OR: u8 = 0x19;
const ATOMIC_INC: u8 = 0x1b;
const GET_LOD: u8 = 0x60;

/// SPIR-V `ImageFormat` `R32ui`.
const R32UI: u32 = 33;

/// `mimg_dim` with `unorm` (as the title's atomics carry) and `glc`.
fn atomic(dim: u8, op: u8, vdata: u8, dmask: u8, glc: bool) -> [u32; 2] {
    let [w0, w1] = mimg_dim(dim, op, vdata, 0, dmask, false, false);
    [w0 | 1 << 12 | u32::from(glc) << 13, w1]
}

fn samples(module: &[u8]) -> usize {
    count(module, Op::ImageSampleExplicitLod) + count(module, Op::ImageSampleImplicitLod)
}

/// Whether the module declares a storage `OpTypeImage` of format `R32ui`.
fn has_r32ui_storage(module: &[u8]) -> bool {
    parse(module).expect("parses").iter().any(|i| {
        // OpTypeImage %res %sampled dim depth arrayed ms sampled format
        i.op == Op::TypeImage as u32 && i.operands.get(6) == Some(&2) && i.operands.get(7) == Some(&R32UI)
    })
}

#[test]
fn a_2d_umin_and_or_are_texel_atomics_not_samples() {
    for (op, spirv) in [(ATOMIC_UMIN, Op::AtomicUMin), (ATOMIC_OR, Op::AtomicOr)] {
        // image_atomic_umin v4, v[0:1], s[8:15] dmask:0x1 unorm dim:2D
        let body = atomic(1, op, 4, 0x1, false);
        let (module, _) = translate_stage(HwStage::Ps, &body);
        assert_eq!(count(&module, Op::ImageTexelPointer), 1);
        assert_eq!(count(&module, spirv), 1);
        assert_eq!(samples(&module), 0, "an atomic is not a sample");
        assert!(has_r32ui_storage(&module), "the atomic's image type names R32ui");
    }
}

#[test]
fn a_3d_umax_in_compute_is_a_texel_atomic() {
    let body = atomic(2, ATOMIC_UMAX, 4, 0x1, false);
    let (module, _) = translate_stage(HwStage::Cs, &body);
    assert_eq!(count(&module, Op::ImageTexelPointer), 1);
    assert_eq!(count(&module, Op::AtomicUMax), 1);
    assert_eq!(samples(&module), 0);
}

#[test]
fn a_32_bit_cmpswap_returns_the_old_value() {
    // image_atomic_cmpswap v[4:5], v[0:2], s[8:15] dmask:0x3 glc dim:3D (the title's only one).
    let body = atomic(2, ATOMIC_CMPSWAP, 4, 0x3, true);
    let (module, _) = translate_stage(HwStage::Cs, &body);
    assert_eq!(count(&module, Op::AtomicCompareExchange), 1);
    assert_eq!(samples(&module), 0);
}

#[test]
fn a_64_bit_umax_is_skipped_not_sampled() {
    // image_atomic_umax v[4:5], v[0:1], s[8:15] dmask:0x3 dim:2D: 64 bits, no R64 view.
    let body = atomic(1, ATOMIC_UMAX, 4, 0x3, false);
    let (module, _) = translate_stage(HwStage::Ps, &body);
    assert_eq!(count(&module, Op::AtomicUMax), 0);
    assert_eq!(samples(&module), 0);
    assert_eq!(count(&module, Op::ImageTexelPointer), 0);
}

#[test]
fn the_wrapping_increment_is_refused() {
    // No SPIR-V atomic is its rule (`old >= src ? 0 : old + 1`); none in the title.
    let body = atomic(1, ATOMIC_INC, 4, 0x1, false);
    assert!(std::panic::catch_unwind(|| translate_stage(HwStage::Cs, &body)).is_err());
}

#[test]
fn get_lod_is_a_lod_query() {
    for dmask in [0x1u8, 0x2, 0x3] {
        // image_get_lod v10, v[0:1], s[8:15], s[16:19] dmask:<dmask> dim:2D
        let body = mimg_dim(1, GET_LOD, 10, 0, dmask, false, false);
        let (module, _) = translate_stage(HwStage::Ps, &body);
        assert_eq!(count(&module, Op::ImageQueryLod), 1, "dmask {dmask:#x}");
        assert_eq!(samples(&module), 0, "the LOD is not a texel");
    }
    // A 3D view's query and a cube's (a layered 2D view, the face is not a coordinate) validate.
    for dim in [2u8, 3] {
        let body = mimg_dim(dim, GET_LOD, 10, 0, 0x1, false, false);
        let (module, _) = translate_stage(HwStage::Ps, &body);
        assert!(count(&module, Op::ImageQueryLod) >= 1, "dim {dim}");
    }
}

#[test]
fn get_lod_outside_a_pixel_shader_reads_zero() {
    let body = mimg_dim(1, GET_LOD, 10, 0, 0x1, false, false);
    let (module, _) = translate_stage(HwStage::Cs, &body);
    assert_eq!(count(&module, Op::ImageQueryLod), 0);
    assert_eq!(samples(&module), 0);
}

#[test]
fn victory_image_atomic_0_and_image_lod_0_keep_the_old_path() {
    // SAFETY: nextest runs one test per process; both are read once.
    unsafe {
        std::env::set_var("VICTORY_IMAGE_ATOMIC", "0");
        std::env::set_var("VICTORY_IMAGE_LOD", "0");
    }
    let (module, _) = translate_stage(HwStage::Ps, &atomic(1, ATOMIC_UMIN, 4, 0x1, false));
    assert_eq!(count(&module, Op::AtomicUMin), 0);
    assert_eq!(samples(&module), 1);
    let (module, _) = translate_stage(HwStage::Ps, &mimg_dim(1, GET_LOD, 10, 0, 0x1, false, false));
    assert_eq!(count(&module, Op::ImageQueryLod), 0);
    assert_eq!(samples(&module), 1);
}
