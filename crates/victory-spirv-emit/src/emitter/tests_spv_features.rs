//! `MaximallyReconvergesKHR`, quad control and the compute derivative group
//! (`victory_shader::spv_features`, `crate::spv_features`): declared only where the device
//! offers them and the body needs them; a device that offers nothing gets today's module.

use victory_shader::native::HwStage;
use victory_shader::spv_features::{self, support};
use victory_spirv::ops::{Capability, ExecutionMode, Op};
use victory_spirv::parse::parse;

use super::tests_image_sample::{mimg_dim, translate_stage};

const IMAGE_SAMPLE: u8 = 0x20;
const IMAGE_SAMPLE_L: u8 = 0x24;

fn modes(module: &[u8]) -> Vec<u32> {
    let insts = parse(module).expect("valid module");
    insts.iter().filter(|i| i.op == Op::ExecutionMode as u32).map(|i| i.operands[1]).collect()
}

fn has_cap(module: &[u8], cap: Capability) -> bool {
    parse(module).expect("valid module").iter().any(|i| i.op == Op::Capability as u32 && i.operands[..] == [cap as u32])
}

fn has_ext(module: &[u8], name: &str) -> bool {
    parse(module).expect("valid module").iter().any(|i| {
        i.op == Op::Extension as u32
            && victory_spirv::parse::read_string(&i.operands[..]).as_deref() == Some(name)
    })
}

fn sample(stage: HwStage, op: u8, bits: u32) -> Vec<u8> {
    let body = mimg_dim(1, op, 10, 0, 0xF, false, false);
    spv_features::with_features(bits, || translate_stage(stage, &body).0)
}

#[test]
fn a_pixel_implicit_sample_gets_reconvergence_and_full_quads() {
    let m = sample(HwStage::Ps, IMAGE_SAMPLE, support::NVIDIA_4090);
    let modes = modes(&m);
    for mode in [ExecutionMode::MaximallyReconvergesKHR, ExecutionMode::QuadDerivativesKHR, ExecutionMode::RequireFullQuadsKHR] {
        assert!(modes.contains(&(mode as u32)), "{mode:?} missing from {modes:?}");
    }
    assert!(has_cap(&m, Capability::QuadControlKHR));
    assert!(has_ext(&m, "SPV_KHR_quad_control") && has_ext(&m, "SPV_KHR_maximal_reconvergence"));
    // A pixel program never takes the compute group.
    assert!(!modes.contains(&(ExecutionMode::DerivativeGroupLinearKHR as u32)));
}

#[test]
fn reconvergence_alone_leaves_out_the_quad_modes() {
    let m = sample(HwStage::Ps, IMAGE_SAMPLE, support::STATED | support::MAXIMAL_RECONVERGENCE);
    let modes = modes(&m);
    assert!(modes.contains(&(ExecutionMode::MaximallyReconvergesKHR as u32)));
    assert!(!modes.contains(&(ExecutionMode::QuadDerivativesKHR as u32)));
    assert!(!has_cap(&m, Capability::QuadControlKHR));
}

#[test]
fn a_device_with_none_gets_todays_module() {
    for stage in [HwStage::Ps, HwStage::Cs] {
        let plain = sample(stage, IMAGE_SAMPLE, 0);
        let stated_nothing = sample(stage, IMAGE_SAMPLE, support::STATED);
        assert_eq!(plain, stated_nothing);
        let modes = modes(&plain);
        for mode in [
            ExecutionMode::MaximallyReconvergesKHR,
            ExecutionMode::QuadDerivativesKHR,
            ExecutionMode::RequireFullQuadsKHR,
            ExecutionMode::DerivativeGroupLinearKHR,
        ] {
            assert!(!modes.contains(&(mode as u32)), "{mode:?} declared with no support");
        }
    }
}

#[test]
fn a_compute_implicit_sample_uses_the_linear_group() {
    let m = sample(HwStage::Cs, IMAGE_SAMPLE, support::NVIDIA_4090);
    let insts = parse(&m).expect("valid module");
    assert!(insts.iter().any(|i| i.op == Op::ImageSampleImplicitLod as u32), "real derivatives");
    let modes = modes(&m);
    assert!(modes.contains(&(ExecutionMode::DerivativeGroupLinearKHR as u32)));
    assert!(modes.contains(&(ExecutionMode::MaximallyReconvergesKHR as u32)));
    assert!(has_cap(&m, Capability::ComputeDerivativeGroupLinearKHR));
    assert!(has_ext(&m, "SPV_KHR_compute_shader_derivatives"));
    // Quad control is a fragment-only guarantee.
    assert!(!modes.contains(&(ExecutionMode::RequireFullQuadsKHR as u32)));
}

#[test]
fn a_compute_implicit_sample_without_the_group_stays_at_lod_zero() {
    let m = sample(HwStage::Cs, IMAGE_SAMPLE, support::STATED | support::MAXIMAL_RECONVERGENCE | support::QUAD_CONTROL);
    let insts = parse(&m).expect("valid module");
    assert!(!insts.iter().any(|i| i.op == Op::ImageSampleImplicitLod as u32));
    assert!(!modes(&m).contains(&(ExecutionMode::DerivativeGroupLinearKHR as u32)));
}

#[test]
fn an_explicit_lod_sample_needs_no_group_or_quads() {
    let m = sample(HwStage::Cs, IMAGE_SAMPLE_L, support::NVIDIA_4090);
    let modes = modes(&m);
    assert!(!modes.contains(&(ExecutionMode::DerivativeGroupLinearKHR as u32)));
    assert!(!modes.contains(&(ExecutionMode::MaximallyReconvergesKHR as u32)), "nothing cross-lane or derivative");
}

#[test]
fn the_linear_group_needs_a_multiple_of_four() {
    use crate::spv_features::{compute_derivatives, linear_group_ok};
    assert!(linear_group_ok([64, 1, 1]) && linear_group_ok([8, 8, 1]) && linear_group_ok([2, 2, 1]));
    assert!(!linear_group_ok([1, 1, 1]) && !linear_group_ok([6, 1, 1]) && !linear_group_ok([3, 3, 1]));
    assert!(!compute_derivatives(support::NVIDIA_4090, [3, 1, 1]));
    assert!(compute_derivatives(support::NVIDIA_4090, [64, 1, 1]));
    assert!(!compute_derivatives(support::STATED | support::DERIVATIVES_QUADS, [64, 1, 1]));
}

#[test]
fn a_cross_lane_op_gets_reconvergence_exactly_when_the_body_has_one() {
    // v_readfirstlane_b32 s0, v0
    let body = [0x7E00_0500u32];
    let m = spv_features::with_features(support::NVIDIA_4090, || translate_stage(HwStage::Cs, &body).0);
    let reconverges = modes(&m).contains(&(ExecutionMode::MaximallyReconvergesKHR as u32));
    let cross_lane = parse(&m).expect("valid module").iter().any(|i| (333..=366).contains(&i.op));
    assert_eq!(reconverges, cross_lane);
}

#[test]
fn the_derivative_group_replaces_the_quad_broadcast_gradients_and_they_stay_the_fallback() {
    let broadcasts = |m: &[u8]| parse(m).expect("valid module").iter().filter(|i| i.op == 365).count();
    assert_eq!(broadcasts(&sample(HwStage::Cs, IMAGE_SAMPLE, support::NVIDIA_4090)), 0);
    assert!(broadcasts(&sample(HwStage::Cs, IMAGE_SAMPLE, support::STATED | support::MAXIMAL_RECONVERGENCE)) > 0);
}
