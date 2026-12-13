//! `MaximallyReconvergesKHR`, `QuadDerivativesKHR` / `RequireFullQuadsKHR` and the compute
//! derivative group, declared on the entry point when the device offers them and the module
//! needs them (`victory_shader::spv_features` has the why and the switches).
//!
//! Only modules that need a guarantee get it: reconvergence for a module with a cross-lane
//! (`OpGroupNonUniform*`) or derivative instruction, full quads for a pixel module with a
//! derivative or quad instruction, a derivative group for a compute module whose body samples
//! with an implicit LOD. Every other module is word for word what it was.

use victory_shader::spv_features::support;
use victory_spirv::builder::Builder;
use victory_spirv::module::{Id, Section};
use victory_spirv::ops::{Capability, ExecutionMode};

use crate::module::Stage;

/// `OpImageSampleImplicitLod` .. `OpImageSampleProjDrefImplicitLod`, `OpImageQueryLod`, `OpDPdx` .. `OpFwidthCoarse`.
fn is_derivative(op: u32) -> bool {
    matches!(op, 87 | 89 | 91 | 93 | 105 | 207..=215 | 305 | 307 | 309 | 311)
}

/// `OpGroupNonUniform*` (333..=366), the KHR quad all/any, the older subgroup ballot/vote ops.
fn is_cross_lane(op: u32) -> bool {
    matches!(op, 334..=366 | 4421..=4432 | 5110 | 5111)
}

/// `OpGroupNonUniformQuadBroadcast` / `QuadSwap` and the KHR quad all/any.
fn is_quad(op: u32) -> bool {
    matches!(op, 365 | 366 | 5110 | 5111)
}

/// What the entry point's body does that a guarantee is about.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Needs {
    pub derivatives: bool,
    pub cross_lane: bool,
    pub quad: bool,
}

/// Scans the function section's instruction stream.
pub fn scan(b: &Builder) -> Needs {
    let words = b.module.section(Section::Function);
    let mut needs = Needs::default();
    let mut at = 0;
    while at < words.len() {
        let op = words[at] & 0xffff;
        needs.derivatives |= is_derivative(op);
        needs.cross_lane |= is_cross_lane(op);
        needs.quad |= is_quad(op);
        at += ((words[at] >> 16) as usize).max(1);
    }
    needs
}

/// A compute workgroup can use `DerivativeGroupLinearKHR` when its size is a multiple of four.
pub fn linear_group_ok(local_size: [u32; 3]) -> bool {
    local_size.iter().map(|&n| u64::from(n)).product::<u64>() % 4 == 0
}

/// Declares what `bits` (the device's features) and the body's `needs` call for.
/// `compute` is a `GLCompute` entry point (a mesh program made as compute included).
pub fn declare(b: &mut Builder, entry: Id, stage: Stage, compute: bool, local_size: [u32; 3], bits: u32) {
    if bits & !support::STATED == 0 {
        return;
    }
    let needs = scan(b);
    let reconverge = bits & support::MAXIMAL_RECONVERGENCE != 0
        && (needs.cross_lane || needs.derivatives)
        && (compute || stage == Stage::Pixel || stage == Stage::Vertex);
    let full_quads = bits & support::QUAD_CONTROL != 0 && stage == Stage::Pixel && (needs.derivatives || needs.quad);
    let group = compute
        && needs.derivatives
        && bits & support::DERIVATIVES_LINEAR != 0
        && linear_group_ok(local_size);
    if reconverge || full_quads {
        b.extension("SPV_KHR_maximal_reconvergence");
        b.execution_mode(entry, ExecutionMode::MaximallyReconvergesKHR, &[]);
    }
    if full_quads {
        b.capability(Capability::QuadControlKHR);
        b.extension("SPV_KHR_quad_control");
        b.execution_mode(entry, ExecutionMode::QuadDerivativesKHR, &[]);
        b.execution_mode(entry, ExecutionMode::RequireFullQuadsKHR, &[]);
    }
    if group {
        b.capability(Capability::ComputeDerivativeGroupLinearKHR);
        b.extension("SPV_KHR_compute_shader_derivatives");
        b.execution_mode(entry, ExecutionMode::DerivativeGroupLinearKHR, &[]);
    }
}

/// Whether the emitter may sample with an implicit LOD in this compute program: the device has
/// the linear derivative group and the workgroup fits it.
pub fn compute_derivatives(bits: u32, local_size: [u32; 3]) -> bool {
    bits & support::DERIVATIVES_LINEAR != 0 && linear_group_ok(local_size)
}
