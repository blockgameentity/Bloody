//! LOD operands shared by ordinary and comparison samples. SPIR-V permits MinLod on
//! implicit samples and on explicit Grad, never alongside an explicit Lod.
use victory_spirv::Id;
use victory_spirv::builder::{Builder, ImageOperands};
use victory_spirv::ops::Capability;

use super::Emitter;

const BIAS: u32 = 1;
const LOD: u32 = 2;
const GRAD: u32 = 4;
const MIN_LOD: u32 = 0x80;

pub(super) fn supported() -> bool {
    use victory_shader::spv_features::{features, support};
    features() & support::MIN_LOD != 0
}

#[derive(Clone, Copy)]
pub(in crate::emitter) struct SampleLod {
    pub(super) grad: Option<(Id, Id)>,
    pub(super) explicit_lod: Option<Id>,
    pub(super) bias: Option<Id>,
    pub(super) min_lod: Option<Id>,
}

impl Emitter<'_> {
    pub(super) fn emit_sample_with(
        &mut self,
        b: &mut Builder,
        sampled: Id,
        coordinate: Id,
        lod: SampleLod,
        dref: Option<Id>,
    ) -> Id {
        let implicit = self.stage() == crate::module::Stage::Pixel || self.compute_derivs;
        let mut ids = [sampled; 3];
        let (explicit, mut mask, mut count) = if let Some((dx, dy)) = lod.grad {
            ids[..2].copy_from_slice(&[dx, dy]);
            (true, GRAD, 2)
        } else if let Some(level) = lod.explicit_lod {
            ids[0] = level;
            (true, LOD, 1)
        } else if !implicit {
            let zero = b.constant_f32(0.0);
            ids[0] = match lod.min_lod {
                Some(min) => self.glsl(b, self.types.f32_, super::Glsl::NMax, &[zero, min]),
                None => zero,
            };
            (true, LOD, 1)
        } else if let Some(bias) = lod.bias {
            ids[0] = bias;
            (false, BIAS, 1)
        } else {
            (false, 0, 0)
        };
        if let Some(min) = lod.min_lod && mask != LOD {
            b.capability(Capability::MinLod);
            ids[count] = min;
            count += 1;
            mask |= MIN_LOD;
        }
        let ops = if mask == 0 { ImageOperands::None } else { ImageOperands::Some(mask, &ids[..count]) };
        let f4 = self.types.f32_4;
        if let Some(reference) = dref {
            let f = self.types.f32_;
            let r = if explicit {
                b.image_sample_dref_explicit_lod(f, sampled, coordinate, reference, ops)
            } else {
                b.image_sample_dref_implicit_lod(f, sampled, coordinate, reference, ops)
            };
            b.composite_construct(f4, &[r, r, r, r])
        } else if explicit {
            b.image_sample_explicit_lod(f4, sampled, coordinate, ops)
        } else {
            b.image_sample_implicit_lod(f4, sampled, coordinate, ops)
        }
    }
}

/// The GFX10 offset dword has one signed six-bit texel displacement per
/// spatial axis. Keep the coordinate (and therefore the derivatives) intact.
/// The portable Vulkan ConstOffset range is -8..=7, and excludes the array layer.
pub(super) fn const_offset(b: &mut Builder, word: u32, dim: super::ImageDim) -> Option<Id> {
    use super::ImageDim::*;
    let n = match dim {
        OneD | OneDArray => 1,
        TwoD | TwoDArray => 2,
        ThreeD => 3,
        Ms | MsArray => return None,
    };
    let mut axes = [0; 3];
    for (axis, value) in axes[..n].iter_mut().enumerate() {
        *value = ((word >> (8 * axis)) << 26) as i32 >> 26;
        if !(-8..=7).contains(value) {
            return None;
        }
    }
    if axes == [0; 3] { return None; }
    if n == 1 { return Some(b.constant_i32(axes[0])); }
    let parts = axes.map(|value| b.constant_i32(value));
    let scalar = b.int(32, true);
    let ty = b.vector(scalar, n as u32);
    Some(b.constant_composite(ty, &parts[..n]))
}
