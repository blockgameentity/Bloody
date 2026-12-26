//! MIMG `image_get_lod`: the level of detail a sample at the coordinate would use.
//!
//! RDNA2 returns two floats, picked by `dmask`: the LOD clamped by the
//! resource and sampler (D3D `CalculateLevelOfDetail`) and the raw one
//! (`CalculateLevelOfDetailUnclamped`). That is `OpImageQueryLod`'s `x` and `y`
//! (the pair DXVK maps the two D3D calls to). The address is the coordinates
//! alone, `a16`-packed or not, as a plain `image_sample`'s.
//!
//! The emitter used to take the sample path: the texel's colour came back as
//! the LOD. The title has 718 of them in 645 pixel shaders (alpha-clipped
//! materials fade the clip threshold with `1 - lod`: `PS_*_AlphaClip`,
//! `PS_VfxVBuffer_AlphaClip`), so their cut-out edges followed texture colour.
//! `VICTORY_IMAGE_LOD=0` keeps the old path (translation-keyed). Outside a pixel
//! shader (none in the title) there are no derivatives: both values read 0.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::{Emitter, ImageDim, ImageOp, unsupported};
use crate::Error;

/// `VICTORY_IMAGE_LOD=0`: `image_get_lod` takes the old sample path. On by default.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_IMAGE_LOD").map_or(true, |v| v.trim() != "0"))
}

/// Coordinates per GFX10 `dim & 7` that the LOD depends on (no layer or face).
const LOD_COORDS: [usize; 8] = [1, 2, 3, 2, 1, 2, 2, 2];

impl Emitter<'_> {
    /// `image_get_lod`.
    pub(crate) fn image_get_lod(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Image { dim, rsrc, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        if self.heap_sample().is_some() {
            return self.image_sample(b, inst);
        }
        if self.stage() != super::Stage::Pixel && !self.compute_derivs {
            let zero = b.constant_f32(0.0);
            return self.store_lod_pair(b, inst, [zero, zero]);
        }
        let (dim, rsrc) = (*dim, *rsrc);
        self.with_sample_alias(b, inst, rsrc, ImageDim::for_op(dim, ImageOp::Sample), |s, b, d, slot| {
            s.image_get_lod_as(b, inst, d, slot.filter(|slot| slot.either))
        })
    }

    /// `either`: the one slot of `sampled_array`, readable whatever the tag was.
    fn image_get_lod_as(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        img_dim: ImageDim,
        either: Option<super::image_ext::CheckedSlot>,
    ) -> Result<(), Error> {
        let Fields::Image { addr, rsrc, dim, a16, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        if !self.image_query_cap {
            self.image_query_cap = true;
            b.capability(victory_spirv::ops::Capability::ImageQuery);
        }
        // The coordinate `OpImageQueryLod` takes has no array layer.
        let coord_dim = match img_dim {
            ImageDim::OneD | ImageDim::OneDArray => ImageDim::OneD,
            ImageDim::ThreeD => ImageDim::ThreeD,
            _ => ImageDim::TwoD,
        };
        let count = LOD_COORDS[usize::from(*dim & 7)];
        let coordinate = self.image_addr_for_dim(b, inst, addr, 0, count, coord_dim, *a16);
        let single = either.is_some();
        let (raw_index, dim_ok) = if let Some(slot) = either {
            (slot.index, slot.tag_ok)
        } else {
            let (index, _, ok) = self.image_slot_info(b, inst, *rsrc, img_dim);
            (index, ok)
        };
        let alias = super::sampled_array::alias(img_dim);
        let zero_i = b.constant_i32(0);
        let f32_2 = self.types.f32_2;
        let query = |s: &mut Self, b: &mut Builder, index| {
            let binding = s.types.sampled_binding(alias, false);
            let ptr = b.pointer(StorageClass::UniformConstant, binding.sampled);
            let at = b.access_chain(ptr, binding.block, &[index]);
            let sampled = b.load(binding.sampled, at);
            b.image_query_lod(f32_2, sampled, coordinate)
        };
        let lod = if single {
            query(self, b, raw_index)
        } else if img_dim == ImageDim::TwoD {
            let index = b.select(self.types.i32_, dim_ok, raw_index, zero_i);
            query(self, b, index)
        } else {
            // Any other alias must never read the 2D stand-in or a view of another kind.
            let nonzero = b.inotequal(self.types.bool_, raw_index, zero_i);
            let can = b.logical_and(self.types.bool_, nonzero, dim_ok);
            let zero_f = b.constant_f32(0.0);
            let zeros = b.constant_composite(f32_2, &[zero_f, zero_f]);
            let var = self.new_variable(b, f32_2);
            b.store(var, zeros);
            let (then_l, merge_l) = (b.reserve_label().label, b.reserve_label().label);
            let (then_at, merge_at) = (b.at(then_l), b.at(merge_l));
            b.selection_merge(merge_at, 0);
            b.branch_conditional(can, then_at, merge_at);
            b.label(then_l);
            self.block = then_l;
            let v = query(self, b, raw_index);
            b.store(var, v);
            b.branch(merge_at);
            b.label(merge_l);
            self.block = merge_l;
            b.load(f32_2, var)
        };
        let clamped = b.composite_extract(self.types.f32_, lod, 0);
        let raw = b.composite_extract(self.types.f32_, lod, 1);
        self.store_lod_pair(b, inst, [clamped, raw])
    }

    /// The `dmask`-selected components of `(clamped, raw, 0, 0)` into `v[data..]`.
    fn store_lod_pair(&mut self, b: &mut Builder, inst: &Inst, pair: [victory_spirv::Id; 2]) -> Result<(), Error> {
        let Fields::Image { data, dmask, d16, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let Operand::Vector { reg, .. } = *data else {
            return Err(unsupported(inst));
        };
        if *d16 {
            return Err(unsupported(inst));
        }
        let zero = b.constant_f32(0.0);
        let parts = [pair[0], pair[1], zero, zero];
        let dmask = if *dmask == 0 { 1 } else { *dmask };
        let mut to = 0u8;
        for (k, part) in parts.into_iter().enumerate() {
            if (dmask >> k) & 1 == 0 {
                continue;
            }
            let bits = b.bitcast(self.types.i32_, part);
            self.store_i32(b, Reg::V(reg.wrapping_add(to)), bits);
            to += 1;
        }
        Ok(())
    }
}
