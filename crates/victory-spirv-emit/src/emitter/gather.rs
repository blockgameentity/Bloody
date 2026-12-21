//! MIMG `image_gather4*` as `OpImageGather`, not as a sample.
//!
//! RDNA2 `image_gather4*` returns the **four texels** of the bilinear footprint,
//! one component each (the single `dmask` bit picks R, G, B or A), in the order
//! `(i0,j1), (i1,j1), (i1,j0), (i0,j0)` -- the order `OpImageGather` returns them
//! too. `_o` adds a texel offset from its first address dword (6-bit signed
//! fields: `[5:0]` u, `[13:8]` v), and `_c` compares each of the four with the
//! reference (`z_compare`) by the S#'s function (word 0, bits 12-14), 1.0 when
//! it passes.
//!
//! The emitter used to take the sample path for these: one filtered `vec4` at
//! the coordinate, offsets skipped, no comparison. So the title's GPU texture
//! compressor (`texturecompression:CS_Compress*`: 12 `image_gather4_lz[_o]` of
//! the R, G and B planes per 4x4 block) read one blurred texel for every
//! quarter of its block and wrote flat blocks, and percentage-closer shadow
//! filters got depths for comparison results. `VICTORY_GATHER=0` keeps the old
//! sample path (an A/B switch: translation-keyed).
//!
//! The offset is added to the coordinate (`offset / size of the view's base
//! level`): a gather reads the base level, and Vulkan lets a non-constant
//! `Offset` operand be used only with `shaderImageGatherExtended`, which the
//! device does not enable. A gather's footprint is chosen with half a texel of
//! margin, so the division's rounding cannot move it.

use victory_spirv::Id;
use victory_spirv::builder::{Builder, ImageOperands};

use super::{Emitter, ImageDim};

/// `VICTORY_GATHER=0`: gathers take the old sample path. On by default.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_GATHER").map_or(true, |v| v.trim() != "0"))
}

/// One gather's own parts, read where its address dwords are.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gather {
    /// The component `dmask` names (0 = R .. 3 = A).
    pub(crate) component: u32,
    /// The raw `_o` offset dword.
    pub(crate) offset: Option<Id>,
    /// `_c`: the reference and the S#'s compare function (0..7).
    pub(crate) compare: Option<(Id, Id)>,
    /// `_l` (not `_lz`): the named level; the four texels are fetched at it (`gather_level.rs`).
    pub(crate) level: Option<Id>,
    /// `image_sample_c*` with no comparison sampler (`pcf`): the S#'s magnification filter is point.
    pub(crate) pcf: Option<Id>,
}

/// The component a gather's `dmask` names: its lowest set bit (R when none).
pub(crate) fn component(dmask: u8) -> u32 {
    if dmask == 0 { 0 } else { dmask.trailing_zeros().min(3) }
}

/// Whether a gather of this alias can be an `OpImageGather` (2D and 2D-array views; a cube
/// instruction reaches here as a 2D array).
pub(crate) fn fits(img_dim: ImageDim) -> bool {
    matches!(img_dim, ImageDim::TwoD | ImageDim::TwoDArray)
}

/// The signed 6-bit field of `word` at `shift`, as an `i32`.
pub(super) fn signed6(e: &mut Emitter<'_>, b: &mut Builder, word: Id, shift: i32) -> Id {
    let ty = e.types.i32_;
    let up = b.constant_i32(26 - shift);
    let down = b.constant_i32(26);
    let high = b.shift_left(ty, word, up);
    b.shift_right_arithmetic(ty, high, down)
}

impl Emitter<'_> {
    /// `OpImageGather` of `sampled` (of image type `image_ty`, alias `img_dim`) at
    /// `coordinate`, with `g`'s offset and comparison.
    pub(super) fn gather_with(&mut self, b: &mut Builder, image_ty: Id, sampled: Id, img_dim: ImageDim, coordinate: Id, g: Gather) -> Id {
        let f32_ = self.types.f32_;
        if g.level.is_some() {
            let texels = self.gather_level(b, image_ty, sampled, img_dim, coordinate, &g);
            return self.gather_compared(b, texels, g.compare);
        }
        let coordinate0 = coordinate;
        let coordinate = match g.offset {
            Some(word) => {
                if !self.image_query_cap {
                    self.image_query_cap = true;
                    b.capability(victory_spirv::ops::Capability::ImageQuery);
                }
                let image = b.image_from_sampled(image_ty, sampled);
                let zero = b.constant_i32(0);
                let (i32_, arrayed) = (self.types.i32_, img_dim == ImageDim::TwoDArray);
                let size_ty = b.vector(i32_, if arrayed { 3 } else { 2 });
                let size = b.image_query_size_lod(size_ty, image, zero);
                let word = b.bitcast(i32_, word);
                let mut moved = Vec::with_capacity(3);
                for (k, shift) in [(0u32, 0), (1, 8)] {
                    let texels = signed6(self, b, word, shift);
                    let texels = b.convert_s_to_f(f32_, texels);
                    let extent = b.composite_extract(i32_, size, k);
                    let extent = b.convert_s_to_f(f32_, extent);
                    let step = b.fdiv(f32_, texels, extent);
                    let at = b.composite_extract(f32_, coordinate, k);
                    moved.push(b.fadd(f32_, at, step));
                }
                if arrayed {
                    moved.push(b.composite_extract(f32_, coordinate, 2));
                    b.composite_construct(self.types.f32_3, &moved)
                } else {
                    b.composite_construct(self.types.f32_2, &moved)
                }
            }
            None => coordinate,
        };
        let component = b.constant_u32(if g.compare.is_some() { 0 } else { g.component });
        let texels = b.image_gather(self.types.f32_4, sampled, coordinate, component, ImageOperands::None);
        // The two arms of an aliased shadow lookup share the compare and the blend (`pcf_share`).
        if let Some(point) = g.pcf
            && self.pcf_defer(b, image_ty, sampled, img_dim, coordinate0, texels, g.compare, point)
        {
            return texels;
        }
        let compared = self.gather_compared(b, texels, g.compare);
        match g.pcf {
            Some(point) => self.pcf_blend(b, image_ty, sampled, img_dim, coordinate0, compared, point),
            None => compared,
        }
    }

    /// The comparison of `_c` gathers: each of the four texels against the reference, 1.0 where it passes.
    pub(super) fn gather_compared(&mut self, b: &mut Builder, texels: Id, compare: Option<(Id, Id)>) -> Id {
        let f32_ = self.types.f32_;
        let Some((dref, func)) = compare else {
            return texels;
        };
        let (one, zero) = (b.constant_f32(1.0), b.constant_f32(0.0));
        let mut out = Vec::with_capacity(4);
        // The S# function is one value for the tap: its flags are made once, not per texel.
        let flags = super::compare_mask::on().then(|| self.compare_flags(b, func));
        for k in 0..4 {
            let texel = b.composite_extract(f32_, texels, k);
            let pass = match flags {
                Some(flags) => self.compare_with(b, dref, texel, flags),
                None => self.compare_by_func(b, dref, texel, func),
            };
            out.push(b.select(f32_, pass, one, zero));
        }
        b.composite_construct(self.types.f32_4, &out)
    }

    /// The S#'s compare function (word 0, bits 12-14) of `sampler`, or "never" (0) without one.
    pub(super) fn gather_compare_func(&mut self, b: &mut Builder, inst: &victory_shader::ir::Inst, sampler: Option<victory_shader::gfx10::Operand>) -> Id {
        let ty = self.types.i32_;
        let Some(victory_shader::gfx10::Operand::Scalar { code, .. }) = sampler else {
            return b.constant_i32(0);
        };
        let w0 = self.bits_of(b, inst, victory_shader::gfx10::Operand::Scalar { code, dwords: 1 });
        let sh = b.constant_i32(12);
        let shifted = b.shift_right_logical(ty, w0, sh);
        let seven = b.constant_i32(7);
        b.bitwise_and(ty, shifted, seven)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_component_is_the_lowest_dmask_bit() {
        assert_eq!(component(0x1), 0);
        assert_eq!(component(0x2), 1);
        assert_eq!(component(0x4), 2);
        assert_eq!(component(0x8), 3);
        assert_eq!(component(0), 0);
    }
}
