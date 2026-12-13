//! MIMG `image_gather4_l` / `image_gather4_l_o`: the four texels of the bilinear footprint at a
//! *named* mip level.
//!
//! `OpImageGather` has no `Lod` operand (it reads the base level), so a gather that names a
//! level read level 0 where the title asks for another. The 232 such instructions of 16 compute
//! programs are the meshlet / batch culling kernels reading their depth pyramid (a 4x4 block of
//! it as one gather and three offset ones): they tested a meshlet against full-resolution depth
//! instead of the pyramid's level. Semantics from vodka (larp-shader,
//! `crates/larp-shader/src/emit/lower.rs`, the `image_gather4_l` arm of `image`; GPL-3.0),
//! re-done in SPIR-V: the level is rounded to nearest and clamped to the view's levels, then
//! the four texels are `OpImageFetch`ed at the footprint `floor(coord * size - 0.5)` and `+1`,
//! the `_o` offset (signed 6-bit fields, in texels of that level) added, each clamped to the
//! level's edge. Order `(u0,v1) (u1,v1) (u1,v0) (u0,v0)`, as the hardware and `OpImageGather`
//! return them. `VICTORY_GATHER_LEVEL=0` keeps the base-level gather (translation-keyed).

use victory_spirv::Id;
use victory_spirv::builder::{Builder, ImageOperands};

use super::gather::{Gather, signed6};
use super::trans::Glsl;
use super::{Emitter, ImageDim};

/// `VICTORY_GATHER_LEVEL=0`: a gather that names a level reads level 0, as before. On by default.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_GATHER_LEVEL").map_or(true, |v| v.trim() != "0"))
}

impl Emitter<'_> {
    /// The four texels of `g`'s component at `g.level`, around `coordinate` (normalised, with
    /// the layer in `z` of an arrayed alias), as a `vec4` in gather order.
    pub(super) fn gather_level(
        &mut self,
        b: &mut Builder,
        image_ty: Id,
        sampled: Id,
        img_dim: ImageDim,
        coordinate: Id,
        g: &Gather,
    ) -> Id {
        if !self.image_query_cap {
            self.image_query_cap = true;
            b.capability(victory_spirv::ops::Capability::ImageQuery);
        }
        let (f32_, i32_) = (self.types.f32_, self.types.i32_);
        let image = b.image_from_sampled(image_ty, sampled);
        let (zero_f, one_f, half) = (b.constant_f32(0.0), b.constant_f32(1.0), b.constant_f32(0.5));
        // The level: rounded to nearest, at least 0 and at most the last one.
        let level = g.level.unwrap_or(zero_f);
        let level = self.glsl(b, f32_, Glsl::NMax, &[level, zero_f]);
        let level = self.glsl(b, f32_, Glsl::RoundEven, &[level]);
        let level = b.convert_f_to_s(i32_, level);
        let levels = b.image_query_levels(self.types.u32_, image);
        let levels = b.bitcast(i32_, levels);
        let one_i = b.constant_i32(1);
        let last = b.isub(i32_, levels, one_i);
        let level = self.glsl(b, i32_, Glsl::SMin, &[level, last]);
        let arrayed = img_dim == ImageDim::TwoDArray;
        let size_ty = b.vector(i32_, if arrayed { 3 } else { 2 });
        let size = b.image_query_size_lod(size_ty, image, level);
        let word = g.offset.map(|w| b.bitcast(i32_, w));
        let mut lo = Vec::with_capacity(2);
        let mut hi = Vec::with_capacity(2);
        for (k, shift) in [(0u32, 0), (1, 8)] {
            let extent = b.composite_extract(i32_, size, k);
            let n = b.convert_s_to_f(f32_, extent);
            let top = b.fsub(f32_, n, one_f);
            let at = b.composite_extract(f32_, coordinate, k);
            let scaled = b.fmul(f32_, at, n);
            let t = b.fsub(f32_, scaled, half);
            let mut first = self.glsl(b, f32_, Glsl::Floor, &[t]);
            if let Some(word) = word {
                let texels = signed6(self, b, word, shift);
                let by = b.convert_s_to_f(f32_, texels);
                first = b.fadd(f32_, first, by);
            }
            let next = b.fadd(f32_, first, one_f);
            for (slot, x) in [(&mut lo, first), (&mut hi, next)] {
                let x = self.glsl(b, f32_, Glsl::NMax, &[x, zero_f]);
                let x = self.glsl(b, f32_, Glsl::NMin, &[x, top]);
                slot.push(b.convert_f_to_s(i32_, x));
            }
        }
        let layer = if arrayed {
            // The array alias's layer: a float, rounded to a whole layer inside the view.
            let z = b.composite_extract(f32_, coordinate, 2);
            let z = self.glsl(b, f32_, Glsl::NMax, &[z, zero_f]);
            let z = b.fadd(f32_, z, half);
            let z = self.glsl(b, f32_, Glsl::Floor, &[z]);
            let layers = b.composite_extract(i32_, size, 2);
            let layers = b.convert_s_to_f(f32_, layers);
            let top = b.fsub(f32_, layers, one_f);
            let z = self.glsl(b, f32_, Glsl::NMin, &[z, top]);
            Some(b.convert_f_to_s(i32_, z))
        } else {
            None
        };
        let component = if g.compare.is_some() { 0 } else { g.component };
        let level_ops = [level];
        let (i32_2, i32_3) = (b.vector(i32_, 2), b.vector(i32_, 3));
        let mut out = Vec::with_capacity(4);
        for (x, y) in [(lo[0], hi[1]), (hi[0], hi[1]), (hi[0], lo[1]), (lo[0], lo[1])] {
            let at = match layer {
                Some(l) => b.composite_construct(i32_3, &[x, y, l]),
                None => b.composite_construct(i32_2, &[x, y]),
            };
            let texel = b.image_fetch(self.types.f32_4, image, at, ImageOperands::Some(0x2, &level_ops));
            out.push(b.composite_extract(f32_, texel, component));
        }
        b.composite_construct(self.types.f32_4, &out)
    }
}
