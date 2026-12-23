//! `image_sample_c*` without a comparison sampler: percentage-closer filtering made in the shader.
//!
//! Set 1's `VkSampler`s are not comparison samplers unless `VICTORY_SAMPLER_STATE=1` (off: the host
//! side is unproven), so without it the `z_compare` dword was skipped and a shadow lookup
//! (`image_sample_c_lz`: 15,155 instructions in 3,685 programs) returned the raw depth where the
//! console returns the filtered comparison. Here the four texels of the footprint are gathered,
//! each compared with the reference by the S#'s function (word 0, bits 12-14), and the results
//! blended by the bilinear weights `fract(coord * size - 0.5)`, which is what a linear
//! comparison fetch does; a point-filtered S# (word 2, bits 20-21 not 1 or 3) takes the nearest
//! texel's result (weights rounded to 0 or 1). Level 0 (`_lz`; the title has no other `_c` form).
//! `VICTORY_SAMPLE_C_PCF=0` keeps the raw depth (translation-keyed); with `VICTORY_SAMPLER_STATE=1`
//! the comparison sampler does it and this stays off.

use victory_shader::gfx10::Operand;
use victory_shader::ir::Inst;
use victory_spirv::Id;
use victory_spirv::builder::Builder;

use super::trans::Glsl;
use super::{Emitter, ImageDim};

/// `VICTORY_SAMPLE_C_PCF=0`: `image_sample_c*` without a comparison sampler returns the depth. On by default.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SAMPLE_C_PCF").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_HW_PCF=1`: under `VICTORY_SAMPLER_STATE=1`, depth-flagged `image_sample_c*` uses
/// hardware `OpImageSampleDrefExplicitLod` and the non-depth fallback uses a plain sample plus a
/// single compare instead of the 55-instruction software gather PCF arm. Translation-keyed.
pub(crate) fn hw_pcf_on() -> bool {
    std::env::var_os("VICTORY_HW_PCF").is_some_and(|v| v == "1")
}

impl Emitter<'_> {
    /// Whether the S# `sampler` names a point magnification filter (word 2, bits 20-21: 1 and 3
    /// are linear).
    pub(super) fn sampler_is_point(&mut self, b: &mut Builder, inst: &Inst, sampler: Operand) -> Option<Id> {
        let Operand::Scalar { code, .. } = sampler else { return None };
        let ty = self.types.i32_;
        let w2 = self.bits_of(b, inst, Operand::Scalar { code: code.wrapping_add(2), dwords: 1 });
        let sh = b.constant_i32(20);
        let shifted = b.shift_right_logical(ty, w2, sh);
        let one = b.constant_i32(1);
        let bit0 = b.bitwise_and(ty, shifted, one);
        let zero = b.constant_i32(0);
        Some(b.iequal(self.types.bool_, bit0, zero))
    }

    /// The comparison results `passes` (gather order `(u0,v1) (u1,v1) (u1,v0) (u0,v0)`, 0.0 or 1.0)
    /// blended by the footprint weights of `coordinate`, in all four channels.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pcf_blend(
        &mut self,
        b: &mut Builder,
        image_ty: Id,
        sampled: Id,
        img_dim: ImageDim,
        coordinate: Id,
        passes: Id,
        point: Id,
    ) -> Id {
        let (f32_, i32_) = (self.types.f32_, self.types.i32_);
        let size = self.pcf_size(b, image_ty, sampled, img_dim);
        let mut weight = Vec::with_capacity(2);
        for k in 0..2u32 {
            let extent = b.composite_extract(i32_, size, k);
            weight.push(self.pcf_weight(b, extent, |b| b.composite_extract(f32_, coordinate, k), point));
        }
        self.pcf_lerp(b, passes, [weight[0], weight[1]])
    }

    /// The size of the sampled image's base level: `(w, h[, layers])`, one `ImageQuerySizeLod`.
    pub(super) fn pcf_size(&mut self, b: &mut Builder, image_ty: Id, sampled: Id, img_dim: ImageDim) -> Id {
        if !self.image_query_cap {
            self.image_query_cap = true;
            b.capability(victory_spirv::ops::Capability::ImageQuery);
        }
        let image = b.image_from_sampled(image_ty, sampled);
        let size_ty = b.vector(self.types.i32_, if img_dim == ImageDim::TwoDArray { 3 } else { 2 });
        let zero_i = b.constant_i32(0);
        b.image_query_size_lod(size_ty, image, zero_i)
    }

    /// The bilinear weight along one axis: `fract(at * extent - 0.5)`, rounded to 0 or 1 for a
    /// point-filtered S#. `at` makes the coordinate's component (so the old emission order stays).
    pub(super) fn pcf_weight(&mut self, b: &mut Builder, extent: Id, at: impl FnOnce(&mut Builder) -> Id, point: Id) -> Id {
        let (f32_, bool_) = (self.types.f32_, self.types.bool_);
        let (half, one, zero) = (b.constant_f32(0.5), b.constant_f32(1.0), b.constant_f32(0.0));
        let n = b.convert_s_to_f(f32_, extent);
        let at = at(b);
        let scaled = b.fmul(f32_, at, n);
        let t = b.fsub(f32_, scaled, half);
        let f = self.glsl(b, f32_, Glsl::Fract, &[t]);
        let far = b.ford_greater_than_equal(bool_, f, half);
        let nearest = b.select(f32_, far, one, zero);
        b.select(f32_, point, nearest, f)
    }

    /// The four compare results `passes` blended by the two weights, in all four channels.
    pub(super) fn pcf_lerp(&mut self, b: &mut Builder, passes: Id, weight: [Id; 2]) -> Id {
        let f32_ = self.types.f32_;
        let p: Vec<Id> = (0..4).map(|k| b.composite_extract(f32_, passes, k)).collect();
        // Rows of v0 (z, w) and of v1 (y, x), each blended along u, then along v.
        let mix = |b: &mut Builder, a: Id, c: Id, w: Id| {
            let d = b.fsub(f32_, c, a);
            let m = b.fmul(f32_, d, w);
            b.fadd(f32_, a, m)
        };
        let top = mix(b, p[3], p[2], weight[0]);
        let bottom = mix(b, p[0], p[1], weight[0]);
        let r = mix(b, top, bottom, weight[1]);
        b.composite_construct(self.types.f32_4, &[r, r, r, r])
    }
}
