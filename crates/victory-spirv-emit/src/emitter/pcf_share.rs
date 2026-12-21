//! `VICTORY_PCF_SHARED_TAIL`: one compare-and-blend tail for the two image-alias arms of a
//! shadow lookup.
//!
//! A plain 2D `image_sample_c*` meets a descriptor the host stamped as a 2D array or as a 2D
//! image (`image_ext::with_sample_alias`), so the instruction is emitted in two arms that
//! differ in the image type only. Each arm used to hold the whole percentage-closer filter
//! (`pcf`): the gather, the four compares, the size query, both weights and the blend, ~55
//! instructions twice per site. The arms now stop at what really depends on the image type:
//! the gather's four texels and the size query's width and height. The merge block joins
//! those with a phi each (every other input is the same id on both sides and is not joined),
//! and one copy of the compare, the weights and the blend runs after it. The arithmetic and
//! its order are those of the arms (`pcf_blend`), so a lookup returns the same bits; what
//! goes is one tail per site (4 compares, 4 selects, 2 converts, 2 `fract`s, the blend and
//! the register stores), which the driver cannot merge across two divergent branches.
//!
//! `VICTORY_PCF_SHARED_TAIL=0` = the tail in each arm (translation-keyed). Only the two-armed
//! path of a base-level `_c` lookup takes it: a single arm, a heap sample, a guarded
//! comparison-sampler path and every other sample are untouched.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::Id;
use victory_spirv::builder::{Block, Builder};

use super::image_sample::parse_sample_mods;
use super::trans::Glsl;
use super::{Emitter, ImageDim};
use crate::Error;

/// `VICTORY_PCF_SHARED_TAIL=0`: every arm of an aliased shadow lookup blends on its own. On by default.
pub(crate) fn on() -> bool {
    // Read per lookup site (not per instruction), so the archdiff A/B can flip it inside one process.
    std::env::var("VICTORY_PCF_SHARED_TAIL").map_or(true, |v| v.trim() != "0")
}

/// What one arm hands to the shared tail.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Parts {
    /// The gather's four texels, uncompared.
    texels: Id,
    /// The base level's width and height (`i32`).
    size: [Id; 2],
    /// The coordinate's `u` and `v` (`f32`, before an `_o` offset).
    coord: [Id; 2],
    /// The reference (`f32`) and the S#'s compare function (`i32`).
    dref: Id,
    func: Id,
    /// Whether the S#'s magnification filter is point (`bool`).
    point: Id,
}

/// The state of one two-armed lookup that shares its tail.
#[derive(Debug, Default)]
pub(crate) struct Split {
    /// An arm is on a path that may hand its gather over.
    armed: bool,
    /// An arm did (cleared by [`Emitter::pcf_took_arm`]).
    took: bool,
    parts: Vec<Parts>,
}

impl Emitter<'_> {
    /// Whether the two-armed emission of `inst` (aliases `ext` and `other`) shares a PCF tail:
    /// the base-level `_c` form `image_sample_as` turns into a gather, with both arms 2D-like.
    pub(super) fn pcf_split_wanted(&self, inst: &Inst, ext: ImageDim, other: ImageDim) -> bool {
        if !on() || !super::pcf::on() || super::sampler_pick::sampler_state_on() || self.heap_sample().is_some() {
            return false;
        }
        let Fields::Image { sampler: Some(Operand::Scalar { .. }), .. } = &inst.fields else { return false };
        let m = parse_sample_mods(inst.name());
        m.compare && !m.gather && !m.derivs && !m.lod && super::gather::fits(ext) && super::gather::fits(other)
    }

    /// Starts a shared-tail lookup; the arms hand their parts over until [`Self::pcf_join`].
    pub(super) fn pcf_split_begin(&mut self) {
        self.pcf_split = Some(Split::default());
    }

    /// Marks the sample the next `emit_sample_call` makes as one that hands its gather over.
    pub(super) fn pcf_arm(&mut self, armed: bool) {
        if let Some(s) = self.pcf_split.as_mut() {
            s.armed = armed;
        }
    }

    /// Whether the arm just emitted handed its gather over (and clears the arming).
    pub(super) fn pcf_took_arm(&mut self) -> bool {
        match self.pcf_split.as_mut() {
            Some(s) => {
                s.armed = false;
                std::mem::take(&mut s.took)
            }
            None => false,
        }
    }

    /// In an armed arm: queries the size, records what the tail needs and answers `true`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pcf_defer(
        &mut self,
        b: &mut Builder,
        image_ty: Id,
        sampled: Id,
        img_dim: ImageDim,
        coordinate: Id,
        texels: Id,
        compare: Option<(Id, Id)>,
        point: Id,
    ) -> bool {
        let Some((dref, func)) = compare else { return false };
        if !self.pcf_split.as_ref().is_some_and(|s| s.armed) {
            return false;
        }
        let (f32_, i32_) = (self.types.f32_, self.types.i32_);
        let size = self.pcf_size(b, image_ty, sampled, img_dim);
        let size = [b.composite_extract(i32_, size, 0), b.composite_extract(i32_, size, 1)];
        let coord = [b.composite_extract(f32_, coordinate, 0), b.composite_extract(f32_, coordinate, 1)];
        let s = self.pcf_split.as_mut().expect("armed");
        s.parts.push(Parts { texels, size, coord, dref, func, point });
        s.took = true;
        true
    }

    /// At the merge of the two arms (`left_end`, `right_end` their last blocks): joins their
    /// parts, runs the compare and the blend once and stores the result.
    pub(super) fn pcf_join(&mut self, b: &mut Builder, inst: &Inst, left_end: Block, right_end: Block) -> Result<(), Error> {
        let Some(split) = self.pcf_split.take() else { return Ok(()) };
        let [l, r] = <[Parts; 2]>::try_from(split.parts).map_err(|_| super::body::unsupported(inst))?;
        let (f32_, i32_, bool_) = (self.types.f32_, self.types.i32_, self.types.bool_);
        // The same id on both sides was made before the branch: no phi.
        let join = |b: &mut Builder, ty: Id, a: Id, c: Id| {
            if a == c { a } else { b.phi(ty, &[(a, left_end), (c, right_end)]) }
        };
        let texels = join(b, self.types.f32_4, l.texels, r.texels);
        let size = [0, 1].map(|k| join(b, i32_, l.size[k], r.size[k]));
        let coord = [0, 1].map(|k| join(b, f32_, l.coord[k], r.coord[k]));
        let dref = join(b, f32_, l.dref, r.dref);
        let func = join(b, i32_, l.func, r.func);
        let point = join(b, bool_, l.point, r.point);
        let compared = self.gather_compared(b, texels, Some((dref, func)));
        let w0 = self.pcf_weight(b, size[0], |_| coord[0], point);
        let w1 = self.pcf_weight(b, size[1], |_| coord[1], point);
        let blended = self.pcf_lerp(b, compared, [w0, w1]);
        self.store_sample_result(b, inst, blended)
    }

    /// The `dmask` channels of `texel` into the data registers of `inst` (packed 2x `f16` per
    /// register when `d16` is set; a gather returns the four texels of the one component).
    pub(super) fn store_sample_result(&mut self, b: &mut Builder, inst: &Inst, texel: Id) -> Result<(), Error> {
        let Fields::Image { data: Operand::Vector { reg, .. }, dmask, d16, tfe, lwe, .. } = &inst.fields else {
            return Err(super::body::unsupported(inst));
        };
        let reg = *reg;
        let dmask = if parse_sample_mods(inst.name()).gather || *dmask == 0 { 0xF } else { *dmask };
        let mut channels = Vec::with_capacity(4);
        for k in 0..4u8 {
            if (dmask >> k) & 1 != 0 {
                channels.push(b.composite_extract(self.types.f32_, texel, u32::from(k)));
            }
        }
        let mut to = 0u8;
        if *d16 {
            let zero_f = b.constant_f32(0.0);
            for pair in channels.chunks(2) {
                let c0 = pair[0];
                let c1 = pair.get(1).copied().unwrap_or(zero_f);
                let vec2 = b.composite_construct(self.types.f32_2, &[c0, c1]);
                let packed = self.glsl(b, self.types.u32_, Glsl::PackHalf2x16, &[vec2]);
                let bits = b.bitcast(self.types.i32_, packed);
                self.store_i32(b, Reg::V(reg.wrapping_add(to)), bits);
                to += 1;
            }
        } else {
            for ch in channels {
                let bits = b.bitcast(self.types.i32_, ch);
                self.store_i32(b, Reg::V(reg.wrapping_add(to)), bits);
                to += 1;
            }
        }
        if *tfe || *lwe {
            let zero = b.constant_i32(0);
            self.store_i32(b, Reg::V(reg.wrapping_add(to)), zero);
        }
        Ok(())
    }
}
