//! Arrayed, cube and multisampled MIMG accesses: the dispatch between the
//! exact alias and the plain-2D fallback, and the coordinates they take.

use victory_shader::gfx10::Operand;
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::trans::Glsl;
use super::{Emitter, ImageDim};
use crate::Error;

/// GFX10 MIMG `dim` of a cube (`SQ_RSRC_IMG_CUBE`).
pub(super) const DIM_CUBE: u8 = 3;

/// GFX10 MIMG `dim` of a plain 2D image (`SQ_RSRC_IMG_2D`).
pub(super) const DIM_2D: u8 = 1;

/// Values that dominate the exact alias arm. Only that arm knows its slot is
/// nonzero and the descriptor dimension matches; with `either` it knows neither.
pub(super) struct CheckedSlot {
    pub index: Id,
    pub is_uint: Id,
    pub tag_ok: Id,
    /// `sampled_array`: there is one arm. The slot is 0 (the stand-in) where the tag is not `tag_ok`.
    pub either: bool,
}

impl<'a> Emitter<'a> {
    /// Runs `body` once with `ext`, or, when `ext` is an arrayed / multisampled
    /// alias, in two arms: the exact one for a descriptor whose tag names `ext`
    /// (and whose slot is not the stand-in), and the old plain-alias one
    /// (`ext.legacy()`) for every other tag. A descriptor the host still stamps
    /// as plain 2D therefore behaves as before this alias existed, and one it
    /// stamps as `ext` is read through the right `OpTypeImage`.
    pub(super) fn with_image_alias(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        rsrc: Operand,
        ext: ImageDim,
        body: impl Fn(&mut Self, &mut Builder, ImageDim, Option<CheckedSlot>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if !ext.is_extended() {
            return body(self, b, ext, None);
        }
        self.two_armed(b, inst, rsrc, ext, ext.legacy(), body)
    }

    /// A plain 2D *sample* of a descriptor the host stamped as a 2D array (a
    /// `TEXTURE2DARRAY` view, which the title's bindless materials sample as
    /// `Texture2D`): the hardware reads its first layer, so this does too, through
    /// the array alias at layer 0 (the coordinate gains a layer in `image_sample_as`); before, the tag mismatch
    /// took the stand-in and every such texel was black (G-buffer walls).
    /// `VICTORY_ARRAY_AS_2D=0` keeps the old single arm.
    pub(super) fn with_sample_alias(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        rsrc: Operand,
        dim: ImageDim,
        body: impl Fn(&mut Self, &mut Builder, ImageDim, Option<CheckedSlot>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if dim != ImageDim::TwoD || !array_as_2d() {
            return self.with_image_alias(b, inst, rsrc, dim, body);
        }
        if super::sampled_array::on() {
            let slot = self.either_slot(b, inst, rsrc);
            return body(self, b, ImageDim::TwoDArray, Some(slot));
        }
        self.two_armed(b, inst, rsrc, ImageDim::TwoDArray, ImageDim::TwoD, body)
    }

    /// `body` with `exact` where the descriptor's tag names it and its slot is
    /// not the stand-in, else with `other`.
    fn two_armed(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        rsrc: Operand,
        ext: ImageDim,
        other: ImageDim,
        body: impl Fn(&mut Self, &mut Builder, ImageDim, Option<CheckedSlot>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let (index, is_uint, tag_ok) = self.image_slot_info(b, inst, rsrc, ext);
        let zero = b.constant_i32(0);
        let nonzero = b.inotequal(self.types.bool_, index, zero);
        let exact = b.logical_and(self.types.bool_, nonzero, tag_ok);
        // Both aliases produce the same physical VGPR range. Carry the
        // dominating cache into each arm and join only the returned words.
        // Leave atomics, queries and zero-mask encodings on the conservative
        // path (their effective result width can differ from the IR writes).
        let name = inst.name();
        let forward = matches!(inst.fields, victory_shader::gfx10::Fields::Image { dmask: 1..=15, .. })
            && ["image_sample", "image_gather4", "image_load", "image_store"]
                .iter().any(|prefix| name.starts_with(prefix))
            && inst.writes.iter().all(|(r, _)| matches!(r, victory_shader::ir::Reg::V(_)));
        let saved = forward.then(|| self.ssa_cache.save());
        if !forward {
            self.flush_and_clear_ssa(b);
        }
        // A shadow lookup's arms stop at the gather and the size query: no words to join.
        let split = forward && self.pcf_split_wanted(inst, ext, other);
        if split {
            self.pcf_split_begin();
        }
        let finish = |s: &mut Self, b: &mut Builder| {
            if let Some(saved) = &saved {
                let words: Vec<_> = if split { Vec::new() } else { inst.writes.iter().map(|&(r, _)| s.load_reg_i32(b, r)).collect() };
                s.ssa_cache.restore(saved);
                words
            } else {
                s.flush_and_clear_ssa(b);
                Vec::new()
            }
        };
        let ext_lbl = b.reserve_label().label;
        let plain_lbl = b.reserve_label().label;
        let merge_lbl = b.reserve_label().label;
        let (ext_at, plain_at, merge_at) = (b.at(ext_lbl), b.at(plain_lbl), b.at(merge_lbl));
        b.selection_merge(merge_at, 0);
        b.branch_conditional(exact, ext_at, plain_at);

        b.label(ext_lbl);
        self.block = ext_lbl;
        body(self, b, ext, Some(CheckedSlot { index, is_uint, tag_ok, either: false }))?;
        let left = finish(self, b);
        let left_end = b.at(b.current_label().expect("exact image alias"));
        b.branch(merge_at);

        b.label(plain_lbl);
        self.block = plain_lbl;
        body(self, b, other, None)?;
        let right = finish(self, b);
        let right_end = b.at(b.current_label().expect("fallback image alias"));
        b.branch(merge_at);

        b.label(merge_lbl);
        self.block = merge_lbl;
        for (&(reg, _), (a, c)) in inst.writes.iter().zip(left.into_iter().zip(right)) {
            let value = b.phi(self.types.i32_, &[(a, left_end), (c, right_end)]);
            self.store_i32(b, reg, value);
        }
        if split {
            self.pcf_join(b, inst, left_end, right_end)?;
        }
        Ok(())
    }

    /// The coordinate of an `image_sample*` for the alias `img_dim`, from the address dwords at `base`.
    /// `dim`: the instruction's own dimension.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sample_coordinate(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        addr: &[Operand],
        base: usize,
        img_dim: ImageDim,
        dim: u8,
        a16: bool,
    ) -> Id {
        let (coords, _) = super::image_sample::DIM_LAYOUT[usize::from(dim & 7)];
        let coordinate = self.image_addr_for_dim(b, inst, addr, base, coords, img_dim, a16);
        if img_dim != ImageDim::TwoDArray {
            coordinate
        } else if dim & 7 == DIM_CUBE {
            let faced = self.cube_face_coords(b, coordinate);
            self.cube_layer(b, faced)
        } else if dim & 7 == DIM_2D {
            // A 2D instruction on a 2D-array view (`with_sample_alias`): its first layer.
            let x = b.composite_extract(self.types.f32_, coordinate, 0);
            let y = b.composite_extract(self.types.f32_, coordinate, 1);
            let layer = b.constant_f32(0.0);
            b.composite_construct(self.types.f32_3, &[x, y, layer])
        } else {
            coordinate
        }
    }

    /// The layer of a cube sample from its hardware coordinate: `face + 8 *
    /// slice` as a float (the layer stride of a cube array is eight faces
    /// there, six in a Vulkan image), so `layer = z - 2 * floor(z / 8)`. A
    /// plain cube has `z = face < 6`, which this leaves unchanged.
    pub(super) fn cube_layer(&mut self, b: &mut Builder, coord: Id) -> Id {
        let f32_ = self.types.f32_;
        let x = b.composite_extract(f32_, coord, 0);
        let y = b.composite_extract(f32_, coord, 1);
        let z = b.composite_extract(f32_, coord, 2);
        let eighth = b.constant_f32(0.125);
        let two = b.constant_f32(2.0);
        let scaled = b.fmul(f32_, z, eighth);
        let slice = self.glsl(b, f32_, Glsl::Floor, &[scaled]);
        let back = b.fmul(f32_, slice, two);
        let layer = b.fsub(f32_, z, back);
        b.composite_construct(self.types.f32_3, &[x, y, layer])
    }
}

/// The arithmetic of [`Emitter::cube_layer`] on plain floats, for tests.
#[cfg(test)]
pub(super) fn cube_layer_ref(z: f32) -> f32 {
    z - 2.0 * (z * 0.125).floor()
}

/// Whether a plain 2D sample reads a 2D-array-stamped descriptor's first layer
/// ([`Emitter::with_sample_alias`]); `VICTORY_ARRAY_AS_2D=0` = the stand-in, as before.
pub(crate) fn array_as_2d() -> bool {
    std::env::var_os("VICTORY_ARRAY_AS_2D").is_none_or(|v| v != "0")
}

#[cfg(test)]
mod tests {
    use super::cube_layer_ref;

    /// Hardware cube coordinate `face + 8 * slice` becomes the Vulkan layer
    /// `face + 6 * slice` for every face and a generous number of slices.
    #[test]
    fn cube_layer_maps_eight_face_stride_to_six() {
        for slice in 0..512u32 {
            for face in 0..6u32 {
                let z = (face + 8 * slice) as f32;
                assert_eq!(cube_layer_ref(z), (face + 6 * slice) as f32);
            }
        }
        // A plain cube's z is its face index and is untouched.
        for face in 0..6 {
            assert_eq!(cube_layer_ref(face as f32), face as f32);
        }
    }
}
