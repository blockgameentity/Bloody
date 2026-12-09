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
        body: impl Fn(&mut Self, &mut Builder, ImageDim) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if !ext.is_extended() {
            return body(self, b, ext);
        }
        let (index, _, tag_ok) = self.image_slot_info(b, inst, rsrc, ext);
        let zero = b.constant_i32(0);
        let nonzero = b.inotequal(self.types.bool_, index, zero);
        let exact = b.logical_and(self.types.bool_, nonzero, tag_ok);
        self.flush_and_clear_ssa(b);
        let ext_lbl = b.reserve_label().label;
        let plain_lbl = b.reserve_label().label;
        let merge_lbl = b.reserve_label().label;
        let (ext_at, plain_at, merge_at) = (b.at(ext_lbl), b.at(plain_lbl), b.at(merge_lbl));
        b.selection_merge(merge_at, 0);
        b.branch_conditional(exact, ext_at, plain_at);

        b.label(ext_lbl);
        self.block = ext_lbl;
        body(self, b, ext)?;
        self.flush_and_clear_ssa(b);
        b.branch(merge_at);

        b.label(plain_lbl);
        self.block = plain_lbl;
        body(self, b, ext.legacy())?;
        self.flush_and_clear_ssa(b);
        b.branch(merge_at);

        b.label(merge_lbl);
        self.block = merge_lbl;
        Ok(())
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
