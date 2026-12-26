//! `VICTORY_SAMPLED_ARRAYS=1` (off by default, translation-keyed, **runtime-coupled**): every plain 2D
//! view in Set 1 is a one-layer 2D *array* view, so a 2D instruction needs one image access, not two.
//!
//! A `Texture2D` instruction may meet a plain 2D view or a 2D-array view, and an `OpTypeImage` must be
//! of the view's own type, so `image_ext::with_sample_alias` emits the sample once per type behind a
//! branch on the descriptor's tag. With this switch the host writes the array twin of each 2D view into
//! Set 1 (`victory_vulkan::image::array_twin`, same variable), and both cases are one type: the array
//! alias at layer 0.
//!
//! **The stamped tag does not change**: `2D` still means "a plain view" and `2D array` "the title asked for
//! layers", so every decision the tag makes (a load of an array view through a 2D instruction reads the
//! stand-in, a query answers depth 1, a mismatch reads the stand-in) is the old one. Only the image type
//! behind the tag `2D` differs. Set 2 (storage images) and the descriptor heap keep plain 2D views.

use victory_shader::gfx10::Operand;
use victory_shader::ir::Inst;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::image_ext::CheckedSlot;
use super::{Emitter, ImageDim};

/// Whether Set 1 holds array twins. Must read the variable as `victory_vulkan::image::array_twin::asked`
/// does. `VICTORY_DESC_HEAP=1` wins (its mirror of Set 1 holds the plain views). Read per call: the A/B
/// tests flip it inside one process.
pub(crate) fn on() -> bool {
    std::env::var("VICTORY_SAMPLED_ARRAYS").is_ok_and(|v| v.trim() == "1")
        && std::env::var_os("VICTORY_DESC_HEAP").is_none_or(|v| v != "1")
}

/// The Set 1 alias that reads a view tagged `dim`.
pub(super) fn alias(dim: ImageDim) -> ImageDim {
    if dim == ImageDim::TwoD && on() { ImageDim::TwoDArray } else { dim }
}

impl Emitter<'_> {
    /// The alias and float coordinate a Set 1 sample of a view tagged `dim` takes: a plain 2D view's twin
    /// at layer 0 under the switch, else (and always for the descriptor heap) what was given.
    pub(super) fn sampled_alias(&mut self, b: &mut Builder, dim: ImageDim, coordinate: Id, heap: bool) -> (ImageDim, Id) {
        let to = if heap { dim } else { alias(dim) };
        if to == dim {
            return (dim, coordinate);
        }
        let f32_ = self.types.f32_;
        let x = b.composite_extract(f32_, coordinate, 0);
        let y = b.composite_extract(f32_, coordinate, 1);
        let layer = b.constant_f32(0.0);
        (to, b.composite_construct(self.types.f32_3, &[x, y, layer]))
    }

    /// [`Self::sampled_alias`] for the integer coordinate of a fetch.
    pub(super) fn fetched_alias(&mut self, b: &mut Builder, dim: ImageDim, coordinate: Id) -> (ImageDim, Id) {
        let to = alias(dim);
        if to == dim {
            return (dim, coordinate);
        }
        let i32_ = self.types.i32_;
        let x = b.composite_extract(i32_, coordinate, 0);
        let y = b.composite_extract(i32_, coordinate, 1);
        let layer = b.constant_i32(0);
        let ty = b.vector(i32_, 3);
        (to, b.composite_construct(ty, &[x, y, layer]))
    }

    /// The slot of a descriptor a 2D sample may read, whichever of the two tags it has: any other tag is
    /// slot 0, the stand-in, as in the two-armed form.
    pub(super) fn either_slot(&mut self, b: &mut Builder, inst: &Inst, rsrc: Operand) -> CheckedSlot {
        let (index, is_uint, plain) = self.image_slot_info(b, inst, rsrc, ImageDim::TwoD);
        let (_, _, array) = self.image_slot_info(b, inst, rsrc, ImageDim::TwoDArray);
        let tag_ok = b.logical_or(self.types.bool_, plain, array);
        let zero = b.constant_i32(0);
        let index = b.select(self.types.i32_, tag_ok, index, zero);
        CheckedSlot { index, is_uint, tag_ok, either: true }
    }
}
