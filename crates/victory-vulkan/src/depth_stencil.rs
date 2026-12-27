//! A console pipeline's depth and stencil state (`DB_DEPTH_CONTROL`,
//! `DB_STENCIL_CONTROL`, `DB_STENCILREFMASK`), in Vulkan's terms.
//!
//! Scaleform masks a scrolling panel with the stencil: the mask shape is
//! drawn with stencil EQUAL and z-pass ADD_WRAP, and what draws inside it
//! tests LEQUAL against the level. A pipeline without the title's state got a
//! fixed `LESS_OR_EQUAL` depth test with writes and no stencil, so the text
//! inside a mask (the legal screen's copyright) was rejected.

use ash::vk;

/// The depth and stencil state a console pipeline was described with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthStencil {
    /// `DB_DEPTH_CONTROL`.
    pub depth: u32,
    /// `DB_STENCIL_CONTROL`.
    pub ops: u32,
    /// `DB_STENCILREFMASK`: test value, compare mask, write mask, op value.
    pub masks: u32,
}

impl DepthStencil {
    /// From the three words, in register order.
    pub fn from_words([depth, ops, masks]: [u32; 3]) -> Self {
        Self { depth, ops, masks }
    }

    /// Whether the stencil test is on: the pipeline then takes its reference
    /// as dynamic state (`OMSetStencilRef`).
    pub fn stencil(&self) -> bool {
        self.depth & 1 != 0
    }

    /// Whether the depth-bounds test is on (`DB_DEPTH_CONTROL` bit 3).
    pub fn bounds_test(&self) -> bool {
        self.depth & 8 != 0
    }

    /// The Vulkan state.
    pub fn state(&self) -> vk::PipelineDepthStencilStateCreateInfo<'static> {
        let d = self.depth;
        let bit = |n: u32| d >> n & 1 != 0;
        let front = self.face(d >> 8 & 7, self.ops);
        // Back faces use their own function and ops only when
        // `BACKFACE_ENABLE` (bit 7) says so.
        let back = if bit(7) {
            self.face(d >> 20 & 7, self.ops >> 12)
        } else {
            front
        };
        vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(bit(1))
            .depth_write_enable(bit(1) && bit(2))
            .depth_compare_op(compare(d >> 4 & 7))
            .depth_bounds_test_enable(false)
            .stencil_test_enable(bit(0))
            .front(front)
            .back(back)
            .min_depth_bounds(0.0)
            .max_depth_bounds(1.0)
    }

    /// Whether a draw under this state reads or writes the depth or stencil
    /// attachment at all: the test, or the stencil. (A depth write needs the
    /// test on, `DB_DEPTH_CONTROL` bit 2 under bit 1.) A pipeline whose draws
    /// do neither need not name the attachment's format
    /// (`dynamicRenderingUnusedAttachments`).
    pub fn uses_attachment(&self) -> bool {
        self.depth & 0b11 != 0
    }

    /// The same state as eight dynamic calls, in the order
    /// [`crate::dynamic::depth_stencil_states`] documents. The reference is
    /// not among them: it is the title's `OMSetStencilRef`.
    pub fn dynamic_states(&self) -> [crate::dynamic::DynamicState; 8] {
        use crate::dynamic::DynamicState as D;
        let s = self.state();
        let op = |face: vk::StencilFaceFlags, f: vk::StencilOpState| D::StencilOp {
            faces: face,
            fail: f.fail_op,
            pass: f.pass_op,
            depth_fail: f.depth_fail_op,
            compare: f.compare_op,
        };
        [
            D::DepthTest(s.depth_test_enable != 0),
            D::DepthWrite(s.depth_write_enable != 0),
            D::DepthCompare(s.depth_compare_op),
            D::StencilTest(s.stencil_test_enable != 0),
            op(vk::StencilFaceFlags::FRONT, s.front),
            op(vk::StencilFaceFlags::BACK, s.back),
            D::StencilCompareMask(s.front.compare_mask),
            D::StencilWriteMask(s.front.write_mask),
        ]
    }

    /// One face: its function and the three ops at the bottom of `ops`.
    fn face(&self, function: u32, ops: u32) -> vk::StencilOpState {
        vk::StencilOpState {
            fail_op: op(ops & 0xf),
            pass_op: op(ops >> 4 & 0xf),
            depth_fail_op: op(ops >> 8 & 0xf),
            compare_op: compare(function),
            compare_mask: self.masks >> 8 & 0xff,
            write_mask: self.masks >> 16 & 0xff,
            // Dynamic: the title's `OMSetStencilRef`.
            reference: self.masks & 0xff,
        }
    }
}

/// The hardware's compare functions, which are Vulkan's in the same order
/// (`NEVER`, `LESS`, `EQUAL`, `LEQUAL`, `GREATER`, `NOTEQUAL`, `GEQUAL`,
/// `ALWAYS`).
fn compare(function: u32) -> vk::CompareOp {
    vk::CompareOp::from_raw((function & 7) as i32)
}

/// A hardware stencil op. `ONES` and `REPLACE_OP` (write all ones, write the
/// op value) have no Vulkan op: both are `REPLACE`, with the reference.
/// shortcut: `ADD`/`SUB` step by one, not by the op value (it is 1 in every
/// state block this title has).
fn op(code: u32) -> vk::StencilOp {
    match code {
        0 => vk::StencilOp::KEEP,
        1 => vk::StencilOp::ZERO,
        2..=4 => vk::StencilOp::REPLACE,
        5 => vk::StencilOp::INCREMENT_AND_CLAMP,
        6 => vk::StencilOp::DECREMENT_AND_CLAMP,
        7 => vk::StencilOp::INVERT,
        8 => vk::StencilOp::INCREMENT_AND_WRAP,
        9 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => vk::StencilOp::KEEP,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three states the title's Scaleform uses, as measured.
    #[test]
    fn only_a_test_or_a_stencil_uses_the_attachment() {
        assert!(!DepthStencil::from_words([0x007007f0, 0, 0x0100ff00]).uses_attachment());
        assert!(DepthStencil::from_words([0x002002f1, 0x00080080, 0x01ffff00]).uses_attachment());
        assert!(DepthStencil::from_words([0x007007f2, 0, 0]).uses_attachment());
    }

    #[test]
    fn scaleform_masks_decode() {
        let off = DepthStencil::from_words([0x007007f0, 0, 0x0100ff00]).state();
        assert_eq!((off.depth_test_enable, off.stencil_test_enable), (0, 0));
        let mask = DepthStencil::from_words([0x002002f1, 0x00080080, 0x01ffff00]);
        let s = mask.state();
        assert!(mask.stencil());
        assert_eq!(s.depth_test_enable, 0);
        assert_eq!(s.front.compare_op, vk::CompareOp::EQUAL);
        assert_eq!(s.front.pass_op, vk::StencilOp::INCREMENT_AND_WRAP);
        assert_eq!(s.back.pass_op, vk::StencilOp::INCREMENT_AND_WRAP);
        assert_eq!((s.front.compare_mask, s.front.write_mask), (0xff, 0xff));
        let inside = DepthStencil::from_words([0x003003f1, 0, 0x0100ff00]).state();
        assert_eq!(inside.front.compare_op, vk::CompareOp::LESS_OR_EQUAL);
        assert_eq!(inside.front.pass_op, vk::StencilOp::KEEP);
        assert_eq!(inside.front.write_mask, 0);
    }
}
