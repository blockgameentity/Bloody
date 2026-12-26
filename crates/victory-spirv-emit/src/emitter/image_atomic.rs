//! MIMG `image_atomic_*`: a read-modify-write of one texel of a storage image.
//!
//! RDNA2 takes the operand(s) in `v[data..]` (`cmpswap`: the new value, then
//! the compare value), the texel by integer coordinates like `image_store`,
//! and with `glc` returns the texel's value before the operation in
//! `v[data]`. `dmask` gives the width: `0x1` a 32-bit atomic (`0x3` for a
//! 32-bit `cmpswap`), `0x3` a 64-bit one (`0xF` for a 64-bit `cmpswap`).
//!
//! The emitter used to send these down the sample path (`memory.rs`' last
//! arm): no write ever happened and the sampled texel overwrote the operand
//! registers. The title has 3,936 of them in 1,025 programs (alpha prepasses:
//! `umin`/`or` on 2D, a 64-bit `umax` on 2D; volumes: a 32-bit `umax` on 3D).
//! Now a 32-bit atomic is `OpImageTexelPointer` + `OpAtomic*` on Set 2 aliased
//! as `R32ui` storage images (an atomic's image type must name its format),
//! through the slot stamped in `s[rsrc + 6]`, only when the slot is bound, of
//! the access's dimension and an integer view. A 64-bit atomic would need
//! `VK_EXT_shader_image_atomic_int64` and an `R64` view of the title's
//! `R32G32_UINT` image: it is skipped (the old value reads zero), but for the pixel
//! programs' `umax` (`VICTORY_IMAGE_ATOMIC64`, `image_atomic64.rs`). The
//! wrapping `inc`/`dec` and the float forms are refused (none in the title).
//! `VICTORY_IMAGE_ATOMIC=0` keeps the old sample path (translation-keyed).

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::buffer_atomic::Rmw;
use super::{Emitter, ImageDim, ImageOp, SAMPLED_COUNT, StorageBinding, unsupported};
use crate::Error;
use crate::module::Module;

/// `VICTORY_IMAGE_ATOMIC=0`: image atomics take the old sample path. On by default.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_IMAGE_ATOMIC").map_or(true, |v| v.trim() != "0"))
}

/// Whether an `image_atomic_*` with this `dmask` is the 64-bit form.
pub(crate) fn is_64(name: &str, dmask: u8) -> bool {
    if name.ends_with("cmpswap") { dmask == 0xF } else { dmask == 0x3 }
}

/// Index of `dim` in [`Emitter::atomic_bindings`].
fn slot(dim: ImageDim) -> usize {
    match dim {
        ImageDim::OneD => 0,
        ImageDim::TwoD => 1,
        ImageDim::ThreeD => 2,
        ImageDim::OneDArray => 3,
        ImageDim::TwoDArray => 4,
        ImageDim::Ms => 5,
        ImageDim::MsArray => 6,
    }
}

impl Emitter<'_> {
    /// Declares the `R32ui` alias of every shape an `image_atomic_*` of this
    /// program uses (and the plain fallback alias of an arrayed one).
    pub(crate) fn declare_atomics(&mut self, module: &mut Module) {
        if !on() || !matches!(self.stage(), super::Stage::Compute | super::Stage::Pixel) {
            return;
        }
        let mut want = [false; 7];
        for i in self.ir.blocks.iter().flat_map(|blk| blk.insts.iter()) {
            if let Fields::Image { dim, .. } = i.fields
                && i.name().starts_with("image_atomic_")
            {
                let d = ImageDim::for_op(dim, ImageOp::Store);
                want[slot(d)] = true;
                want[slot(d.legacy())] = true;
            }
        }
        for d in [ImageDim::OneD, ImageDim::TwoD, ImageDim::ThreeD].into_iter().chain(ImageDim::EXTENDED) {
            if want[slot(d)] {
                let (v, image) = module.atomic_alias(d.shape(), SAMPLED_COUNT);
                self.atomic_bindings[slot(d)] = StorageBinding { image, block: v.id };
            }
        }
    }

    /// `image_atomic_*`.
    pub(crate) fn image_atomic(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Image { dim, rsrc, data, dmask, cache, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let name = inst.name();
        let rmw = Rmw::of(&name.replace("image_atomic_", "buffer_atomic_")).ok_or_else(|| unsupported(inst))?;
        if matches!(rmw, Rmw::Inc | Rmw::Dec | Rmw::FMin | Rmw::FMax | Rmw::FCmpSwap)
            || !matches!(self.stage(), super::Stage::Compute | super::Stage::Pixel)
        {
            return Err(unsupported(inst));
        }
        let Operand::Vector { reg, .. } = *data else {
            return Err(unsupported(inst));
        };
        let returns = cache.glc;
        if is_64(name, *dmask) {
            if self.image_atomic64(b, inst, reg, returns)? {
                return Ok(());
            }
            // Skipped: the old value (two dwords) reads zero.
            if returns {
                let zero = b.constant_i32(0);
                self.store_i32(b, Reg::V(reg), zero);
                self.store_i32(b, Reg::V(reg.wrapping_add(1)), zero);
            }
            return Ok(());
        }
        let (dim, rsrc) = (*dim, *rsrc);
        self.with_image_alias(b, inst, rsrc, ImageDim::for_op(dim, ImageOp::Store), |s, b, d, _| {
            s.image_atomic_as(b, inst, d, rmw, reg, returns)
        })
    }

    fn image_atomic_as(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        img_dim: ImageDim,
        rmw: Rmw,
        reg: u8,
        returns: bool,
    ) -> Result<(), Error> {
        let Fields::Image { addr, rsrc, a16, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let binding = self.atomic_bindings[slot(img_dim)];
        if binding.block == victory_spirv::Id(0) {
            return Err(unsupported(inst));
        }
        let count = if matches!(rmw, Rmw::CmpSwap) { 2 } else { 1 };
        let operands = self.dword_values(b, inst, reg, count)?;
        let (index, is_uint, dim_ok) = self.image_slot_info(b, inst, *rsrc, img_dim);
        let zero = b.constant_i32(0);
        let nonzero = b.inotequal(self.types.bool_, index, zero);
        let bound = b.logical_and(self.types.bool_, nonzero, dim_ok);
        let bound = b.logical_and(self.types.bool_, bound, is_uint);
        let coordinate = self.image_int_coord(b, inst, addr, img_dim, *a16);
        self.flush_and_clear_ssa(b);
        let (then_l, else_l, merge_l) = (b.reserve_label().label, b.reserve_label().label, b.reserve_label().label);
        let (then_at, else_at, merge_at) = (b.at(then_l), b.at(else_l), b.at(merge_l));
        b.selection_merge(merge_at, 0);
        b.branch_conditional(bound, then_at, else_at);

        b.label(then_l);
        self.block = then_l;
        let u32_ = self.types.u32_;
        let image_ptr_ty = b.pointer(StorageClass::UniformConstant, binding.image);
        let image_ptr = b.access_chain(image_ptr_ty, binding.block, &[index]);
        let texel_ptr_ty = b.pointer(StorageClass::Image, u32_);
        let sample = b.constant_u32(0);
        let ptr = b.image_texel_pointer(texel_ptr_ty, image_ptr, coordinate, sample);
        // Device scope, relaxed: the console's image atomics order nothing else.
        let scope = b.constant_u32(1).0;
        let relaxed = b.constant_u32(0).0;
        let v = operands[0];
        let old = match rmw {
            Rmw::Swap => b.atomic_exchange(u32_, ptr, scope, relaxed, v),
            Rmw::CmpSwap => b.atomic_compare_exchange(u32_, ptr, scope, relaxed, relaxed, v, operands[1]),
            Rmw::Add => b.atomic_iadd(u32_, ptr, scope, relaxed, v),
            Rmw::Sub => b.atomic_isub(u32_, ptr, scope, relaxed, v),
            Rmw::SMin => b.atomic_smin(u32_, ptr, scope, relaxed, v),
            Rmw::UMin => b.atomic_umin(u32_, ptr, scope, relaxed, v),
            Rmw::SMax => b.atomic_smax(u32_, ptr, scope, relaxed, v),
            Rmw::UMax => b.atomic_umax(u32_, ptr, scope, relaxed, v),
            Rmw::And => b.atomic_and(u32_, ptr, scope, relaxed, v),
            Rmw::Or => b.atomic_or(u32_, ptr, scope, relaxed, v),
            Rmw::Xor => b.atomic_xor(u32_, ptr, scope, relaxed, v),
            _ => return Err(unsupported(inst)),
        };
        if returns {
            let bits = b.bitcast(self.types.i32_, old);
            self.store_i32(b, Reg::V(reg), bits);
        }
        self.flush_and_clear_ssa(b);
        b.branch(merge_at);

        // An unbound slot, another dimension or a float view: no write, the old value reads zero.
        b.label(else_l);
        self.block = else_l;
        if returns {
            self.store_i32(b, Reg::V(reg), zero);
        }
        self.flush_and_clear_ssa(b);
        b.branch(merge_at);

        b.label(merge_l);
        self.block = merge_l;
        Ok(())
    }
}
