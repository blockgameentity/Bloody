//! `VICTORY_IMAGE_ATOMIC64` (on by default, keyed; `0` = skipped as before): the 64-bit `image_atomic_umax` of the pixel programs.
//!
//! The title's alpha prepass (`PS_AlphaPrepass`, glass) keeps the nearest layer of a pixel with
//! `image_atomic_umax v[n:n+1] dmask:0x3` on `R32G32` images: the high dword is the device depth (reverse Z,
//! nearest wins), the low one the packed normal and roughness, or the motion. Skipped (`image_atomic.rs`),
//! those images stay cleared, the alpha tile list (`sr_tracing:CS_Tiling_Generate_Alpha`) stays empty and
//! glass gets no reflection.
//!
//! Vulkan's 64-bit image atomics need an `R64` view, which an `R32G32` image we bind has not. A fragment only
//! touches its own texel here, so with `VK_EXT_fragment_shader_interlock` the read, the compare and the
//! write are one step when the whole program is the critical section (`interlock.rs`): `OpImageRead`, an
//! unsigned 64-bit compare, `OpImageWrite`, through `Coherent` aliases of Set 2. This orders fragments of
//! *one pixel* only: a program that addressed another fragment's texel would race. None does: every one of the archive's
//! 952 is addressed by the truncated pixel position (`examples/image_atomic64_census.rs`, `addr`). Everything else (compute,
//! other operations and dimensions, no interlock on the device) is skipped as before.

use victory_shader::gfx10::Fields;
use victory_shader::ir::{Inst, Program, Reg};
use victory_shader::native::{HwStage, NativeProgram};
use victory_spirv::Id;
use victory_spirv::builder::{Builder, ImageOperands};
use victory_spirv::enums::StorageClass;

use super::{Emitter, ImageDim, ImageOp, SAMPLED_COUNT, StorageBinding, unsupported};
use crate::Error;
use crate::module::Module;

/// `VICTORY_IMAGE_ATOMIC64=0`: skipped as before. On by default.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let read = || std::env::var("VICTORY_IMAGE_ATOMIC64").map_or(true, |v| v.trim() != "0");
    // Tests flip it (the switch census makes both sides in one process).
    (if cfg!(test) { read() } else { *ON.get_or_init(read) }) && super::image_atomic::on()
}

/// Whether `inst` is the form served here.
fn served(inst: &Inst) -> bool {
    matches!(&inst.fields, Fields::Image { dim, dmask: 0x3, .. }
        if inst.name() == "image_atomic_umax" && ImageDim::for_op(*dim, ImageOp::Store) == ImageDim::TwoD)
}

fn holds(ir: &Program) -> bool {
    ir.blocks.iter().flat_map(|blk| blk.insts.iter()).any(served)
}

/// Whether `program` must run as an interlock's critical section for its 64-bit image atomics.
pub(crate) fn wanted(program: &NativeProgram, ir: &Program) -> bool {
    on() && program.stage == HwStage::Ps && victory_shader::interlock::enabled() && holds(ir)
}

/// The archive census runs pixel programs as compute (`ARCHDIFF_PS_AS_CS`), one lane at a time: there the atomic is
/// made without a section, or nothing of it would be compared.
fn compared(program: &NativeProgram, ir: &Program) -> bool {
    cfg!(test) && on() && program.stage == HwStage::Cs && std::env::var_os("ARCHDIFF_PS_AS_CS").is_some() && holds(ir)
}

impl Emitter<'_> {
    /// Declares the `Coherent` aliases (float, uint) when this program is [`wanted`].
    pub(crate) fn declare_atomics64(&mut self, module: &mut Module) {
        if !wanted(self.program, self.ir) && !compared(self.program, self.ir) {
            return;
        }
        for uint in [false, true] {
            let (v, image) = module.coherent_alias(ImageDim::TwoD.shape(), uint, SAMPLED_COUNT);
            self.atomic64_bindings[usize::from(uint)] = StorageBinding { image, block: v.id };
        }
    }

    /// The read-compare-write of a [`served`] instruction; `false` when it is to be skipped.
    pub(crate) fn image_atomic64(&mut self, b: &mut Builder, inst: &Inst, reg: u8, returns: bool) -> Result<bool, Error> {
        let bindings = self.atomic64_bindings;
        if bindings[0].block == Id(0) || !served(inst) {
            return Ok(false);
        }
        let Fields::Image { addr, rsrc, a16, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let new = self.dword_values(b, inst, reg, 2)?;
        let (index, is_uint, dim_ok) = self.image_slot_info(b, inst, *rsrc, ImageDim::TwoD);
        let (bool_, u32_, i32_) = (self.types.bool_, self.types.u32_, self.types.i32_);
        let zero = b.constant_i32(0);
        let nonzero = b.inotequal(bool_, index, zero);
        let bound = b.logical_and(bool_, nonzero, dim_ok);
        let coordinate = self.image_int_coord(b, inst, addr, ImageDim::TwoD, *a16);
        if returns {
            // The old value of an unbound slot reads zero.
            self.store_i32(b, Reg::V(reg), zero);
            self.store_i32(b, Reg::V(reg.wrapping_add(1)), zero);
        }
        self.flush_and_clear_ssa(b);
        let [go, merge, uint_l, float_l] = std::array::from_fn(|_| b.reserve_label().label);
        let (go_at, merge_at, uint_at, float_at) = (b.at(go), b.at(merge), b.at(uint_l), b.at(float_l));
        b.selection_merge(merge_at, 0);
        b.branch_conditional(bound, go_at, merge_at);
        b.label(go);
        self.block = go;
        let inner = b.reserve_label().label;
        let inner_at = b.at(inner);
        b.selection_merge(inner_at, 0);
        b.branch_conditional(is_uint, uint_at, float_at);
        for (label, uint) in [(uint_l, true), (float_l, false)] {
            b.label(label);
            self.block = label;
            let binding = bindings[usize::from(uint)];
            let (scalar, vec4) =
                if uint { (u32_, self.types.u32_4) } else { (self.types.f32_, self.types.f32_4) };
            let ptr = b.pointer(StorageClass::UniformConstant, binding.image);
            let at = b.access_chain(ptr, binding.block, &[index]);
            let image = b.load(binding.image, at);
            let texel = b.image_read(vec4, image, coordinate, ImageOperands::None);
            let old: [Id; 2] = std::array::from_fn(|k| {
                let c = b.composite_extract(scalar, texel, k as u32);
                if uint { c } else { b.bitcast(u32_, c) }
            });
            // (hi, lo) as one unsigned 64-bit value: new > old.
            let high_above = b.ugt(bool_, new[1], old[1]);
            let high_same = b.iequal(bool_, new[1], old[1]);
            let low_above = b.ugt(bool_, new[0], old[0]);
            let tie = b.logical_and(bool_, high_same, low_above);
            let above = b.logical_or(bool_, high_above, tie);
            if returns {
                for (k, old) in (0u8..).zip(old) {
                    let bits = b.bitcast(i32_, old);
                    self.store_i32(b, Reg::V(reg.wrapping_add(k)), bits);
                }
                self.flush_and_clear_ssa(b);
            }
            let (write, done) = (b.reserve_label().label, b.reserve_label().label);
            let (write_at, done_at) = (b.at(write), b.at(done));
            b.selection_merge(done_at, 0);
            b.branch_conditional(above, write_at, done_at);
            b.label(write);
            self.block = write;
            let pad = if uint { b.constant_u32(0) } else { b.constant_f32(0.0) };
            let [lo, hi] = [new[0], new[1]].map(|v| if uint { v } else { b.bitcast(scalar, v) });
            let value = b.composite_construct(vec4, &[lo, hi, pad, pad]);
            b.image_write(image, coordinate, value);
            b.branch(done_at);
            b.label(done);
            self.block = done;
            b.branch(inner_at);
        }
        b.label(inner);
        self.block = inner;
        b.branch(merge_at);
        b.label(merge);
        self.block = merge;
        Ok(true)
    }
}
