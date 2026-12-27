//! Interpolation: a pixel shader's inputs, as the hardware interpolates them.
//!
//! A console pixel shader interpolates an attribute in two halves: a
//! `v_interp_p1*` produces the per-vertex part and `v_interp_p2*` combines
//! it with the barycentric of the sample being shaded. Vulkan does the whole
//! thing in the rasteriser, so the pair collapses to a load of the input
//! variable: the pipeline's interpolation state chooses the barycentric, and
//! the `p1` half stores nothing that any other instruction reads.
//!
//! The tracer already worked out which attribute and which barycentric each
//! site means (`Io::interps`), because that is a property of the signature.
//! So `p1` is a number the hardware produces only to feed `p2`, and `p2` is
//! the load.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::io::Interp;
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;

use super::{Emitter, unsupported};
use crate::Error;

/// `VICTORY_INTERP_F16=0`: `v_interp_p2_f16` writes a full f32 (old). On by default.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_INTERP_F16").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_INTERP_F16_KEEP=0`: `v_interp_p2_f16` with `op_sel[3] == 0` clears `VDST[31:16]` (old).
/// On by default: RDNA2 preserves the unwritten half in both `op_sel[3]` positions.
pub(crate) fn keep_high() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_INTERP_F16_KEEP").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_INTERP_MOV_F16=0`: `v_interp_mov_f32` of an `fp16` row writes a full f32 (old).
/// On by default: the instruction copies the raw LDS parameter dword (one f16 in `[15:0]`,
/// or a packed pair when `pack2` is set).
pub(crate) fn mov_f16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_INTERP_MOV_F16").map_or(true, |v| v.trim() != "0"))
}

impl<'a> Emitter<'a> {
    /// One interpolation instruction.
    pub(crate) fn interp(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let site = self.site;
        // The first half: nothing reads it except the second half, which is
        // the load, so it stores zero and the value never reaches an output.
        if inst.name().contains("_p1") {
            if let Some(dst) = dst_of(inst) {
                let zero = b.constant_i32(0);
                self.store_i32(b, dst, zero);
            }
            return Ok(());
        }
        let Some(interp) = self.io.interps.iter().find(|(at, _)| *at == site) else {
            return Err(Error::Unsupported {
                offset: inst.machine.offset,
                what: "an interpolation the tracer did not name",
            });
        };
        let attribute = match &interp.1 {
            Interp::Interpolated { attribute, .. } | Interp::Vertex { attribute, .. } => attribute,
        };
        let Some(row) = self
            .interface
            .interpolated(attribute.row, attribute.channel)
        else {
            return Err(Error::Unsupported {
                offset: inst.machine.offset,
                what: "an interpolation of an input the signature lacks",
            });
        };
        let dst = dst_of(inst).ok_or_else(|| unsupported(inst))?;
        // A whole `vec4` input is loaded and the channel picked out of it.
        let ty = row.variable.ty;
        let four = self.types.f32_4;
        let _ = four;
        let vector = b.load(ty, row.variable.id);
        let channel = u32::from(attribute.channel.min(3));
        let f32_ = self.types.f32_;
        let scalar = b.composite_extract(f32_, vector, channel);
        // `v_interp_p2_f16` (RDNA2 ISA, VOP3 interpolation; vodka `interphigh.rs`
        // as the spec): the omod then clamp apply to the f32 value, ONE f16
        // rounding follows, and the half lands in the low or (`op_sel[3]`) high
        // 16 bits of vdst with the other half kept. Consumers (`v_fma_mix_f32`
        // sel_lo, `v_cvt_f32_f16`, packed ops) read halves. `attrN.c high` was
        // mapped to the attribute's second row by the tracer (`PsInput::row2`).
        // `VICTORY_INTERP_F16=0`: the old full f32 in vdst.
        // `VICTORY_INTERP_F16_KEEP=0`: the old clear of `VDST[31:16]` when `op_sel[3] == 0`.
        if on()
            && let Fields::Valu(v) = &inst.fields
            && inst.name() == "v_interp_p2_f16"
        {
            let modified = self.output_modifier(b, scalar, v)?;
            let field = self.half_of_f32(b, modified);
            let bits = if keep_high() {
                self.finish_half_field_keep(b, inst, v, dst, field)?
            } else {
                self.finish_half_field(b, inst, v, dst, field)?
            };
            self.store_i32(b, dst, bits);
            return Ok(());
        }
        // `v_interp_mov_f32` copies the raw LDS parameter dword: for an `fp16` row that is
        // one half in `[15:0]` (high clear), or a packed pair when `pack2` is set.
        // `VICTORY_INTERP_MOV_F16=0`: the old full f32 in vdst.
        if mov_f16()
            && inst.name() == "v_interp_mov_f32"
            && let victory_shader::native::StageIo::Ps { inputs, .. } = &self.program.io
            && let Fields::Vintrp { attr: Operand::Attr { index, .. }, .. } = &inst.fields
            && let Some(ps_in) = inputs.iter().find(|i| i.attr == *index)
            && ps_in.fp16
        {
            let high = if ps_in.pack2 {
                let row2 = victory_shader::pack2::high_row(ps_in.row).unwrap_or(ps_in.row2);
                match self.interface.interpolated(row2, attribute.channel) {
                    Some(r2) => {
                        let v2 = b.load(r2.variable.ty, r2.variable.id);
                        b.composite_extract(f32_, v2, channel)
                    }
                    None => b.constant_f32(0.0),
                }
            } else {
                b.constant_f32(0.0)
            };
            let packed = self.pack_halves_rne(b, scalar, high);
            let bits = b.bitcast(self.types.i32_, packed);
            self.store_i32(b, dst, bits);
            return Ok(());
        }
        // The register file holds bit patterns, and a half-precision input
        // is a 32-bit float here: the console's f16 pair is the host's f32.
        let bits = b.bitcast(self.types.i32_, scalar);
        self.store_i32(b, dst, bits);
        Ok(())
    }
}

/// The register an interpolation writes.
fn dst_of(inst: &Inst) -> Option<Reg> {
    match &inst.fields {
        Fields::Vintrp { dst, .. } => Some(super::operands::register_of(*dst)),
        Fields::Valu(v) => match v.dst {
            Some(Operand::Vector { reg, .. }) => Some(Reg::V(reg)),
            Some(other) => Some(super::operands::register_of(other)),
            None => None,
        },
        _ => None,
    }
}
