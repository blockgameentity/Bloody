//! M0-relative VGPR moves: `v_movrels_b32` and `v_movreld_b32`.
//!
//! The register file is one `OpVariable` per dword ([`super::registers`]),
//! so a register chosen by a run-time index has no address to index. The
//! index here is M0, a wave-uniform scalar, and the instruction can only
//! name registers from its operand up to the program's last VGPR (the IR
//! records the same range in its reads and writes), so the access is a
//! selection over that range:
//!
//! * `v_movrels_b32 vdst, vsrc`: `vdst = v[vsrc + M0]` is a chain of
//!   `OpSelect (M0 == k) ? v[vsrc + k] : previous`, `k` from 0;
//! * `v_movreld_b32 vdst, vsrc`: `v[vdst + M0] = vsrc` stores to each
//!   `v[vdst + k]` the selection `(M0 == k) ? vsrc : v[vdst + k]`.
//!
//! An M0 past the range selects nothing: the read gives 0 and the write is
//! dropped, where the hardware's result is undefined. An array-backed
//! register file would make this one `OpAccessChain`, but it would also give
//! up the per-register variables every other arm, the guards and the phis
//! rely on, and the VGPR counts of the programs that use these are small.

use victory_shader::gfx10::{Operand, Valu};
use victory_shader::ir::{Inst, M0, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::{Emitter, unsupported};
use crate::Error;

impl<'a> Emitter<'a> {
    /// `v_movrels_b32` or `v_movreld_b32`.
    pub(super) fn movrel(&mut self, b: &mut Builder, inst: &Inst, v: &Valu) -> Result<(), Error> {
        let i32_ = self.types.i32_;
        let m0_var = self.var_of(b, Reg::S(M0));
        let m0 = b.load(i32_, m0_var);
        let vgprs = self.ir.vgprs;
        let (Some(Operand::Vector { reg: dst, .. }), Some(&src)) = (v.dst, v.src.first()) else {
            return Err(unsupported(inst));
        };
        if inst.name() == "v_movrels_b32" {
            let Operand::Vector { reg: base, .. } = src else {
                return Err(unsupported(inst));
            };
            let mut result = b.constant_i32(0);
            for k in 0..vgprs.saturating_sub(u16::from(base)) {
                let reg = Reg::V((u16::from(base) + k) as u8);
                let chosen = self.is_index(b, m0, k);
                let var = self.var_of(b, reg);
                let value = b.load(i32_, var);
                result = b.select(i32_, chosen, value, result);
            }
            self.store_i32(b, Reg::V(dst), result);
        } else {
            let value = self.bits_of(b, inst, src);
            for k in 0..vgprs.saturating_sub(u16::from(dst)) {
                let reg = Reg::V((u16::from(dst) + k) as u8);
                let chosen = self.is_index(b, m0, k);
                let var = self.var_of(b, reg);
                let old = b.load(i32_, var);
                let new = b.select(i32_, chosen, value, old);
                self.store_i32(b, reg, new);
            }
        }
        Ok(())
    }

    /// Whether `m0 == k`.
    fn is_index(&mut self, b: &mut Builder, m0: Id, k: u16) -> Id {
        let k = b.constant_i32(i32::from(k));
        b.iequal(self.types.bool_, m0, k)
    }
}
