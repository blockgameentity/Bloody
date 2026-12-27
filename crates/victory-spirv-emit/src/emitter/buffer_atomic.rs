//! MUBUF `buffer_atomic_*`: the 32-bit read-modify-writes through a
//! descriptor's address.

use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::lds_rmw::Combine;
use super::memory_guard::DWORD;
use super::names::ReadValue;
use super::{Emitter, unsupported};
use crate::Error;

/// `Scope::Device`: a buffer atomic is visible to every workgroup.
pub(super) const DEVICE: u32 = 1;

/// No memory-ordering semantics: the console's buffer atomics are relaxed.
pub(super) const RELAXED: u32 = 0;

/// The read-modify-write a `buffer_atomic_*` mnemonic names.
#[derive(Clone, Copy)]
pub(super) enum Rmw {
    Swap,
    CmpSwap,
    Add,
    Sub,
    SMin,
    UMin,
    SMax,
    UMax,
    And,
    Or,
    Xor,
    /// The wrapping counters and the float forms: no SPIR-V atomic is exactly
    /// their rule, so a compare-and-swap loop does them.
    Inc,
    Dec,
    FMin,
    FMax,
    FCmpSwap,
}

impl Rmw {
    /// The combine of the loop forms.
    fn combine(self) -> Option<Combine> {
        Some(match self {
            Rmw::Inc => Combine::Inc,
            Rmw::Dec => Combine::Dec,
            Rmw::FMin => Combine::MinF,
            Rmw::FMax => Combine::MaxF,
            Rmw::FCmpSwap => Combine::FCmpSwap,
            _ => return None,
        })
    }

    /// A `global_atomic_*` / `flat_atomic_*` mnemonic.
    pub(super) fn of_flat(name: &str) -> Option<Rmw> {
        let op = name.strip_prefix("global_atomic_").or_else(|| name.strip_prefix("flat_atomic_"))?;
        Rmw::of(&format!("buffer_atomic_{op}"))
    }

    /// The 32-bit forms; the `_x2`, `inc`, `dec`, `csub` and float ones stay
    /// refused (no SPIR-V instruction is exactly their rule).
    pub(super) fn of(name: &str) -> Option<Rmw> {
        Some(match name.strip_prefix("buffer_atomic_")? {
            "swap" => Rmw::Swap,
            "cmpswap" => Rmw::CmpSwap,
            "add" => Rmw::Add,
            "sub" => Rmw::Sub,
            "smin" => Rmw::SMin,
            "umin" => Rmw::UMin,
            "smax" => Rmw::SMax,
            "umax" => Rmw::UMax,
            "and" => Rmw::And,
            "or" => Rmw::Or,
            "xor" => Rmw::Xor,
            "inc" => Rmw::Inc,
            "dec" => Rmw::Dec,
            "fmin" => Rmw::FMin,
            "fmax" => Rmw::FMax,
            "fcmpswap" => Rmw::FCmpSwap,
            _ => return None,
        })
    }
}

impl<'a> Emitter<'a> {
    /// The `n` dwords of `v[reg..]` the instruction reads, as `u32`.
    pub(super) fn dword_values(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        reg: u8,
        n: u8,
    ) -> Result<Vec<Id>, Error> {
        let mut vals = Vec::with_capacity(usize::from(n));
        for k in 0..n {
            let value = self.load_i32(b, self.read_value(inst, Reg::V(reg.wrapping_add(k))));
            let Some(value) = value else {
                return Err(unsupported(inst));
            };
            vals.push(b.bitcast(self.types.u32_, value));
        }
        Ok(vals)
    }

    /// `buffer_atomic_*` on the dword at `at.0 + at.1` (base, byte offset).
    ///
    /// `v[data_reg]` is the operand (for `cmpswap`, `v[reg]` is the new value and
    /// `v[reg+1]` the compare value). With `glc` the old memory value comes
    /// back in `v[reg]`; a null base discards the write and returns zero, the
    /// console's rule for an unbound buffer.
    pub(super) fn buffer_atomic(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        rmw: Rmw,
        at: (Id, Id),
        data_reg: u8,
        dst: Option<u8>,
    ) -> Result<(), Error> {
        let count = if matches!(rmw, Rmw::CmpSwap | Rmw::FCmpSwap) { 2 } else { 1 };
        let operands = self.dword_values(b, inst, data_reg, count)?;
        let fold = self.folds_atomic(inst, dst.is_some());
        self.atomic_with(b, rmw, at, &operands, dst, fold)
    }

    /// [`Self::buffer_atomic`] with its operands (`u32` dwords) already in hand.
    pub(super) fn atomic_values(
        &mut self,
        b: &mut Builder,
        rmw: Rmw,
        at: (Id, Id),
        operands: &[Id],
        dst: Option<u8>,
    ) -> Result<(), Error> {
        self.atomic_with(b, rmw, at, operands, dst, false)
    }

    /// `fold`: the host subgroup's lanes add as one ([`super::atomic_fold`]).
    fn atomic_with(
        &mut self,
        b: &mut Builder,
        rmw: Rmw,
        at: (Id, Id),
        operands: &[Id],
        dst: Option<u8>,
        fold: bool,
    ) -> Result<(), Error> {
        let (base_u64, offset) = at;
        let min_addr = b.constant_u64(super::memory_guard::MIN_DEVICE_ADDRESS);
        let live = b.uge(self.types.bool_, base_u64, min_addr);
        // `VICTORY_PTR_CHECK`: an atomic outside every imported range must not
        // touch memory *at all*, so the admission test joins the same branch
        // the null check already takes. The `else` arm is what makes that true:
        // it stores zero and never reaches the atomic, which is why this site
        // needed no selection around the instruction itself -- the existing
        // structure already is one.
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                let inside = self.access_admits(b, check, base_u64, offset, u64::from(DWORD));
                b.logical_and(self.types.bool_, live, inside)
            }
        };
        self.flush_and_clear_ssa(b);
        let then_label = b.reserve_label().label;
        let else_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let then_block = b.at(then_label);
        let else_block = b.at(else_label);
        let merge_block = b.at(merge_label);
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, else_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let base = self.direct_ptr(b, ptr_ty, base_u64);
        let ptr = self.dword_pointer(b, base, offset, 0);
        let u32_ = self.types.u32_;
        let v = operands[0];
        // Scope and semantics are ids of constants, not literals.
        let scope = b.constant_u32(DEVICE).0;
        let relaxed = b.constant_u32(RELAXED).0;
        let old = match rmw {
            Rmw::Add | Rmw::Sub if fold => {
                // Without `dst` nobody reads the old value.
                self.folded_atomic(b, rmw, ptr, at, v, dst.is_some()).unwrap_or(v)
            }
            Rmw::Swap => b.atomic_exchange(u32_, ptr, scope, relaxed, v),
            // `OpAtomicCompareExchange` stores `value` when memory equals
            // `comparator`, and returns the old content either way.
            Rmw::CmpSwap => {
                b.atomic_compare_exchange(u32_, ptr, scope, relaxed, relaxed, v, operands[1])
            }
            Rmw::Add => b.atomic_iadd(u32_, ptr, scope, relaxed, v),
            Rmw::Sub => b.atomic_isub(u32_, ptr, scope, relaxed, v),
            Rmw::SMin => b.atomic_smin(u32_, ptr, scope, relaxed, v),
            Rmw::UMin => b.atomic_umin(u32_, ptr, scope, relaxed, v),
            Rmw::SMax => b.atomic_smax(u32_, ptr, scope, relaxed, v),
            Rmw::UMax => b.atomic_umax(u32_, ptr, scope, relaxed, v),
            Rmw::And => b.atomic_and(u32_, ptr, scope, relaxed, v),
            Rmw::Or => b.atomic_or(u32_, ptr, scope, relaxed, v),
            Rmw::Xor => b.atomic_xor(u32_, ptr, scope, relaxed, v),
            other => {
                let combine = other.combine().expect("a loop form");
                self.cas_loop(b, combine, ptr, operands, DEVICE)
            }
        };
        self.devmem_mark(b, base_u64, offset);
        if let Some(dst) = dst {
            let bits = b.bitcast(self.types.i32_, old);
            self.store_i32(b, Reg::V(dst), bits);
        }
        self.flush_and_clear_ssa(b);
        b.branch(merge_block);

        b.label(else_label);
        self.block = else_label;
        if let Some(dst) = dst {
            let zero = b.constant_i32(0);
            self.store_i32(b, Reg::V(dst), zero);
        }
        // The refusal is counted like the load's: an atomic that never reached
        // memory is the same title word used as a pointer, and the count is
        // what the report reads back (`victory_vulkan::sanitize::refused`).
        if let Some(check) = self.ptr_check {
            self.ptr_check_refused(b, check, live);
        }
        self.flush_and_clear_ssa(b);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        Ok(())
    }
}
