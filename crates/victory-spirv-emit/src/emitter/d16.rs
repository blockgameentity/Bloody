//! MUBUF `buffer_load_format_d16_*` and `buffer_store_format_d16_*`: typed
//! buffer accesses whose registers hold half-precision channels, two to a
//! dword.
//!
//! A MUBUF access names no data format; as for the full-width forms
//! ([`super::names::typed_dwords`]) the buffer is taken to hold one 32-bit
//! float per channel, so a load reads `c` floats and rounds each to half
//! (`OpPackHalf2x16`, SPIR-V's only rounding to half without the `Float16`
//! capability), and a store widens halves back (`OpUnpackHalf2x16`). Channel
//! `2j` is the low half of `v[reg + j]` and `2j + 1` the high one; an odd
//! count leaves the high half of the last register as it was.

use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::memory_guard::DWORD;
use super::names::ReadValue;
use super::trans::Glsl;
use super::{Emitter, unsupported};
use crate::Error;

/// The channels of a `*_format_d16_<channels>` mnemonic; the `_hi` forms
/// (which write the high half of one register) are not in the answer.
pub(crate) fn d16_channels(name: &str) -> Option<u8> {
    match name.split_once("format_d16_")?.1 {
        "x" => Some(1),
        "xy" => Some(2),
        "xyz" => Some(3),
        "xyzw" => Some(4),
        _ => None,
    }
}

impl<'a> Emitter<'a> {
    /// The access at `base_u64 + offset`, for the registers from `reg`.
    pub(super) fn buffer_d16(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        at: (Id, Id),
        reg: u8,
        channels: u8,
        storing: bool,
    ) -> Result<(), Error> {
        let (base_u64, offset) = at;
        let (u32_, i32_, f32_) = (self.types.u32_, self.types.i32_, self.types.f32_);
        if storing {
            let mut values = Vec::with_capacity(usize::from(channels));
            for k in 0..channels {
                let register = Reg::V(reg.wrapping_add(k / 2));
                let value = self.load_i32(b, self.read_value(inst, register));
                let value = value.ok_or_else(|| unsupported(inst))?;
                let bits = b.bitcast(u32_, value);
                let pair = self.glsl(b, self.types.f32_2, Glsl::UnpackHalf2x16, &[bits]);
                let half = b.composite_extract(f32_, pair, u32::from(k % 2));
                values.push(b.bitcast(u32_, half));
            }
            return self.guarded_store_u64(b, base_u64, offset, &values);
        }
        // The old registers, for the half an odd count does not write.
        let mut old = Vec::new();
        for j in 0..channels.div_ceil(2) {
            let value = self.load_i32(b, self.read_value(inst, Reg::V(reg.wrapping_add(j))));
            old.push(value.ok_or_else(|| unsupported(inst))?);
        }
        // The channels land in scratch variables, so the registers after the
        // last one written keep their contents.
        let scratch: Vec<Id> = (0..channels).map(|_| self.new_variable(b, i32_)).collect();
        let min_addr = b.constant_u64(super::memory_guard::MIN_DEVICE_ADDRESS);
        let live = b.uge(self.types.bool_, base_u64, min_addr);
        // `VICTORY_PTR_CHECK`: the same admission test the full-width load
        // takes, so a half-width read is refused outside every imported range
        // instead of faulting. The span is the channels' dwords: `channels`
        // halves live two to a dword, so `(channels + 1) / 2` of them.
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                let span = u64::from(channels.div_ceil(2)) * u64::from(DWORD);
                let inside = self.ptr_check_admits(b, check, base_u64, offset, span);
                b.logical_and(self.types.bool_, live, inside)
            }
        };
        let then_label = b.reserve_label().label;
        let else_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, else_block, merge_block) =
            (b.at(then_label), b.at(else_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, else_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let base = b.convert_u_to_ptr(ptr_ty, base_u64);
        let base_idx = self.dword_index(b, offset);
        for (k, &variable) in scratch.iter().enumerate() {
            let ptr = self.dword_pointer_at(b, base, base_idx, k as u8);
            let value = b.load_aligned(u32_, ptr, 4);
            let bits = b.bitcast(i32_, value);
            b.store(variable, bits);
        }
        b.branch(merge_block);

        b.label(else_label);
        self.block = else_label;
        let zero = b.constant_i32(0);
        for &variable in &scratch {
            b.store(variable, zero);
        }
        // Counted like the full-width load's refusal: this site had the
        // admission test but wrote no tally, so a run's counter under-reported
        // by every half-width read of a bad address.
        if let Some(check) = self.ptr_check {
            self.ptr_check_refused(b, check, live);
        }
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let mut halves = Vec::with_capacity(scratch.len());
        for &variable in &scratch {
            let bits = b.load(i32_, variable);
            halves.push(b.bitcast(f32_, bits));
        }
        for (j, pair) in halves.chunks(2).enumerate() {
            let low = pair[0];
            let high = pair.get(1).copied().unwrap_or_else(|| b.constant_f32(0.0));
            let both = b.composite_construct(self.types.f32_2, &[low, high]);
            let mut packed = self.glsl(b, u32_, Glsl::PackHalf2x16, &[both]);
            packed = b.bitcast(i32_, packed);
            if pair.len() == 1 {
                let keep = b.constant_i32(0xFFFF_0000_u32 as i32);
                let kept = b.bitwise_and(i32_, old[j], keep);
                packed = b.bitwise_or(i32_, packed, kept);
            }
            self.store_i32(b, Reg::V(reg.wrapping_add(j as u8)), packed);
        }
        Ok(())
    }
}
