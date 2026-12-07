//! Inline 32-bit root constants (`Set*Root32BitConstant(s)`), seeded into
//! their user-data SGPRs in the entry block.
//!
//! Each `RootParam` with `RootType::Constants` arrives in `sgprs` consecutive
//! user-data SGPRs starting at `stage.user_sgpr(entry.user_data)`. The host
//! packs those dwords into slots `64..128` of the 1024-byte parameter slice
//! (`set 0, binding 0`, `struct { u64[] }`) and writes the starting `u64`
//! index (`64..128`) into `block[entry.slot]` (or `0` when unset).
//!
//! Without this, every shader that reads root constants (such as loop counts
//! in `WindNew:CS_ApplyAeroWakesToWindField`, `CS_DensityMap`, `CS_RainMap`,
//! `CS_CloudMap`, and draw/object indices in graphics shaders) read
//! uninitialized function variables — causing loops to spin to the 65,535
//! bound (343 ms/dispatch in `world-rel-75`).

use victory_shader::RootType;
use victory_shader::ir::Reg;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;

/// First `u64` slot in the 1024-byte parameter slice that holds packed 32-bit
/// root constants (slots `0..64` are root parameter addresses/indices).
pub(crate) const CONSTANTS_BASE_SLOT: u32 = 64;

/// Total `u64` slots in one 1024-byte parameter slice.
pub(crate) const SLICE_U64_SLOTS: u32 = 128;

impl<'a> Emitter<'a> {
    /// Loads every `RootType::Constants` user-data SGPR that the program reads
    /// as an input from the parameter block (`set 0, binding 0`).
    pub(crate) fn load_root_constants(&mut self, b: &mut Builder) {
        let Some(block) = self.parameters else {
            return;
        };
        let entries: Vec<_> = self
            .program
            .layout
            .iter()
            .filter(|e| e.root == RootType::Constants && e.sgprs > 0)
            .cloned()
            .collect();
        if entries.is_empty() {
            return;
        }
        let u64_ = b.int(64, false);
        let ptr_ty = b.pointer(StorageClass::StorageBuffer, u64_);
        let array = b.runtime_array(u64_);
        let array_ty = b.pointer(StorageClass::StorageBuffer, array);
        let member = b.constant_u32(0);
        let u32_ty = self.types.u32_;
        let bool_ty = self.types.bool_;
        let zero_u32 = b.constant_u32(0);
        let shift32 = b.constant_u64(32);
        let min_base = b.constant_u32(CONSTANTS_BASE_SLOT);
        let max_end = b.constant_u32(SLICE_U64_SLOTS);

        for entry in entries {
            let sgprs = entry.sgprs.min(64);
            // Collect only the constant SGPRs this program actually reads as inputs.
            let wanted: Vec<(u32, Reg)> = (0..sgprs)
                .filter_map(|i| {
                    let s = self
                        .program
                        .stage
                        .user_sgpr(entry.user_data.wrapping_add(i as u8));
                    let reg = Reg::S(s);
                    self.ir.inputs.iter().any(|(r, _)| *r == reg).then_some((i, reg))
                })
                .collect();
            if wanted.is_empty() {
                continue;
            }
            let pairs = sgprs.div_ceil(2);
            let pairs_const = b.constant_u32(pairs);

            let arr = b.access_chain(array_ty, block, &[member]);
            let slot_idx = b.constant_u32(u32::from(entry.slot));
            let slot_ptr = b.access_chain(ptr_ty, arr, &[slot_idx]);
            let base_u64 = b.load(u64_, slot_ptr);
            let base = b.uconvert(u32_ty, base_u64);

            // Valid iff `base >= 64 && base + pairs <= 128` (and no wrap).
            let ge_min = b.uge(bool_ty, base, min_base);
            let end = b.iadd(u32_ty, base, pairs_const);
            let le_max = b.ule(bool_ty, end, max_end);
            let no_wrap = b.uge(bool_ty, end, base);
            let in_range = b.logical_and(bool_ty, ge_min, le_max);
            let valid = b.logical_and(bool_ty, in_range, no_wrap);
            let safe_base = b.select(u32_ty, valid, base, zero_u32);

            for (i, reg) in wanted {
                let pair_off = b.constant_u32(i / 2);
                let idx = b.iadd(u32_ty, safe_base, pair_off);
                let elem_ptr = b.access_chain(ptr_ty, arr, &[idx]);
                let pair = b.load(u64_, elem_ptr);
                let shifted = if i % 2 == 1 {
                    b.shift_right_logical(u64_, pair, shift32)
                } else {
                    pair
                };
                let raw = b.uconvert(u32_ty, shifted);
                let value = b.select(u32_ty, valid, raw, zero_u32);
                self.store_i32(b, reg, value);
            }
        }
    }
}
