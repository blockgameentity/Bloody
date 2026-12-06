//! Null-address guards and table-descriptor indirection for
//! `PhysicalStorageBuffer` loads and stores.
//!
//! A root parameter the title has not set holds `0` in the descriptor block.
//! Converting `0` with `OpConvertUToPtr` and dereferencing it faults the GPU's
//! MMU with no validation message and hangs the queue. Guarding every physical
//! access on `addr != 0` matches the console's rule (an unbound buffer reads as
//! zero and discards writes) without risking a lost device.
//!
//! For a buffer descriptor loaded out of a descriptor table (`Source::Loaded`),
//! `victory-gpu` writes the resolved 64-bit Vulkan device address at byte
//! offset `+16` inside each 32-byte descriptor slot. `resolve_table_address`
//! performs that one null-guarded `u64` indirection so `s_buffer_load_*` and
//! `buffer_load_*` read the actual CBV/SRV buffer instead of the table bytes.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_shader::resource::Address;
use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::body::unsupported;
use super::{Emitter, SAMPLED_COUNT};
use crate::Error;

/// Alignment of a 32-bit dword access.
pub(super) const DWORD: u32 = 4;

/// Maximum clamped byte offset within an imported range.
const IMPORT_SPAN: u32 = 64 * 1024 * 1024;

/// Byte offset inside each 32-byte descriptor slot where `victory-gpu` writes
/// the resolved 64-bit Vulkan device address of the view's underlying buffer.
const SLOT_DEV_ADDR_OFFSET: u32 = 16;

/// Magic tag (`"vVIE"`, `0x4549_5676`) written at byte `+0` of every 32-byte
/// descriptor slot. Checking this before reading `+16` prevents non-table root
/// buffers from having their payload bytes dereferenced as 64-bit pointers.
pub(crate) const VIEW_TAG: u32 = 0x4549_5676;

/// Reserved ids for per-module helper functions, emitted lazily after `main`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HelperFns {
    pub admits: Option<Id>,
    pub refused: Option<Id>,
    pub resolve_table: Option<Id>,
}

impl<'a> Emitter<'a> {
    /// MIMG: `image_sample`, through set 1's combined image samplers.
    ///
    /// When `rsrc` is a scalar T# loaded from a stamped descriptor table
    /// (`s[code] == VIEW_TAG`), `s[code + 6]` holds the bound Set 1 texture
    /// slot (`1..SAMPLED_COUNT`, or `0` for the stand-in).
    pub(crate) fn image_sample(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            ..
        } = &inst.fields
        else {
            return Err(unsupported(inst));
        };
        let dmask = *dmask;
        let raw_tag = self.bits_of(b, inst, *rsrc);
        let index = match *rsrc {
            Operand::Scalar { code, .. } if code < 100 => {
                let slot_word = self.bits_of(
                    b,
                    inst,
                    Operand::Scalar {
                        code: code.wrapping_add(6),
                        dwords: 1,
                    },
                );
                let magic = b.constant_i32(VIEW_TAG as i32);
                let is_table = b.iequal(self.types.bool_, raw_tag, magic);
                // Set 1 has SAMPLED_COUNT = 262,144 entries, not 256: the
                // old 8-bit mask turned slot 319 into 63, so a composite
                // sampling a texture bound above 255 read a different one
                // (the black frame). Keep the whole slot.
                let mask = b.constant_i32(SAMPLED_COUNT as i32 - 1);
                let masked = b.bitwise_and(self.types.i32_, slot_word, mask);
                let zero = b.constant_i32(0);
                b.select(self.types.i32_, is_table, masked, zero)
            }
            _ => {
                let mask = b.constant_i32(SAMPLED_COUNT as i32 - 1);
                b.bitwise_and(self.types.i32_, raw_tag, mask)
            }
        };
        let combined = self.types.sampled;
        let ptr = b.pointer(StorageClass::UniformConstant, combined);
        let at = b.access_chain(ptr, self.types.sampled_block, &[index]);
        let sampled = b.load(combined, at);
        let u = self.float_of(b, inst, addr[0], None, 0)?;
        let v = match addr.get(1) {
            Some(second) => self.float_of(b, inst, *second, None, 1)?,
            None => match addr[0] {
                Operand::Vector { reg, dwords } if dwords >= 2 => {
                    let second = Operand::Vector {
                        reg: reg.wrapping_add(1),
                        dwords: 1,
                    };
                    self.float_of(b, inst, second, None, 1)?
                }
                _ => b.constant_f32(0.0),
            },
        };
        let coordinate = b.composite_construct(self.types.f32_2, &[u, v]);
        // Only a fragment stage has the derivatives an implicit LOD takes: a
        // compute or vertex stage's `image_sample` is the top level, as
        // `spirv-val` requires there ("ImplicitLod instructions require
        // DerivativeGroup*KHR ... for GLCompute"), which refused the compute
        // pipeline whose dispatches were every one this title records.
        let texel = if self.stage() == crate::module::Stage::Pixel {
            b.image_sample_implicit_lod(
                self.types.f32_4,
                sampled,
                coordinate,
                victory_spirv::builder::ImageOperands::None,
            )
        } else {
            let lod = b.constant_f32(0.0);
            b.image_sample_explicit_lod(
                self.types.f32_4,
                sampled,
                coordinate,
                victory_spirv::builder::ImageOperands::Some(0x2, &[lod]),
            )
        };
        let Operand::Vector { reg, .. } = data else {
            return Err(unsupported(inst));
        };
        let reg = *reg;
        // `dmask` picks the components, and they land in consecutive
        // registers from `data`: `dmask:0x8` writes the alpha to `data` and
        // nothing else. Writing all four (as this did) handed a font shader
        // red for alpha -- every glyph a solid box -- and overwrote the two
        // registers after `data`, which held the vertex colour. A gather
        // returns four texels of the one component `dmask` names.
        let gather = inst.name().starts_with("image_gather4");
        let dmask = if gather || dmask == 0 { 0xF } else { dmask };
        let mut to = 0u8;
        for k in 0..4u8 {
            if dmask >> k & 1 == 0 {
                continue;
            }
            let part = b.composite_extract(self.types.f32_, texel, u32::from(k));
            let bits = b.bitcast(self.types.i32_, part);
            self.store_i32(b, Reg::V(reg.wrapping_add(to)), bits);
            to += 1;
        }
        Ok(())
    }

    /// Adds an SMEM `s_buffer_load_*` immediate + `soffset` to `offset`,
    /// clamped to `IMPORT_SPAN`.
    pub(crate) fn add_smem_offset(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        mut offset: Id,
        imm: i32,
        soffset: Operand,
    ) -> Id {
        if imm != 0 {
            let add = b.constant_u32(imm as u32);
            offset = b.iadd(self.types.u32_, offset, add);
        }
        if !matches!(
            soffset,
            Operand::Scalar { code: 125, .. } | Operand::Const(128)
        ) {
            let bits = self.bits_of(b, inst, soffset);
            let add = b.bitcast(self.types.u32_, bits);
            offset = b.iadd(self.types.u32_, offset, add);
        }
        let ceiling = b.constant_u32(IMPORT_SPAN);
        let over = b.ugt(self.types.bool_, offset, ceiling);
        b.select(self.types.u32_, over, ceiling, offset)
    }
    /// Reads the 64-bit buffer device address stored at `table_addr + 16`,
    /// returning `0` if the table's root parameter is null, via the per-module
    /// `resolve_table_address` helper function.
    pub(crate) fn resolve_table_address(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: Address,
    ) -> Result<Id, Error> {
        let table_u64 = self.base_address(b, inst, table_addr)?;
        let table_off = self.byte_offset(b, table_addr)?;
        let u64_ = b.int(64, false);
        let fn_id = *self.helpers.resolve_table.get_or_insert_with(|| b.id());
        Ok(b.call(u64_, fn_id, &[table_u64, table_off]))
    }

    /// Emits the body of the per-module `resolve_table_address` helper `OpFunction`.
    fn emit_resolve_table_fn(&mut self, b: &mut Builder, fn_id: Id) {
        let u64_ = b.int(64, false);
        let (function, params) = b.function_with_params_at(
            fn_id,
            "resolve_table_address",
            u64_,
            &[u64_, self.types.u32_],
            victory_spirv::enums::function_control::DONT_INLINE,
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [table_u64, table_off] = [params[0], params[1]];
        let zero64 = b.constant_u64(0);
        let out_var = self.new_variable(b, u64_);
        b.store(out_var, zero64);

        let ok = b.inotequal(self.types.bool_, table_u64, zero64);
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let then_block = b.at(then_label);
        let merge_block = b.at(merge_label);
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let base = b.convert_u_to_ptr(ptr_ty, table_u64);
        let tag_ptr = self.dword_pointer(b, base, table_off, 0);
        let tag = b.load_aligned(self.types.u32_, tag_ptr, DWORD);
        let want_tag = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(self.types.bool_, tag, want_tag);
        let off16 = b.constant_u32(SLOT_DEV_ADDR_OFFSET);
        let at = b.iadd(self.types.u32_, table_off, off16);
        let base_idx = self.dword_index(b, at);
        let lo_ptr = self.dword_pointer_at(b, base, base_idx, 0);
        let hi_ptr = self.dword_pointer_at(b, base, base_idx, 1);
        let lo = b.load_aligned(self.types.u32_, lo_ptr, DWORD);
        let hi = b.load_aligned(self.types.u32_, hi_ptr, DWORD);
        let lo64 = b.uconvert(u64_, lo);
        let hi64 = b.uconvert(u64_, hi);
        let shift = b.constant_u64(32);
        let hi_shifted = b.shift_left(u64_, hi64, shift);
        let dev_addr = b.bitwise_or(u64_, lo64, hi_shifted);
        let chosen = b.select(u64_, is_view, dev_addr, table_u64);
        b.store(out_var, chosen);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let result = b.load(u64_, out_var);
        b.return_value(result);
        b.end_function(function);
    }

    /// Emits whichever helper functions `main` called, after `main` ends.
    pub(crate) fn emit_helper_functions(&mut self, b: &mut Builder) {
        let helpers = self.helpers;
        if let Some(id) = helpers.admits {
            self.emit_ptr_check_admits_fn(b, id);
        }
        if let Some(id) = helpers.refused {
            self.emit_ptr_check_refused_fn(b, id);
        }
        if let Some(id) = helpers.resolve_table {
            self.emit_resolve_table_fn(b, id);
        }
        self.decls_at = None;
    }

    /// Reads `n` dwords from `base_u64 + offset` into `dst(0..n)`, storing
    /// zero when `base_u64` is null.
    pub(crate) fn guarded_load_u64(
        &mut self,
        b: &mut Builder,
        base_u64: Id,
        offset: Id,
        n: u8,
        dst: impl Fn(u8) -> Reg,
    ) -> Result<(), Error> {
        let zero64 = b.constant_u64(0);
        let live = b.inotequal(self.types.bool_, base_u64, zero64);
        // `VICTORY_PTR_CHECK`: the address must also lie inside one of the
        // host's imported ranges ([`super::ptr_check`]). Vulkan does not bound
        // a `PhysicalStorageBuffer` access by a buffer -- `robustBufferAccess2`
        // bounds it by the device's address space -- so with the switch unset
        // the null test is all there is and the module is the words it has
        // always been.
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                let span = u64::from(n) * u64::from(DWORD);
                let inside = self.ptr_check_admits(b, check, base_u64, offset, span);
                b.logical_and(self.types.bool_, live, inside)
            }
        };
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
        let base = b.convert_u_to_ptr(ptr_ty, base_u64);
        let base_idx = self.dword_index(b, offset);
        for k in 0..n {
            let ptr = self.dword_pointer_at(b, base, base_idx, k);
            let value = b.load_aligned(self.types.u32_, ptr, DWORD);
            let bits = b.bitcast(self.types.i32_, value);
            self.store_i32(b, dst(k), bits);
        }
        b.branch(merge_block);

        b.label(else_label);
        self.block = else_label;
        let zero = b.constant_i32(0);
        for k in 0..n {
            self.store_i32(b, dst(k), zero);
        }
        // The miss is the one the host has to be able to see.
        if let Some(check) = self.ptr_check {
            self.ptr_check_refused(b, check, live);
        }
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        Ok(())
    }

    /// Reads `n` dwords from `address` + `offset` into `dst(0..n)`.
    pub(crate) fn guarded_load(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        address: Address,
        offset: Id,
        n: u8,
        dst: impl Fn(u8) -> Reg,
    ) -> Result<(), Error> {
        let slot = self.base_address(b, inst, address)?;
        self.guarded_load_u64(b, slot, offset, n, dst)
    }

    /// Writes `values` (already bitcast to `u32`) to `base_u64 + offset`,
    /// skipping the store when `base_u64` is null.
    pub(crate) fn guarded_store_u64(
        &mut self,
        b: &mut Builder,
        base_u64: Id,
        offset: Id,
        values: &[Id],
    ) -> Result<(), Error> {
        let zero64 = b.constant_u64(0);
        let live = b.inotequal(self.types.bool_, base_u64, zero64);
        // `VICTORY_PTR_CHECK`: a store outside every imported range is dropped,
        // the console's rule for a write past a bound. The *value* needs no
        // selection because a refused store writes nothing at all: the branch
        // is what makes it conditional, so this is the one site where the
        // guard costs no `OpSelect` per word (which is why it, and not the
        // atomic or the half-width load, was the second one wired).
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                let span = values.len() as u64 * u64::from(DWORD);
                let inside = self.ptr_check_admits(b, check, base_u64, offset, span);
                b.logical_and(self.types.bool_, live, inside)
            }
        };
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let then_block = b.at(then_label);
        let merge_block = b.at(merge_label);
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let base = b.convert_u_to_ptr(ptr_ty, base_u64);
        let base_idx = self.dword_index(b, offset);
        for (k, &bits) in values.iter().enumerate() {
            let ptr = self.dword_pointer_at(b, base, base_idx, k as u8);
            b.store_aligned(ptr, bits, DWORD);
        }
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        Ok(())
    }

    /// Writes `values` (already bitcast to `u32`) to `address` + `offset`.
    pub(crate) fn guarded_store(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        address: Address,
        offset: Id,
        values: &[Id],
    ) -> Result<(), Error> {
        let slot = self.base_address(b, inst, address)?;
        self.guarded_store_u64(b, slot, offset, values)
    }
}
