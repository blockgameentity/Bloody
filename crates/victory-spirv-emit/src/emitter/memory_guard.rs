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

/// Minimum valid 64-bit GPU device address. Any value below 64 KiB (including
/// `0` and inline root-constants slice indices `64..128` in `block[slot]`) is
/// treated as null so a stale or non-pointer slot can never fault page 0.
pub(super) const MIN_DEVICE_ADDRESS: u64 = 0x10000;

/// Maximum clamped byte offset within an imported range.
const IMPORT_SPAN: u32 = 64 * 1024 * 1024;

/// Byte offset inside each 32-byte descriptor slot where `victory-gpu` writes
/// the buffer's byte length (`0` for textures/unknown) for D3D12 OOB write
/// discard.
const SLOT_BYTE_LEN_OFFSET: u32 = 12;

/// Byte offset inside each 32-byte descriptor slot where `victory-gpu` writes
/// the resolved 64-bit Vulkan device address of the view's underlying buffer.
const SLOT_DEV_ADDR_OFFSET: u32 = 16;

/// Byte offset inside each 32-byte descriptor slot where `victory-gpu` writes
/// the buffer's element stride (`StructureByteStride` / typed element width)
/// for buffer views (`tex_slot == 0`), used by `idxen` MUBUF accesses.
const SLOT_STRIDE_OFFSET: u32 = 24;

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
    pub resolve_stride: Option<Id>,
    pub guarded_load: [Option<Id>; 4],
    pub guarded_store: [Option<Id>; 4],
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
    ///
    /// When `allow_raw_fallback` is `false` (used for stores and atomics), a
    /// slot that does not carry the `"vVIE"` view tag resolves to `0`, and any
    /// write past the stamped buffer byte length at `+12` (`access_end > byte_len`)
    /// or with `access_end == 0` (overflow) also resolves to `0`, matching
    /// D3D12 / RDNA2 hardware `num_records` OOB write discard.
    pub(crate) fn resolve_table_address(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: Address,
        allow_raw_fallback: bool,
        access_end: Id,
    ) -> Result<Id, Error> {
        let table_u64 = self.base_address(b, inst, table_addr)?;
        let table_off = self.byte_offset(b, table_addr)?;
        let fallback = b.constant_bool(allow_raw_fallback);
        let u64_ = b.int(64, false);
        let fn_id = *self.helpers.resolve_table.get_or_insert_with(|| b.id());
        Ok(b.call(u64_, fn_id, &[table_u64, table_off, fallback, access_end]))
    }

    /// Reads the stamped buffer element stride at `table_addr + 24`, returning
    /// `default_stride` when the table is null, lacks the `"vVIE"` tag, or has
    /// stride `0` (e.g. CBV/unknown).
    pub(crate) fn resolve_table_stride(
        &mut self,
        b: &mut Builder,
        inst: &Inst,
        table_addr: Address,
        default_stride: Id,
    ) -> Result<Id, Error> {
        let table_u64 = self.base_address(b, inst, table_addr)?;
        let table_off = self.byte_offset(b, table_addr)?;
        let fn_id = *self.helpers.resolve_stride.get_or_insert_with(|| b.id());
        Ok(b.call(self.types.u32_, fn_id, &[table_u64, table_off, default_stride]))
    }

    /// Emits the body of the per-module `resolve_table_stride` helper `OpFunction`.
    fn emit_resolve_stride_fn(&mut self, b: &mut Builder, fn_id: Id) {
        let u64_ = b.int(64, false);
        let (function, params) = b.function_with_params_at(
            fn_id,
            "resolve_table_stride",
            self.types.u32_,
            &[u64_, self.types.u32_, self.types.u32_],
            victory_spirv::enums::function_control::DONT_INLINE,
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [table_u64, table_off, default_stride] = [params[0], params[1], params[2]];
        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let zero32 = b.constant_u32(0);
        let out_var = self.new_variable(b, self.types.u32_);
        b.store(out_var, default_stride);

        let live = b.uge(self.types.bool_, table_u64, min_addr);
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                // Reads tag at +0 and stamped stride at +24 (28 bytes total).
                let inside = self.ptr_check_admits(b, check, table_u64, table_off, 28);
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
        let base = b.convert_u_to_ptr(ptr_ty, table_u64);
        let tag_ptr = self.dword_pointer(b, base, table_off, 0);
        let tag = b.load_aligned(self.types.u32_, tag_ptr, DWORD);
        let want_tag = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(self.types.bool_, tag, want_tag);
        let off24 = b.constant_u32(SLOT_STRIDE_OFFSET);
        let at24 = b.iadd(self.types.u32_, table_off, off24);
        let stride_ptr = self.dword_pointer(b, base, at24, 0);
        let stride = b.load_aligned(self.types.u32_, stride_ptr, DWORD);
        let nonzero = b.inotequal(self.types.bool_, stride, zero32);
        let use_stamped = b.logical_and(self.types.bool_, is_view, nonzero);
        let chosen = b.select(self.types.u32_, use_stamped, stride, default_stride);
        b.store(out_var, chosen);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let result = b.load(self.types.u32_, out_var);
        b.return_value(result);
        b.end_function(function);
    }

    /// Emits the body of the per-module `resolve_table_address` helper `OpFunction`.
    fn emit_resolve_table_fn(&mut self, b: &mut Builder, fn_id: Id) {
        let u64_ = b.int(64, false);
        let (function, params) = b.function_with_params_at(
            fn_id,
            "resolve_table_address",
            u64_,
            &[u64_, self.types.u32_, self.types.bool_, self.types.u32_],
            victory_spirv::enums::function_control::DONT_INLINE,
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [table_u64, table_off, allow_fallback, access_end] =
            [params[0], params[1], params[2], params[3]];
        let zero64 = b.constant_u64(0);
        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let zero32 = b.constant_u32(0);
        let out_var = self.new_variable(b, u64_);
        b.store(out_var, zero64);

        let live = b.uge(self.types.bool_, table_u64, min_addr);
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                // Reads tag (+0), byte_len (+12), and dev_addr (+16..+24).
                let inside = self.ptr_check_admits(b, check, table_u64, table_off, 24);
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
        let base = b.convert_u_to_ptr(ptr_ty, table_u64);
        let tag_ptr = self.dword_pointer(b, base, table_off, 0);
        let tag = b.load_aligned(self.types.u32_, tag_ptr, DWORD);
        let want_tag = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(self.types.bool_, tag, want_tag);
        let off12 = b.constant_u32(SLOT_BYTE_LEN_OFFSET);
        let at12 = b.iadd(self.types.u32_, table_off, off12);
        let len_ptr = self.dword_pointer(b, base, at12, 0);
        let byte_len = b.load_aligned(self.types.u32_, len_ptr, DWORD);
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
        // For stores/atomics (`!allow_fallback`), discard writes past `byte_len`
        // (when `byte_len != 0`) or with wrapped/zero `access_end`.
        let no_len = b.iequal(self.types.bool_, byte_len, zero32);
        let end_nz = b.inotequal(self.types.bool_, access_end, zero32);
        let within = b.ule(self.types.bool_, access_end, byte_len);
        let len_ok = b.logical_or(self.types.bool_, no_len, within);
        let store_in_bounds = b.logical_and(self.types.bool_, end_nz, len_ok);
        let bounds_ok = b.logical_or(self.types.bool_, allow_fallback, store_in_bounds);
        let bounded_dev = b.select(u64_, bounds_ok, dev_addr, zero64);
        let fallback_addr = b.select(u64_, allow_fallback, table_u64, zero64);
        let chosen = b.select(u64_, is_view, bounded_dev, fallback_addr);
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
        // Emit guarded_load / guarded_store first because their bodies may
        // lazily request `admits` and `refused` helpers.
        let loads = self.helpers.guarded_load;
        for (idx, maybe_id) in loads.into_iter().enumerate() {
            if let Some(id) = maybe_id {
                self.emit_guarded_load_fn(b, id, (idx + 1) as u8);
            }
        }
        let stores = self.helpers.guarded_store;
        for (idx, maybe_id) in stores.into_iter().enumerate() {
            if let Some(id) = maybe_id {
                self.emit_guarded_store_fn(b, id, (idx + 1) as u8);
            }
        }
        if let Some(id) = self.helpers.resolve_table {
            self.emit_resolve_table_fn(b, id);
        }
        if let Some(id) = self.helpers.resolve_stride {
            self.emit_resolve_stride_fn(b, id);
        }
        let helpers = self.helpers;
        if let Some(id) = helpers.admits {
            self.emit_ptr_check_admits_fn(b, id);
        }
        if let Some(id) = helpers.refused {
            self.emit_ptr_check_refused_fn(b, id);
        }
        self.decls_at = None;
    }

    /// Reads `n` dwords from `base_u64 + offset` into `dst(0..n)`, storing
    /// zero when `base_u64` is null or refused by `VICTORY_PTR_CHECK`.
    pub(crate) fn guarded_load_u64(
        &mut self,
        b: &mut Builder,
        base_u64: Id,
        offset: Id,
        n: u8,
        dst: impl Fn(u8) -> Reg,
    ) -> Result<(), Error> {
        let mut chunk = 0u8;
        while chunk < n {
            let take = (n - chunk).min(4);
            let chunk_off = if chunk == 0 {
                offset
            } else {
                let delta = b.constant_u32(u32::from(chunk) * DWORD);
                b.iadd(self.types.u32_, offset, delta)
            };
            let ret_ty = self.guarded_load_ret_ty(b, take);
            let fn_id = *self.helpers.guarded_load[usize::from(take - 1)]
                .get_or_insert_with(|| b.id());
            let result = b.call(ret_ty, fn_id, &[base_u64, chunk_off]);
            if take == 1 {
                self.store_i32(b, dst(chunk), result);
            } else {
                for k in 0..take {
                    let elem = b.composite_extract(self.types.i32_, result, u32::from(k));
                    self.store_i32(b, dst(chunk + k), elem);
                }
            }
            chunk += take;
        }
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
    /// skipping the store when `base_u64` is null or refused by `VICTORY_PTR_CHECK`.
    pub(crate) fn guarded_store_u64(
        &mut self,
        b: &mut Builder,
        base_u64: Id,
        offset: Id,
        values: &[Id],
    ) -> Result<(), Error> {
        let mut chunk = 0usize;
        while chunk < values.len() {
            let take = (values.len() - chunk).min(4);
            let chunk_off = if chunk == 0 {
                offset
            } else {
                let delta = b.constant_u32((chunk as u32) * DWORD);
                b.iadd(self.types.u32_, offset, delta)
            };
            let fn_id = *self.helpers.guarded_store[take - 1].get_or_insert_with(|| b.id());
            let mut args = [base_u64; 6];
            args[0] = base_u64;
            args[1] = chunk_off;
            for (k, &v) in values[chunk..chunk + take].iter().enumerate() {
                args[2 + k] = v;
            }
            let void = b.void();
            let _ = b.call(void, fn_id, &args[..2 + take]);
            chunk += take;
        }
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
