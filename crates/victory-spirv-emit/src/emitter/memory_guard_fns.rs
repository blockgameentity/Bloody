//! Outlined `DontInline` SPIR-V helper functions for guarded `PhysicalStorageBuffer`
//! loads and stores (`guarded_load_1..4` and `guarded_store_1..4`).
//!
//! Emitting the null + `VICTORY_PTR_CHECK` branch inline at every buffer load
//! and store turned large compute shaders (`e72257eabafce4b8`, 16 KB console
//! code) into 2,443-block, 69k-instruction `%main` functions that caused
//! `libnvidia-glcore` to allocate 7–13 GiB of compiler IR and spin for 66 s.
//! Outlining the guard into one `DontInline` helper per dword width keeps `%main`
//! flat while preserving exact null-guard and `VICTORY_PTR_CHECK` semantics.

use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;

use super::Emitter;
use super::memory_guard::{
    DWORD, MIN_DEVICE_ADDRESS, SLOT_DEV_ADDR_OFFSET, SLOT_STRIDE_OFFSET, VIEW_TAG,
};

fn load_fn_name(n: u8) -> &'static str {
    match n {
        1 => "guarded_load_1",
        2 => "guarded_load_2",
        3 => "guarded_load_3",
        4 => "guarded_load_4",
        8 => "guarded_load_8",
        16 => "guarded_load_16",
        _ => unreachable!("unsupported guarded_load width {n}"),
    }
}

const STORE_NAMES: [&str; 4] = [
    "guarded_store_1",
    "guarded_store_2",
    "guarded_store_3",
    "guarded_store_4",
];

impl<'a> Emitter<'a> {
    /// Returns the return type for a `guarded_load_{n}` helper (`i32` for `n=1`,
    /// `v{n}i32` for `n=2..=4`, `[i32; n]` for `n=8|16`).
    pub(super) fn guarded_load_ret_ty(&mut self, b: &mut Builder, n: u8) -> Id {
        match n {
            1 => self.types.i32_,
            2..=4 => b.vector(self.types.i32_, u32::from(n)),
            8 | 16 => b.array(self.types.i32_, u32::from(n)),
            _ => unreachable!("unsupported guarded_load width {n}"),
        }
    }

    /// Emits a `DontInline` helper `guarded_load_{n}(base_u64, offset) -> i32 | v{n}i32 | [i32; n]`.
    pub(super) fn emit_guarded_load_fn(&mut self, b: &mut Builder, fn_id: Id, n: u8) {
        debug_assert!(matches!(n, 1..=4 | 8 | 16));
        let u64_ = b.int(64, false);
        let ret_ty = self.guarded_load_ret_ty(b, n);
        let (function, params) = b.function_with_params_at(
            fn_id,
            load_fn_name(n),
            ret_ty,
            &[u64_, self.types.u32_],
            self.helper_control(),
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [base_u64, offset] = [params[0], params[1]];

        let zero = b.constant_i32(0);
        let zero_ret = if n == 1 {
            zero
        } else {
            let zeros = [zero; 16];
            b.composite_construct(ret_ty, &zeros[..usize::from(n)])
        };
        let out_var = self.new_variable(b, ret_ty);
        b.store(out_var, zero_ret);

        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let live = b.uge(self.types.bool_, base_u64, min_addr);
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
        let base = self.direct_ptr(b, ptr_ty, base_u64);
        let base_idx = self.dword_index(b, offset);
        let mut loaded = [zero; 16];
        for k in 0..n {
            let ptr = self.dword_pointer_at(b, base, base_idx, k);
            let value = b.load_aligned(self.types.u32_, ptr, DWORD);
            loaded[usize::from(k)] = b.bitcast(self.types.i32_, value);
        }
        let val = if n == 1 {
            loaded[0]
        } else {
            b.composite_construct(ret_ty, &loaded[..usize::from(n)])
        };
        b.store(out_var, val);
        b.branch(merge_block);

        b.label(else_label);
        self.block = else_label;
        if let Some(check) = self.ptr_check && !self.sparse_direct() {
            self.ptr_check_refused(b, check, live);
        }
        self.mesh_probe_refused(b, live, base_u64, offset);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let result = b.load(ret_ty, out_var);
        b.return_value(result);
        b.end_function(function);
    }

    /// Emits a `DontInline` helper `guarded_store_{n}(base_u64, offset, v0..vn) -> void`.
    pub(super) fn emit_guarded_store_fn(&mut self, b: &mut Builder, fn_id: Id, n: u8) {
        debug_assert!((1..=4).contains(&n));
        let u64_ = b.int(64, false);
        let mut param_tys = Vec::with_capacity(2 + usize::from(n));
        param_tys.push(u64_);
        param_tys.push(self.types.u32_);
        for _ in 0..n {
            param_tys.push(self.types.u32_);
        }
        let void = b.void();
        let (function, params) = b.function_with_params_at(
            fn_id,
            STORE_NAMES[usize::from(n - 1)],
            void,
            &param_tys,
            self.helper_control(),
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let base_u64 = params[0];
        let offset = params[1];
        let values = &params[2..];

        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let live = b.uge(self.types.bool_, base_u64, min_addr);
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                let span = u64::from(n) * u64::from(DWORD);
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
        let base = self.direct_ptr(b, ptr_ty, base_u64);
        let base_idx = self.dword_index(b, offset);
        for (k, &bits) in values.iter().enumerate() {
            let ptr = self.dword_pointer_at(b, base, base_idx, k as u8);
            b.store_aligned(ptr, bits, DWORD);
        }
        self.devmem_mark(b, base_u64, offset);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        b.return_void();
        b.end_function(function);
    }

    /// Emits `resolve_table_load_stride(table_u64, table_off, default_stride) -> { u64, u32 }`,
    /// combining `resolve_table_address` (read-only) and `resolve_table_stride` into a single
    /// `ptr_check_admits` check and a single `"vVIE"` tag read.
    pub(super) fn emit_resolve_load_stride_fn(&mut self, b: &mut Builder, fn_id: Id) {
        let u64_ = b.int(64, false);
        let u32_ = self.types.u32_;
        let ret_ty = b.struct_of(&[u64_, u32_]);
        let (function, params) = b.function_with_params_at(
            fn_id,
            "resolve_table_load_stride",
            ret_ty,
            &[u64_, u32_, u32_],
            self.helper_control(),
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [table_u64, table_off, default_stride] = [params[0], params[1], params[2]];
        let zero64 = b.constant_u64(0);
        let zero32 = b.constant_u32(0);
        let min_addr = b.constant_u64(MIN_DEVICE_ADDRESS);
        let default_ret = b.composite_construct(ret_ty, &[zero64, default_stride]);
        let out_var = self.new_variable(b, ret_ty);
        b.store(out_var, default_ret);

        let live = b.uge(self.types.bool_, table_u64, min_addr);
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                // Reads tag (+0), dev_addr (+16..+24), and stride (+24..+28).
                let inside = self.ptr_check_admits(b, check, table_u64, table_off, 28);
                b.logical_and(self.types.bool_, live, inside)
            }
        };
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, merge_block);

        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let base = self.direct_ptr(b, ptr_ty, table_u64);
        let tag_ptr = self.dword_pointer(b, base, table_off, 0);
        let tag = b.load_aligned(u32_, tag_ptr, DWORD);
        let want_tag = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(self.types.bool_, tag, want_tag);

        let off16 = b.constant_u32(SLOT_DEV_ADDR_OFFSET);
        let at16 = b.iadd(u32_, table_off, off16);
        let base_idx = self.dword_index(b, at16);
        let lo_ptr = self.dword_pointer_at(b, base, base_idx, 0);
        let hi_ptr = self.dword_pointer_at(b, base, base_idx, 1);
        let lo = b.load_aligned(u32_, lo_ptr, DWORD);
        let hi = b.load_aligned(u32_, hi_ptr, DWORD);
        let lo64 = b.uconvert(u64_, lo);
        let hi64 = b.uconvert(u64_, hi);
        let shift = b.constant_u64(32);
        let hi_shifted = b.shift_left(u64_, hi64, shift);
        let dev_addr = b.bitwise_or(u64_, lo64, hi_shifted);
        let dev_addr = self.title_address(b, dev_addr);
        let untagged = self.untagged_base(b, base, table_off, table_u64);
        let chosen_addr = b.select(u64_, is_view, dev_addr, untagged);

        let off24 = b.constant_u32(SLOT_STRIDE_OFFSET);
        let at24 = b.iadd(u32_, table_off, off24);
        let stride_ptr = self.dword_pointer(b, base, at24, 0);
        let stride = b.load_aligned(u32_, stride_ptr, DWORD);
        let stride = self.strip(b, stride);
        let nonzero = b.inotequal(self.types.bool_, stride, zero32);
        let use_stamped = b.logical_and(self.types.bool_, is_view, nonzero);
        let raw_stride = self.untagged_stride(b, base, table_off, default_stride);
        let chosen_stride = b.select(u32_, use_stamped, stride, raw_stride);

        let pair = b.composite_construct(ret_ty, &[chosen_addr, chosen_stride]);
        b.store(out_var, pair);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let result = b.load(ret_ty, out_var);
        b.return_value(result);
        b.end_function(function);
    }
    /// Emits the body of the per-module `resolve_table_stride` helper `OpFunction`.
    pub(super) fn emit_resolve_stride_fn(&mut self, b: &mut Builder, fn_id: Id) {
        let u64_ = b.int(64, false);
        let (function, params) = b.function_with_params_at(
            fn_id,
            "resolve_table_stride",
            self.types.u32_,
            &[u64_, self.types.u32_, self.types.u32_],
            self.helper_control(),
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
        let base = self.direct_ptr(b, ptr_ty, table_u64);
        let tag_ptr = self.dword_pointer(b, base, table_off, 0);
        let tag = b.load_aligned(self.types.u32_, tag_ptr, DWORD);
        let want_tag = b.constant_u32(VIEW_TAG);
        let is_view = b.iequal(self.types.bool_, tag, want_tag);
        let off24 = b.constant_u32(SLOT_STRIDE_OFFSET);
        let at24 = b.iadd(self.types.u32_, table_off, off24);
        let stride_ptr = self.dword_pointer(b, base, at24, 0);
        let stride = b.load_aligned(self.types.u32_, stride_ptr, DWORD);
        let stride = self.strip(b, stride);
        let nonzero = b.inotequal(self.types.bool_, stride, zero32);
        let use_stamped = b.logical_and(self.types.bool_, is_view, nonzero);
        let raw_stride = self.untagged_stride(b, base, table_off, default_stride);
        let chosen = b.select(self.types.u32_, use_stamped, stride, raw_stride);
        b.store(out_var, chosen);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let result = b.load(self.types.u32_, out_var);
        b.return_value(result);
        b.end_function(function);
    }

}
