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
use victory_spirv::enums::{StorageClass, function_control};

use super::Emitter;
use super::memory_guard::{DWORD, MIN_DEVICE_ADDRESS};

const LOAD_NAMES: [&str; 4] = [
    "guarded_load_1",
    "guarded_load_2",
    "guarded_load_3",
    "guarded_load_4",
];

const STORE_NAMES: [&str; 4] = [
    "guarded_store_1",
    "guarded_store_2",
    "guarded_store_3",
    "guarded_store_4",
];

impl<'a> Emitter<'a> {
    /// Returns the return type for a `guarded_load_{n}` helper (`i32` for `n=1`,
    /// `v{n}i32` for `n=2..=4`).
    pub(super) fn guarded_load_ret_ty(&mut self, b: &mut Builder, n: u8) -> Id {
        if n == 1 {
            self.types.i32_
        } else {
            b.vector(self.types.i32_, u32::from(n))
        }
    }

    /// Emits a `DontInline` helper `guarded_load_{n}(base_u64, offset) -> i32 | v{n}i32`.
    pub(super) fn emit_guarded_load_fn(&mut self, b: &mut Builder, fn_id: Id, n: u8) {
        debug_assert!((1..=4).contains(&n));
        let u64_ = b.int(64, false);
        let ret_ty = self.guarded_load_ret_ty(b, n);
        let (function, params) = b.function_with_params_at(
            fn_id,
            LOAD_NAMES[usize::from(n - 1)],
            ret_ty,
            &[u64_, self.types.u32_],
            function_control::DONT_INLINE,
        );
        self.block = function.entry.label;
        self.decls_at = Some(b.function_len());
        let [base_u64, offset] = [params[0], params[1]];

        let zero = b.constant_i32(0);
        let zero_ret = if n == 1 {
            zero
        } else {
            let zeros = [zero; 4];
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
        let base = b.convert_u_to_ptr(ptr_ty, base_u64);
        let base_idx = self.dword_index(b, offset);
        let mut loaded = [zero; 4];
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
        if let Some(check) = self.ptr_check {
            self.ptr_check_refused(b, check, live);
        }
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
            function_control::DONT_INLINE,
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
        let base = b.convert_u_to_ptr(ptr_ty, base_u64);
        let base_idx = self.dword_index(b, offset);
        for (k, &bits) in values.iter().enumerate() {
            let ptr = self.dword_pointer_at(b, base, base_idx, k as u8);
            b.store_aligned(ptr, bits, DWORD);
        }
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        b.return_void();
        b.end_function(function);
    }
}
