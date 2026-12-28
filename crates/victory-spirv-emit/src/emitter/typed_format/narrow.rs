//! A whole byte or aligned halfword needs no read-modify-write. Keep the
//! original dword admission test, including the view's remaining reach.
use super::{Builder, Emitter, Error, Glsl, Id, MIN_DEVICE_ADDRESS};
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Section;
use victory_spirv::ops::Capability;

pub(super) fn enabled() -> bool {
    use victory_shader::spv_features::{features, support};
    features() & support::NARROW_STORES != 0
}

impl Emitter<'_> {
    pub(super) fn store_partial(&mut self, b: &mut Builder, base: Id, off: Id, mask: Id, val: Id) -> Result<(), Error> {
        let u = self.types.u32_;
        let t = self.types.bool_;
        // The caller excludes zero. Round down to a byte boundary before
        // comparing, so a packed field crossing two bytes cannot match.
        let bit = self.glsl(b, u, Glsl::FindILsb, &[mask]);
        let byte_bits = b.constant_u32(24);
        let shift = b.bitwise_and(u, bit, byte_bits);
        let ff = b.constant_u32(255);
        let byte_mask = b.shift_left(u, ff, shift);
        let byte = b.iequal(t, mask, byte_mask);
        let lo = b.constant_u32(0xffff);
        let hi = b.constant_u32(0xffff0000);
        let low = b.iequal(t, mask, lo);
        let high = b.iequal(t, mask, hi);
        let half = b.logical_or(t, low, high);
        let narrow = b.logical_or(t, byte, half);
        self.flush_and_clear_ssa(b);
        let direct = b.reserve_label().label;
        let direct_at = b.at(direct);
        let packed = b.reserve_label().label;
        let packed_at = b.at(packed);
        let done = b.reserve_label().label;
        let done_at = b.at(done);
        b.selection_merge(done_at, 0);
        b.branch_conditional(narrow, direct_at, packed_at);
        b.label(packed);
        self.block = packed;
        self.store_masked_atomic(b, base, off, mask, val)?;
        self.flush_and_clear_ssa(b);
        b.branch(done_at);
        b.label(direct);
        self.block = direct;
        let min = b.constant_u64(MIN_DEVICE_ADDRESS);
        let mut ok = b.uge(t, base, min);
        if let Some(check) = self.ptr_check {
            let inside = self.access_admits(b, check, base, off, 4);
            ok = b.logical_and(t, ok, inside);
        }
        let write = b.reserve_label().label;
        let write_at = b.at(write);
        let finish = b.reserve_label().label;
        let finish_at = b.at(finish);
        self.flush_and_clear_ssa(b);
        b.selection_merge(finish_at, 0);
        b.branch_conditional(ok, write_at, finish_at);
        b.label(write);
        self.block = write;
        let wide = b.int(64, false);
        let off64 = b.uconvert(wide, off);
        let physical = self.fold_into_window(b, base);
        let addr = b.iadd(wide, physical, off64);
        let three = b.constant_u32(3);
        let index = b.shift_right_logical(u, shift, three);
        let index = b.uconvert(wide, index);
        let addr = b.iadd(wide, addr, index);
        let field = b.shift_right_logical(u, val, shift);
        let one = b.reserve_label().label;
        let one_at = b.at(one);
        let two = b.reserve_label().label;
        let two_at = b.at(two);
        let join = b.reserve_label().label;
        let join_at = b.at(join);
        b.selection_merge(join_at, 0);
        b.branch_conditional(byte, one_at, two_at);
        for (label, width, cap) in [(one, 8, Capability::StorageBuffer8BitAccess), (two, 16, Capability::StorageBuffer16BitAccess)] {
            if !b.module.section(Section::Capability).as_chunks::<2>().0.iter().any(|x| x[1] == cap as u32) {
                b.capability(cap);
                if width == 8 {
                    // Modules targeting SPIR-V 1.3 need the extension declaration.
                    b.extension("SPV_KHR_8bit_storage");
                }
            }
            b.label(label);
            self.block = label;
            let ty = b.int(width, false);
            let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, ty);
            let ptr = b.convert_u_to_ptr(ptr_ty, addr);
            let value = b.uconvert(ty, field);
            b.store_aligned(ptr, value, width / 8);
            b.branch(join_at);
        }
        b.label(join);
        self.block = join;
        self.devmem_mark(b, base, off);
        self.flush_and_clear_ssa(b);
        b.branch(finish_at);
        b.label(finish);
        self.block = finish;
        b.branch(done_at);
        b.label(done);
        self.block = done;
        Ok(())
    }
}
