//! The node test's memory reads: a node is 64 (triangle, 16-bit box) or 112 (32-bit box) bytes at
//! a 64-byte aligned address (`base << 8` plus a multiple of 64), so it is read as `uvec4`s at
//! `Aligned 16` rather than one dword at a time: 4 or 7 loads per node instead of 16 or 28.
//! `VICTORY_BVH_LOAD4=0` = one dword per load, the old form.

use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;

/// Whether a node is read in 16-byte pieces (default).
pub(crate) fn load4_on() -> bool {
    !std::env::var_os("VICTORY_BVH_LOAD4").is_some_and(|v| v == "0")
}

impl<'a> Emitter<'a> {
    /// Loads `N` consecutive dwords (`N` a multiple of 4) from `address`, 64-byte aligned.
    pub(super) fn bvh_load_dwords<const N: usize>(&mut self, b: &mut Builder, address: Id) -> [Id; N] {
        const { assert!(N % 4 == 0) };
        let u32_ = self.types.u32_;
        if !load4_on() {
            let at_zero = b.constant_u32(0);
            let array = self.physical_array(b);
            let pointer_type = b.pointer(StorageClass::PhysicalStorageBuffer, array);
            let base = self.direct_ptr(b, pointer_type, address);
            return std::array::from_fn(|k| {
                let source = self.dword_pointer(b, base, at_zero, k as u8);
                b.load_aligned(u32_, source, 4)
            });
        }
        let u64_ = b.int(64, false);
        let vec4 = b.vector(u32_, 4);
        let pointer_type = b.pointer(StorageClass::PhysicalStorageBuffer, vec4);
        let base = self.fold_into_window(b, address);
        let quads: Vec<Id> = (0..N as u64 / 4)
            .map(|q| {
                let at = if q == 0 {
                    base
                } else {
                    let step = b.constant_u64(16 * q);
                    b.iadd(u64_, base, step)
                };
                let pointer = b.convert_u_to_ptr(pointer_type, at);
                b.load_aligned(vec4, pointer, 16)
            })
            .collect();
        std::array::from_fn(|k| b.composite_extract(u32_, quads[k / 4], (k % 4) as u32))
    }
}
