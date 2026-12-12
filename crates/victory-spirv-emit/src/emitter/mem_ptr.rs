//! Pointers into physical buffer memory, the parameter block word probe and the workgroup's
//! shared memory: the small builders every memory access shares (moved out of `memory.rs`).

use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::Emitter;

const DWORD: u32 = 4;

impl Emitter<'_> {
    /// The physical memory of a buffer, as a runtime array of dwords: the
    /// element type every `OpLoad`/`OpStore` here reads and writes. Made and
    /// laid out once in `Emitter::declare`, because the physical storage
    /// class requires an `ArrayStride` and decorating a cached type twice is
    /// "decorated with ArrayStride multiple times".
    pub(crate) fn physical_array(&self, _b: &mut Builder) -> Id {
        self.types.u32_array
    }

    /// The dword index for byte `offset`: `offset >> 2`.
    pub(crate) fn dword_index(&self, b: &mut Builder, offset: Id) -> Id {
        let two = b.constant_u32(2);
        b.shift_right_logical(self.types.u32_, offset, two)
    }

    /// The pointer to dword `k` from a precomputed dword `base_index`.
    pub(crate) fn dword_pointer_at(&self, b: &mut Builder, base: Id, base_index: Id, k: u8) -> Id {
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, self.types.u32_);
        let index = if k == 0 {
            base_index
        } else {
            let step = b.constant_u32(u32::from(k));
            b.iadd(self.types.u32_, base_index, step)
        };
        b.access_chain(ptr_ty, base, &[index])
    }

    /// The pointer to dword `k` of the buffer `base` at byte `offset`.
    pub(crate) fn dword_pointer(&self, b: &mut Builder, base: Id, offset: Id, k: u8) -> Id {
        let at = if k == 0 {
            offset
        } else {
            let step = b.constant_u32(u32::from(k) * DWORD);
            b.iadd(self.types.u32_, offset, step)
        };
        // The console's address is a byte address, so the dword index is
        // `at >> 2`, avoiding an integer division per dword.
        let index = self.dword_index(b, at);
        let ptr_ty = b.pointer(StorageClass::PhysicalStorageBuffer, self.types.u32_);
        b.access_chain(ptr_ty, base, &[index])
    }

    /// `block[slot]` as the shader loads it, for a probe.
    ///
    /// A root parameter that reads zero is a frame with no data and no
    /// validation message, so the one thing worth being able to see from
    /// outside is whether the value the shader *loads* is the address the host
    /// published. `VICTORY_VERTEX_TEST=root` exports its two dwords as colour
    /// channels, which turns "the block is bound and holds X" into a pixel.
    pub(crate) fn block_word(&mut self, b: &mut Builder, slot: u32) -> Option<Id> {
        let block = self.parameters?;
        let u64_ = b.int(64, false);
        let ptr_ty = b.pointer(StorageClass::StorageBuffer, u64_);
        let array = b.runtime_array(u64_);
        let array_ty = b.pointer(StorageClass::StorageBuffer, array);
        let member = b.constant_u32(0);
        let array = b.access_chain(array_ty, block, &[member]);
        let index = b.constant_u32(slot);
        let at = b.access_chain(ptr_ty, array, &[index]);
        Some(b.load(u64_, at))
    }

    /// The workgroup's shared memory, made once.
    ///
    /// A fixed array, not a runtime one: Vulkan allows `OpTypeRuntimeArray`
    /// only as the last member of a struct, so a variable of it is refused
    /// (VUID-StandaloneSpirv-OpTypeRuntimeArray-04680) and every compute
    /// shader that used LDS was one `spirv-val` error away from translating.
    /// The console's LDS is 64 KiB, which is [`LDS_DWORDS`] dwords; an access
    /// past the end is the title's own bug and reads whatever the host's
    /// array has there, as the console would read its own scratch.
    pub(crate) fn shared_memory(&mut self, b: &mut Builder) -> Id {
        if let Some(id) = self.shared {
            return id;
        }
        let array = b.array(self.types.u32_, super::lds_size::lds_dwords_for(self.program));
        let id = b.variable(array, StorageClass::Workgroup, None);
        self.shared = Some(id);
        id
    }
}
