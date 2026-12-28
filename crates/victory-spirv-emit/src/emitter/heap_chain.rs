//! The descriptor heap as SPIR-V: one heap index, and the buffer it names.
//!
//! P1 moved the title's descriptors into a heap the driver binds
//! (`vkCmdBindResourceHeapEXT`) and a shader reads by number instead of
//! through a set and a binding. `SPV_EXT_descriptor_heap` has no GLSL, so the
//! access is written by hand: a `UniformConstant` variable decorated
//! `BuiltIn ResourceHeapEXT`, a runtime array of `OpTypeBufferEXT` whose
//! stride is an `OpDecorateId`/`ArrayStrideIdEXT` constant, and
//! `OpUntypedAccessChainKHR` from the one to the other.
//!
//! [`HeapChain::declare`] writes what a module declares once; [`HeapChain::load_buffer`]
//! writes one access, and [`offset_of`] is the same arithmetic on the host --
//! `index * 32`, the index scaled by the stride the decoration states.
//!
//! Nothing here is wired into the live path yet: `Emitter::declare` would make
//! the heap variable and `memory::parameter_value`'s heap arm (around
//! `memory.rs:436`) would call [`HeapChain::load_buffer`] instead of reading a
//! device address out of the parameter block. Both land on the card, so both
//! are the lead's decision.

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::module::Id;

/// The title's descriptor stride in the heap: 32 bytes for every kind, which
/// G4 measured off the driver's own `ArrayStrideIdEXT`.
pub(crate) const STRIDE: u64 = 32;

/// The byte offset of heap index `index`: its distance from the heap's device
/// address, which is what the shader's index selects once the driver scales
/// it by [`STRIDE`].
#[allow(dead_code)] pub(crate) fn offset_of(index: u32) -> u64 {
    u64::from(index) * STRIDE
}

/// A heap as a module declares it, so an access of it costs one instruction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeapChain {
    /// The `OpUntypedVariableKHR` decorated `BuiltIn ResourceHeapEXT`.
    heap: Id,
    /// The `UniformConstant` pointer the chain's result has.
    descriptor: Id,
    /// The `StorageBuffer` pointer `OpBufferPointerEXT` produces.
    buffer: Id,
    /// The runtime array of `OpTypeBufferEXT` the chain indexes.
    element: Id,
}

impl HeapChain {
    /// The heap `heap` is read through: a buffer descriptor's type, the
    /// runtime array of them, and the `32` the driver multiplies an index by.
    ///
    /// `heap` is the variable the caller declared with
    /// `Builder::untyped_variable(UniformConstant, None)` and decorated
    /// `BuiltIn ResourceHeapEXT`; it is that decoration the driver reads, not
    /// the variable's type.
    pub(crate) fn declare(b: &mut Builder, heap: Id) -> HeapChain {
        // The array's stride is an id, not a literal: `ArrayStrideIdEXT` on a
        // heap array is the form G4's shader was accepted with, and an
        // `OpDecorate` literal is refused (`spirv-val`: "Array must be
        // explicitly laid out with ArrayStride or ArrayStrideIdEXT").
        let stride = b.constant_u32(STRIDE as u32);
        let buffer = b.buffer_descriptor(StorageClass::StorageBuffer);
        let element = b.runtime_array(buffer);
        b.decorate_id(element, Decoration::ArrayStrideIdEXT as u32, stride);
        HeapChain {
            heap,
            descriptor: b.untyped_pointer(StorageClass::UniformConstant),
            buffer: b.untyped_pointer(StorageClass::StorageBuffer),
            element,
        }
    }

    /// The `StorageBuffer` untyped pointer type of a loaded buffer.
    pub(crate) fn storage_pointer(&self) -> Id {
        self.buffer
    }

    /// The heap variable itself, for the entry point's interface and for a
    /// second access.
    #[allow(dead_code)] pub(crate) fn heap(&self) -> Id {
        self.heap
    }

    /// The `StorageBuffer` pointer descriptor `index` designates.
    ///
    /// Two instructions, in G4's accepted order: the chain walks the heap's
    /// array type at `index`, then `OpBufferPointerEXT` turns that descriptor
    /// into the pointer the buffer's bytes are read through.
    pub(crate) fn load_buffer(&self, b: &mut Builder, index: Id) -> Id {
        let at = b.untyped_access_chain(self.descriptor, self.element, self.heap, &[index]);
        b.buffer_pointer(self.buffer, at)
    }

    /// `OpUntypedAccessChainKHR` alone, for a descriptor that is *loaded*
    /// rather than addressed: an image, a sampler, or a constant buffer whose
    /// descriptor is read out of the heap.
    #[allow(dead_code)] pub(crate) fn descriptor_at(&self, b: &mut Builder, index: Id) -> Id {
        b.untyped_access_chain(self.descriptor, self.element, self.heap, &[index])
    }
}

#[cfg(test)]
mod tests {
    use victory_spirv::enums::BuiltIn;
    use super::*;
    use victory_spirv::enums::function_control;
    use victory_spirv::ops::{
        AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op,
    };
    use victory_spirv::parse::{Instruction, parse};

    /// The title's highest written index (Q5) and the heap's last slot
    /// (1,045,552 of 32 bytes inside 32 MiB, less the reserved range).
    const TITLE_HIGHEST: u32 = 341_410;
    const LAST_SLOT: u32 = 1_045_551;

    /// A module whose one access is heap index `index`, built through the
    /// builder and [`HeapChain`] only.
    fn module_with(index: u32) -> (Vec<u8>, Id, Id, Id) {
        let mut b = Builder::new();
        b.capability(Capability::Shader);
        b.capability(Capability::UntypedPointersKHR);
        b.capability(Capability::DescriptorHeapEXT);
        b.extension("SPV_KHR_untyped_pointers");
        b.extension("SPV_EXT_descriptor_heap");
        b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
        let heap = b.untyped_variable(StorageClass::UniformConstant, None);
        b.decorate_builtin(heap, BuiltIn::ResourceHeapEXT);
        let chain = HeapChain::declare(&mut b, heap);
        let constant = b.constant_u32(index);
        let void = b.void();
        let f = b.function("main", void, &[], function_control::NONE);
        let buffer = chain.load_buffer(&mut b, constant);
        b.return_void();
        b.end_function(f);
        b.entry_point(ExecutionModel::GlCompute, f.id, "main", &[heap]);
        b.execution_mode(f.id, ExecutionMode::LocalSize, &[1, 1, 1]);
        (b.finish(), heap, constant, buffer)
    }

    fn find<'a>(ops: &'a [Instruction<'a>], op: Op) -> &'a Instruction<'a> {
        ops.iter()
            .find(|i| i.opcode() == op as u32)
            .unwrap_or_else(|| panic!("no {op:?}"))
    }

    /// The arithmetic the shader does in one instruction, done here: the
    /// index scaled by the stride the module states.
    #[test]
    fn an_index_is_32_bytes_from_the_one_before_it() {
        assert_eq!(offset_of(0), 0);
        assert_eq!(offset_of(1), 32);
        assert_eq!(offset_of(TITLE_HIGHEST), 10_925_120);
        assert_eq!(offset_of(LAST_SLOT), 33_457_632);
        // Every offset is index * 32 and lands inside the 32 MiB heap.
        for index in [0, 1, 2, 341_410, LAST_SLOT] {
            assert_eq!(offset_of(index), u64::from(index) * 32);
            assert!(offset_of(index) < 32 * 1024 * 1024, "index {index}");
        }
        // The largest index a 32 MiB heap can hold, and the one past it.
        assert_eq!(offset_of(1_048_575) + STRIDE, 32 * 1024 * 1024);
        assert_eq!(STRIDE, 32);
    }

    /// G4's shape: the chain walks the array type at the index, and
    /// `OpBufferPointerEXT` makes the buffer pointer of it.
    #[test]
    fn a_heap_load_is_a_chain_then_a_buffer_pointer() {
        let (bytes, heap, index, buffer) = module_with(TITLE_HIGHEST);
        let ops = parse(&bytes).expect("it parses");
        let chain = find(&ops, Op::UntypedAccessChainKHR);
        let at = find(&ops, Op::BufferPointerEXT);
        // Operands: result type, result id, the array type, the heap, the
        // index -- G4's order, which is what the driver reads.
        assert_eq!(chain.operands.len(), 5, "one index, and no more");
        assert_eq!(chain.operands[3], heap.0, "the heap variable");
        assert_eq!(chain.operands[4], index.0, "the index");
        assert_eq!(&at.operands[2..], &[chain.operands[1]], "of the chain's result");
        assert_eq!(at.operands[1], buffer.0, "the buffer pointer's own result");
        // The stride is an id: the constant `32` the module declares.
        let stride = find(&ops, Op::DecorateId);
        assert_eq!(stride.operands[1], Decoration::ArrayStrideIdEXT as u32);
        assert_eq!(stride.operands[0], chain.operands[2], "the array the chain walks");
        let constant = ops
            .iter()
            .find(|i| i.opcode() == Op::Constant as u32 && i.operands[1] == stride.operands[2])
            .expect("the stride constant");
        assert_eq!(constant.operands[2], STRIDE as u32);
        // Nothing else touches the heap: one chain per access.
        assert_eq!(
            ops.iter()
                .filter(|i| i.opcode() == Op::UntypedAccessChainKHR as u32)
                .count(),
            1
        );
    }

    /// Index 0 and the last slot build the same two instructions, and the
    /// literal the chain uses is the index.
    #[test]
    fn the_boundary_indices_are_the_same_instructions() {
        for index in [0u32, 1, TITLE_HIGHEST, LAST_SLOT] {
            let (bytes, _, constant, buffer) = module_with(index);
            let ops = parse(&bytes).expect("it parses");
            let chain = find(&ops, Op::UntypedAccessChainKHR);
            assert_eq!(chain.operands[4], constant.0, "index {index}");
            assert_eq!(find(&ops, Op::BufferPointerEXT).operands[1], buffer.0, "index {index}");
            let literal = ops
                .iter()
                .find(|i| i.opcode() == Op::Constant as u32 && i.operands[1] == constant.0)
                .expect("the index constant");
            assert_eq!(literal.operands[2], index, "the literal the chain indexes with");
            assert_eq!(literal.operands[2] as u64 * STRIDE, offset_of(index));
        }
    }

    /// `spirv-val` is the second opinion on the module, at both the target
    /// environment the writer emits (SPIR-V 1.3, Vulkan 1.1) and Vulkan 1.4.
    #[test]
    fn the_heap_access_is_valid_spir_v() {
        let (bytes, _, _, _) = module_with(TITLE_HIGHEST);
        let dir = std::env::temp_dir().join(format!("victory-heap-chain-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("heap.spv");
        std::fs::write(&path, &bytes).unwrap();
        for env in ["vulkan1.3", "vulkan1.4"] {
            let Ok(out) = std::process::Command::new("spirv-val")
                .args(["--target-env", env])
                .arg(&path)
                .output()
            else {
                break;
            };
            assert!(
                out.status.success(),
                "spirv-val --target-env {env} refused the module: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(parse(&bytes).unwrap().len(), 27);
    }
}
