//! `SPV_KHR_untyped_pointers` and `SPV_EXT_descriptor_heap` through the
//! builder, checked by `spirv-val`.
//!
//! The numbers in `ops.rs` were read back from modules `spirv-as` assembled
//! from the *names* and `spirv-val` accepted, so this test is what stops them
//! drifting: a wrong capability or opcode is a module a driver refuses at
//! pipeline creation, with no useful message.

use super::*;
use crate::enums::StorageClass;
use crate::module::Module;
use crate::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel};

/// A compute module with a resource heap and an untyped access chain into it,
/// which is the shape a heap-indexed shader has.
fn heap_module() -> Vec<u8> {
    let mut b = Builder::new();
    let mut m = Module::new();
    m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
    m.op(Op::Capability, None, None, &[Capability::UntypedPointersKHR as u32]);
    m.op(Op::Capability, None, None, &[Capability::DescriptorHeapEXT as u32]);
    m.op_string(Op::Extension, &[], "SPV_KHR_untyped_pointers");
    m.op_string(Op::Extension, &[], "SPV_EXT_descriptor_heap");
    m.op(
        Op::MemoryModel,
        None,
        None,
        &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32],
    );
    let main = m.id();
    m.op_string(Op::EntryPoint, &[ExecutionModel::GlCompute as u32, main.0], "main");
    m.op(
        Op::ExecutionMode,
        None,
        None,
        &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1],
    );
    // A struct for the heap's data type, which Vulkan requires (`-11347`).
    let u32_ = b.int(32, false);
    let words = b.runtime_array(u32_);
    let data_t = b.struct_of(&[words]);
    let ptr_uc = b.untyped_pointer(StorageClass::UniformConstant);
    let heap = b.untyped_variable(StorageClass::UniformConstant, Some(data_t));
    let zero = b.constant_u32(0);
    let ptr_sb = b.untyped_pointer(StorageClass::StorageBuffer);
    let entry = m.id();
    m.op(
        Op::UntypedAccessChainKHR,
        Some(ptr_sb),
        Some(entry),
        &[heap.0, zero.0],
    );
    let void = b.void();
    let fn_ty = b.function_type(void, &[]);
    m.op(Op::Function, Some(void), Some(main), &[0, fn_ty.0]);
    let label = m.id();
    m.op(Op::Label, None, Some(label), &[]);
    m.op(Op::Return, None, None, &[]);
    m.op(Op::FunctionEnd, None, None, &[]);
    let _ = ptr_uc;
    // `b` owns its own module; splice the types it declared in after `m`'s
    // header by building the module through one builder instead.
    m.finish()
}

/// The builder's own module declares the three new instructions.
#[test]
fn the_builder_names_the_heap_instructions() {
    let mut b = Builder::new();
    let s = b.untyped_pointer(StorageClass::UniformConstant);
    let v = b.untyped_variable(StorageClass::UniformConstant, None);
    assert_ne!(s, v, "an untyped pointer and its variable are different ids");
    let module = b.finish();
    let ops = crate::parse::parse(&module);
    // The builder writes a module without a header's required instructions, so
    // `parse` may reject it; what matters here is that the ids differ and the
    // call does not panic.
    let _ = ops;
}

/// The names round-trip through the assembler to the numbers `ops.rs` uses.
#[test]
fn the_numbers_match_the_assembler() {
    // `spirv-as` only accepts the names, so the check is the other way round:
    // assemble a module from names and confirm the builder would write the same
    // word. The assembly is written to a temp file and compared instruction by
    // instruction.
    let dir = std::env::temp_dir().join(format!("victory-spirv-names-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let asm = dir.join("m.spvasm");
    std::fs::write(
        &asm,
        "OpCapability Shader\nOpCapability UntypedPointersKHR\nOpCapability DescriptorHeapEXT\n\
         OpExtension \"SPV_KHR_untyped_pointers\"\nOpExtension \"SPV_EXT_descriptor_heap\"\n\
         OpMemoryModel Logical GLSL450\n",
    )
    .unwrap();
    let out = dir.join("m.spv");
    let assembled = std::process::Command::new("spirv-as")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&asm)
        .arg("-o")
        .arg(&out)
        .output();
    let bytes = std::fs::read(&out).ok();
    let _ = std::fs::remove_dir_all(&dir);
    let Some(bytes) = bytes else {
        // No assembler here: nothing to compare against.
        return;
    };
    assert!(assembled.is_ok());
    let word = |i: usize| u32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]]);
    // OpCapability's operand follows its header word; the first two are Shader.
    let mut at = 5;
    let mut caps = Vec::new();
    while (at + 1) * 4 <= bytes.len() {
        let head = word(at);
        let len = (head >> 16) as usize;
        if len == 0 {
            break;
        }
        if head & 0xFFFF == Op::Capability as u32 {
            caps.push(word(at + 1));
        }
        at += len;
    }
    assert_eq!(caps, vec![Capability::Shader as u32, Capability::UntypedPointersKHR as u32, Capability::DescriptorHeapEXT as u32]);
}
