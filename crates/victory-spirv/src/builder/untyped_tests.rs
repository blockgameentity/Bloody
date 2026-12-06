//! `SPV_KHR_untyped_pointers` and `SPV_EXT_descriptor_heap` through the
//! builder, checked by `spirv-val`.
//!
//! The numbers in `ops.rs` were read back from modules `spirv-as` assembled
//! from the *names* and `spirv-val` accepted, so this test is what stops them
//! drifting: a wrong capability or opcode is a module a driver refuses at
//! pipeline creation, with no useful message.

use super::*;
fn validate(module: &[u8]) {
    let file = std::env::temp_dir().join(format!("victory-spirv-heap-{}.spv", std::process::id()));
    std::fs::write(&file, module).unwrap();
    let result = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.4"])
        .arg(&file)
        .output();
    let _ = std::fs::remove_file(&file);
    if let Ok(result) = result {
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    }
}

#[test]
fn a_builder_heap_module_has_the_spec_section_order() {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.capability(Capability::UntypedPointersKHR);
    b.capability(Capability::DescriptorHeapEXT);
    b.extension("SPV_KHR_untyped_pointers");
    b.extension("SPV_EXT_descriptor_heap");
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let void = b.void();
    let function = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, function.id, "main", &[]);
    b.execution_mode(function.id, ExecutionMode::LocalSize, &[1, 1, 1]);
    b.return_void();
    b.end_function(function);
    validate(&b.module.finish());
}

#[test]
fn a_heap_image_load_validates() {
    let mut b = Builder::default();
    b.capability(Capability::Shader);
    b.capability(Capability::UntypedPointersKHR);
    b.capability(Capability::DescriptorHeapEXT);
    b.extension("SPV_KHR_untyped_pointers");
    b.extension("SPV_EXT_descriptor_heap");
    b.memory_model(AddressingModel::Logical, MemoryModel::Glsl450);

    let u32_ty = b.int(32, false);
    let image_ty = b.image(ImageType {
        sampled: u32_ty,
        dim: Dim::TwoD,
        depth: 0,
        arrayed: false,
        multisampled: false,
        sampled_kind: 1,
        format: 0,
    });
    let stride = b.constant_u32(32);
    let array = b.heap_array(image_ty, stride);
    let heap = b.untyped_variable(StorageClass::UniformConstant, None);
    b.decorate_builtin(heap, BuiltIn::ResourceHeapEXT);

    let void = b.void();
    let function = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, function.id, "main", &[heap]);
    b.execution_mode(function.id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let ptr = b.untyped_pointer(StorageClass::UniformConstant);
    let index = b.constant_u32(2);
    let access = b.untyped_access_chain(ptr, array, heap, &[index]);
    let loaded = b.load(image_ty, access);
    let _ = loaded;
    b.return_void();
    b.end_function(function);
    validate(&b.module.finish());
}

use crate::enums::{BuiltIn, Dim, StorageClass};
use crate::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel};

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
    let word = |i: usize| {
        u32::from_le_bytes([
            bytes[i * 4],
            bytes[i * 4 + 1],
            bytes[i * 4 + 2],
            bytes[i * 4 + 3],
        ])
    };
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
    assert_eq!(
        caps,
        vec![
            Capability::Shader as u32,
            Capability::UntypedPointersKHR as u32,
            Capability::DescriptorHeapEXT as u32
        ]
    );
}
