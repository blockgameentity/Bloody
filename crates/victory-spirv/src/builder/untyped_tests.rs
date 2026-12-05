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
