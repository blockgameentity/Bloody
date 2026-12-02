//! In-process SPIR-V disassembly via `rspirv`.
//!
//! Lets `--frame-dump` write readable `.spvasm` alongside every `.spv` without
//! spawning external `spirv-dis` subprocesses.

use rspirv::binary::Disassemble;

/// Disassembles raw little-endian SPIR-V bytes into readable assembly text.
pub fn disassemble_spv(bytes: &[u8]) -> Option<String> {
    let mut loader = rspirv::dr::Loader::new();
    rspirv::binary::parse_bytes(bytes, &mut loader).ok()?;
    Some(loader.module().disassemble())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rspirv::binary::Assemble;

    #[test]
    fn disassembles_minimal_spirv_module() {
        let mut b = rspirv::dr::Builder::new();
        b.capability(rspirv::spirv::Capability::Shader);
        b.memory_model(
            rspirv::spirv::AddressingModel::Logical,
            rspirv::spirv::MemoryModel::GLSL450,
        );
        let words = b.module().assemble();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let text = disassemble_spv(&bytes).expect("valid SPIR-V disassembles");
        assert!(text.contains("OpCapability Shader"), "{text}");
    }
}
