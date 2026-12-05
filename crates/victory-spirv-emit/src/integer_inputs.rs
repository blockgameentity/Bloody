//! Vertex inputs the pipeline fetches as integers.
//!
//! The emitter declares every vertex attribute row a `vec4` of floats and
//! bit-casts a channel to the register's `i32` where the console shader used
//! it as an integer. That reads the *raw bits* of an attribute the title
//! described as `R8G8B8A8_UINT` (Scaleform's batch index) only if the host
//! delivers the integer unchanged; a `UINT` attribute into a float-typed input
//! is undefined in Vulkan (`VUID-vkCmdDraw-None-09203`), and the card converts
//! it: index 5 arrives as `5.0f`, the shader indexes its constant array with
//! `0x40a00000`, and every glyph of a batch is transformed by the same entry.
//!
//! The translation is cached by shader, before any pipeline's vertex layout
//! is known, so the type is fixed up per pipeline here: the named input
//! variables become `uvec4`, and each load of one is followed by a bit-cast
//! back to the `vec4` the rest of the module expects, which keeps the bits.

use rspirv::binary::Assemble;
use rspirv::dr::{Instruction, Loader, Operand};
use rspirv::spirv::{Decoration, Op, StorageClass};

/// `spirv` with the `Input` variables at `locations` typed as `uvec4`, or
/// `None` when the module has none of them, cannot be read, or uses such a
/// variable in a way other than a whole load.
pub fn retype_as_uint(spirv: &[u8], locations: &[u32]) -> Option<Vec<u8>> {
    if locations.is_empty() {
        return None;
    }
    let mut loader = Loader::new();
    rspirv::binary::parse_bytes(spirv, &mut loader).ok()?;
    let mut module = loader.module();
    // The variables: `OpDecorate %v Location n`.
    let wanted: Vec<u32> = module
        .annotations
        .iter()
        .filter(|i| i.class.opcode == Op::Decorate)
        .filter_map(|i| match &i.operands[..] {
            [
                Operand::IdRef(id),
                Operand::Decoration(Decoration::Location),
                Operand::LiteralBit32(at),
            ] if locations.contains(at) => Some(*id),
            _ => None,
        })
        .collect();
    let inputs: Vec<u32> = wanted
        .into_iter()
        .filter(|&id| {
            module.types_global_values.iter().any(|i| {
                i.class.opcode == Op::Variable
                    && i.result_id == Some(id)
                    && matches!(
                        i.operands.first(),
                        Some(Operand::StorageClass(StorageClass::Input))
                    )
            })
        })
        .collect();
    if inputs.is_empty() {
        return None;
    }
    // Anything but a load of the whole variable is not rewritten.
    let only_loads = module.functions.iter().all(|f| {
        f.blocks.iter().flat_map(|b| &b.instructions).all(|i| {
            i.class.opcode == Op::Load
                || !i
                    .operands
                    .iter()
                    .any(|o| matches!(o, Operand::IdRef(id) if inputs.contains(id)))
        })
    });
    if !only_loads {
        return None;
    }
    let mut bound = module.header.as_ref()?.bound;
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    // `u32`, `uvec4` and `Input uvec4`, reusing the module's own where it has them.
    let find = |module: &rspirv::dr::Module, op: Op, ops: &[Operand]| {
        module
            .types_global_values
            .iter()
            .find(|i| i.class.opcode == op && i.operands == ops)
            .and_then(|i| i.result_id)
    };
    let mut added: Vec<Instruction> = Vec::new();
    let u32_ty = find(
        &module,
        Op::TypeInt,
        &[Operand::LiteralBit32(32), Operand::LiteralBit32(0)],
    )
    .unwrap_or_else(|| {
        let id = fresh();
        added.push(Instruction::new(
            Op::TypeInt,
            None,
            Some(id),
            vec![Operand::LiteralBit32(32), Operand::LiteralBit32(0)],
        ));
        id
    });
    let uvec4 = find(
        &module,
        Op::TypeVector,
        &[Operand::IdRef(u32_ty), Operand::LiteralBit32(4)],
    )
    .unwrap_or_else(|| {
        let id = fresh();
        added.push(Instruction::new(
            Op::TypeVector,
            None,
            Some(id),
            vec![Operand::IdRef(u32_ty), Operand::LiteralBit32(4)],
        ));
        id
    });
    let ptr = find(
        &module,
        Op::TypePointer,
        &[
            Operand::StorageClass(StorageClass::Input),
            Operand::IdRef(uvec4),
        ],
    )
    .unwrap_or_else(|| {
        let id = fresh();
        added.push(Instruction::new(
            Op::TypePointer,
            None,
            Some(id),
            vec![
                Operand::StorageClass(StorageClass::Input),
                Operand::IdRef(uvec4),
            ],
        ));
        id
    });
    // The retyped variables move to the end, behind the types they now name
    // (the module's own `u32` may be declared after the variable).
    let (moved, mut rest): (Vec<Instruction>, Vec<Instruction>) =
        std::mem::take(&mut module.types_global_values)
            .into_iter()
            .partition(|i| {
                i.class.opcode == Op::Variable && i.result_id.is_some_and(|id| inputs.contains(&id))
            });
    rest.extend(added);
    for mut variable in moved {
        variable.result_type = Some(ptr);
        rest.push(variable);
    }
    module.types_global_values = rest;
    for function in &mut module.functions {
        for block in &mut function.blocks {
            let mut out = Vec::with_capacity(block.instructions.len());
            for instruction in block.instructions.drain(..) {
                let loads = instruction.class.opcode == Op::Load
                    && matches!(instruction.operands.first(), Some(Operand::IdRef(id)) if inputs.contains(id));
                if !loads {
                    out.push(instruction);
                    continue;
                }
                let (Some(float4), Some(result)) = (instruction.result_type, instruction.result_id)
                else {
                    out.push(instruction);
                    continue;
                };
                let raw = fresh();
                let mut load = instruction;
                load.result_type = Some(uvec4);
                load.result_id = Some(raw);
                out.push(load);
                out.push(Instruction::new(
                    Op::Bitcast,
                    Some(float4),
                    Some(result),
                    vec![Operand::IdRef(raw)],
                ));
            }
            block.instructions = out;
        }
    }
    module.header.as_mut()?.bound = bound;
    Some(
        module
            .assemble()
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rspirv::binary::Disassemble;
    use rspirv::dr::Builder;
    use rspirv::spirv::{
        AddressingModel, Capability, ExecutionModel, FunctionControl, MemoryModel,
    };

    fn vertex(location: u32) -> Vec<u8> {
        module(location, false)
    }

    fn module(location: u32, late_uint: bool) -> Vec<u8> {
        let mut b = Builder::new();
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let void = b.type_void();
        let f32_ = b.type_float(32);
        let v4 = b.type_vector(f32_, 4);
        let ptr = b.type_pointer(None, StorageClass::Input, v4);
        let input = b.variable(ptr, None, StorageClass::Input, None);
        b.decorate(
            input,
            Decoration::Location,
            [Operand::LiteralBit32(location)],
        );
        if late_uint {
            b.type_int(32, 0);
        }
        let ty = b.type_function(void, vec![]);
        let main = b
            .begin_function(void, None, FunctionControl::NONE, ty)
            .unwrap();
        b.begin_block(None).unwrap();
        let loaded = b.load(v4, None, input, None, []).unwrap();
        let _ = b.composite_extract(f32_, None, loaded, [0]).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.entry_point(ExecutionModel::Vertex, main, "main", [input]);
        b.module()
            .assemble()
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect()
    }

    /// The named location becomes a `uvec4` read and bit-cast back; another
    /// location is left as it was.
    #[test]
    fn a_named_input_is_read_as_integers_and_bit_cast_back() {
        let out = retype_as_uint(&vertex(3), &[3]).expect("retyped");
        let mut loader = Loader::new();
        rspirv::binary::parse_bytes(&out, &mut loader).unwrap();
        let text = loader.module().disassemble();
        assert!(text.contains("OpTypeInt 32 0"), "{text}");
        assert!(text.contains("OpBitcast"), "{text}");
        assert!(text.contains("OpTypePointer Input %12"), "{text}");
        assert!(retype_as_uint(&vertex(3), &[2]).is_none());
        assert!(retype_as_uint(&vertex(3), &[]).is_none());
    }

    /// `spirv-val` (when on PATH, as in the dev shell) accepts the rewritten module.
    #[test]
    fn the_rewritten_module_validates() {
        for late in [false, true] {
            validates(&retype_as_uint(&module(3, late), &[3]).expect("retyped"));
        }
    }

    fn validates(out: &[u8]) {
        let path = std::env::temp_dir().join(format!("integer-inputs-{}.spv", std::process::id()));
        std::fs::write(&path, out).unwrap();
        let run = std::process::Command::new("spirv-val").arg(&path).output();
        let _ = std::fs::remove_file(&path);
        if let Ok(run) = run {
            assert!(
                run.status.success(),
                "{}",
                String::from_utf8_lossy(&run.stderr)
            );
        }
    }
}
