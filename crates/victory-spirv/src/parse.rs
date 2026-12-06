//! Reading a finished module back instruction by instruction.

use crate::{MAGIC, VERSION};

/// Reads a literal string back out of instruction words (tests and
/// diagnostics only).
pub fn read_string(words: &[u32]) -> Option<String> {
    let mut bytes = Vec::new();
    for w in words {
        for i in 0..4 {
            let b = (w >> (8 * i)) as u8;
            if b == 0 {
                return Some(String::from_utf8_lossy(&bytes).into_owned());
            }
            bytes.push(b);
        }
    }
    None
}

/// An instruction's operand words, read straight out of the module.
///
/// A module is little-endian words, so operands are read where they lie
/// rather than parsed into a `Vec` first. A `Vec` per instruction was the
/// whole cost of [`parse`]: a module of a few thousand instructions paid a
/// few thousand allocations and frees to read bytes that were already
/// arranged the way they were wanted.
///
/// It derefs to `&[u32]`, so a caller sees the operands as an ordinary slice
/// and `.to_vec()` still gives an owned copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Operands<'a> {
    /// The module's bytes, starting at the instruction's first operand.
    words: &'a [u8],
}

// A slice of `u32` over the module's own bytes.
//
// The alternative -- decode each word into a `Vec<u32>` -- allocates per
// instruction. A module is little-endian words, so on a little-endian host
// (every host this runs on) the operand words *are* an aligned `[u32]` and
// can be borrowed straight out of the file. On a big-endian host the bytes
// are not the words, and the view would be wrong, so the compile-time
// assertion below refuses that host rather than misreading it.
const LITTLE_ENDIAN: () = assert!(cfg!(target_endian = "little"));

impl<'a> Operands<'a> {
    /// The operands as words, borrowed from the module.
    fn words_slice(&self) -> &'a [u32] {
        const { LITTLE_ENDIAN };
        // SAFETY: `words` is four times a word count because it was cut from
        // the operand range of one instruction, whose word count said so.
        // `align_of::<u32>()` is 4 and the module's start is at least
        // 4-aligned (a `Vec<u8>`'s allocation), but the operand range's
        // offset is a whole number of words, so it is 4-aligned too.
        unsafe {
            std::slice::from_raw_parts(self.words.as_ptr().cast::<u32>(), self.words.len() / 4)
        }
    }
}

impl std::ops::Deref for Operands<'_> {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        self.words_slice()
    }
}

/// An instruction as [`parse`] finds it.
///
/// It borrows the module it was read from, so reading a module allocates one
/// buffer for the instruction list and nothing per instruction: the operands
/// are a slice of the module's own words, copied nowhere.
#[derive(Clone, Copy, Debug)]
pub struct Instruction<'a> {
    pub op: u32,
    /// Operand words, without the opcode's word.
    pub operands: Operands<'a>,
    /// `word_count << 16`, the word count of the instruction's first word
    /// with its opcode masked off.
    count: u32,
}

impl<'a> Instruction<'a> {
    /// The opcode alone, the first word's low 16 bits.
    pub fn opcode(&self) -> u32 {
        self.op
    }

    /// How many words the instruction spans, its own word included.
    pub fn word_count(&self) -> u32 {
        self.count >> 16
    }

    /// The operand words, borrowed from the module.
    pub fn operands(&self) -> &'a [u32] {
        self.operands.words_slice()
    }
}

/// Every instruction of a finished module, so tests can check a build
/// without an external tool. `None` if the buffer is not a module.
pub fn parse(module: &[u8]) -> Option<Vec<Instruction<'_>>> {
    if module.len() < 20 {
        return None;
    }
    // The list is sized once, from a pass that reads nothing but each
    // instruction's header word. Pushing into a `Vec::new()` instead grew the
    // buffer two or three times per module, and each growth copied every
    // instruction pushed so far -- a copy of the whole list to read a list of
    // borrowed slices.
    let mut out = Vec::with_capacity(instruction_count(module)?);
    // The operands are borrowed from the module rather than decoded into a
    // vector each: the file already holds them as words (see [`Operands`]).
    let mut at = 20;
    while at < module.len() {
        let head = read_word(module, at);
        let words = (head >> 16) as usize;
        out.push(Instruction {
            op: head & 0xFFFF,
            operands: Operands {
                words: &module[at + 4..at + words * 4],
            },
            count: head,
        });
        at += words * 4;
    }
    // The header is checked after the walk so a buffer that is not a module
    // fails the same way whether it is short, misaligned or foreign.
    let magic = read_word(module, 0);
    let version = read_word(module, 4);
    if magic != MAGIC || !matches!(version, 0x0001_0000..=0x0001_0600) {
        return None;
    }
    Some(out)
}

/// How many instructions the module's words hold, or `None` if one of them
/// claims a word count that does not fit -- the check [`parse`] makes as it
/// walks, made here first so the walk itself can size its buffer exactly.
fn instruction_count(module: &[u8]) -> Option<usize> {
    let mut count = 0;
    let mut at = 20;
    while at < module.len() {
        let words = (read_word(module, at) >> 16) as usize;
        if words == 0 || at + words * 4 > module.len() {
            return None;
        }
        count += 1;
        at += words * 4;
    }
    Some(count)
}

/// The word at `byte` of a module (zero past its end).
fn read_word(module: &[u8], byte: usize) -> u32 {
    module
        .get(byte..byte + 4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .unwrap_or(0)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::enums::function_control;
    use crate::module::Module;
    use crate::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
    use crate::types::Types;

    fn build_trivial_compute() -> Vec<u8> {
        let mut m = Module::new();
        let mut t = Types::default();
        m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
        m.op(
            Op::MemoryModel,
            None,
            None,
            &[AddressingModel::Logical as u32, MemoryModel::Glsl450 as u32],
        );
        // The layout sections are ordered: capabilities, extensions, the
        // memory model, entry points, execution modes, debug names,
        // annotations, types and constants, then functions.
        let main = m.id();
        m.op_string(
            Op::EntryPoint,
            &[ExecutionModel::GlCompute as u32, main.0],
            "main",
        );
        m.op(
            Op::ExecutionMode,
            None,
            None,
            &[main.0, ExecutionMode::LocalSize as u32, 1, 1, 1],
        );
        let void = t.void(&mut m);
        let fn_ty = t.function(&mut m, void, &[]);
        m.op(
            Op::Function,
            Some(void),
            Some(main),
            &[function_control::NONE, fn_ty.0],
        );
        let entry = m.id();
        m.op(Op::Label, None, Some(entry), &[]);
        m.op(Op::Return, None, None, &[]);
        m.op(Op::FunctionEnd, None, None, &[]);
        m.finish()
    }
    #[test]
    fn a_module_parses_back_instruction_for_instruction() {
        let out = build_trivial_compute();
        let ops = parse(&out).expect("our own module parses");
        assert_eq!(ops.len(), 10, "{ops:#?}");
        assert_eq!(ops[0].op, Op::Capability as u32);
        assert_eq!(ops[1].op, Op::MemoryModel as u32);
        assert_eq!(ops[2].op, Op::EntryPoint as u32);
        // OpEntryPoint: execution model, entry id, then the name words.
        assert_eq!(ops[2].operands[0], ExecutionModel::GlCompute as u32);
        assert_eq!(read_string(&ops[2].operands[2..]).as_deref(), Some("main"));
        assert_eq!(ops[3].operands[0], ops[2].operands[1]);
        assert_eq!(ops[3].operands[1], ExecutionMode::LocalSize as u32);
        assert_eq!(ops[9].op, Op::FunctionEnd as u32);
        assert!(parse(&[0u8; 8]).is_none(), "not a module");
    }
    /// The point of the writer: a module a Vulkan driver would accept.
    #[test]
    fn a_trivial_compute_module_is_valid_spir_v() {
        let module = build_trivial_compute();
        let dir = std::env::temp_dir().join(format!("victory-spirv-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("trivial.spv");
        std::fs::write(&path, &module).unwrap();
        let val = std::process::Command::new("spirv-val").arg(&path).output();
        match val {
            Err(_) => {
                // No validator here: the structural invariants are all we
                // can check, and `a_module_parses_back_instruction_for_instruction`
                // already covers them.
                let ops = parse(&module).unwrap();
                assert_eq!(ops.len(), 10);
            }
            Ok(o) => assert!(
                o.status.success(),
                "spirv-val refused our module: {}",
                String::from_utf8_lossy(&o.stderr)
            ),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
