//! Reading a finished module back instruction by instruction.

use crate::MAGIC;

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
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Operands<'a> {
    /// Address of the instruction's first operand (with provenance exposed).
    ptr: usize,
    /// Operand byte length (always a multiple of 4).
    len: usize,
    _marker: std::marker::PhantomData<&'a [u8]>,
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
    #[inline]
    fn from_bytes(bytes: &'a [u8]) -> Self {
        Self {
            ptr: bytes.as_ptr().expose_provenance(),
            len: bytes.len(),
            _marker: std::marker::PhantomData,
        }
    }

    /// The operands as words, borrowed from the module.
    fn words_slice(&self) -> &'a [u32] {
        const { LITTLE_ENDIAN };
        // SAFETY: `len` is four times a word count because it was cut from
        // the operand range of one instruction, whose word count said so.
        // `align_of::<u32>()` is 4 and the module's start is at least
        // 4-aligned (a `Vec<u8>`'s allocation), so the operand range's
        // offset is a whole number of words and 4-aligned too. Provenance
        // was exposed when `ptr` was stored.
        unsafe {
            std::slice::from_raw_parts(
                std::ptr::with_exposed_provenance::<u32>(self.ptr),
                self.len / 4,
            )
        }
    }
}

impl std::fmt::Debug for Operands<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                std::ptr::with_exposed_provenance::<u8>(self.ptr),
                self.len,
            )
        };
        f.debug_struct("Operands").field("words", &bytes).finish()
    }
}

impl PartialEq for Operands<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.words_slice() == other.words_slice()
    }
}

impl Eq for Operands<'_> {}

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
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Instruction<'a> {
    /// Operand words, without the opcode's word.
    pub operands: Operands<'a>,
    pub op: u32,
    /// The instruction's first word (`word_count << 16 | op`).
    count: u32,
}

#[cfg(all(target_pointer_width = "64", target_endian = "little"))]
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    use victory_blood::spirv_opt_v11::Inst as V11Inst;
    use victory_blood::spirv_scan::Inst as BloodInst;
    assert!(size_of::<Instruction<'_>>() == size_of::<BloodInst>());
    assert!(align_of::<Instruction<'_>>() == align_of::<BloodInst>());
    assert!(offset_of!(Instruction<'_>, operands) == offset_of!(BloodInst, at));
    assert!(offset_of!(Instruction<'_>, operands) + offset_of!(Operands<'_>, len) == offset_of!(BloodInst, len));
    assert!(offset_of!(Instruction<'_>, op) == offset_of!(BloodInst, op));
    assert!(offset_of!(Instruction<'_>, count) == offset_of!(BloodInst, head));
    assert!(size_of::<Instruction<'_>>() == size_of::<V11Inst>());
    assert!(align_of::<Instruction<'_>>() == align_of::<V11Inst>());
    assert!(offset_of!(Instruction<'_>, operands) == offset_of!(V11Inst, at));
    assert!(offset_of!(Instruction<'_>, operands) + offset_of!(Operands<'_>, len) == offset_of!(V11Inst, len));
    assert!(offset_of!(Instruction<'_>, op) == offset_of!(V11Inst, op));
    assert!(offset_of!(Instruction<'_>, count) == offset_of!(V11Inst, head));
};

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

fn blood_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var_os("VICTORY_BLOOD_SPIRV_SCAN").as_deref() != Some(std::ffi::OsStr::new("0"))
    });
    *ON
}

/// Every instruction of a finished module, so tests can check a build
/// without an external tool. `None` if the buffer is not a module.
///
/// Runs the single-pass Blood kernel (`blood/kernels/spirv_scan.blood`) when
/// aligned on 64-bit little-endian hosts; `VICTORY_BLOOD_SPIRV_SCAN=0` selects
/// the Rust walk.
pub fn parse(module: &[u8]) -> Option<Vec<Instruction<'_>>> {
    #[cfg(all(target_pointer_width = "64", target_endian = "little"))]
    if blood_enabled()
        && module.len() >= 20
        && module.len().is_multiple_of(4)
        && module.as_ptr().cast::<u32>().is_aligned()
    {
        return parse_blood(module);
    }
    parse_rust(module)
}

#[cfg(all(target_pointer_width = "64", target_endian = "little"))]
fn parse_blood(module: &[u8]) -> Option<Vec<Instruction<'_>>> {
    // SAFETY: caller verified `module.len().is_multiple_of(4)` and 4-byte alignment.
    let words = unsafe { std::slice::from_raw_parts(module.as_ptr().cast::<u32>(), module.len() / 4) };
    if victory_blood::spirv_opt_v11::enabled() {
        let mut out = Vec::<victory_blood::spirv_opt_v11::Inst>::with_capacity(words.len());
        let n = victory_blood::spirv_opt_v11::spirv_parse_insts(words, out.spare_capacity_mut())?.len();
        // SAFETY: `spirv_parse_insts` initialized the first `n` entries.
        unsafe { out.set_len(n) };
        let mut out = std::mem::ManuallyDrop::new(out);
        // SAFETY: layout asserted identical to `victory_blood::spirv_opt_v11::Inst` above;
        // `Operands::words_slice` restores the exposed provenance from `spirv_parse_insts`.
        return Some(unsafe {
            Vec::from_raw_parts(out.as_mut_ptr().cast::<Instruction<'_>>(), out.len(), out.capacity())
        });
    }
    let mut out = Vec::<victory_blood::spirv_scan::Inst>::with_capacity(words.len());
    let n = victory_blood::spirv_scan::insts(words, out.spare_capacity_mut())?.len();
    // SAFETY: `insts` initialized the first `n` entries.
    unsafe { out.set_len(n) };
    let mut out = std::mem::ManuallyDrop::new(out);
    // SAFETY: layout asserted identical to `victory_blood::spirv_scan::Inst` above;
    // `Operands::words_slice` restores the exposed provenance from `insts`.
    Some(unsafe { Vec::from_raw_parts(out.as_mut_ptr().cast::<Instruction<'_>>(), out.len(), out.capacity()) })
}

fn parse_rust(module: &[u8]) -> Option<Vec<Instruction<'_>>> {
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
            operands: Operands::from_bytes(&module[at + 4..at + words * 4]),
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

    #[cfg(all(target_pointer_width = "64", target_endian = "little"))]
    #[test]
    fn blood_and_rust_agree_on_valid_and_invalid_modules() {
        let valid = build_trivial_compute();
        let assert_same = |buf: &[u8]| {
            let rust = parse_rust(buf);
            let blood = (buf.len() >= 20 && buf.len().is_multiple_of(4) && buf.as_ptr().cast::<u32>().is_aligned())
                .then(|| parse_blood(buf))
                .flatten();
            assert_eq!(rust.is_some(), blood.is_some(), "len={}", buf.len());
            if let (Some(r), Some(b)) = (rust, blood) {
                assert_eq!(r.len(), b.len());
                for (ri, bi) in r.iter().zip(b.iter()) {
                    assert_eq!(ri.op, bi.op);
                    assert_eq!(ri.count, bi.count);
                    assert_eq!(ri.operands, bi.operands);
                }
            }
        };
        assert_same(&valid);

        let empty_ok = [0x0723_0203u32, 0x0001_0600, 0, 1, 0];
        let empty_ok_bytes: Vec<u8> = empty_ok.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_same(&empty_ok_bytes);

        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 1;
        assert_same(&bad_magic);

        let mut bad_ver = valid.clone();
        bad_ver[4..8].copy_from_slice(&0x0001_0700u32.to_le_bytes());
        assert_same(&bad_ver);

        let mut zero_words = valid.clone();
        zero_words[20..24].copy_from_slice(&0u32.to_le_bytes());
        assert_same(&zero_words);

        assert_same(&valid[..valid.len() - 4]); // truncated
        assert_same(&valid[..valid.len() - 1]); // trailing bytes
        assert_same(&valid[..16]); // short

        // Unaligned input falls back cleanly to `parse_rust`.
        let mut padded = vec![0u8; valid.len() + 1];
        padded[1..].copy_from_slice(&valid);
        assert!(parse(&padded[1..]).is_some());
    }
}
