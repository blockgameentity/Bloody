//! The word buffer: an id allocator and the instructions written so far.

use crate::ops::Op;
use crate::{MAGIC, VERSION};

/// A result id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(pub u32);

/// A growable SPIR-V instruction buffer and its id allocator.
///
/// SPIR-V fixes the order of its sections: capabilities and extensions, the
/// memory model, entry points, execution modes, debug names, decorations,
/// types and constants, then functions. A shader is simplest to emit in
/// program order, not in section order, so each instruction goes into the
/// buffer of its section and the file is assembled in [`Module::finish`].
pub struct Module {
    /// One buffer per section, indexed by [`Section`].
    sections: [Vec<u32>; Section::COUNT],
    /// One past the largest id handed out.
    bound: u32,
    /// Header version; heap interfaces require SPIR-V 1.6.
    version: u32,
    /// Operand words for [`Module::op_with`]: an inline array that spills to
    /// the heap only for an instruction with more than eight operands.
    operands: Operands,
    /// The result type of each id handed out, by `id.0`. An emitter that
    /// stores a value in a typed variable has to know the type it computed,
    /// and the type is a property of the instruction that produced the id.
    result_types: Vec<Option<Id>>,
}

impl Default for Module {
    /// An empty module. Id 0 is never used (the specification reserves it),
    /// so a defaulted module starts its allocator at 1 like [`Module::new`].
    fn default() -> Self {
        Module {
            sections: Default::default(),
            bound: 1,
            version: VERSION,
            result_types: Vec::new(),
            operands: Operands::default(),
        }
    }
}

/// An instruction's operands, assembled without a heap allocation.
///
/// Eight words covers every instruction the emitter writes with a computed
/// (rather than fixed) operand list; a longer one spills to `spilled`, which
/// stays allocated for the next instruction.
#[derive(Default)]
pub struct Operands {
    inline: [u32; Operands::INLINE],
    len: usize,
    spilled: Vec<u32>,
}

impl Operands {
    /// How many operands fit without allocating.
    const INLINE: usize = 8;

    /// Empties the list, keeping any spilled capacity.
    pub fn clear(&mut self) {
        self.len = 0;
        self.spilled.clear();
    }

    /// Appends one operand.
    ///
    /// The first [`Operands::INLINE`] words live in the array and the rest in
    /// `spilled`, so the spill starts by copying the array across: [`Deref`]
    /// hands out one contiguous slice, and a spill that only appended to
    /// `spilled` silently dropped the operands before it (an `OpSwitch`'s
    /// selector and default, which `spirv-val` then reported as "selector id
    /// 3 is a type, not a value").
    ///
    /// [`Deref`]: std::ops::Deref
    pub fn push(&mut self, word: u32) {
        if self.len < Operands::INLINE {
            self.inline[self.len] = word;
        } else {
            if self.spilled.is_empty() {
                self.spilled.extend_from_slice(&self.inline);
            }
            self.spilled.push(word);
        }
        self.len += 1;
    }

    /// Appends a list of operands.
    pub fn extend(&mut self, words: &[u32]) {
        for &w in words {
            self.push(w);
        }
    }

    /// Appends a list of ids as operands.
    ///
    /// An instruction whose operands are ids used to build a `Vec<u32>` for
    /// [`Module::op`] from them -- one allocation and one free per
    /// instruction of a shader's body; this pushes straight into the buffer
    /// [`Module::op_with`] reuses instead.
    pub fn extend_ids(&mut self, ids: &[Id]) {
        for id in ids {
            self.push(id.0);
        }
    }
}

impl std::ops::Deref for Operands {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        if self.spilled.is_empty() {
            &self.inline[..self.len]
        } else {
            &self.spilled
        }
    }
}

/// The module's sections, in the order a file lays them out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Section {
    Capability = 0,
    Extension,
    ExtInstImport,
    MemoryModel,
    EntryPoint,
    ExecutionMode,
    Debug,
    Annotation,
    Type,
    Function,
}

impl Section {
    /// One per variant, for the array's length.
    pub const COUNT: usize = 10;

    /// Which section an instruction belongs to.
    ///
    /// The mapping is fixed by the specification; anything not named here
    /// is a function-body instruction.
    pub fn of(op: Op) -> Section {
        match op {
            Op::Capability => Section::Capability,
            Op::Extension => Section::Extension,
            Op::ExtInstImport => Section::ExtInstImport,
            Op::MemoryModel => Section::MemoryModel,
            Op::EntryPoint => Section::EntryPoint,
            Op::ExecutionMode => Section::ExecutionMode,
            Op::SourceContinued
            | Op::Source
            | Op::SourceExtension
            | Op::Name
            | Op::MemberName
            | Op::String
            | Op::Line => Section::Debug,
            Op::Decorate | Op::MemberDecorate | Op::DecorateId => Section::Annotation,
            Op::TypeVoid
            | Op::TypeBool
            | Op::TypeInt
            | Op::TypeFloat
            | Op::TypeVector
            | Op::TypeMatrix
            | Op::TypeImage
            | Op::TypeSampler
            | Op::TypeSampledImage
            | Op::TypeArray
            | Op::TypeRuntimeArray
            | Op::TypeStruct
            | Op::TypeOpaque
            | Op::TypePointer
            | Op::TypeFunction
            | Op::ConstantTrue
            | Op::ConstantFalse
            | Op::Constant
            | Op::ConstantComposite
            | Op::ConstantSampler
            | Op::ConstantNull
            | Op::SpecConstantTrue
            | Op::SpecConstantFalse
            | Op::SpecConstant
            | Op::SpecConstantComposite
            | Op::Undef
            | Op::TypeUntypedPointerKHR
            | Op::TypeBufferEXT
            | Op::TypeRayQueryKHR
            | Op::TypeAccelerationStructureKHR
            | Op::UntypedVariableKHR
            | Op::Variable => Section::Type,
            _ => Section::Function,
        }
    }
}

impl Module {
    /// An empty module: no header yet, no ids.
    pub fn new() -> Self {
        Module {
            sections: Default::default(),
            bound: 1,
            version: VERSION,
            result_types: Vec::new(),
            operands: Operands::default(),
        }
    }

    /// The selected SPIR-V header version.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Raises the header version to at least what a capability requires.
    pub fn require_version(&mut self, version: u32) {
        self.version = self.version.max(version);
    }

    /// A fresh id. Ids are never reused.
    pub fn id(&mut self) -> Id {
        let id = Id(self.bound);
        self.bound += 1;
        self.result_types.push(None);
        id
    }

    /// The instruction words written into the function body so far, as an
    /// insertion point for instructions that must come first (the
    /// function-scope `OpVariable`s of a function whose registers are only
    /// known as its body is translated).
    pub fn function_len(&self) -> usize {
        self.sections[Section::Function as usize].len()
    }

    /// Inserts `words` into the function body at `at`, which a previous
    /// [`Module::function_len`] returned.
    pub fn insert_function_words(&mut self, at: usize, words: &[u32]) {
        let section = &mut self.sections[Section::Function as usize];
        let at = at.min(section.len());
        section.splice(at..at, words.iter().copied());
    }

    /// The result type of `id`, when the instruction made it had one.
    ///
    /// An emitter that writes a computed value into a typed variable has to
    /// store an object of the variable's type (`spirv-val`: "OpStore Pointer
    /// <id>'s type does not match Object <id>'s type"), and the type is a
    /// property of the producing instruction, so it is recorded here rather
    /// than guessed by name.
    pub fn type_of(&self, id: Id) -> Option<Id> {
        self.result_types
            .get((id.0 as usize).wrapping_sub(1))
            .copied()
            .flatten()
    }

    /// Records that `id` is a result of type `ty`.
    fn record_type(&mut self, id: Id, ty: Option<Id>) {
        record_type(&mut self.result_types, id, ty);
    }

    /// The largest id handed out so far (zero when none has been).
    pub fn bound(&self) -> u32 {
        self.bound
    }

    /// Appends `op` with an optional result type and result id and its
    /// operand words.
    pub fn op(&mut self, op: Op, result_type: Option<Id>, result: Option<Id>, operands: &[u32]) {
        let mut words = 1;
        words += usize::from(result_type.is_some());
        words += usize::from(result.is_some());
        words += operands.len();
        assert!(words < 0x1_0000, "an instruction's word count is 16 bits");
        if let Some(r) = result {
            self.record_type(r, result_type);
        }
        let section = &mut self.sections[Section::of(op) as usize];
        section.push((words as u32) << 16 | op as u32);
        if let Some(t) = result_type {
            section.push(t.0);
        }
        if let Some(r) = result {
            section.push(r.0);
        }
        section.extend_from_slice(operands);
    }

    /// Appends `op` whose operands are built by `fill` into a scratch buffer
    /// this module reuses, without allocating a slice per instruction.
    ///
    /// `op` takes its operands as a `&[u32]`, so a caller that concatenates
    /// two lists has to build a `Vec` -- one allocation and one free for every
    /// instruction of a shader's body. Most instructions have a fixed, short
    /// operand list, so the words go into a stack array and only a longer list
    /// spills to the heap; the scratch buffer keeps the spilled case from
    /// paying it twice.
    pub fn op_with(
        &mut self,
        op: Op,
        result_type: Option<Id>,
        result: Option<Id>,
        mut fill: impl FnMut(&mut Operands),
    ) {
        // The module's fields are borrowed apart rather than one operation
        // going through [`Module::op`]: `operands` moves 56 bytes on the
        // stack, and taking it out of `self` and putting it back per
        // instruction was a copy of it on both sides of a body instruction.
        let Module {
            sections,
            result_types,
            operands,
            ..
        } = self;
        operands.clear();
        fill(operands);
        if let Some(r) = result {
            record_type(result_types, r, result_type);
        }
        let section = &mut sections[Section::of(op) as usize];
        let mut words = 1;
        words += usize::from(result_type.is_some());
        words += usize::from(result.is_some());
        words += operands.len();
        assert!(words < 0x1_0000, "an instruction's word count is 16 bits");
        section.push((words as u32) << 16 | op as u32);
        if let Some(t) = result_type {
            section.push(t.0);
        }
        if let Some(r) = result {
            section.push(r.0);
        }
        section.extend_from_slice(operands);
    }

    /// Appends `op` for a result of `ty`, id `result`.
    pub fn op_result(&mut self, op: Op, ty: Id, result: Id, operands: &[u32]) {
        self.op(op, Some(ty), Some(result), operands);
    }

    /// Appends `op` into the function body whatever its usual section is.
    ///
    /// `OpVariable` is the instruction this exists for: at module scope it
    /// belongs with the types, and inside a function it belongs in the body,
    /// and a function-scope one written to the type section is a module
    /// Vulkan (and `spirv-val`) rejects.
    pub fn op_in_function(
        &mut self,
        op: Op,
        result_type: Option<Id>,
        result: Option<Id>,
        operands: &[u32],
    ) {
        let mut words = 1;
        words += usize::from(result_type.is_some());
        words += usize::from(result.is_some());
        words += operands.len();
        assert!(words < 0x1_0000, "an instruction's word count is 16 bits");
        if let Some(r) = result {
            self.record_type(r, result_type);
        }
        let section = &mut self.sections[Section::Function as usize];
        section.push((words as u32) << 16 | op as u32);
        if let Some(t) = result_type {
            section.push(t.0);
        }
        if let Some(r) = result {
            section.push(r.0);
        }
        section.extend_from_slice(operands);
    }

    /// Appends `op` whose only operand is `id` (branch targets, merges).
    pub fn op_id(&mut self, op: Op, id: Id) {
        self.op(op, None, None, &[id.0]);
    }

    /// Appends an instruction carrying a literal string as its last
    /// operand: `OpName`, `OpMemberName`, `OpEntryPoint`.
    pub fn op_string(&mut self, op: Op, prefix: &[u32], s: &str) {
        let mut operands = prefix.to_vec();
        operands.extend(literal_string(s));
        self.op(op, None, None, &operands);
    }

    /// The instruction words of one section (no header).
    pub fn section(&self, section: Section) -> &[u32] {
        &self.sections[section as usize]
    }

    /// Mutable access to one section's instruction words (for [`crate::opt`]).
    pub(crate) fn section_mut(&mut self, section: Section) -> &mut Vec<u32> {
        &mut self.sections[section as usize]
    }

    /// The instruction words written so far, in the file's order.
    pub fn words(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for section in self.sections.iter() {
            out.extend_from_slice(section);
        }
        out
    }

    /// The module as a file: the header, then each section in the order the
    /// specification fixes.
    pub fn finish(self) -> Vec<u8> {
        let total: usize = self.sections.iter().map(|s| s.len()).sum();
        let mut out = Vec::with_capacity((total + 5) * 4);
        let header = [MAGIC, self.version, 0, self.bound.max(1), 0];
        for w in header {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for section in &self.sections {
            #[cfg(target_endian = "little")]
            {
                // SAFETY: `section` is initialized `[u32]` and little-endian byte order matches `to_le_bytes`.
                let bytes = unsafe {
                    std::slice::from_raw_parts(section.as_ptr().cast::<u8>(), section.len() * 4)
                };
                out.extend_from_slice(bytes);
            }
            #[cfg(not(target_endian = "little"))]
            {
                for &w in section {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        out
    }
}

/// Records that `id` is a result of type `ty` in a type table.
fn record_type(result_types: &mut Vec<Option<Id>>, id: Id, ty: Option<Id>) {
    let at = (id.0 as usize).wrapping_sub(1);
    if result_types.len() <= at {
        result_types.resize(at + 1, None);
    }
    result_types[at] = ty;
}

/// A NUL-terminated literal string as SPIR-V words, zero-padded.
pub fn literal_string(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let words = bytes.len() / 4 + 1;
    let mut out = vec![0u32; words];
    for (i, &b) in bytes.iter().enumerate() {
        out[i / 4] |= u32::from(b) << (8 * (i % 4));
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::Capability;
    use crate::parse::read_string;

    #[test]
    fn the_header_is_magic_version_generator_bound_schema() {
        let out = Module::new().finish();
        let words: Vec<u32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert_eq!(words, [MAGIC, VERSION, 0, 1, 0]);
        assert_eq!(out.len(), 20);
    }

    #[test]
    fn an_instructions_word_count_and_opcode_are_packed() {
        let mut m = Module::new();
        m.op(Op::Capability, None, None, &[Capability::Shader as u32]);
        assert_eq!(m.words(), [2 << 16 | 17, 1]);
        // With a type and result: two more words.
        let mut m = Module::new();
        let (ty, result) = (m.id(), m.id());
        m.op(Op::Load, Some(ty), Some(result), &[7]);
        assert_eq!(m.words(), [4 << 16 | 61, ty.0, result.0, 7]);
    }

    #[test]
    fn ids_increase_and_the_bound_follows() {
        let mut m = Module::new();
        let a = m.id();
        let b = m.id();
        assert_eq!((a, b), (Id(1), Id(2)));
        assert_eq!(m.bound(), 3);
    }

    #[test]
    fn literal_strings_pad_and_read_back() {
        assert_eq!(
            literal_string("ab"),
            [u32::from_le_bytes([b'a', b'b', 0, 0])]
        );
        let words = literal_string("main");
        assert_eq!(words.len(), 2);
        assert_eq!(read_string(&words).as_deref(), Some("main"));
        // Four characters need a fifth byte for the terminator.
        assert_eq!(literal_string("abcd").len(), 2);
    }
}
