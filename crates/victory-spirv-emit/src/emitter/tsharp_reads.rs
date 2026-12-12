//! Which words of a scalar-loaded descriptor a program reads *as numbers*: the
//! static half of `tsharp.rs` (and of the archive census, `archdiff/tsharp_census.rs`).
//!
//! The console's compiler inlines `GetDimensions()` on a texture into scalar ALU work on
//! the T# words (`ShallowWaterSim:CS_MinTimestepReduce` f85a2c1918c69d74:
//! `(s9 >> 30 | s10 << 2) & 0xffff` + 1, `s_bfe_u32 s10, 14, 16` + 1, `s_bfe_u32 s11, 12, 4`).
//! Our table slot is no T# (`descriptor::record` + the stamp), so those words read the
//! record index, the generation and the byte size.
//!
//! Every SGPR word an `s_load_dword*` / `s_buffer_load_dword*` writes carries an origin
//! `(load, word)`; copies (`s_mov_b32/b64`, `v_mov_b32`, `v_readfirstlane_b32`) and phis
//! whose arguments agree keep it. A read of such a value is a *use as descriptor* when it
//! is the resource (or sampler) range of an image or buffer instruction, and a *numeric
//! read* otherwise; for the latter the bits it can see are taken from the instruction
//! (`s_bfe_*`, shifts, `s_and_b32` by a constant), else all 32.

use std::collections::HashMap;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Program, Reg, Value};

use super::names::dwords;
use super::operands::const_value;

/// One numeric read of a loaded descriptor word.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumericRead {
    /// The word of the load (0 = the first dword written).
    pub word: u8,
    /// Byte offset of the reading instruction.
    pub offset: usize,
    pub name: &'static str,
    /// The bits of the word the instruction can see (over-approximated).
    pub bits: u32,
}

/// A scalar descriptor load and what reads its words.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DescLoad {
    /// Byte offset of the load.
    pub offset: usize,
    pub name: &'static str,
    /// First SGPR written.
    pub code: u8,
    pub dwords: u8,
    /// `dim` of the first image instruction taking it as its resource.
    pub image_dim: Option<u8>,
    /// Taken as an image resource / a sampler / a buffer resource somewhere.
    pub as_image: bool,
    pub as_sampler: bool,
    pub as_buffer: bool,
    pub reads: Vec<NumericRead>,
}

impl DescLoad {
    /// A T#: an image takes it, or it is 8 dwords (a V# is 4, an S# 4).
    pub fn is_tsharp(&self) -> bool {
        self.as_image || (self.dwords == 8 && !self.as_buffer && !self.as_sampler)
    }

    /// Bit `k` set: word `k` is read as a number.
    pub fn numeric_words(&self) -> u8 {
        self.reads.iter().fold(0, |m, r| m | 1u8.checked_shl(u32::from(r.word)).unwrap_or(0))
    }
}

fn copies(name: &str) -> bool {
    matches!(name, "s_mov_b32" | "s_mov_b64" | "v_mov_b32" | "v_readfirstlane_b32")
}

fn covers(op: &Operand, reg: Reg) -> bool {
    match (op, reg) {
        (Operand::Scalar { code, dwords }, Reg::S(r)) => (*code..code.saturating_add(*dwords)).contains(&r),
        _ => false,
    }
}

fn constant(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Literal(v) => Some(v),
        Operand::Const(c @ 128..=208) => Some(const_value(c) as u32),
        _ => None,
    }
}

/// The bits of the word in `reg` that `inst` can see.
fn bits_seen(inst: &Inst, reg: Reg) -> u32 {
    let src: &[Operand] = match &inst.fields {
        Fields::Sop { src, .. } => src,
        Fields::Valu(v) => &v.src,
        _ => return u32::MAX,
    };
    let at = src.iter().position(|o| covers(o, reg));
    let c = |i: usize| src.get(i).and_then(constant);
    match (inst.name(), at) {
        ("s_bfe_u32" | "s_bfe_i32", Some(0)) => c(1).map_or(u32::MAX, |k| field(k & 31, (k >> 16) & 0x7f)),
        ("v_bfe_u32" | "v_bfe_i32", Some(0)) => match (c(1), c(2)) {
            (Some(o), Some(w)) => field(o & 31, w & 31),
            _ => u32::MAX,
        },
        ("s_lshr_b32", Some(0)) | ("v_lshrrev_b32", Some(1)) => {
            c(if at == Some(0) { 1 } else { 0 }).map_or(u32::MAX, |k| u32::MAX << (k & 31))
        }
        ("s_lshl_b32", Some(0)) | ("v_lshlrev_b32", Some(1)) => {
            c(if at == Some(0) { 1 } else { 0 }).map_or(u32::MAX, |k| u32::MAX >> (k & 31))
        }
        ("s_and_b32" | "v_and_b32", Some(i)) => c(1 - i.min(1)).unwrap_or(u32::MAX),
        _ => u32::MAX,
    }
}

fn field(offset: u32, width: u32) -> u32 {
    if width == 0 {
        return 0;
    }
    let m = if width >= 32 { u32::MAX } else { (1u32 << width) - 1 };
    m.checked_shl(offset).unwrap_or(0)
}

/// Every scalar descriptor load of `p` with the uses of its words.
pub fn analyse(p: &Program) -> Vec<DescLoad> {
    let mut loads: Vec<DescLoad> = Vec::new();
    let mut by_offset: HashMap<usize, usize> = HashMap::new();
    let mut origin: HashMap<Value, (usize, u8)> = HashMap::new();
    // Origins: loads, copies, agreeing phis, to a fixed point (loops feed phis late).
    for _ in 0..4 {
        let before = origin.len();
        for block in &p.blocks {
            for phi in &block.phis {
                let mut args = phi.args.iter().map(|a| origin.get(a).copied());
                if let Some(Some(first)) = args.next() {
                    if args.all(|a| a == Some(first)) {
                        origin.insert(phi.value, first);
                    }
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                if let (Fields::Smem { data: Some(Operand::Scalar { code, .. }), .. }, Some(n)) = (&inst.fields, dwords(name))
                    && name.contains("load")
                {
                    let at = *by_offset.entry(inst.machine.offset).or_insert_with(|| {
                        loads.push(DescLoad { offset: inst.machine.offset, name, code: *code, dwords: n, ..DescLoad::default() });
                        loads.len() - 1
                    });
                    for (reg, value) in &inst.writes {
                        if let Reg::S(r) = *reg
                            && r >= *code
                        {
                            origin.insert(*value, (at, r - code));
                        }
                    }
                } else if copies(name) {
                    let reads: Vec<_> = inst.reads.iter().filter(|(r, _)| matches!(r, Reg::S(_))).collect();
                    let writes: Vec<_> = inst.writes.iter().filter(|(r, _)| matches!(r, Reg::S(_) | Reg::V(_))).collect();
                    for (k, (_, w)) in writes.iter().enumerate() {
                        if let Some(o) = reads.get(k).and_then(|(_, v)| origin.get(v).copied()) {
                            origin.insert(*w, o);
                        }
                    }
                }
            }
        }
        if origin.len() == before {
            break;
        }
    }
    let mut seen = std::collections::HashSet::new();
    for block in &p.blocks {
        for inst in &block.insts {
            if copies(inst.name()) {
                continue;
            }
            for (reg, value) in &inst.reads {
                let Some(&(at, word)) = origin.get(value) else { continue };
                let load = &mut loads[at];
                match &inst.fields {
                    Fields::Image { rsrc, dim, .. } if covers(rsrc, *reg) => {
                        load.as_image = true;
                        load.image_dim.get_or_insert(*dim);
                    }
                    Fields::Image { sampler: Some(s), .. } if covers(s, *reg) => load.as_sampler = true,
                    Fields::Buffer { rsrc, .. } if covers(rsrc, *reg) => load.as_buffer = true,
                    _ => {
                        // A loop copy repeats an instruction: one read per site.
                        if seen.insert((inst.machine.offset, at, word)) {
                            let bits = bits_seen(inst, *reg);
                            load.reads.push(NumericRead { word, offset: inst.machine.offset, name: inst.name(), bits });
                        }
                    }
                }
            }
        }
    }
    loads
}

/// The GFX10 image descriptor (T#) fields: `(word, first bit, width, name)`.
#[cfg(test)]
pub const TSHARP_FIELDS: [(u8, u32, u32, &str); 19] = [
    (0, 0, 32, "BASE_ADDRESS"),
    (1, 0, 8, "BASE_ADDRESS_HI"),
    (1, 8, 12, "MIN_LOD"),
    (1, 20, 9, "FORMAT"),
    (1, 30, 2, "WIDTH"),
    (2, 0, 14, "WIDTH"),
    (2, 14, 16, "HEIGHT"),
    (2, 31, 1, "RESOURCE_LEVEL"),
    (3, 0, 12, "DST_SEL"),
    (3, 12, 4, "BASE_LEVEL"),
    (3, 16, 4, "LAST_LEVEL"),
    (3, 20, 5, "SW_MODE"),
    (3, 25, 3, "BC_SWIZZLE"),
    (3, 28, 4, "TYPE"),
    (4, 0, 16, "DEPTH"),
    (4, 16, 13, "BASE_ARRAY"),
    (5, 0, 4, "ARRAY_PITCH"),
    (5, 8, 4, "MAX_MIP"),
    (7, 0, 32, "META_DATA_ADDRESS"),
];

/// The T# fields `bits` of `word` overlap (word 6 and unnamed bits: `w<k>[other]`).
#[cfg(test)]
pub fn fields_of(word: u8, bits: u32) -> Vec<String> {
    let mut out = Vec::new();
    let mut left = bits;
    for &(w, lo, width, name) in &TSHARP_FIELDS {
        if w != word {
            continue;
        }
        let m = field(lo, width);
        if bits & m != 0 && !out.iter().any(|o| o == name) {
            out.push(name.to_owned());
        }
        left &= !m;
    }
    if left != 0 {
        out.push(format!("w{word}[other]"));
    }
    out
}
