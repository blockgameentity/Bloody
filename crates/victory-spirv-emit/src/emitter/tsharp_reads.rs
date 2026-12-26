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

use std::collections::{HashMap, HashSet};

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Exit, Inst, Program, Reg, Value};

use super::names::dwords;
use super::operands::const_value;
use super::tsharp_index::is_table_index;

/// `VICTORY_TSHARP_CONSTANTS` (off unless `1`): exclude `s_buffer_load_dwordx8` loads
/// positively proven to be consumed only as `f32` numeric operands, or as those and a table
/// index (`tsharp_index.rs`).
pub(crate) fn deflate_constants() -> bool {
    std::env::var_os("VICTORY_TSHARP_CONSTANTS").is_some_and(|v| v == "1")
}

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
    /// True for an `s_buffer_load_dwordx8` with at least one `f32` numeric consumer and
    /// every reachable use positively proven `f32` numeric (no phis, spills, indirects,
    /// descriptor uses, or non-`f32` consumers but a table index of another word, `tsharp_index.rs`).
    pub proven_numeric_const: bool,
    /// Bit `k`: word `k` was let through by the table-index rule (`tsharp_index.rs`).
    pub index_words: u8,
    pub reads: Vec<NumericRead>,
}

impl DescLoad {
    /// A T#: an image takes it, or it is 8 dwords (a V# is 4, an S# 4) and not excluded
    /// as a proven numeric `s_buffer_load_dwordx8` constant under `VICTORY_TSHARP_CONSTANTS=1`.
    pub fn is_tsharp(&self) -> bool {
        // The extra proof is run only when the program opted in.
        self.is_tsharp_with(true)
    }

    /// Like [`Self::is_tsharp`], taking the `VICTORY_TSHARP_CONSTANTS` flag directly.
    pub fn is_tsharp_with(&self, deflate: bool) -> bool {
        if self.as_image {
            return true;
        }
        if self.dwords != 8 || self.as_buffer || self.as_sampler {
            return false;
        }
        !(deflate && self.proven_numeric_const)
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
    analyse_with(p, deflate_constants())
}

pub(crate) fn analyse_with(p: &Program, prove_constants: bool) -> Vec<DescLoad> {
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
    let mut seen = HashSet::new();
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
    if prove_constants {
        prove_numeric_constants(p, &by_offset, &mut loads);
    }
    loads
}

fn covers_reg(op: &Operand, reg: Reg) -> bool {
    match (op, reg) {
        (Operand::Scalar { code, dwords }, Reg::S(r)) => (*code..code.saturating_add(*dwords)).contains(&r),
        (Operand::Vector { reg: base, dwords }, Reg::V(r)) => (*base..base.saturating_add(*dwords)).contains(&r),
        _ => false,
    }
}

/// Verified transparent 1-to-1 register copies allowed during the numeric constant proof.
fn plain_copy_pairs(inst: &Inst) -> Option<[Option<(Value, Value)>; 2]> {
    if inst.src_reads > inst.reads.len() {
        return None;
    }
    match (inst.name(), &inst.fields) {
        (
            "s_mov_b32",
            Fields::Sop { dst: Some(Operand::Scalar { code: d, dwords: 1 }), src, imm: None },
        ) if *d < 106
            && inst.src_reads == 1
            && inst.writes.len() == 1
            && matches!(src.as_slice(), [Operand::Scalar { code: s, dwords: 1 }] if *s < 106) =>
        {
            let (sr, sv) = inst.reads[0];
            let (dr, dv) = inst.writes[0];
            (covers_reg(&src[0], sr) && dr == Reg::S(*d)).then_some([Some((sv, dv)), None])
        }
        (
            "s_mov_b64",
            Fields::Sop { dst: Some(Operand::Scalar { code: d, dwords: 2 }), src, imm: None },
        ) if d.saturating_add(2) <= 106
            && inst.src_reads == 2
            && inst.writes.len() == 2
            && matches!(src.as_slice(), [Operand::Scalar { code: s, dwords: 2 }] if s.saturating_add(2) <= 106) =>
        {
            let Operand::Scalar { code: s, .. } = src[0] else { return None };
            let ok = inst.reads[0].0 == Reg::S(s)
                && inst.reads[1].0 == Reg::S(s + 1)
                && inst.writes[0].0 == Reg::S(*d)
                && inst.writes[1].0 == Reg::S(*d + 1);
            ok.then_some([Some((inst.reads[0].1, inst.writes[0].1)), Some((inst.reads[1].1, inst.writes[1].1))])
        }
        ("v_mov_b32", Fields::Valu(v))
            if v.neg == 0
                && v.abs == 0
                && !v.clamp
                && v.omod == 0
                && v.sdwa.is_none()
                && v.dpp.is_none()
                && v.carry.is_none()
                && inst.src_reads == 1
                && inst.writes.len() == 1 =>
        {
            let Some(Operand::Vector { reg: d, dwords: 1 }) = v.dst else { return None };
            let [src] = v.src.as_slice() else { return None };
            let plain_src = matches!(src, Operand::Scalar { code: s, dwords: 1 } if *s < 106)
                || matches!(src, Operand::Vector { dwords: 1, .. });
            let ok = plain_src && covers_reg(src, inst.reads[0].0) && inst.writes[0].0 == Reg::V(d);
            ok.then_some([Some((inst.reads[0].1, inst.writes[0].1)), None])
        }
        _ => None,
    }
}

/// Verified GFX10 32-bit float instructions that positively prove an explicit source is numeric.
fn is_proven_f32_numeric(name: &str) -> bool {
    matches!(
        name,
        "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32"
            | "v_mac_f32" | "v_mac_legacy_f32" | "v_fmac_f32" | "v_fmamk_f32" | "v_fmaak_f32"
            | "v_mad_f32" | "v_mad_legacy_f32" | "v_madmk_f32" | "v_madak_f32" | "v_fma_f32"
            | "v_min_f32" | "v_max_f32" | "v_min3_f32" | "v_max3_f32" | "v_med3_f32"
            | "v_rcp_f32" | "v_rcp_iflag_f32" | "v_rsq_f32" | "v_sqrt_f32"
            | "v_log_f32" | "v_exp_f32" | "v_sin_f32" | "v_cos_f32"
            | "v_floor_f32" | "v_ceil_f32" | "v_trunc_f32" | "v_rndne_f32" | "v_fract_f32"
            | "v_cvt_i32_f32" | "v_cvt_u32_f32" | "v_cvt_f16_f32" | "v_cvt_f64_f32"
            | "v_cvt_rpi_i32_f32" | "v_cvt_flr_i32_f32" | "v_cvt_pkrtz_f16_f32"
            | "v_cvt_pknorm_i16_f32" | "v_cvt_pknorm_u16_f32"
    ) || (name.starts_with("v_cmp_") && name.ends_with("_f32") && name != "v_cmp_class_f32")
}

fn is_proven_f32_use(inst: &Inst, reg: Reg) -> bool {
    let Fields::Valu(v) = &inst.fields else { return false };
    v.dpp.is_none()
        && v.sdwa.is_none()
        && matches!(reg, Reg::S(0..=105) | Reg::V(_))
        && is_proven_f32_numeric(inst.name())
        && v.src.iter().any(|o| covers_reg(o, reg))
}

/// Proves `s_buffer_load_dwordx8` loads are plain `f32` constants; bails conservatively on any
/// indirect control flow, M0-relative register access, phi, spill, implicit preserve, or non-`f32` use
/// other than the table index of `tsharp_index.rs` (its conditions are listed there).
fn prove_numeric_constants(p: &Program, by_offset: &HashMap<usize, usize>, loads: &mut [DescLoad]) {
    let candidate: Vec<bool> = loads
        .iter()
        .map(|l| l.name == "s_buffer_load_dwordx8" && l.dwords == 8 && !l.as_image && !l.as_sampler && !l.as_buffer)
        .collect();
    if !candidate.iter().any(|&c| c) {
        return;
    }
    for block in &p.blocks {
        if matches!(block.exit, Exit::Indirect) {
            return;
        }
        for inst in &block.insts {
            let n = inst.name();
            if n.starts_with("v_movrel") || n.starts_with("v_swaprel") || n == "s_setpc_b64" || n == "s_swappc_b64" {
                return;
            }
        }
    }
    let mut disqualified = vec![false; loads.len()];
    // Bit `k`: word `k` has a proven `f32` use / is a table index.
    let mut f32_words = vec![0u8; loads.len()];
    let mut index_words = vec![0u8; loads.len()];
    let mut origin: HashMap<Value, usize> = HashMap::new();
    let mut word_of: HashMap<Value, u8> = HashMap::new();
    for block in &p.blocks {
        for inst in &block.insts {
            let Some(&at) = by_offset.get(&inst.machine.offset) else { continue };
            if !candidate[at] {
                continue;
            }
            let load = &loads[at];
            let valid = inst.name() == "s_buffer_load_dwordx8"
                && matches!(
                    &inst.fields,
                    Fields::Smem { data: Some(Operand::Scalar { code, dwords: 8 }), .. }
                        if *code == load.code && code.saturating_add(8) <= 106
                )
                && inst.writes.len() == 8;
            if !valid {
                disqualified[at] = true;
                continue;
            }
            let mut seen_mask = 0u8;
            for &(reg, val) in &inst.writes {
                let Reg::S(r) = reg else {
                    disqualified[at] = true;
                    continue;
                };
                if r < load.code || r - load.code >= 8 {
                    disqualified[at] = true;
                    continue;
                }
                let bit = 1u8 << (r - load.code);
                if seen_mask & bit != 0 {
                    disqualified[at] = true;
                    continue;
                }
                seen_mask |= bit;
                word_of.insert(val, r - load.code);
                if let Some(prev) = origin.insert(val, at)
                    && prev != at
                {
                    disqualified[prev] = true;
                    disqualified[at] = true;
                }
            }
            if seen_mask != u8::MAX {
                disqualified[at] = true;
            }
        }
    }
    let mut converged = false;
    for _ in 0..64 {
        let mut changed = false;
        for block in &p.blocks {
            for inst in &block.insts {
                let Some(pairs) = plain_copy_pairs(inst) else { continue };
                for (sv, dv) in pairs.into_iter().flatten() {
                    let Some(&at) = origin.get(&sv) else { continue };
                    match origin.get(&dv).copied() {
                        Some(prev) if prev == at => {}
                        Some(prev) => {
                            disqualified[prev] = true;
                            disqualified[at] = true;
                        }
                        None => {
                            origin.insert(dv, at);
                            if let Some(&w) = word_of.get(&sv) {
                                word_of.insert(dv, w);
                            }
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return;
    }
    for block in &p.blocks {
        for phi in &block.phis {
            if let Some(&at) = origin.get(&phi.value) {
                disqualified[at] = true;
            }
            for arg in &phi.args {
                if let Some(&at) = origin.get(arg) {
                    disqualified[at] = true;
                }
            }
        }
        for inst in &block.insts {
            let src_end = inst.src_reads.min(inst.reads.len());
            for &(_, val) in &inst.reads[src_end..] {
                if let Some(&at) = origin.get(&val) {
                    disqualified[at] = true;
                }
            }
            let copy_pairs = plain_copy_pairs(inst);
            for &(reg, val) in &inst.reads[..src_end] {
                let Some(&at) = origin.get(&val) else { continue };
                if copy_pairs.is_some_and(|pairs| pairs.iter().flatten().any(|&(sv, _)| sv == val)) {
                    continue;
                }
                let Some(&word) = word_of.get(&val) else {
                    disqualified[at] = true;
                    continue;
                };
                if is_proven_f32_use(inst, reg) {
                    f32_words[at] |= 1 << word;
                } else if !disqualified[at] && is_table_index(p, inst, word, val) {
                    index_words[at] |= 1 << word;
                } else {
                    disqualified[at] = true;
                }
            }
        }
    }
    for (at, load) in loads.iter_mut().enumerate() {
        if candidate[at] && !disqualified[at] && f32_words[at] & !index_words[at] != 0 {
            load.proven_numeric_const = true;
            load.index_words = index_words[at];
        }
    }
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
