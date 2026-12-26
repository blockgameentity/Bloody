//! The table-index rule of `VICTORY_TSHARP_CONSTANTS` (`tsharp_reads::prove_numeric_constants`).
//!
//! `CS_GatherRaymarchedLocalLightsClassified16` e93df6716fe499af at 0x31fc and 0x6a24 loads eight
//! constants, takes four of them as floats and word 2 as an index into a table in the code:
//! `s_mul_i32 s8, s10, 3; s_ashr_i32 s9, s8, 31; s_lshl_b64 s[12:13], s[8:9], 2; s_load_dword`.
//! An integer read alone says nothing (a descriptor's fields are integers too), so such a read is
//! let through only when **all** of this holds:
//!
//! 1. The load passes every other check of the constant proof: `s_buffer_load_dwordx8`, no image,
//!    sampler or buffer takes it, no phi, spill, lane or M0-relative read, every use known.
//! 2. *Another* word of the same load has a proven `f32` use. No T# field is a float, so the eight
//!    words are not a T#. The index read never counts as proof itself.
//! 3. The read is `s_mul_i32` of the whole word by a positive inline constant that is not a power
//!    of two. (Shifts, `s_bfe`, `s_and` and multiplies that are shifts are how fields are taken
//!    out; they still reject the load.)
//! 4. The word is 1, 2 or 3. In those a T# always has a non-zero field above its lowest one
//!    (`FORMAT` at w1 bit 20, `RESOURCE_LEVEL` at w2 bit 31, `TYPE` >= 8 at w3 bit 28), so the whole
//!    word is never one small number. Words 0 and 7 are whole addresses, 4..=6 can be one field.
//! 5. The product, and the product plus inline constants, is read *only* as a signed 64-bit index:
//!    by `s_ashr_i32 _, 31` and by `s_lshl_b64` of the pair (value, that same value's sign), at
//!    least once. Nothing masks or shifts it back down, so no field can be recovered from it.
//!
//! Not followed: SCC of the adds and shifts, and the scaled address after `s_lshl_b64`.

use std::collections::HashSet;

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Program, Reg, Value};

use super::operands::const_value;

/// Condition 4.
const INDEX_WORDS: std::ops::RangeInclusive<u8> = 1..=3;

fn inline_int(op: &Operand) -> Option<i32> {
    match *op {
        Operand::Const(c @ 128..=208) => Some(const_value(c)),
        _ => None,
    }
}

/// `(name, value read, inline constant, value written)` of `op sD, sS, const` in either order.
fn scalar_by_constant(inst: &Inst) -> Option<(&'static str, Value, i32, Value)> {
    let Fields::Sop { dst: Some(Operand::Scalar { code: d, dwords: 1 }), src, imm: None } = &inst.fields else {
        return None;
    };
    let (s, k, first) = match src.as_slice() {
        [Operand::Scalar { code, dwords: 1 }, c] => (*code, inline_int(c)?, true),
        [c, Operand::Scalar { code, dwords: 1 }] => (*code, inline_int(c)?, false),
        _ => return None,
    };
    let name = inst.name();
    let commutes = matches!(name, "s_mul_i32" | "s_add_i32" | "s_add_u32");
    if s >= 106 || *d >= 106 || inst.src_reads != 1 || !(first || commutes) {
        return None;
    }
    Some((name, inst.read(Reg::S(s))?, k, inst.write(Reg::S(*d))?))
}

/// Whether `inst` reads word `word` of a load (its value: `value`) only to index a table
/// (conditions 3 to 5; 1 and 2 are the caller's).
pub(super) fn is_table_index(p: &Program, inst: &Inst, word: u8, value: Value) -> bool {
    match scalar_by_constant(inst) {
        Some(("s_mul_i32", read, k, product)) => {
            INDEX_WORDS.contains(&word)
                && read == value
                && k > 0
                && !(k as u32).is_power_of_two()
                && only_indexes(p, product)
        }
        _ => false,
    }
}

/// Condition 5 for `product`.
fn only_indexes(p: &Program, product: Value) -> bool {
    let insts = || p.blocks.iter().flat_map(|b| &b.insts);
    // The product and its sums with inline constants, to a fixed point.
    let mut index = HashSet::from([product]);
    loop {
        let before = index.len();
        for inst in insts() {
            if let Some(("s_add_i32" | "s_add_u32", read, _, sum)) = scalar_by_constant(inst)
                && index.contains(&read)
            {
                index.insert(sum);
            }
        }
        if index.len() == before {
            break;
        }
    }
    // `(value, its sign)` pairs.
    let signs: HashSet<(Value, Value)> = insts()
        .filter_map(|i| match scalar_by_constant(i) {
            Some(("s_ashr_i32", read, 31, sign)) if index.contains(&read) => Some((read, sign)),
            _ => None,
        })
        .collect();
    let ours = |v: &Value| index.contains(v) || signs.iter().any(|(_, s)| s == v);
    if p.blocks.iter().flat_map(|b| &b.phis).any(|phi| ours(&phi.value) || phi.args.iter().any(ours)) {
        return false;
    }
    let mut scaled = false;
    for inst in insts() {
        if !inst.reads.iter().any(|(_, v)| ours(v)) {
            continue;
        }
        if is_scaled_pair(inst, &signs) {
            scaled = true;
            continue;
        }
        let known = match scalar_by_constant(inst) {
            Some(("s_add_i32" | "s_add_u32", read, _, _)) => index.contains(&read),
            Some(("s_ashr_i32", read, 31, _)) => index.contains(&read),
            _ => false,
        };
        if !known {
            return false;
        }
    }
    scaled
}

/// `s_lshl_b64 _, s[n:n+1], const` of an index and its own sign.
fn is_scaled_pair(inst: &Inst, signs: &HashSet<(Value, Value)>) -> bool {
    let Fields::Sop { src, imm: None, .. } = &inst.fields else { return false };
    let [Operand::Scalar { code, dwords: 2 }, shift] = src.as_slice() else { return false };
    inst.name() == "s_lshl_b64"
        && inst.src_reads == 2
        && inline_int(shift).is_some_and(|k| (0..32).contains(&k))
        && match (inst.read(Reg::S(*code)), inst.read(Reg::S(code.saturating_add(1)))) {
            (Some(lo), Some(hi)) => signs.contains(&(lo, hi)),
            _ => false,
        }
}
