//! A `v_cndmask_b32` whose selector SGPR holds a constant (`s_mov_b32 s7, 0xaaaaaaaa`).
//!
//! A mask a compare made is kept as the lane's own 0/1, so the select tests the register
//! against zero. A constant moved into an SGPR is the console's whole word: every lane of a
//! non-zero one selected, so the steps of a `ds_swizzle_b32` prefix scan
//! (`XboxBvhBuilder.dll`'s radix sorts and allocators) added in the lanes they mask off. Such
//! a selector is now the lane's bit of the word.
//!
//! Only words traced to `s_mov`/`s_movk` of a constant are covered; a word loaded or computed
//! and then selected on still tests against zero.
//!
//! `VICTORY_LITERAL_MASK=0` = the test against zero.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Program, Reg, Value};
use victory_shader::structure::Atom;
use victory_spirv::builder::Builder;
use victory_spirv::det::HashMap;
use victory_spirv::module::Id;

use super::Emitter;

/// The SGPR values that are a constant dword.
pub(super) fn constant_words(ir: &Program) -> HashMap<Value, u32> {
    let mut words: HashMap<Value, u32> = HashMap::default();
    if std::env::var_os("VICTORY_LITERAL_MASK").is_some_and(|v| v == "0") {
        return words;
    }
    for inst in ir.blocks.iter().flat_map(|b| &b.insts) {
        let (dst, src) = match &inst.fields {
            Fields::Sop { dst: Some(Operand::Scalar { code, .. }), src, .. } if inst.name().starts_with("s_mov_b") => {
                (*code, src.first().copied())
            }
            Fields::Sop { dst: Some(Operand::Scalar { code, .. }), imm: Some(imm), .. } if inst.name() == "s_movk_i32" => {
                (*code, Some(Operand::Literal(i32::from(*imm as i16) as u32)))
            }
            _ => continue,
        };
        let wide = inst.name() == "s_mov_b64";
        for half in 0..1 + u8::from(wide) {
            let word = match src {
                // A literal is zero-extended to 64 bits, an inline integer sign-extended.
                Some(Operand::Literal(x)) => Some(if half == 0 { x } else { 0 }),
                Some(Operand::Const(c @ 128..=192)) => Some(if half == 0 { u32::from(c - 128) } else { 0 }),
                Some(Operand::Const(c @ 193..=208)) => {
                    Some(if half == 0 { (192 - i32::from(c)) as u32 } else { u32::MAX })
                }
                Some(Operand::Scalar { code, .. }) => {
                    inst.read(Reg::S(code + half)).and_then(|v| words.get(&v).copied())
                }
                _ => None,
            };
            if let (Some(word), Some(value)) = (word, inst.write(Reg::S(dst + half))) {
                words.insert(value, word);
            }
        }
    }
    words
}

impl Emitter<'_> {
    /// This lane's bit of the constant mask the current `v_cndmask_b32` selects on, if its
    /// selector is one.
    pub(super) fn literal_select(&mut self, b: &mut Builder, inst: &victory_shader::ir::Inst, selector: Operand) -> Option<Id> {
        let Operand::Scalar { code, .. } = selector else { return None };
        let word = |reg| inst.read(Reg::S(reg)).and_then(|v| self.literal_words.get(&v).copied());
        let low = word(code)?;
        let high = if self.ir.wave64 { word(code + 1)? } else { 0 };
        self.atom(b, Atom::Constant(u64::from(low) | u64::from(high) << 32))
    }
}
