//! `guard_coalesce::pure_dce` through the Blood kernel (`blood/kernels/spirv_dce.blood`; default on,
//! `VICTORY_BLOOD_SPIRV_DCE=0` = the Rust walk): the same words, about five times faster, because no operand list is
//! allocated an instruction and an id's uses and definition share one word. The gain is the algorithm's: the same walk
//! in safe Rust is as fast (`benches/spirv_dce.rs` of `victory-blood`).
//!
//! The switch changes no word of any module, so it is not in the translation's key.

use std::sync::LazyLock;

use victory_blood::spirv_dce::{self, CLASSES};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::guard_coalesce::pure_dce_op;

// A class word: bits 0..8 the first operand that is a use, 8..16 how many at most (255 = all), then these.
const ALL: u32 = 255 << 8;
const STRIDE2: u32 = 0x1_0000;
const DEF0: u32 = 0x2_0000;
const DEF1: u32 = 0x4_0000;
const CANDIDATE: u32 = 0x8_0000;
const FUNCTION: u32 = 0x10_0000;
const FUNCTION_END: u32 = 0x20_0000;
const NAMES: u32 = 0x40_0000;
const EXT_INST: u32 = 0x80_0000;
const IMPORT: u32 = 0x100_0000;

const OP_DECORATE_STRING: u32 = 5632;

/// `guard_coalesce::operand_uses`, `def_id` and `pure_dce_op` of an opcode in one word.
fn class(op: u32) -> u32 {
    let is = |o: Op| op == o as u32;
    let names = is(Op::Name) || is(Op::Decorate) || is(Op::DecorateId) || op == OP_DECORATE_STRING;
    let def = defined_id_index(op as u16).flatten();
    let uses = if names || is(Op::Label) || is(Op::LoopMerge) || is(Op::SelectionMerge) || is(Op::Branch) {
        0
    } else if is(Op::Switch) || is(Op::BranchConditional) {
        1 << 8
    } else if is(Op::Phi) {
        STRIDE2 | ALL | 2
    } else if is(Op::CompositeExtract) || is(Op::Load) {
        1 << 8 | 2
    } else if is(Op::Store) {
        2 << 8
    } else if is(Op::ExtInst) {
        ALL | 4
    } else if is(Op::FunctionCall) || is(Op::Variable) {
        ALL | 3
    } else if def == Some(1) {
        ALL | 2
    } else {
        ALL
    };
    let flags = [
        (def == Some(0), DEF0),
        (def == Some(1), DEF1),
        (pure_dce_op(op), CANDIDATE),
        (is(Op::Function), FUNCTION),
        (is(Op::FunctionEnd), FUNCTION_END),
        (names, NAMES),
        (is(Op::ExtInst), EXT_INST),
        (is(Op::ExtInstImport), IMPORT),
    ];
    flags.iter().filter(|f| f.0).fold(uses, |c, f| c | f.1)
}

static TABLE: LazyLock<Box<[u32; CLASSES]>> = LazyLock::new(|| {
    let mut t = Box::new([0; CLASSES]);
    for (op, c) in t.iter_mut().enumerate() {
        *c = class(op as u32);
    }
    t
});

static ON: LazyLock<bool> =
    LazyLock::new(|| super::switch::default_on("VICTORY_BLOOD_SPIRV_DCE") && spirv_dce::supported());

/// `Some(answer of pure_dce)`, or `None`: switched off, or a module the kernel does not take.
pub(super) fn run(bytes: &[u8]) -> Option<Option<Vec<u8>>> {
    if *ON { sweep(bytes) } else { None }
}

fn sweep(bytes: &[u8]) -> Option<Option<Vec<u8>>> {
    let w = spirv_dce::words(bytes).filter(|w| w.len() >= 6)?;
    let bound = (w[3] as usize).max(1) + 1;
    let (mut state, mut queue) = (vec![0; bound], vec![0; bound]);
    let n = spirv_dce::mark(w, &TABLE, &mut state, &mut queue)?;
    Some((n > 0).then(|| without(bytes, w, &queue[..n])))
}

/// The module without the instructions at the words `dead`: what lies between them is copied in one piece.
fn without(bytes: &[u8], w: &[u32], dead: &[u32]) -> Vec<u8> {
    let len = |at: usize| (w[at] >> 16) as usize;
    let mut bits = vec![0u64; w.len() / 64 + 1];
    let mut gone = 0;
    for &at in dead {
        bits[at as usize / 64] |= 1 << (at % 64);
        gone += len(at as usize);
    }
    let mut out = Vec::with_capacity(bytes.len() - 4 * gone);
    let mut from = 0;
    for (k, &word) in bits.iter().enumerate() {
        let mut left = word;
        while left != 0 {
            let at = 64 * k + left.trailing_zeros() as usize;
            left &= left - 1;
            out.extend_from_slice(&bytes[4 * from..4 * at]);
            from = at + len(at);
        }
    }
    out.extend_from_slice(&bytes[4 * from..]);
    out
}

#[cfg(test)]
#[path = "tests_pure_dce_blood.rs"]
mod tests;
