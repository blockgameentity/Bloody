//! Stores into `Private` variables nothing reads (default on, `VICTORY_PRIVATE_DEAD=0` keeps them).
//!
//! Every translation with the pointer guard on opens `main` with the guard's table snapshot
//! (`ptr_regs`): `root[62]`, the header's table pointer, five range words and the count, six
//! dependent-or-parallel device loads into seven `Private` variables, behind a `table != 0` branch. A
//! program with no guarded access (a blit, a pass-through vertex shader, a pixel shader that only
//! interpolates) never reads them; the snapshot is then 40 SPIR-V instructions and three levels of
//! dependent loads in front of work that is often 5-10 instructions (`prologue_census`: one in eight
//! vertex programs, one in twenty-five pixel programs).
//!
//! A variable that is only ever the pointer of an `OpStore` is write-only: dropping the stores changes
//! nothing any instruction can observe. [`dead_calls`](super::dead_calls) then removes the loads that
//! only fed them, and [`dead_branches`](super::dead_branches) the empty `if` that held them.
//! Only `Private` module variables are judged: an `Output` or a `StorageBuffer` store is visible to
//! the pipeline.

use std::collections::HashSet;

use victory_spirv::parse::{Instruction, parse};

const OP_ENTRY_POINT: u32 = 15;
const OP_NAME: u32 = 5;
const OP_MEMBER_NAME: u32 = 6;
const OP_VARIABLE: u32 = 59;
const OP_STORE: u32 = 62;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_DECORATE_STRING: u32 = 5632;
const PRIVATE_CLASS: u32 = 6;

/// Whether the pass runs (`VICTORY_PRIVATE_DEAD=0` turns it off).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_PRIVATE_DEAD").is_none_or(|v| v != "0")
}

/// `spirv` without the stores into write-only `Private` variables, and how many went.
pub(crate) fn strip_stores(spirv: Vec<u8>) -> (Vec<u8>, usize) {
    let Some(all) = parse(&spirv) else { return (spirv, 0) };
    let mut candidates: HashSet<u32> = HashSet::new();
    for i in &all {
        let o = i.operands();
        if i.op == OP_VARIABLE && o.len() >= 3 && o[2] == PRIVATE_CLASS {
            candidates.insert(o[1]);
        }
    }
    if candidates.is_empty() {
        return (spirv, 0);
    }
    // Any other mention (a load, an access chain, a call argument, a store *of* it, a copy) is a read.
    for i in &all {
        if matches!(i.op, OP_NAME | OP_MEMBER_NAME | OP_DECORATE | OP_MEMBER_DECORATE | OP_DECORATE_STRING | OP_ENTRY_POINT) {
            continue;
        }
        let o = i.operands();
        if i.op == OP_VARIABLE {
            // The initializer is a constant id, the result is the variable itself.
            continue;
        }
        let words = if i.op == OP_STORE { &o[1..] } else { o };
        for w in words {
            candidates.remove(w);
        }
    }
    if candidates.is_empty() {
        return (spirv, 0);
    }
    let dead = |i: &Instruction<'_>| i.op == OP_STORE && candidates.contains(&i.operands()[0]);
    let n = all.iter().filter(|i| dead(i)).count();
    if n == 0 {
        return (spirv, 0);
    }
    let mut out = Vec::with_capacity(spirv.len());
    out.extend_from_slice(&spirv[..20]);
    for i in &all {
        if dead(i) {
            continue;
        }
        out.extend_from_slice(&(i.word_count() << 16 | i.op).to_le_bytes());
        for w in i.operands() {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    (out, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module(body: &[u32]) -> Vec<u8> {
        [victory_spirv::MAGIC, victory_spirv::VERSION, 0, 40, 0]
            .into_iter()
            .chain(body.iter().copied())
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    /// `%10`: Private variable of pointer type `%2`; a function that stores `%7` into it and
    /// optionally loads it back.
    fn with_use(load: bool) -> Vec<u8> {
        let mut w = vec![0x4003b, 2, 10, PRIVATE_CLASS];
        w.extend([0x3003e, 10, 7]); // OpStore %10 %7
        if load {
            w.extend([0x4003d, 3, 11, 10]); // %11 = OpLoad %3 %10
        }
        module(&w)
    }

    #[test]
    fn a_write_only_private_variable_loses_its_stores() {
        let (out, n) = strip_stores(with_use(false));
        assert_eq!(n, 1);
        let ops: Vec<u32> = parse(&out).unwrap().iter().map(|i| i.op).collect();
        assert_eq!(ops, [OP_VARIABLE]);
    }

    #[test]
    fn a_read_private_variable_keeps_them() {
        let before = with_use(true);
        let (out, n) = strip_stores(before.clone());
        assert_eq!(n, 0);
        assert_eq!(out, before);
    }

    #[test]
    fn storing_the_variable_as_a_value_is_a_read() {
        // OpStore %12 %10: the variable's pointer is data.
        let mut w = vec![0x4003b, 2, 10, PRIVATE_CLASS, 0x3003e, 10, 7, 0x3003e, 12, 10];
        let (_, n) = strip_stores(module(&w));
        assert_eq!(n, 0, "%10 is read as a value, so its store stays");
        w.truncate(7);
        assert_eq!(strip_stores(module(&w)).1, 1);
    }

    #[test]
    fn a_non_private_variable_is_left_alone() {
        // StorageClass 7 = Function.
        let w = vec![0x4003b, 2, 10, 7, 0x3003e, 10, 7];
        assert_eq!(strip_stores(module(&w)).1, 0);
    }
}
