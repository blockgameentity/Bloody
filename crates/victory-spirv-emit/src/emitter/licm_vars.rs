//! Register-file state live into a loop, for the hoist's register cap (`VICTORY_LICM_VARS`).
//!
//! The cap of `VICTORY_LICM_REGS` ([`super::licm_pressure::live_in`]) counts SSA values defined before a
//! loop and read in it. The emulated register file lives in `Function` variables instead (one per console
//! dword: SGPRs, VGPRs, SCC), which the driver turns into per-lane registers: 54 of the 110 dwords that
//! `CS_GenerateShadowMasks_Checkerboard_NoHair`'s 26k-line loop keeps live into it, none of which the cap
//! saw (it measured 45 and let 14 more resolves, 61 dwords, join them). [`live_in`] is a backward liveness
//! over the function's blocks: a variable is live into a block when some path from it loads the variable
//! before storing it. A variable that is address-taken (`escaped`) is left out, as the hoist's own
//! invariance test leaves it out.
//!
//! `VICTORY_LICM_VARS` (keyed): `1` the cap sees these dwords (and defaults to 128, [`super::licm_budget::VARS_REGS`]);
//! `0` is the old count; **`auto` (the default)** builds the module both ways and keeps the variable-aware one only
//! when no loop runs more global loads or helper calls per iteration than in the plain one
//! ([`super::licm_cost`]). The `1` form re-materialises the resolves it no longer hoists inside the loop: on the
//! shadowmask kernels that is +120 loads in a 26k-line loop (SASS +11 %, spill unchanged), while on `Gather16` it
//! removes the duplicated chains and saves loads (-7 % SASS, -29 % local spill).

use std::collections::HashMap;

use victory_spirv::ops::Op;
use victory_spirv::parse::Instruction;

/// How `VICTORY_LICM_VARS` applies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    /// `0` / `off`: the old count.
    Off,
    /// Any other value (`1`): always.
    On,
    /// Unset, empty or `auto`: per module, where the loops pay no more loads and calls.
    Auto,
}

/// The mode a value of `VICTORY_LICM_VARS` names.
pub(crate) fn parse(v: Option<&str>) -> Mode {
    match v {
        None | Some("" | "auto") => Mode::Auto,
        Some("0" | "off") => Mode::Off,
        Some(_) => Mode::On,
    }
}

/// `VICTORY_LICM_VARS` as the environment has it.
pub(crate) fn mode() -> Mode {
    parse(std::env::var("VICTORY_LICM_VARS").ok().as_deref())
}

/// The dwords of the variable state live into each block. `spans[b]` is `(first, end)` of block `b` in
/// `body`, `succ[b]` its successors, `words` the dwords of each tracked variable (id -> dwords).
pub(crate) fn live_in(body: &[Instruction<'_>], spans: &[(usize, usize)], succ: &[&[usize]], words: &HashMap<u32, usize>) -> Vec<usize> {
    let n_vars = words.len();
    if n_vars == 0 || spans.is_empty() {
        return vec![0; spans.len()];
    }
    let max_id = words.keys().copied().max().unwrap_or(0) as usize;
    let mut width: Vec<usize> = Vec::with_capacity(n_vars);
    let dense = max_id < 4 * 1024 * 1024;
    let mut dense_idx: Vec<u32> = if dense { vec![u32::MAX; max_id + 1] } else { Vec::new() };
    let mut sparse_idx: victory_spirv::det::HashMap<u32, u32> =
        if dense { victory_spirv::det::HashMap::default() } else { victory_spirv::det::HashMap::with_capacity_and_hasher(n_vars, Default::default()) };
    for (&v, &w) in words {
        let idx = width.len() as u32;
        width.push(w);
        if dense {
            dense_idx[v as usize] = idx;
        } else {
            sparse_idx.insert(v, idx);
        }
    }
    let lookup = |id: u32| -> Option<usize> {
        let v = if dense { dense_idx.get(id as usize).copied()? } else { sparse_idx.get(&id).copied()? };
        (v != u32::MAX).then_some(v as usize)
    };
    let lanes = n_vars.div_ceil(64);
    let n = spans.len();
    // Flat 2D bitsets `[b * lanes + l]`: `used` = loaded before any store in b, `kill` = stored in b.
    let mut used = vec![0u64; n * lanes];
    let mut kill = vec![0u64; n * lanes];
    for (b, &(first, end)) in spans.iter().enumerate() {
        let base = b * lanes;
        for i in &body[first..end] {
            let o = i.operands();
            if i.op == Op::Load as u32 && o.len() >= 3 {
                if let Some(x) = lookup(o[2]) {
                    let word = base + x / 64;
                    let bit = 1u64 << (x % 64);
                    if kill[word] & bit == 0 {
                        used[word] |= bit;
                    }
                }
            } else if i.op == Op::Store as u32
                && let Some(x) = lookup(o[0])
            {
                kill[base + x / 64] |= 1u64 << (x % 64);
            }
        }
    }
    let mut live = used.clone();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let sb = succ[b];
            if sb.is_empty() {
                continue;
            }
            let base = b * lanes;
            if let &[s] = sb {
                let sbase = s * lanes;
                for l in 0..lanes {
                    let v = used[base + l] | (live[sbase + l] & !kill[base + l]);
                    if v != live[base + l] {
                        live[base + l] = v;
                        changed = true;
                    }
                }
            } else {
                for l in 0..lanes {
                    let mut out = 0u64;
                    for &s in sb {
                        out |= live[s * lanes + l];
                    }
                    let v = used[base + l] | (out & !kill[base + l]);
                    if v != live[base + l] {
                        live[base + l] = v;
                        changed = true;
                    }
                }
            }
        }
    }
    (0..n)
        .map(|b| {
            let base = b * lanes;
            let mut sum = 0usize;
            for l in 0..lanes {
                let mut bits = live[base + l];
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    sum += width[l * 64 + tz];
                    bits &= bits - 1;
                }
            }
            sum
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use victory_spirv::enums::{StorageClass, function_control};
    use victory_spirv::module::Module;
    use victory_spirv::parse::parse;

    use super::*;

    /// entry (store a) -> header (load a; load b) -> body (store b) -> header; exit.
    /// `a` is live into the header (read before any store on the way), `b` is read before its store in
    /// the loop but stored nowhere before it: live into the header too; `c` is stored before its load in
    /// the body only: not live into the header.
    #[test]
    fn a_variable_read_before_it_is_written_is_live_into_the_loop() {
        let mut m = Module::new();
        let (void, bool_, u32_, ptr, fn_main, main) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
        m.op(Op::TypeVoid, None, Some(void), &[]);
        m.op(Op::TypeBool, None, Some(bool_), &[]);
        m.op(Op::TypeInt, None, Some(u32_), &[32, 0]);
        m.op(Op::TypePointer, None, Some(ptr), &[StorageClass::Function as u32, u32_.0]);
        m.op(Op::TypeFunction, None, Some(fn_main), &[void.0]);
        let (zero, cond) = (m.id(), m.id());
        m.op(Op::Constant, Some(u32_), Some(zero), &[0]);
        m.op(Op::ConstantTrue, Some(bool_), Some(cond), &[]);
        m.op(Op::Function, Some(void), Some(main), &[function_control::NONE, fn_main.0]);
        let (entry, header, body_b, exit) = (m.id(), m.id(), m.id(), m.id());
        m.op(Op::Label, None, Some(entry), &[]);
        let (a, b, c) = (m.id(), m.id(), m.id());
        for v in [a, b, c] {
            m.op_in_function(Op::Variable, Some(ptr), Some(v), &[StorageClass::Function as u32]);
        }
        m.op(Op::Store, None, None, &[a.0, zero.0]);
        m.op(Op::Branch, None, None, &[header.0]);
        m.op(Op::Label, None, Some(header), &[]);
        let (la, lb) = (m.id(), m.id());
        m.op(Op::Load, Some(u32_), Some(la), &[a.0]);
        m.op(Op::Load, Some(u32_), Some(lb), &[b.0]);
        m.op(Op::BranchConditional, None, None, &[cond.0, body_b.0, exit.0]);
        m.op(Op::Label, None, Some(body_b), &[]);
        m.op(Op::Store, None, None, &[c.0, zero.0]);
        let lc = m.id();
        m.op(Op::Load, Some(u32_), Some(lc), &[c.0]);
        m.op(Op::Store, None, None, &[b.0, lc.0]);
        m.op(Op::Branch, None, None, &[header.0]);
        m.op(Op::Label, None, Some(exit), &[]);
        m.op(Op::Return, None, None, &[]);
        m.op(Op::FunctionEnd, None, None, &[]);
        let bytes = m.finish();
        let all = parse(&bytes).expect("parses");
        let start = all.iter().position(|i| i.op == Op::Function as u32).expect("function");
        let body = &all[start + 1..];
        let mut spans = Vec::new();
        for (k, i) in body.iter().enumerate() {
            if i.op == Op::Label as u32 {
                if let Some(s) = spans.last_mut() {
                    let s: &mut (usize, usize) = s;
                    s.1 = k;
                }
                spans.push((k + 1, body.len()));
            }
        }
        let succ: Vec<Vec<usize>> = vec![vec![1], vec![2, 3], vec![1], vec![]];
        let succ: Vec<&[usize]> = succ.iter().map(Vec::as_slice).collect();
        let words = HashMap::from([(a.0, 1), (b.0, 1), (c.0, 2)]);
        let live = live_in(body, &spans, &succ, &words);
        assert_eq!(live[1], 2, "a and b are read in the header before any store on the way; c is not");
        assert_eq!(live[2], 1, "the body stores c and b before reading them, but a is read again by the header");
        assert_eq!(live[0], 1, "a is stored in the entry; b is read before any store, c never is");
    }
}
