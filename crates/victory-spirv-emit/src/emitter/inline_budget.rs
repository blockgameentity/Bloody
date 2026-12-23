//! `VICTORY_GUARD_INLINE_BUDGET=<kinstr>` (keyed): the `auto` inline decision by what the driver would compile, not
//! by the module's bytes.
//!
//! This is the decision *before* the late passes, made only when a number is given. The same switch also bounds
//! [`super::call_free`], which decides on the finished module and is on by default (`0`, `off`, `false` = off).
//!
//! `auto` ([`super::inline_auto`]) inlines a compute module's helpers up to `VICTORY_GUARD_INLINE_MAX_KIB`
//! (256) of SPIR-V. Bytes are a poor proxy for the cost of inlining: a module of 286 KiB (`d296ec86`
//! `CS_PedStandardSkinning_0`, 141 `DontInline` calls, 5.1 ms/frame in w88) is just over the cap and keeps every
//! resolve and reach a real call, where one of 241 KiB (`b5cb7235`) is inlined whole; `2f302729`
//! (`CS_UpdateParticles`, 1137 KiB, 34 calls) expands to only 63k instructions. What inlining adds is
//! the callee bodies at every call site, which this counts: the entry point's own instructions plus, for
//! each call, the callee's expansion ([`expanded`]). Under the switch a compute module is inlined whole when
//! that count is at most `<kinstr> * 1000` instructions; above it, the loop-only inlining of
//! [`super::inline_loops`] applies as above the byte cap. The giants (`19f092b5`: 437k, the culling
//! kernels) stay above any budget in the tens of thousands.
//!
//! Only control words change (as `auto`): the module computes the same, so the only risks are the driver's
//! compile time and register allocation, which a live A/B reads. Unset, `0` or not a number = the byte cap here.

use std::collections::HashMap;

const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_LABEL: u32 = 248;
const OP_ENTRY_POINT: u32 = 15;

/// The budget in instructions, `None` when the switch is unset, `0` or not a number.
pub(crate) fn budget() -> Option<usize> {
    let kinstr = std::env::var("VICTORY_GUARD_INLINE_BUDGET").ok()?.trim().parse::<usize>().ok()?;
    (kinstr > 0).then(|| kinstr.saturating_mul(1000))
}

/// Instructions of the entry point with every call expanded (a callee's body counted at each call
/// site, labels and function brackets left out), or `None` when the words are not a module. A function
/// that stays `DontInline` whatever the size ([`super::inline_auto::pinned_ids`]) is counted as its call.
pub(crate) fn expanded(spirv: &[u8]) -> Option<usize> {
    expanded_skipping(spirv, &super::inline_auto::pinned_ids(spirv))
}

/// [`expanded`] with every function counted, pinned or not (what [`super::typed_pin`] measures a module by).
pub(crate) fn expanded_raw(spirv: &[u8]) -> Option<usize> {
    expanded_skipping(spirv, &std::collections::HashSet::new())
}

fn expanded_skipping(spirv: &[u8], skip: &std::collections::HashSet<u32>) -> Option<usize> {
    if spirv.len() < 20 || spirv.len() % 4 != 0 {
        return None;
    }
    let w: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    // id -> (own instructions, callees)
    let mut funcs: HashMap<u32, (usize, Vec<u32>)> = HashMap::new();
    let (mut entry, mut cur) = (None, None::<u32>);
    let mut at = 5;
    while at < w.len() {
        let (n, op) = ((w[at] >> 16) as usize, w[at] & 0xffff);
        if n == 0 || at + n > w.len() {
            return None;
        }
        match op {
            OP_ENTRY_POINT => entry = w.get(at + 2).copied(),
            OP_FUNCTION => {
                cur = Some(w[at + 2]);
                funcs.entry(w[at + 2]).or_default();
            }
            OP_FUNCTION_END => cur = None,
            _ => {
                if let Some(f) = cur.and_then(|id| funcs.get_mut(&id)) {
                    if op != OP_LABEL && op != 55 {
                        f.0 += 1;
                    }
                    if op == OP_FUNCTION_CALL {
                        f.1.push(w[at + 3]);
                    }
                }
            }
        }
        at += n;
    }
    fn walk(
        id: u32,
        funcs: &HashMap<u32, (usize, Vec<u32>)>,
        skip: &std::collections::HashSet<u32>,
        memo: &mut HashMap<u32, usize>,
        depth: u32,
    ) -> usize {
        if let Some(&v) = memo.get(&id) {
            return v;
        }
        if depth > 0 && skip.contains(&id) {
            return 0;
        }
        let Some((own, calls)) = funcs.get(&id) else { return 0 };
        // A recursive module is not valid SPIR-V; the depth bound keeps a bad one finite.
        let total = if depth > 32 { *own } else { own + calls.iter().map(|c| walk(*c, funcs, skip, memo, depth + 1)).sum::<usize>() };
        memo.insert(id, total);
        total
    }
    Some(walk(entry?, &funcs, skip, &mut HashMap::new(), 0))
}

/// Whether a compute module of these bytes is inlined whole under the switch: `Some(true/false)`,
/// `None` when the switch is off (the byte cap decides).
pub(crate) fn fits(spirv: &[u8]) -> Option<bool> {
    let budget = budget()?;
    Some(expanded(spirv).is_some_and(|n| n <= budget))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A module of two functions: `main` (`calls` calls and a return) and `helper` (3 instructions).
    fn module_with(calls: usize) -> Vec<u8> {
        let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
        let inst = |op: u32, ops: &[u32]| -> Vec<u32> { [&[((ops.len() as u32 + 1) << 16) | op][..], ops].concat() };
        w.extend(inst(OP_ENTRY_POINT, &[5, 1, 0x6e69_616d, 0]));
        // helper: id 2
        w.extend(inst(OP_FUNCTION, &[10, 2, 2, 11]));
        w.extend(inst(OP_LABEL, &[20]));
        w.extend(inst(100, &[1]));
        w.extend(inst(101, &[1]));
        w.extend(inst(253, &[]));
        w.extend(inst(OP_FUNCTION_END, &[]));
        // main: id 1
        w.extend(inst(OP_FUNCTION, &[10, 1, 0, 11]));
        w.extend(inst(OP_LABEL, &[21]));
        for k in 0..calls as u32 {
            w.extend(inst(OP_FUNCTION_CALL, &[10, 30 + k, 2]));
        }
        w.extend(inst(253, &[]));
        w.extend(inst(OP_FUNCTION_END, &[]));
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn module() -> Vec<u8> {
        module_with(2)
    }

    #[test]
    fn a_callee_body_counts_at_every_call_site() {
        // main: 2 calls + return = 3; each call adds helper's 3 (two ops + return).
        assert_eq!(expanded(&module()), Some(3 + 2 * 3));
    }

    #[test]
    fn the_budget_decides_by_expanded_size() {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_GUARD_INLINE_BUDGET", "1") };
        assert_eq!(budget(), Some(1000));
        // 300 calls of a 3-instruction body: 301 + 900 = 1201 > 1000.
        let big = module_with(300);
        assert_eq!(expanded(&big), Some(301 + 900));
        assert_eq!(fits(&big), Some(false));
        assert_eq!(fits(&module()), Some(true));
        unsafe { std::env::set_var("VICTORY_GUARD_INLINE_BUDGET", "0") };
        assert_eq!((budget(), fits(&module())), (None, None));
        unsafe { std::env::set_var("VICTORY_GUARD_INLINE_BUDGET", "lots") };
        assert_eq!(budget(), None);
    }

    #[test]
    fn a_truncated_module_is_none() {
        assert_eq!(expanded(&module()[..30]), None);
        assert_eq!(expanded(&[0; 8]), None);
    }
}
