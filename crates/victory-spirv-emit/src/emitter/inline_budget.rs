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

use victory_spirv::det::HashSet;

use super::inline_loops::DenseU32;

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
    expanded_skipping(spirv, &HashSet::default())
}

#[inline]
fn read_word(spirv: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes(spirv[off..off + 4].try_into().unwrap())
}

fn expanded_skipping(spirv: &[u8], skip: &HashSet<u32>) -> Option<usize> {
    if spirv.len() < 20 || !spirv.len().is_multiple_of(4) {
        return None;
    }
    let word_len = spirv.len() / 4;
    let bound = read_word(spirv, 3) as usize;
    let mut fn_idx = DenseU32::new(bound, u32::MAX);
    let mut own: Vec<usize> = Vec::new();
    let mut calls: Vec<Vec<u32>> = Vec::new();
    let mut skip_mask: Vec<bool> = Vec::new();
    let (mut entry, mut cur) = (None, None::<usize>);
    let mut at = 5;
    while at < word_len {
        let head = read_word(spirv, at);
        let (n, op) = ((head >> 16) as usize, head & 0xffff);
        if n == 0 || at + n > word_len {
            return None;
        }
        match op {
            OP_ENTRY_POINT => {
                if at + 2 < word_len {
                    entry = Some(read_word(spirv, at + 2));
                }
            }
            OP_FUNCTION => {
                let fid = read_word(spirv, at + 2);
                let idx = if let Some(i) = fn_idx.get(fid) {
                    i as usize
                } else {
                    let i = own.len();
                    own.push(0);
                    calls.push(Vec::new());
                    skip_mask.push(skip.contains(&fid));
                    fn_idx.insert(fid, i as u32);
                    i
                };
                cur = Some(idx);
            }
            OP_FUNCTION_END => cur = None,
            _ => {
                if let Some(idx) = cur {
                    if op != OP_LABEL && op != 55 {
                        own[idx] += 1;
                    }
                    if op == OP_FUNCTION_CALL {
                        calls[idx].push(read_word(spirv, at + 3));
                    }
                }
            }
        }
        at += n;
    }
    let Some(entry_idx) = fn_idx.get(entry?).map(|v| v as usize) else {
        return Some(0);
    };
    let call_idxs: Vec<Vec<usize>> = calls
        .iter()
        .map(|list| list.iter().filter_map(|&cid| fn_idx.get(cid).map(|v| v as usize)).collect())
        .collect();
    fn walk(
        idx: usize,
        own: &[usize],
        calls: &[Vec<usize>],
        skip_mask: &[bool],
        memo: &mut [usize],
        depth: u32,
    ) -> usize {
        if memo[idx] != usize::MAX {
            return memo[idx];
        }
        if depth > 0 && skip_mask[idx] {
            return 0;
        }
        let own_n = own[idx];
        // A recursive module is not valid SPIR-V; the depth bound keeps a bad one finite.
        let total = if depth > 32 {
            own_n
        } else {
            let mut sum = own_n;
            for &c in &calls[idx] {
                sum += walk(c, own, calls, skip_mask, memo, depth + 1);
            }
            sum
        };
        memo[idx] = total;
        total
    }
    let mut memo = vec![usize::MAX; own.len()];
    Some(walk(entry_idx, &own, &call_idxs, &skip_mask, &mut memo, 0))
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
