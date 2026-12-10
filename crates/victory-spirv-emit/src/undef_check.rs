//! Reads of a `Function` variable that some path reaches before any store.
//!
//! On a GPU such a read is whatever the register held: work of an earlier
//! warp, so a value that differs per host subgroup. The check is a
//! definite-assignment dataflow over each function's blocks (a store through
//! an access chain, or a pointer passed to a call, counts as a store of the
//! whole variable, so the check can miss a read but never invents one).

use std::collections::{HashMap, HashSet};

use victory_spirv::parse::parse;

const LABEL: u32 = 248;
const FUNCTION: u32 = 54;
const FUNCTION_END: u32 = 56;
const VARIABLE: u32 = 59;
const LOAD: u32 = 61;
const STORE: u32 = 62;
const COPY_MEMORY: u32 = 63;
const CALL: u32 = 57;
const FUNCTION_CLASS: u32 = 7;

/// One read of an undefined variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UndefinedRead {
    /// The variable's id and the load's result id.
    pub var: u32,
    pub load: u32,
    /// What the first instruction using the loaded value does with it:
    /// `keep-high-half` for `x & 0xffff0000` (a 16-bit write keeping the rest
    /// of the register), else the opcode number.
    pub use_kind: String,
}

/// Every read of a `Function` variable that a path from the function's entry
/// reaches before any store to it.
pub fn undefined_reads(module: &[u8]) -> Vec<UndefinedRead> {
    let Some(insts) = parse(module) else { return Vec::new() };
    undefined_in(&insts.iter().map(|i| (i.op, i.operands.to_vec())).collect::<Vec<_>>())
}

/// [`undefined_reads`] over parsed `(opcode, operands)`.
pub fn undefined_in(ops: &[(u32, Vec<u32>)]) -> Vec<UndefinedRead> {
    // Constants, for the use classification.
    let mut constants: HashMap<u32, u32> = HashMap::new();
    for (op, o) in ops {
        if *op == 43 && o.len() >= 3 {
            constants.insert(o[1], o[2]);
        }
    }
    let mut out = Vec::new();
    let mut at = 0;
    while at < ops.len() {
        if ops[at].0 != FUNCTION {
            at += 1;
            continue;
        }
        let end = (at..ops.len()).find(|&k| ops[k].0 == FUNCTION_END).unwrap_or(ops.len());
        check_function(&ops[at..end], &constants, &mut out);
        at = end + 1;
    }
    out
}

fn successors(op: u32, o: &[u32]) -> Vec<u32> {
    match op {
        249 => vec![o[0]],
        250 => vec![o[1], o[2]],
        251 => std::iter::once(o[1]).chain(o[2..].chunks(2).filter_map(|c| c.get(1).copied())).collect(),
        _ => Vec::new(),
    }
}

fn check_function(ops: &[(u32, Vec<u32>)], constants: &HashMap<u32, u32>, out: &mut Vec<UndefinedRead>) {
    // Blocks: label -> instruction range.
    let mut blocks: Vec<(u32, usize, usize)> = Vec::new();
    for (k, (op, o)) in ops.iter().enumerate() {
        if *op == LABEL {
            if let Some(last) = blocks.last_mut() {
                last.2 = k;
            }
            blocks.push((o[0], k + 1, ops.len()));
        }
    }
    if blocks.is_empty() {
        return;
    }
    let vars: HashSet<u32> =
        ops.iter().filter(|(op, o)| *op == VARIABLE && o.len() == 3 && o[2] == FUNCTION_CLASS).map(|(_, o)| o[1]).collect();
    if vars.is_empty() {
        return;
    }
    // Pointer id -> the variable it is inside.
    let mut root: HashMap<u32, u32> = vars.iter().map(|v| (*v, *v)).collect();
    for (op, o) in ops {
        if matches!(op, 65..=67 | 70) && o.len() >= 3
            && let Some(&r) = root.get(&o[2])
        {
            root.insert(o[1], r);
        }
    }
    let index: HashMap<u32, usize> = blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    let mut gen_: Vec<HashSet<u32>> = vec![HashSet::new(); blocks.len()];
    for (k, &(_, from, to)) in blocks.iter().enumerate() {
        for (op, o) in &ops[from..to] {
            match *op {
                STORE => gen_[k].extend(root.get(&o[0])),
                COPY_MEMORY => gen_[k].extend(root.get(&o[0])),
                CALL => gen_[k].extend(o[3..].iter().filter_map(|a| root.get(a))),
                _ => {}
            }
            for s in successors(*op, o) {
                if let Some(&t) = index.get(&s) {
                    preds[t].push(k);
                }
            }
        }
    }
    // Definitely stored on entry to each block: entry none, others start full.
    let mut ins: Vec<Option<HashSet<u32>>> = vec![None; blocks.len()];
    ins[0] = Some(HashSet::new());
    let mut changed = true;
    while changed {
        changed = false;
        for k in 1..blocks.len() {
            let mut meet: Option<HashSet<u32>> = None;
            for &p in &preds[k] {
                let Some(pin) = &ins[p] else { continue };
                let pout: HashSet<u32> = pin.union(&gen_[p]).copied().collect();
                meet = Some(match meet {
                    None => pout,
                    Some(m) => m.intersection(&pout).copied().collect(),
                });
            }
            if meet.is_some() && meet != ins[k] {
                ins[k] = meet;
                changed = true;
            }
        }
    }
    for (k, &(_, from, to)) in blocks.iter().enumerate() {
        let Some(mut have) = ins[k].clone() else { continue };
        for (n, (op, o)) in ops[from..to].iter().enumerate() {
            match *op {
                LOAD => {
                    if let Some(&v) = root.get(&o[2])
                        && !have.contains(&v)
                    {
                        let use_kind = classify(&ops[from + n + 1..to], o[1], constants);
                        out.push(UndefinedRead { var: v, load: o[1], use_kind });
                        // One report per variable and block.
                        have.insert(v);
                    }
                }
                STORE | COPY_MEMORY => have.extend(root.get(&o[0])),
                CALL => have.extend(o[3..].iter().filter_map(|a| root.get(a))),
                _ => {}
            }
        }
    }
}

/// What the first user of `value` (through bitcasts) does with it.
fn classify(rest: &[(u32, Vec<u32>)], value: u32, constants: &HashMap<u32, u32>) -> String {
    let mut ids = vec![value];
    for (op, o) in rest {
        if o.len() < 3 || !o[2..].iter().any(|a| ids.contains(a)) {
            continue;
        }
        if *op == 124 {
            ids.push(o[1]);
            continue;
        }
        if *op == 199 {
            let other = o[2..].iter().find(|a| !ids.contains(a));
            return match other.and_then(|c| constants.get(c)) {
                Some(0xffff_0000) => "keep-high-half".into(),
                Some(0x0000_ffff) => "keep-low-half".into(),
                Some(m) => format!("and {m:#x}"),
                None => "and".into(),
            };
        }
        return format!("op {op}");
    }
    "unused in block".into()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_load_before_any_store_is_reported_and_a_stored_one_is_not() {
        // %10 int, %11 ptr; function: %20 = var, %21 = var; store %21; load %20; branch
        // to a block storing %20 on one arm only; a load of %20 at the merge.
        let ops: Vec<(u32, Vec<u32>)> = vec![
            (FUNCTION, vec![1, 2, 0, 3]),
            (LABEL, vec![4]),
            (VARIABLE, vec![11, 20, FUNCTION_CLASS]),
            (VARIABLE, vec![11, 21, FUNCTION_CLASS]),
            (STORE, vec![21, 30]),
            (LOAD, vec![10, 40, 20]),
            (LOAD, vec![10, 41, 21]),
            (250, vec![31, 5, 6]),
            (LABEL, vec![5]),
            (STORE, vec![20, 30]),
            (249, vec![6]),
            (LABEL, vec![6]),
            (LOAD, vec![10, 42, 20]),
            (LOAD, vec![10, 43, 21]),
            (253, vec![]),
            (FUNCTION_END, vec![]),
        ];
        let found: Vec<u32> = undefined_in(&ops).iter().map(|r| r.load).collect();
        assert_eq!(found, vec![40, 42]);
    }
}
