//! Single-caller helper parameter specialization for [`super::hair_v2`].
//!
//! When a non-entry helper function (such as `typed_st` in `41fa1c8d`
//! `CSGenerateHairIB`) has exactly one `OpFunctionCall` site in the module and
//! passes the same caller SSA value to two or more parameters (e.g.
//! `typed_st(addr, off, size, fmt, %738, %738, %738, %738)`), rewrites uses of
//! the duplicate parameters inside the helper to the first matching parameter.
//! This keeps the ABI intact, drops redundant live parameter registers, and
//! enables `OpIEqual(x, x) -> true` folding inside the helper.

use victory_spirv::det::HashMap;
use victory_spirv::ops::Op;

use super::ir::{ModuleIr, inst_op, remap_func};

const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
const OP_FUNCTION_PARAM: u32 = Op::FunctionParameter as u32;

pub(super) fn specialize_single_caller(m: &mut ModuleIr) -> usize {
    if m.funcs.len() <= 1 {
        return 0;
    }
    let mut entry_ids = victory_spirv::det::HashSet::default();
    for inst in &m.preamble {
        if inst_op(inst) == OP_ENTRY_POINT && inst.len() >= 3 {
            entry_ids.insert(inst[2]);
        }
    }
    // Map function id -> index in m.funcs.
    let mut fn_idx: HashMap<u32, usize> = HashMap::default();
    for (i, f) in m.funcs.iter().enumerate() {
        if let Some(h) = f.header.first()
            && h.len() >= 3
        {
            fn_idx.insert(h[2], i);
        }
    }
    // Collect call sites per callee function index.
    let mut calls: HashMap<usize, Vec<Vec<u32>>> = HashMap::default();
    for f in &m.funcs {
        for b in &f.blocks {
            for inst in &b.insts {
                if inst_op(inst) == OP_FUNCTION_CALL
                    && inst.len() >= 4
                    && let Some(&ci) = fn_idx.get(&inst[3])
                {
                    calls.entry(ci).or_default().push(inst[4..].to_vec());
                }
            }
        }
    }
    let mut replaced = 0usize;
    for (ci, sites) in calls {
        if sites.len() != 1 {
            continue;
        }
        let f = &mut m.funcs[ci];
        let Some(fid) = f.header.first().and_then(|h| h.get(2).copied()) else {
            continue;
        };
        if entry_ids.contains(&fid) {
            continue;
        }
        let params: Vec<u32> = f
            .header
            .iter()
            .filter(|i| inst_op(i) == OP_FUNCTION_PARAM && i.len() >= 3)
            .map(|i| i[2])
            .collect();
        let args = &sites[0];
        if params.len() != args.len() {
            continue;
        }
        // Group identical caller arguments -> first matching parameter id.
        let mut first_param_for_arg: HashMap<u32, u32> = HashMap::default();
        let mut remap: HashMap<u32, u32> = HashMap::default();
        for (&p, &a) in params.iter().zip(args.iter()) {
            if let Some(&canon_p) = first_param_for_arg.get(&a) {
                remap.insert(p, canon_p);
            } else {
                first_param_for_arg.insert(a, p);
            }
        }
        if !remap.is_empty() {
            let n = remap_func(f, &remap);
            if n > 0 {
                replaced += n;
            }
        }
    }
    replaced
}
