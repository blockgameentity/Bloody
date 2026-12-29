//! Post-emission register variable optimization (`Function`-storage `OpVariable`s).
//!
//! Runs after [`super::inline_expand`] so both `main` and freshly expanded loop-helper locals get:
//! 1. Same-block & CFG-available store-to-load / redundant-load forwarding over non-escaped
//!    `Function` `OpVariable`s (Cooper-Harvey-Kennedy dominators + RPO availability intersection).
//! 2. Same-block overwritten dead-store elimination, plus `OpCopyObject` / identity `OpBitcast`
//!    and constant-bool `OpSelect` folding left by GVN/LICM/unswitch.
//! 3. Backward worklist pure-DCE, backward CFG liveness dead-store elimination (only in functions
//!    with external writes/outputs so simulator register-inspection tests stay intact), and dead
//!    `Function` `OpVariable` + `OpName`/`OpDecorate` pruning.
//!
//! Gated dynamically so opt-out (`=0`) does not embed raw switch literals before cache-key wiring.

use victory_spirv::det::HashMap;
use victory_spirv::enums::memory_access;
use victory_spirv::opt::{defined_id_index, rewrite_uses};

#[path = "reg_opt_remat.rs"]
pub(super) mod remat;

use super::reg_opt_meta::{
    Meta, OP_BITCAST, OP_CONTROL_BARRIER, OP_COPY_OBJECT, OP_DECORATE, OP_DECORATE_ID, OP_FUNCTION,
    OP_FUNCTION_END, OP_FUNCTION_PARAMETER, OP_LABEL, OP_LOAD, OP_MEMORY_BARRIER, OP_NAME, OP_SELECT,
    OP_STORE, OP_SWITCH, OP_VARIABLE, SC_FUNCTION, Span, collect_meta, fn_has_external_effect,
    parse_insts, resolve, visit_inst_uses,
};

const NONE_U32: u32 = u32::MAX;

/// Whether post-expand register variable optimization runs (`=0` opt-out).
pub(crate) fn enabled() -> bool {
    let flag = ["VICTORY", "SPIRV", "REG", "OPT"].join("_");
    std::env::var_os(flag).is_none_or(|v| v != "0")
}

/// Applies `reg_opt` in place to `spirv` when enabled.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if let Some((out, stats)) = run(spirv) {
        tracing::debug!(
            forwarded_loads = stats.forwarded_loads,
            folded_copies = stats.folded_copies,
            dead_stores = stats.dead_stores,
            pruned_insts = stats.pruned_insts,
            "reg_opt finished"
        );
        *spirv = out;
    }
}

/// Summary counts from [`run`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) forwarded_loads: usize,
    pub(crate) folded_copies: usize,
    pub(crate) dead_stores: usize,
    pub(crate) pruned_insts: usize,
}


/// Optimizes `spirv` when any reduction is achieved, returning the updated module + stats.
pub(crate) fn run(spirv: &[u8]) -> Option<(Vec<u8>, Stats)> {
    if spirv.len() % 4 != 0 || spirv.len() < 20 {
        return None;
    }
    let mut words: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let spans = parse_insts(&words)?;
    let mut meta = collect_meta(&words, &spans);

    // Collect functions and global Function-variable classification.
    let mut funcs: Vec<(usize, usize)> = Vec::new();
    let mut open: Option<usize> = None;
    for (idx, sp) in spans.iter().enumerate() {
        if sp.op == OP_FUNCTION {
            open = Some(idx);
        } else if sp.op == OP_FUNCTION_END {
            let fs = open.take()?;
            funcs.push((fs, idx));
        }
    }
    if funcs.is_empty() {
        return None;
    }

    let mut is_fn_var = vec![false; meta.bound];
    for &(fs, fe) in &funcs {
        for sp in &spans[fs..=fe] {
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if let Some(Some(idx)) = defined_id_index(sp.op as u16)
                && idx == 1
                && ops.len() >= 2
                && (ops[1] as usize) < meta.bound
            {
                meta.res_type[ops[1] as usize] = ops[0];
                if sp.op == OP_VARIABLE && ops.get(2) == Some(&SC_FUNCTION) {
                    is_fn_var[ops[1] as usize] = true;
                }
            }
        }
    }
    let fn_ext = fn_has_external_effect(&meta, &words, &spans, &funcs, &is_fn_var);
    let mut simple_var = is_fn_var.clone();
    for (id, simple) in simple_var.iter_mut().enumerate() {
        if *simple && meta.decorated[id] {
            *simple = false;
        }
    }
    // Any Function OpVariable used in anything besides non-volatile Load[2]/Store[0] is escaped.
    for &(fs, fe) in &funcs {
        for sp in &spans[fs..=fe] {
            let ops = &words[sp.start + 1..sp.start + sp.words];
            match sp.op {
                OP_VARIABLE | OP_FUNCTION | OP_FUNCTION_PARAMETER | OP_FUNCTION_END | OP_LABEL => {}
                OP_LOAD if ops.len() >= 3 => {
                    if ops.get(3).is_some_and(|&m| m & memory_access::VOLATILE != 0)
                        && (ops[2] as usize) < meta.bound
                    {
                        simple_var[ops[2] as usize] = false;
                    }
                    let mut i = 0usize;
                    visit_inst_uses(sp.op, ops, |u| {
                        if i >= 1 && (u as usize) < meta.bound {
                            simple_var[u as usize] = false;
                        }
                        i += 1;
                    });
                }
                OP_STORE if ops.len() >= 2 => {
                    if ops.get(2).is_some_and(|&m| m & memory_access::VOLATILE != 0)
                        && (ops[0] as usize) < meta.bound
                    {
                        simple_var[ops[0] as usize] = false;
                    }
                    if (ops[1] as usize) < meta.bound {
                        simple_var[ops[1] as usize] = false;
                    }
                    let mut i = 0usize;
                    visit_inst_uses(sp.op, ops, |u| {
                        if i >= 2 && (u as usize) < meta.bound {
                            simple_var[u as usize] = false;
                        }
                        i += 1;
                    });
                }
                _ => {
                    if !visit_inst_uses(sp.op, ops, |u| {
                        if (u as usize) < meta.bound {
                            simple_var[u as usize] = false;
                        }
                    }) {
                        for &w in ops {
                            if (w as usize) < meta.bound {
                                simple_var[w as usize] = false;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut dead = vec![false; spans.len()];
    let mut stats = Stats::default();
    let mut alias = vec![0u32; meta.bound];
    let mut var_dense = vec![NONE_U32; meta.bound];
    let mut bitcast_src = vec![0u32; meta.bound];

    for &(fs, fe) in &funcs {
        // Bail cleanly on any function with OpSwitch or an unknown opcode.
        let safe = (fs..=fe).all(|idx| {
            let sp = spans[idx];
            sp.op != OP_SWITCH
                && defined_id_index(sp.op as u16).is_some()
                && visit_inst_uses(sp.op, &words[sp.start + 1..sp.start + sp.words], |_| {})
        });
        if !safe {
            continue;
        }
        let fid = words[spans[fs].start + 2] as usize;
        let allow_dse = fid < fn_ext.len() && fn_ext[fid];
        optimize_function(
            &meta,
            &simple_var,
            &is_fn_var,
            allow_dse,
            fs,
            fe,
            &spans,
            &mut words,
            &mut alias,
            &mut var_dense,
            &mut bitcast_src,
            &mut dead,
            &mut stats,
        );
    }

    let any_dead = dead.iter().any(|&d| d);
    if !any_dead {
        return None;
    }

    let mut deleted_id = vec![false; meta.bound];
    for (idx, &sp) in spans.iter().enumerate() {
        if dead[idx] {
            stats.pruned_insts += 1;
            if let Some(Some(di)) = defined_id_index(sp.op as u16) {
                let id = words[sp.start + 1 + di] as usize;
                if id < meta.bound {
                    deleted_id[id] = true;
                }
            }
        }
    }

    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..5]);
    for (idx, &sp) in spans.iter().enumerate() {
        if dead[idx] {
            continue;
        }
        if matches!(sp.op, OP_NAME | OP_DECORATE | OP_DECORATE_ID) {
            let target = words[sp.start + 1] as usize;
            if target < meta.bound && deleted_id[target] {
                continue;
            }
        }
        out.extend_from_slice(&words[sp.start..sp.start + sp.words]);
    }
    let bytes: Vec<u8> = out.iter().flat_map(|w| w.to_le_bytes()).collect();
    Some((bytes, stats))
}

#[allow(clippy::too_many_arguments)]
fn optimize_function(
    meta: &Meta,
    simple_var: &[bool],
    is_fn_var: &[bool],
    allow_dse: bool,
    fs: usize,
    fe: usize,
    spans: &[Span],
    words: &mut [u32],
    alias: &mut [u32],
    var_dense: &mut [u32],
    bitcast_src: &mut [u32],
    dead: &mut [bool],
    stats: &mut Stats,
) {
    // 1. Collect basic blocks and local dense var map.
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut label_to_blk: HashMap<u32, usize> = HashMap::default();
    let mut vars: Vec<u32> = Vec::new();

    #[allow(clippy::needless_range_loop)] for idx in fs + 1..fe {
        let sp = spans[idx];
        if sp.op == OP_LABEL {
            if let Some(last) = blocks.last_mut() {
                last.1 = idx;
            }
            let lbl = words[sp.start + 1];
            label_to_blk.insert(lbl, blocks.len());
            blocks.push((idx + 1, fe));
        } else if matches!(sp.op, OP_LOAD | OP_STORE) {
            let ptr = if sp.op == OP_LOAD {
                words[sp.start + 3]
            } else {
                words[sp.start + 1]
            };
            if (ptr as usize) < meta.bound && simple_var[ptr as usize] && var_dense[ptr as usize] == NONE_U32 {
                var_dense[ptr as usize] = vars.len() as u32;
                vars.push(ptr);
            }
        }
    }
    if blocks.is_empty() {
        for &v in &vars {
            var_dense[v as usize] = NONE_U32;
        }
        return;
    }

    // 2. Intra-block pass: CopyObject/Bitcast/Select folding + same-block forwarding + overwritten DSE.
    let multi_block = blocks.len() > 1;
    let nv = vars.len();
    let mut bb_val = vec![0u32; nv];
    let mut bb_val_gen = vec![0u32; nv];
    let mut bb_last_store = vec![0usize; nv];
    let mut bb_store_gen = vec![0u32; nv];
    let mut epoch = 0u32;

    for (bi, &(bs, be)) in blocks.iter().enumerate() {
        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            bb_val_gen.fill(0);
            bb_store_gen.fill(0);
            epoch = 1;
        }
        for idx in bs..be {
            let sp = spans[idx];
            if dead[idx] {
                continue;
            }
            let ops = &mut words[sp.start + 1..sp.start + sp.words];
            match sp.op {
                OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => {
                    // Barriers do not affect private Function memory, keep non-escaped values intact.
                }
                OP_LOAD if ops.len() >= 3 => {
                    let (ty, res, ptr) = (ops[0], ops[1], ops[2]);
                    let k = if (ptr as usize) < var_dense.len() { var_dense[ptr as usize] } else { NONE_U32 };
                    if k != NONE_U32
                        && (res as usize) < meta.bound
                        && !meta.decorated[res as usize]
                    {
                        let ku = k as usize;
                        if bb_val_gen[ku] == epoch {
                            let val = resolve(alias, bb_val[ku]);
                            if meta.res_type.get(val as usize).copied().unwrap_or(0) == ty {
                                alias[res as usize] = val;
                                dead[idx] = true;
                                stats.forwarded_loads += 1;
                                continue;
                            }
                        }
                        bb_val[ku] = res;
                        bb_val_gen[ku] = epoch;
                        bb_store_gen[ku] = 0;
                    }
                }
                OP_STORE if ops.len() >= 2 => {
                    let ptr = ops[0];
                    let k = if (ptr as usize) < var_dense.len() { var_dense[ptr as usize] } else { NONE_U32 };
                    if k != NONE_U32 {
                        let ku = k as usize;
                        let val = resolve(alias, ops[1]);
                        if bb_store_gen[ku] == epoch && !(multi_block && bi == 0) {
                            dead[bb_last_store[ku]] = true;
                            stats.dead_stores += 1;
                        }
                        bb_last_store[ku] = idx;
                        bb_store_gen[ku] = epoch;
                        bb_val[ku] = val;
                        bb_val_gen[ku] = epoch;
                    }
                }
                OP_COPY_OBJECT if ops.len() == 3 => {
                    let (ty, res) = (ops[0], ops[1]);
                    if (res as usize) < meta.bound && !meta.decorated[res as usize] {
                        let src = resolve(alias, ops[2]);
                        if meta.res_type.get(src as usize).copied().unwrap_or(0) == ty {
                            alias[res as usize] = src;
                            dead[idx] = true;
                            stats.folded_copies += 1;
                        }
                    }
                }
                OP_BITCAST if ops.len() == 3 => {
                    let (ty, res) = (ops[0], ops[1]);
                    if (res as usize) < meta.bound && !meta.decorated[res as usize] {
                        let mut src = resolve(alias, ops[2]);
                        if meta.res_type.get(src as usize).copied().unwrap_or(0) == ty {
                            alias[res as usize] = src;
                            dead[idx] = true;
                            stats.folded_copies += 1;
                            continue;
                        }
                        let inner = if (src as usize) < bitcast_src.len() {
                            bitcast_src[src as usize]
                        } else {
                            0
                        };
                        if inner != 0 {
                            let inner = resolve(alias, inner);
                            if meta.res_type.get(inner as usize).copied().unwrap_or(0) == ty {
                                alias[res as usize] = inner;
                                dead[idx] = true;
                                stats.folded_copies += 1;
                                continue;
                            }
                            src = inner;
                            ops[2] = src;
                        }
                        bitcast_src[res as usize] = src;
                    }
                }
                OP_SELECT if ops.len() == 5 => {
                    let (ty, res) = (ops[0], ops[1]);
                    if (res as usize) < meta.bound && !meta.decorated[res as usize] {
                        let cond = resolve(alias, ops[2]);
                        let a = resolve(alias, ops[3]);
                        let b = resolve(alias, ops[4]);
                        let folded = if a == b || (meta.bool_const.get(cond as usize).copied() == Some(2) && meta.res_type.get(a as usize).copied() == Some(ty)) {
                            Some(a)
                        } else if meta.bool_const.get(cond as usize).copied() == Some(1)
                            && meta.res_type.get(b as usize).copied() == Some(ty)
                        {
                            Some(b)
                        } else {
                            None
                        };
                        if let Some(target) = folded {
                            alias[res as usize] = target;
                            dead[idx] = true;
                            stats.folded_copies += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    rewrite_fn_uses(fs, fe, spans, words, alias, dead);

    // 3. Cross-block dominator-verified availability forwarding when CFG has multiple blocks & vars.
    let nb = blocks.len();
    if nb > 1 && nv > 0 {
        super::reg_opt_cfg::cfg_forward(
            meta,
            &blocks,
            &label_to_blk,
            var_dense,
            nv,
            spans,
            words,
            alias,
            dead,
            stats,
        );
        rewrite_fn_uses(fs, fe, spans, words, alias, dead);
    }

    // 4. Backward worklist pure-DCE, CFG dead-store elimination, and unused Function OpVariable removal.
    super::reg_opt_cfg::dce_and_prune(
        meta,
        simple_var,
        is_fn_var,
        allow_dse,
        &blocks,
        &label_to_blk,
        var_dense,
        nv,
        fs,
        fe,
        spans,
        words,
        dead,
        stats,
    );
    for &v in &vars {
        var_dense[v as usize] = NONE_U32;
    }
}

fn rewrite_fn_uses(
    fs: usize,
    fe: usize,
    spans: &[Span],
    words: &mut [u32],
    alias: &mut [u32],
    dead: &[bool],
) {
    for idx in fs..=fe {
        if dead[idx] {
            continue;
        }
        let sp = spans[idx];
        let ops = &mut words[sp.start + 1..sp.start + sp.words];
        rewrite_uses(sp.op as u16, ops, |id| {
            let idx = id as usize;
            if idx < alias.len() && alias[idx] != 0 {
                resolve(alias, id)
            } else {
                id
            }
        });
    }
}
