//! Zero-`OpPhi` `Function`-storage memory optimization run after `flag_pack` under
//! `VICTORY_GUARD_COALESCE`.
//!
//! `flag_pack` runs late in `post_licm` and emits fresh packed-word `OpVariable`s with
//! cross-block RMW patterns, while `const_branches`, `dead_branches`, `guard_coalesce`,
//! `finite_flow_spv`, and `lane_batch` simplify control flow around existing locals.
//! This pass cleans up all remaining non-escaped, undecorated, non-volatile `Function`
//! `OpVariable`s without introducing any `OpPhi` nodes (strictly shrinking code size):
//! 1. Intra-block store-to-load forwarding and overwritten dead-store elimination.
//! 2. Cross-block must-available load forwarding (Cooper-Harvey-Kennedy dominators + RPO
//!    intersection over visited predecessors, handling `OpVariable` initializers and
//!    32-bit `OpSwitch` CFGs soundly).
//! 3. Cross-block redundant store elimination (`OpStore %v %rhs` when `%v` already
//!    must-holds `%rhs` on every incoming path).
//! 4. Exact backward-liveness dead-store elimination (when the function has external
//!    effects, preserving simulator tests that inspect `Function` vars directly),
//!    unread `Function` `OpVariable` removal, pure-ALU DCE, and dead `OpName`/`OpDecorate`
//!    cleanup.

use victory_spirv::enums::memory_access;
use victory_spirv::opt::{defined_id_index, rewrite_uses};

use super::fn_mem_opt_dse::{Stats, build_cfg, dce_and_dse, dominates};
use super::reg_opt_meta::{
    BOT, Meta, OP_CONTROL_BARRIER, OP_FUNCTION, OP_FUNCTION_END,
    OP_FUNCTION_PARAMETER, OP_LABEL, OP_LOAD, OP_MEMORY_BARRIER, OP_STORE, OP_SWITCH,
    OP_VARIABLE, SC_FUNCTION, Span, TOP, collect_meta, fn_has_external_effect,
    parse_insts, resolve, visit_inst_uses,
};

const OP_TYPE_INT: u32 = victory_spirv::ops::Op::TypeInt as u32;

/// Zero-allocation replacement for `inst_uses_sw`, supporting verified 32-bit `OpSwitch`.
#[inline]
pub(super) fn visit_uses_sw(op: u32, ops: &[u32], mut f: impl FnMut(u32)) -> bool {
    if op == OP_SWITCH {
        if ops.len() < 2 || !(ops.len() - 2).is_multiple_of(2) {
            return false;
        }
        f(ops[0]);
        f(ops[1]);
        for pair in ops[2..].as_chunks::<2>().0.iter() {
            f(pair[1]);
        }
        return true;
    }
    visit_inst_uses(op, ops, f)
}

fn rewrite_uses_sw(op: u32, ops: &mut [u32], mut rewrite: impl FnMut(u32) -> u32) -> bool {
    if op == OP_SWITCH {
        if ops.len() < 2 || !(ops.len() - 2).is_multiple_of(2) {
            return false;
        }
        ops[0] = rewrite(ops[0]);
        ops[1] = rewrite(ops[1]);
        for pair in ops[2..].as_chunks_mut::<2>().0.iter_mut() {
            pair[1] = rewrite(pair[1]);
        }
        return true;
    }
    rewrite_uses(op as u16, ops, rewrite)
}

/// Applies [`run`] in place and cascades pure SSA cleanup if anything shrank.
pub(crate) fn apply_post_flag_pack(spirv: &mut Vec<u8>) {
    if !super::guard_coalesce::enabled() {
        return;
    }
    let Some(mut cur) = run(spirv) else {
        return;
    };
    if let Some(next) = super::bool_select_opt::run(&cur) {
        cur = next;
    }
    if let Some(next) = super::guard_view_opt::cse_pure_dom(&cur) {
        cur = next;
        if let Some(next2) = super::bool_select_opt::run(&cur) {
            cur = next2;
        }
    }
    super::finite_flow_spv::apply(&mut cur);
    if let Some(next) = super::guard_coalesce::pure_dce(&cur) {
        cur = next;
    }
    *spirv = cur;
}

/// Runs the zero-`OpPhi` `Function`-SC memory optimization on raw SPIR-V bytes.
pub(crate) fn run(spirv: &[u8]) -> Option<Vec<u8>> {
    run_stats(spirv).map(|(b, _)| b)
}

#[cfg(test)]
pub(super) fn run_with_stats(spirv: &[u8]) -> Option<(Vec<u8>, Stats)> {
    run_stats(spirv)
}

fn run_stats(spirv: &[u8]) -> Option<(Vec<u8>, Stats)> {
    if spirv.len() < 24 || !spirv.len().is_multiple_of(4) {
        return None;
    }
    let mut words: Vec<u32> = spirv
        .as_chunks::<4>().0.iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if words[0] != victory_spirv::MAGIC {
        return None;
    }
    let spans = parse_insts(&words)?;
    let mut meta = collect_meta(&words, &spans);
    let mut int32_types = vec![false; meta.bound];
    for sp in &spans {
        if sp.op == OP_TYPE_INT && sp.words == 4 {
            let (ty, width) = (words[sp.start + 1] as usize, words[sp.start + 2]);
            if width == 32 && ty < meta.bound {
                int32_types[ty] = true;
            }
        } else if sp.op == OP_FUNCTION {
            break;
        }
    }
    let mut funcs: Vec<(usize, usize)> = Vec::new();
    let mut open = None;
    for (idx, sp) in spans.iter().enumerate() {
        if sp.op == OP_FUNCTION {
            open = Some(idx);
        } else if sp.op == OP_FUNCTION_END {
            funcs.push((open.take()?, idx));
        }
    }
    if funcs.is_empty() {
        return None;
    }

    let mut is_fn_var = vec![false; meta.bound];
    let mut var_init = vec![0u32; meta.bound];
    for &(fs, fe) in &funcs {
        for sp in &spans[fs..=fe] {
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if let Some(Some(1)) = defined_id_index(sp.op as u16)
                && ops.len() >= 2
                && (ops[1] as usize) < meta.bound
            {
                meta.res_type[ops[1] as usize] = ops[0];
                if sp.op == OP_VARIABLE && ops.get(2) == Some(&SC_FUNCTION) {
                    is_fn_var[ops[1] as usize] = true;
                    if let Some(&init) = ops.get(3) {
                        var_init[ops[1] as usize] = init;
                    }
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
    // Only undecorated Function OpVariables used solely as non-volatile direct
    // Load[2] / Store[0] pointer operands are eligible (never escaped/aliased).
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
                    let mut k = 0usize;
                    visit_uses_sw(sp.op, ops, |u| {
                        if k >= 1 && (u as usize) < meta.bound {
                            simple_var[u as usize] = false;
                        }
                        k += 1;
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
                    let mut k = 0usize;
                    visit_uses_sw(sp.op, ops, |u| {
                        if k >= 2 && (u as usize) < meta.bound {
                            simple_var[u as usize] = false;
                        }
                        k += 1;
                    });
                }
                _ => {
                    if !visit_uses_sw(sp.op, ops, |u| {
                        if (u as usize) < meta.bound {
                            simple_var[u as usize] = false;
                        }
                    }) {
                        for &u in ops {
                            if (u as usize) < meta.bound {
                                simple_var[u as usize] = false;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut dead = vec![false; spans.len()];
    let mut alias = vec![0u32; meta.bound];
    let mut label_to_blk = vec![u32::MAX; meta.bound];
    let mut var_dense = vec![u32::MAX; meta.bound];
    let mut def_blk = vec![usize::MAX; meta.bound];
    let mut def_inst = vec![usize::MAX; meta.bound];
    let mut use_count = vec![0u32; meta.bound];
    let mut load_count = vec![0u32; meta.bound];
    let mut def_blk_t: Vec<u32> = Vec::new();
    let mut dse_t: (Vec<u32>, Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new(), Vec::new());
    let mut stats = Stats::default();
    for &(fs, fe) in &funcs {
        let safe = (fs..=fe).all(|idx| {
            let sp = spans[idx];
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if sp.op == OP_SWITCH {
                let sel_ty = ops
                    .first()
                    .and_then(|&id| meta.res_type.get(id as usize).copied())
                    .unwrap_or(0) as usize;
                if sel_ty >= int32_types.len() || !int32_types[sel_ty] {
                    return false;
                }
            }
            defined_id_index(sp.op as u16).is_some() && visit_uses_sw(sp.op, ops, |_| {})
        });
        if !safe {
            continue;
        }
        let fid = words[spans[fs].start + 2] as usize;
        let allow_dse = fid < fn_ext.len() && fn_ext[fid];
        opt_fn(
            &meta,
            &simple_var,
            &is_fn_var,
            &var_init,
            allow_dse,
            fs,
            fe,
            &spans,
            &mut words,
            &mut alias,
            &mut dead,
            &mut label_to_blk,
            &mut var_dense,
            &mut def_blk,
            &mut def_inst,
            &mut use_count,
            &mut load_count,
            &mut def_blk_t,
            &mut dse_t,
            &mut stats,
        );
    }

    if !dead.iter().any(|&d| d) {
        return None;
    }
    let mut deleted = vec![false; meta.bound];
    for (idx, &sp) in spans.iter().enumerate() {
        if dead[idx]
            && let Some(Some(di)) = defined_id_index(sp.op as u16)
            && let Some(&id) = words.get(sp.start + 1 + di)
            && (id as usize) < meta.bound
        {
            deleted[id as usize] = true;
        }
    }
    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..5]);
    for (idx, &sp) in spans.iter().enumerate() {
        if dead[idx] {
            continue;
        }
        if super::guard_spv::is_id_annotation(sp.op) {
            let tgt = words[sp.start + 1] as usize;
            if tgt < meta.bound && deleted[tgt] {
                continue;
            }
        }
        out.extend_from_slice(&words[sp.start..sp.start + sp.words]);
    }
    Some((super::guard_spv::to_bytes(&out), stats))
}

#[allow(clippy::too_many_arguments)]
fn opt_fn(
    meta: &Meta,
    simple_var: &[bool],
    is_fn_var: &[bool],
    var_init: &[u32],
    allow_dse: bool,
    fs: usize,
    fe: usize,
    spans: &[Span],
    words: &mut [u32],
    alias: &mut [u32],
    dead: &mut [bool],
    label_to_blk: &mut [u32],
    var_dense: &mut [u32],
    def_blk: &mut [usize],
    def_inst: &mut [usize],
    use_count: &mut [u32],
    load_count: &mut [u32],
    def_blk_t: &mut Vec<u32>,
    dse_t: &mut (Vec<u32>, Vec<u32>, Vec<u32>),
    stats: &mut Stats,
) {
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut labels_seen: Vec<u32> = Vec::new();
    let mut vars: Vec<u32> = Vec::new();
    #[allow(clippy::needless_range_loop)] for idx in fs + 1..fe {
        let sp = spans[idx];
        if sp.op == OP_LABEL {
            if let Some(last) = blocks.last_mut() {
                last.1 = idx;
            }
            let lbl = words[sp.start + 1];
            if (lbl as usize) < meta.bound {
                label_to_blk[lbl as usize] = blocks.len() as u32;
                labels_seen.push(lbl);
            }
            blocks.push((idx + 1, fe));
        } else if matches!(sp.op, OP_LOAD | OP_STORE) {
            let ptr = if sp.op == OP_LOAD { words[sp.start + 3] } else { words[sp.start + 1] };
            let pu = ptr as usize;
            if pu < meta.bound && simple_var[pu] && var_dense[pu] == u32::MAX {
                var_dense[pu] = vars.len() as u32;
                vars.push(ptr);
            }
        }
    }
    if blocks.is_empty() || vars.is_empty() {
        for lbl in labels_seen { label_to_blk[lbl as usize] = u32::MAX; }
        for v in vars { var_dense[v as usize] = u32::MAX; }
        return;
    }
    let nb = blocks.len();
    let nv = vars.len();
    let (succ, preds, rpo, rpo_pos, _idom, tin, tout) = build_cfg(&blocks, label_to_blk, spans, words);
    for lbl in labels_seen { label_to_blk[lbl as usize] = u32::MAX; }

    let mut entry_init = vec![BOT; nv];
    for (k, &v) in vars.iter().enumerate() {
        let init = var_init[v as usize];
        if init != 0 {
            entry_init[k] = init;
        }
    }

    let mut blk_kill = vec![false; nb * nv];
    let mut blk_gen = vec![0u32; nb * nv];
    let mut state_out = vec![TOP; nb * nv];
    let mut visited = vec![false; nb];
    let mut dirty = vec![true; nb];
    let mut next_dirty = vec![false; nb];
    let mut cur = vec![0u32; nv];
    let mut last_store = vec![usize::MAX; nv];

    for _round in 0..2 {
        let mut changed = false;
        for &id in def_blk_t.iter() { def_blk[id as usize] = usize::MAX; }
        def_blk_t.clear();
        blk_kill.fill(false);
        blk_gen.fill(0);
        for &bi in &rpo {
            let (bs, be) = blocks[bi];
            let off = bi * nv;
            for idx in bs..be {
                if dead[idx] {
                    continue;
                }
                let sp = spans[idx];
                let ops = &words[sp.start + 1..sp.start + sp.words];
                if let Some(Some(di)) = defined_id_index(sp.op as u16)
                    && let Some(&id) = ops.get(di)
                    && (id as usize) < meta.bound
                {
                    if def_blk[id as usize] == usize::MAX { def_blk_t.push(id); }
                    def_blk[id as usize] = bi;
                }
                if sp.op == OP_STORE && ops.len() >= 2 {
                    let pu = ops[0] as usize;
                    if pu < meta.bound && var_dense[pu] != u32::MAX {
                        let k = var_dense[pu] as usize;
                        blk_kill[off + k] = true;
                        blk_gen[off + k] = resolve(alias, ops[1]);
                    }
                } else if sp.op == OP_LOAD && ops.len() >= 3 {
                    let pu = ops[2] as usize;
                    if pu < meta.bound && var_dense[pu] != u32::MAX {
                        let k = var_dense[pu] as usize;
                        if !blk_kill[off + k] && blk_gen[off + k] == 0 {
                            blk_gen[off + k] = ops[1];
                        }
                    }
                }
            }
        }
        // Only treat global/param initializers (def_blk == MAX) as live-in at block 0.
        for val in &mut entry_init {
            if *val != BOT && def_blk.get(*val as usize).copied().unwrap_or(usize::MAX) != usize::MAX {
                *val = BOT;
            }
        }

        state_out.fill(TOP);
        visited.fill(false);
        dirty.fill(true);
        let mut chg = true;
        while chg {
            chg = false;
            next_dirty.fill(false);
            for &b in &rpo {
                if !dirty[b] && visited[b] {
                    continue;
                }
                in_state(b, &entry_init, &preds[b], &visited, &state_out, def_blk, &tin, &tout, &mut cur);
                let off = b * nv;
                for k in 0..nv {
                    if blk_kill[off + k] || (cur[k] == BOT && blk_gen[off + k] != 0) {
                        cur[k] = blk_gen[off + k];
                    }
                }
                if !visited[b] || state_out[off..off + nv] != cur[..] {
                    state_out[off..off + nv].copy_from_slice(&cur);
                    visited[b] = true;
                    chg = true;
                    for &s in &succ[b] {
                        next_dirty[s] = true;
                    }
                }
            }
            std::mem::swap(&mut dirty, &mut next_dirty);
        }

        for &b in &rpo {
            if rpo_pos[b] == usize::MAX {
                continue;
            }
            in_state(b, &entry_init, &preds[b], &visited, &state_out, def_blk, &tin, &tout, &mut cur);
            last_store.fill(usize::MAX);
            let (bs, be) = blocks[b];
            for idx in bs..be {
                if dead[idx] {
                    continue;
                }
                let sp = spans[idx];
                let ops = &words[sp.start + 1..sp.start + sp.words];
                match sp.op {
                    OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => {}
                    OP_LOAD if ops.len() >= 3 => {
                        let (ty, res, ptr) = (ops[0], ops[1], ops[2]);
                        let pu = ptr as usize;
                        if pu < meta.bound
                            && var_dense[pu] != u32::MAX
                            && (res as usize) < meta.bound
                            && !meta.decorated[res as usize]
                        {
                            let k = var_dense[pu] as usize;
                            let val = cur[k];
                            if val != BOT && val != TOP {
                                let rval = resolve(alias, val);
                                if meta.res_type.get(rval as usize).copied().unwrap_or(0) == ty {
                                    alias[res as usize] = rval;
                                    dead[idx] = true;
                                    stats.fwd_loads += 1;
                                    changed = true;
                                    continue;
                                }
                            }
                            cur[k] = res;
                            last_store[k] = usize::MAX;
                        }
                    }
                    OP_STORE if ops.len() >= 2 => {
                        let pu = ops[0] as usize;
                        if pu < meta.bound && var_dense[pu] != u32::MAX {
                            let k = var_dense[pu] as usize;
                            let rhs = resolve(alias, ops[1]);
                            let held = if cur[k] != BOT && cur[k] != TOP {
                                resolve(alias, cur[k])
                            } else {
                                cur[k]
                            };
                            if held == rhs && rhs != BOT && rhs != TOP {
                                dead[idx] = true;
                                stats.red_stores += 1;
                                changed = true;
                                continue;
                            }
                            if last_store[k] != usize::MAX {
                                dead[last_store[k]] = true;
                                stats.dead_stores += 1;
                                changed = true;
                            }
                            last_store[k] = idx;
                            cur[k] = rhs;
                        }
                    }
                    _ => {}
                }
            }
        }

        if changed {
            for idx in fs..=fe {
                if dead[idx] {
                    continue;
                }
                let sp = spans[idx];
                let ops = &mut words[sp.start + 1..sp.start + sp.words];
                rewrite_uses_sw(sp.op, ops, |id| {
                    let i = id as usize;
                    if i < alias.len() && alias[i] != 0 { resolve(alias, id) } else { id }
                });
            }
        }
        let dce_chg = dce_and_dse(
            meta, simple_var, is_fn_var, allow_dse, &blocks, &succ, &preds, &rpo, var_dense, nv,
            fs, fe, spans, words, dead, def_inst, use_count, load_count, dse_t, stats,
        );
        if !changed && !dce_chg {
            break;
        }
    }
    for v in vars {
        var_dense[v as usize] = u32::MAX;
    }
}

#[allow(clippy::too_many_arguments)]
fn in_state(
    b: usize,
    entry_init: &[u32],
    preds: &[usize],
    visited: &[bool],
    state_out: &[u32],
    def_blk: &[usize],
    tin: &[u32],
    tout: &[u32],
    cur: &mut [u32],
) {
    if b == 0 {
        cur.copy_from_slice(entry_init);
        return;
    }
    let nv = cur.len();
    cur.fill(TOP);
    for &p in preds {
        if !visited[p] {
            continue;
        }
        let off = p * nv;
        for k in 0..nv {
            let pv = state_out[off + k];
            if pv == BOT {
                cur[k] = BOT;
            } else if cur[k] == TOP {
                cur[k] = pv;
            } else if cur[k] != pv {
                cur[k] = BOT;
            }
        }
    }
    for v in cur.iter_mut() {
        if *v == TOP {
            *v = BOT;
        } else if *v != BOT {
            let db = def_blk.get(*v as usize).copied().unwrap_or(usize::MAX);
            if db != usize::MAX && (db == b || !dominates(tin, tout, db, b)) {
                *v = BOT;
            }
        }
    }
}
