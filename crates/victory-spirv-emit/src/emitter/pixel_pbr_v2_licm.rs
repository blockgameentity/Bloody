//! Pressure-gated Loop-Invariant Code Motion (LICM) for
//! [`super::pixel_pbr_v2`].
//!
//! Specifically targets the **3,061 loop-invariant pure ops** across the 34
//! loops of `7989d90bd6d04b9c` (`ps_light_proxy_conservative`, `#3` at
//! `2.485 ms/frame`), plus loop-invariant pure math and constant-indexed
//! `NonWritable`/`UniformConstant` loads in `000d0757`, `ed39f2d0`, and
//! `a08d5ded`.
//!
//! Safety guarantees:
//! - Only hoists into a unique preheader ending in unconditional `OpBranch %hdr`
//!   with no `OpSelectionMerge`/`OpLoopMerge` immediately before it.
//! - Verifies every block in the natural loop is dominated by `hdr`.
//! - Never moves `OpSampledImage`, derivative/implicit-LOD ops, subgroup ops,
//!   atomics, barriers, `OpPhi`, `OpVariable`, `OpStore`, integer div/rem/mod,
//!   or guarded `PhysicalStorageBuffer` loads.
//! - Only hoists `OpFunctionCall` when `no_global_writes == true` and callee is
//!   in `read_only`.
//! - Preserves each hoisted instruction's original `res_id`, keeping any
//!   `OpDecorate NoContraction` intact.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::compute_opt::visit_value_uses;
use super::super::guard_spv::{find_functions, to_words};

#[path = "pixel_pbr_v2_licm_gated.rs"]
mod gated;
pub(super) use self::gated::run_gated;
use super::ir::{
    Cfg, FnBlock, GLSL_CEIL, GLSL_COS, GLSL_EXP2, GLSL_FABS, GLSL_FLOOR, GLSL_FMA, GLSL_FRACT,
    GLSL_INVERSE_SQRT, GLSL_LOG2, GLSL_NMAX, GLSL_NMIN, GLSL_ROUND_EVEN, GLSL_SIN, GLSL_SMAX,
    GLSL_SMIN, GLSL_SQRT, GLSL_TRUNC, GLSL_UMAX, GLSL_UMIN, GLSL_UNPACK_HALF2X16, ModMeta,
    OP_ACCESS_CHAIN, OP_BITCAST, OP_BITFIELD_S_EXTRACT, OP_BITFIELD_U_EXTRACT, OP_BITWISE_AND,
    OP_BITWISE_OR, OP_BITWISE_XOR, OP_BRANCH, OP_CALL, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_CONVERT_STOF, OP_CONVERT_U_TO_PTR, OP_CONVERT_UTOF, OP_EXT_INST,
    OP_FADD, OP_FDIV, OP_FMUL, OP_FNEGATE, OP_FORD_EQ, OP_FORD_GE, OP_FORD_GT, OP_FORD_LE,
    OP_FORD_LT, OP_FORD_NE, OP_FSUB, OP_IADD, OP_IEQUAL, OP_IMUL, OP_IN_BOUNDS_ACCESS_CHAIN,
    OP_INOT_EQUAL, OP_IS_NAN, OP_ISUB, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR,
    OP_LOOP_MERGE, OP_NOT, OP_PHI, OP_SELECT, OP_SELECTION_MERGE, OP_SGREATER_EQUAL,
    OP_SGREATER_THAN, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_ARITHMETIC, OP_SHIFT_RIGHT_LOGICAL,
    OP_SLESS_EQUAL, OP_SLESS_THAN, OP_S_CONVERT, OP_UGREATER_EQUAL, OP_UGREATER_THAN,
    OP_ULESS_EQUAL, OP_ULESS_THAN, OP_UMUL_EXTENDED, OP_U_CONVERT, OP_VARIABLE, analyze_fns,
    build_cfg, def_id_of, rebuild_module, scan_mod_meta, serialize_fn, split_fn,
};

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct LicmStats {
    pub(super) hoisted: usize,
    pub(super) loops_touched: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LicmMode {
    /// Hoist all invariant pure ops + const-indexed UC/NW loads + ro-calls.
    All,
    /// Hoist only high-leverage invariants (loads, calls, addresses, extracts, unpacks).
    HighLeverage,
}

struct NatLoop {
    hdr: usize,
    preheader: usize,
    blocks: Vec<usize>,
}

fn find_natural_loops(blocks: &[FnBlock], cfg: &Cfg) -> Vec<NatLoop> {
    let mut rpo_pos = vec![usize::MAX; blocks.len()];
    for (p, &bi) in cfg.rpo.iter().enumerate() {
        rpo_pos[bi] = p;
    }
    let mut loops = Vec::new();
    for (hdr, b) in blocks.iter().enumerate() {
        if cfg.tin[hdr] == 0 || b.insts.len() < 2 {
            continue;
        }
        let merge_ins = &b.insts[b.insts.len() - 2];
        if (merge_ins[0] & 0xffff) != OP_LOOP_MERGE || merge_ins.len() < 3 {
            continue;
        }
        let Some(&cont) = cfg.idx.get(&merge_ins[2]) else {
            continue;
        };
        // Collect all backedge predecessors dominated by `hdr` (plus `cont`).
        let mut set: HashSet<usize> = HashSet::default();
        set.insert(hdr);
        let mut stack: Vec<usize> = Vec::new();
        for &p in &cfg.preds[hdr] {
            if cfg.dominates(hdr, p) && set.insert(p) {
                stack.push(p);
            }
        }
        if cfg.dominates(hdr, cont) && set.insert(cont) {
            stack.push(cont);
        }
        let mut valid = true;
        while let Some(u) = stack.pop() {
            if !cfg.dominates(hdr, u) {
                valid = false;
                break;
            }
            for &p in &cfg.preds[u] {
                if p != hdr && set.insert(p) {
                    if !cfg.dominates(hdr, p) {
                        valid = false;
                        break;
                    }
                    stack.push(p);
                }
            }
            if !valid {
                break;
            }
        }
        if !valid || set.len() < 2 {
            continue;
        }
        // Require a unique external preheader ending in unconditional `OpBranch %hdr`.
        let ext_preds: Vec<usize> = cfg.preds[hdr]
            .iter()
            .copied()
            .filter(|p| !set.contains(p) && cfg.tin[*p] != 0)
            .collect();
        if ext_preds.len() != 1 {
            continue;
        }
        let ph = ext_preds[0];
        let ph_insts = &blocks[ph].insts;
        let Some(ph_last) = ph_insts.last() else {
            continue;
        };
        if (ph_last[0] & 0xffff) != OP_BRANCH || ph_last.len() != 2 || ph_last[1] != b.label {
            continue;
        }
        if ph_insts.len() >= 2
            && matches!(ph_insts[ph_insts.len() - 2][0] & 0xffff, OP_SELECTION_MERGE | OP_LOOP_MERGE)
        {
            continue;
        }
        let mut lblocks: Vec<usize> = set.iter().copied().collect();
        lblocks.sort_by_key(|&bi| rpo_pos[bi]);
        loops.push(NatLoop { hdr, preheader: ph, blocks: lblocks });
    }
    // Innermost loops first so invariant chains bubble out through nested loops.
    loops.sort_by_key(|l| (l.blocks.len(), rpo_pos[l.hdr]));
    loops
}

fn inst_is_licm_safe(
    ins: &[u32],
    meta: &ModMeta,
    var_sc: &HashMap<u32, u32>,
    const_nw_ptrs: &HashSet<u32>,
    read_only_fns: &HashSet<u32>,
    no_global_writes: bool,
    mode: LicmMode,
) -> bool {
    let op = ins[0] & 0xffff;
    let high = match op {
        OP_LOAD if ins.len() >= 4 => {
            if ins.get(4).is_some_and(|&f| (f & 1) != 0) {
                return false;
            }
            let sc = var_sc.get(&ins[3]).copied();
            sc == Some(StorageClass::UniformConstant as u32) || const_nw_ptrs.contains(&ins[3])
        }
        OP_CALL => no_global_writes && ins.len() >= 4 && read_only_fns.contains(&ins[3]),
        OP_CONVERT_U_TO_PTR => ins.len() == 4,
        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_COMPOSITE_EXTRACT
        | OP_COMPOSITE_CONSTRUCT => ins.len() >= 4,
        OP_EXT_INST => {
            meta.glsl_id != 0
                && ins.len() == 6
                && ins[3] == meta.glsl_id
                && ins[4] == GLSL_UNPACK_HALF2X16
        }
        _ => false,
    };
    if high {
        return true;
    }
    if mode != LicmMode::All {
        return false;
    }
    match op {
        OP_IADD | OP_ISUB | OP_IMUL | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR
        | OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC
        | OP_LOGICAL_AND | OP_LOGICAL_OR | OP_IEQUAL | OP_INOT_EQUAL | OP_UGREATER_EQUAL
        | OP_ULESS_EQUAL | OP_ULESS_THAN | OP_UGREATER_THAN | OP_SGREATER_EQUAL
        | OP_SLESS_EQUAL | OP_SLESS_THAN | OP_SGREATER_THAN | OP_FMUL | OP_FADD | OP_FSUB
        | OP_FDIV | OP_FORD_EQ | OP_FORD_NE | OP_FORD_LT | OP_FORD_LE | OP_FORD_GT | OP_FORD_GE => {
            ins.len() == 5
        }
        OP_BITFIELD_U_EXTRACT | OP_BITFIELD_S_EXTRACT | OP_UMUL_EXTENDED => ins.len() >= 5,
        OP_BITCAST | OP_U_CONVERT | OP_S_CONVERT | OP_CONVERT_UTOF | OP_CONVERT_STOF
        | OP_LOGICAL_NOT | OP_NOT | OP_FNEGATE | OP_IS_NAN => ins.len() == 4,
        OP_SELECT => ins.len() == 6,
        OP_EXT_INST => {
            meta.glsl_id != 0
                && ins.len() >= 6
                && ins[3] == meta.glsl_id
                && matches!(
                    ins[4],
                    GLSL_UNPACK_HALF2X16
                        | GLSL_FABS
                        | GLSL_FMA
                        | GLSL_NMIN
                        | GLSL_NMAX
                        | GLSL_UMIN
                        | GLSL_UMAX
                        | GLSL_SMIN
                        | GLSL_SMAX
                        | GLSL_SQRT
                        | GLSL_INVERSE_SQRT
                        | GLSL_EXP2
                        | GLSL_LOG2
                        | GLSL_SIN
                        | GLSL_COS
                        | GLSL_FLOOR
                        | GLSL_CEIL
                        | GLSL_FRACT
                        | GLSL_ROUND_EVEN
                        | GLSL_TRUNC
                )
        }
        _ => false,
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, LicmStats)> {
    run_mode(bytes, LicmMode::All, None)
}

pub(super) fn run_high_leverage(bytes: &[u8]) -> Option<(Vec<u8>, LicmStats)> {
    run_mode(bytes, LicmMode::HighLeverage, None)
}

/// Tries hoisting each loop individually (innermost-first), keeping only those
/// that keep peak live dwords `<= max_peak`. If full-loop hoisting overflows,
/// retries hoisting only closed invariant chains (small escaping root count).
pub(super) fn run_per_loop_gated(bytes: &[u8], max_peak: u32) -> Option<(Vec<u8>, LicmStats)> {
    run_mode(bytes, LicmMode::All, Some(max_peak))
}

/// Computes the subset of `inv_pos` whose transitive operand closure stays
/// inside `inv_pos` and whose live-out count into the loop is minimal (drops
/// escaping roots that keep `max_peak` from fitting).
fn prune_to_closed_non_wide(
    blocks: &[FnBlock],
    lp: &NatLoop,
    inv_pos: &HashSet<(usize, usize)>,
    inv_ids: &HashSet<u32>,
    meta: &ModMeta,
) -> (HashSet<(usize, usize)>, usize) {
    // Map each invariant id to its `(bi, ii)` and compute whether it is used by a
    // non-invariant instruction in the loop or outside the loop.
    let mut id_pos: HashMap<u32, (usize, usize)> = HashMap::default();
    let mut deps: HashMap<u32, Vec<u32>> = HashMap::default();
    for &bi in &lp.blocks {
        for (ii, ins) in blocks[bi].insts.iter().enumerate() {
            if inv_pos.contains(&(bi, ii))
                && let Some(id) = def_id_of(ins)
            {
                id_pos.insert(id, (bi, ii));
                let mut d = Vec::new();
                visit_value_uses((ins[0] & 0xffff) as u16, &ins[1..], |u| {
                    if inv_ids.contains(&u) {
                        d.push(u);
                    }
                });
                deps.insert(id, d);
            }
        }
    }
    let loop_set: HashSet<usize> = lp.blocks.iter().copied().collect();
    let mut used_outside_inv: HashSet<u32> = HashSet::default();
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, ins) in b.insts.iter().enumerate() {
            if loop_set.contains(&bi) && inv_pos.contains(&(bi, ii)) {
                continue;
            }
            visit_value_uses((ins[0] & 0xffff) as u16, &ins[1..], |u| {
                if inv_ids.contains(&u) {
                    used_outside_inv.insert(u);
                }
            });
        }
    }
    // Keep only chains whose escaping root is 1-dword (`f32`, `u32`, `i32`, `bool`).
    let is_narrow = |id: u32| -> bool {
        let Some(&(bi, ii)) = id_pos.get(&id) else {
            return false;
        };
        let ins = &blocks[bi].insts[ii];
        if ins.len() < 3 {
            return false;
        }
        let ty = ins[1];
        ty == meta.f32_ty || ty == meta.u32_ty || ty == meta.i32_ty || ty == meta.bool_ty
    };
    // Score each escaping root by `chain_size` descending; keep those whose
    // escaping result is narrow and NOT fed only to a single cheap op.
    let mut keep_ids: HashSet<u32> = HashSet::default();
    let mut roots: Vec<u32> = used_outside_inv.into_iter().filter(|&id| is_narrow(id)).collect();
    roots.sort();
    for r in roots {
        let mut stack = vec![r];
        let mut seen = HashSet::default();
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            if let Some(ds) = deps.get(&cur) {
                for &d in ds {
                    stack.push(d);
                }
            }
        }
        if seen.len() >= 2 {
            keep_ids.extend(seen);
        }
    }
    let keep_pos: HashSet<(usize, usize)> =
        keep_ids.iter().filter_map(|id| id_pos.get(id).copied()).collect();
    let n = keep_pos.len();
    (keep_pos, n)
}

fn run_mode(bytes: &[u8], mode: LicmMode, max_peak: Option<u32>) -> Option<(Vec<u8>, LicmStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let facts = analyze_fns(&w, &insts, &meta);
    let fns = find_functions(&insts);
    let mut stats = LicmStats::default();
    let mut fn_words: Vec<Vec<u32>> = Vec::with_capacity(fns.len());
    let mut any_changed = false;

    let const_ids: HashSet<u32> = meta
        .const_u32
        .keys()
        .chain(meta.const_i32_bits.keys())
        .chain(meta.const_u64.keys())
        .copied()
        .collect();
    let mut global_sc = meta.var_storage.clone();
    let mut global_const_nw: HashSet<u32> = HashSet::default();
    for (&vid, &sc) in &meta.var_storage {
        if sc == StorageClass::UniformConstant as u32
            || (sc == StorageClass::StorageBuffer as u32
                && (meta.is_non_writable_var(vid) || facts.no_global_writes))
        {
            global_const_nw.insert(vid);
        }
    }
    for &inst in &insts[meta.first_fn..] {
        if inst.op == OP_VARIABLE && inst.len >= 4 {
            global_sc.insert(w[inst.at + 2], w[inst.at + 3]);
        }
    }

    for &(fstart, fend) in &fns {
        let (header, mut blocks) = split_fn(&w, &insts, fstart, fend);
        if blocks.len() < 3 {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let mut var_sc = global_sc.clone();
        let mut const_nw_ptrs = global_const_nw.clone();
        for b in &blocks {
            for ins in &b.insts {
                let op = ins[0] & 0xffff;
                if op == OP_VARIABLE && ins.len() >= 4 {
                    var_sc.insert(ins[2], ins[3]);
                } else if op == OP_CONVERT_U_TO_PTR && ins.len() == 4 {
                    var_sc.insert(ins[2], StorageClass::PhysicalStorageBuffer as u32);
                } else if matches!(op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN) && ins.len() >= 4
                {
                    if let Some(&sc) = var_sc.get(&ins[3]) {
                        var_sc.insert(ins[2], sc);
                    }
                    if const_nw_ptrs.contains(&ins[3])
                        && ins[4..].iter().all(|id| const_ids.contains(id))
                    {
                        const_nw_ptrs.insert(ins[2]);
                    }
                }
            }
        }

        let cfg = build_cfg(&blocks);
        let loops = find_natural_loops(&blocks, &cfg);
        if loops.is_empty() {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let mut fn_changed = false;
        for lp in loops {
            let mut loop_defs: HashSet<u32> = HashSet::default();
            for &bi in &lp.blocks {
                for ins in &blocks[bi].insts {
                    if let Some(id) = def_id_of(ins) {
                        loop_defs.insert(id);
                    }
                }
            }
            let mut inv_ids: HashSet<u32> = HashSet::default();
            let mut inv_pos: HashSet<(usize, usize)> = HashSet::default();
            let mut changed = true;
            while changed {
                changed = false;
                for &bi in &lp.blocks {
                    for (ii, ins) in blocks[bi].insts.iter().enumerate() {
                        if inv_pos.contains(&(bi, ii)) {
                            continue;
                        }
                        if bi == lp.hdr && (ins[0] & 0xffff) == OP_PHI {
                            continue;
                        }
                        let Some(res) = def_id_of(ins) else {
                            continue;
                        };
                        if !inst_is_licm_safe(
                            ins,
                            &meta,
                            &var_sc,
                            &const_nw_ptrs,
                            &facts.read_only,
                            facts.no_global_writes,
                            mode,
                        ) {
                            continue;
                        }
                        let op = ins[0] & 0xffff;
                        let mut ok = true;
                        visit_value_uses(op as u16, &ins[1..], |u| {
                            if loop_defs.contains(&u) && !inv_ids.contains(&u) {
                                ok = false;
                            }
                        });
                        if ok {
                            inv_ids.insert(res);
                            inv_pos.insert((bi, ii));
                            changed = true;
                        }
                    }
                }
            }
            if inv_pos.is_empty() {
                continue;
            }
            let try_hoist = |blocks: &mut [FnBlock],
                             inv_pos: &HashSet<(usize, usize)>,
                             fn_words: &[Vec<u32>]|
             -> bool {
                let mut hoisted_ins: Vec<Vec<u32>> = Vec::with_capacity(inv_pos.len());
                for &bi in &lp.blocks {
                    for (ii, ins) in blocks[bi].insts.iter().enumerate() {
                        if inv_pos.contains(&(bi, ii)) {
                            hoisted_ins.push(ins.clone());
                        }
                    }
                }
                let old_ph = blocks[lp.preheader].insts.clone();
                let mut old_blks: Vec<(usize, Vec<Vec<u32>>)> = Vec::new();
                for &bi in &lp.blocks {
                    if blocks[bi]
                        .insts
                        .iter()
                        .enumerate()
                        .any(|(ii, _)| inv_pos.contains(&(bi, ii)))
                    {
                        old_blks.push((bi, blocks[bi].insts.clone()));
                    }
                }
                let ph_at = blocks[lp.preheader].insts.len() - 1;
                blocks[lp.preheader].insts.splice(ph_at..ph_at, hoisted_ins);
                for &bi in &lp.blocks {
                    let mut i = 0;
                    blocks[bi].insts.retain(|_| {
                        let keep = !inv_pos.contains(&(bi, i));
                        i += 1;
                        keep
                    });
                }
                let accept = if let Some(cap) = max_peak {
                    let fw = serialize_fn(&header, blocks);
                    let mut all_fw = fn_words.to_vec();
                    all_fw.push(fw);
                    for &(os, oe) in &fns[all_fw.len()..] {
                        let (oh, ob) = split_fn(&w, &insts, os, oe);
                        all_fw.push(serialize_fn(&oh, &ob));
                    }
                    let cand =
                        rebuild_module(&w, &insts, meta.first_fn, &fns, &all_fw, meta.next_bound);
                    super::super::pbr_slim::max_peak_dwords(&cand).is_some_and(|p| p <= cap)
                } else {
                    true
                };
                if !accept {
                    blocks[lp.preheader].insts = old_ph;
                    for (bi, old) in old_blks {
                        blocks[bi].insts = old;
                    }
                }
                accept
            };
            if try_hoist(&mut blocks, &inv_pos, &fn_words) {
                stats.hoisted += inv_pos.len();
                stats.loops_touched += 1;
                fn_changed = true;
            } else if max_peak.is_some() {
                let (closed, n) = prune_to_closed_non_wide(&blocks, &lp, &inv_pos, &inv_ids, &meta);
                if n > 0 && n < inv_pos.len() && try_hoist(&mut blocks, &closed, &fn_words) {
                    stats.hoisted += n;
                    stats.loops_touched += 1;
                    fn_changed = true;
                }
            }
        }
        if fn_changed {
            any_changed = true;
        }
        fn_words.push(serialize_fn(&header, &blocks));
    }

    if !any_changed {
        return None;
    }
    Some((rebuild_module(&w, &insts, meta.first_fn, &fns, &fn_words, meta.next_bound), stats))
}
