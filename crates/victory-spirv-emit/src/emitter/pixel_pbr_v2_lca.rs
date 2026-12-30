//! Dominator-tree LCA hoisting for identical pure/immutable expressions
//! across sibling blocks in [`super::pixel_pbr_v2`].
//!
//! Collapses duplicated `NonWritable` / `UniformConstant` loads,
//! `OpConvertUToPtr`, `OpAccessChain`, `OpCompositeExtract`,
//! `OpCompositeConstruct`, `UnpackHalf2x16`, pure ALU/FP ops, and (when
//! `no_global_writes == true`) read-only helper `OpFunctionCall`s (such as
//! `resolve_table_bounds_root` / `resolve_table_view_root`) into the lowest
//! common dominator of all occurrences.
//!
//! Safety guarantees:
//! - Never moves `OpSampledImage`, derivative/implicit-LOD ops, subgroup ops,
//!   atomics, barriers, `OpPhi`, `OpVariable`, or side-effecting ops.
//! - Only hoists `OpLoad` from `UniformConstant` or `NonWritable`
//!   `StorageBuffer` (constant-indexed `OpAccessChain`), or any non-volatile
//!   `StorageBuffer` load when `no_global_writes == true`.
//! - Only hoists `OpFunctionCall` when `no_global_writes == true` and the
//!   callee is in `read_only`.
//! - Moves the original instruction preserving its `res_id`, keeping any
//!   `OpDecorate NoContraction` intact.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::compute_opt::visit_value_uses;
use super::super::guard_spv::{find_functions, to_words};
use super::super::hoist_gate::{Gate, Widths};
use super::alias::AliasInfo;
use super::ir::{
    GLSL_CEIL, GLSL_COS, GLSL_EXP2, GLSL_FABS, GLSL_FLOOR, GLSL_FMA, GLSL_FRACT,
    GLSL_INVERSE_SQRT, GLSL_LOG2, GLSL_NMAX, GLSL_NMIN, GLSL_ROUND_EVEN, GLSL_SIN, GLSL_SMAX,
    GLSL_SMIN, GLSL_SQRT, GLSL_TRUNC, GLSL_UMAX, GLSL_UMIN, GLSL_UNPACK_HALF2X16, ModMeta,
    OP_ACCESS_CHAIN, OP_BITCAST, OP_BITFIELD_S_EXTRACT, OP_BITFIELD_U_EXTRACT, OP_BITWISE_AND,
    OP_BITWISE_OR, OP_BITWISE_XOR, OP_CALL, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT,
    OP_CONVERT_STOF, OP_CONVERT_U_TO_PTR, OP_CONVERT_UTOF, OP_EXT_INST, OP_FADD, OP_FDIV, OP_FMUL,
    OP_FNEGATE, OP_FORD_EQ, OP_FORD_GE, OP_FORD_GT, OP_FORD_LE, OP_FORD_LT, OP_FORD_NE, OP_FSUB,
    OP_IADD, OP_IEQUAL, OP_IMUL, OP_IN_BOUNDS_ACCESS_CHAIN, OP_INOT_EQUAL, OP_IS_NAN, OP_ISUB,
    OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_LOOP_MERGE, OP_NOT, OP_SELECT,
    OP_SELECTION_MERGE, OP_SGREATER_EQUAL, OP_SGREATER_THAN, OP_SHIFT_LEFT_LOGICAL,
    OP_SHIFT_RIGHT_ARITHMETIC, OP_SHIFT_RIGHT_LOGICAL, OP_SLESS_EQUAL, OP_SLESS_THAN,
    OP_S_CONVERT, OP_UGREATER_EQUAL, OP_UGREATER_THAN, OP_ULESS_EQUAL, OP_ULESS_THAN,
    OP_UMUL_EXTENDED, OP_U_CONVERT, OP_VARIABLE, analyze_fns, build_cfg, def_id_of, rebuild_module,
    rewrite_inst, scan_mod_meta, serialize_fn, split_fn,
};

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct LcaStats {
    pub(super) hoisted: usize,
    pub(super) deduped: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LcaMode {
    /// Hoist all pure + immutable loads + ro-calls (when `no_global_writes`).
    Full,
    /// High-leverage only: immutable loads, ro-calls, `ConvertUToPtr`, `AccessChain`,
    /// `Composite*`, `UnpackHalf2x16`.
    HighLeverage,
    /// Ultra-conservative: only immutable loads, ro-calls, and `ConvertUToPtr`.
    LoadsAndCalls,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct LcaKey {
    op: u32,
    ty: u32,
    args: Vec<u32>,
}

fn key_of(
    ins: &[u32],
    meta: &ModMeta,
    alias: &AliasInfo,
    read_only_fns: &HashSet<u32>,
    no_global_writes: bool,
    mode: LcaMode,
) -> Option<(LcaKey, bool)> {
    let op = ins[0] & 0xffff;
    let mut needs_write_check = false;
    let is_high = match op {
        OP_LOAD if ins.len() >= 4 => {
            if ins.get(4).is_some_and(|&f| (f & 1) != 0) {
                return None;
            }
            if alias.imm_ptrs.contains(&ins[3]) {
                true
            } else if alias.psb_ptrs.contains(&ins[3]) {
                needs_write_check = !no_global_writes;
                true
            } else {
                return None;
            }
        }
        OP_CALL if ins.len() >= 4 && read_only_fns.contains(&ins[3]) => {
            needs_write_check = !no_global_writes;
            true
        }
        OP_CONVERT_U_TO_PTR if ins.len() == 4 => true,
        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN
        | OP_COMPOSITE_EXTRACT
        | OP_COMPOSITE_CONSTRUCT
            if mode != LcaMode::LoadsAndCalls && ins.len() >= 4 =>
        {
            true
        }
        OP_EXT_INST
            if mode != LcaMode::LoadsAndCalls
                && meta.glsl_id != 0
                && ins.len() == 6
                && ins[3] == meta.glsl_id
                && ins[4] == GLSL_UNPACK_HALF2X16 =>
        {
            true
        }
        _ => false,
    };
    if is_high {
        let mut args = ins[3..].to_vec();
        if matches!(op, OP_IADD | OP_IMUL) && args.len() == 2 && args[0] > args[1] {
            args.swap(0, 1);
        }
        return Some((LcaKey { op, ty: ins[1], args }, needs_write_check));
    }
    if mode != LcaMode::Full {
        return None;
    }
    let key = match op {
        OP_IADD | OP_IMUL | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR | OP_LOGICAL_AND
        | OP_LOGICAL_OR | OP_IEQUAL | OP_INOT_EQUAL | OP_FORD_EQ | OP_FORD_NE
            if ins.len() == 5 =>
        {
            let (a, b) = if ins[3] <= ins[4] { (ins[3], ins[4]) } else { (ins[4], ins[3]) };
            Some(LcaKey { op, ty: ins[1], args: vec![a, b] })
        }
        OP_ISUB | OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC
        | OP_FMUL | OP_FADD | OP_FSUB | OP_FDIV | OP_UGREATER_EQUAL | OP_ULESS_EQUAL
        | OP_ULESS_THAN | OP_UGREATER_THAN | OP_SGREATER_EQUAL | OP_SLESS_EQUAL
        | OP_SLESS_THAN | OP_SGREATER_THAN | OP_FORD_LT | OP_FORD_LE | OP_FORD_GT | OP_FORD_GE
            if ins.len() == 5 =>
        {
            Some(LcaKey { op, ty: ins[1], args: vec![ins[3], ins[4]] })
        }
        OP_BITFIELD_U_EXTRACT | OP_BITFIELD_S_EXTRACT | OP_UMUL_EXTENDED if ins.len() >= 5 => {
            Some(LcaKey { op, ty: ins[1], args: ins[3..].to_vec() })
        }
        OP_BITCAST | OP_U_CONVERT | OP_S_CONVERT | OP_CONVERT_UTOF | OP_CONVERT_STOF
        | OP_LOGICAL_NOT | OP_NOT | OP_FNEGATE | OP_IS_NAN
            if ins.len() == 4 =>
        {
            Some(LcaKey { op, ty: ins[1], args: vec![ins[3]] })
        }
        OP_SELECT if ins.len() == 6 => {
            Some(LcaKey { op, ty: ins[1], args: vec![ins[3], ins[4], ins[5]] })
        }
        OP_EXT_INST
            if meta.glsl_id != 0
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
                ) =>
        {
            Some(LcaKey { op, ty: ins[1], args: ins[3..].to_vec() })
        }
        _ => None,
    }?;
    Some((key, false))
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, LcaStats)> {
    run_mode(bytes, LcaMode::Full, false, 2, None)
}

/// Runs full LCA hoisting with per-candidate `hoist_gate::Gate::admit` so
/// individual hoists that fit in block live-dword slack succeed even when
/// hoisting all duplicates at once would exceed `max_peak`.
pub(super) fn run_gated(bytes: &[u8], max_peak: u32) -> Option<(Vec<u8>, LcaStats)> {
    run_mode(bytes, LcaMode::Full, false, 2, Some(max_peak))
}

pub(super) fn run_gated_high_leverage(bytes: &[u8], max_peak: u32) -> Option<(Vec<u8>, LcaStats)> {
    run_mode(bytes, LcaMode::HighLeverage, false, 2, Some(max_peak))
}

pub(super) fn run_gated_loads_and_calls(
    bytes: &[u8],
    max_peak: u32,
) -> Option<(Vec<u8>, LcaStats)> {
    run_mode(bytes, LcaMode::LoadsAndCalls, false, 2, Some(max_peak))
}

pub(super) fn run_gated_dominated(bytes: &[u8], max_peak: u32) -> Option<(Vec<u8>, LcaStats)> {
    run_mode(bytes, LcaMode::Full, true, 2, Some(max_peak))
}

pub(super) fn run_high_leverage(bytes: &[u8]) -> Option<(Vec<u8>, LcaStats)> {
    run_mode(bytes, LcaMode::HighLeverage, false, 2, None)
}

pub(super) fn run_loads_and_calls(bytes: &[u8]) -> Option<(Vec<u8>, LcaStats)> {
    run_mode(bytes, LcaMode::LoadsAndCalls, false, 2, None)
}

/// Deduplicates only keys whose LCA is already one of their occurrence blocks
/// (zero hoisting above sibling forks; minimal live-range growth).
pub(super) fn run_dominated_only(bytes: &[u8]) -> Option<(Vec<u8>, LcaStats)> {
    run_mode(bytes, LcaMode::Full, true, 2, None)
}

/// Hoists only `NonWritable`/`UC` loads, `ro-calls`, and pure
/// extracts/constructs/addresses/unpacks with at least 3 occurrences.
pub(super) fn run_high_dups_only(bytes: &[u8]) -> Option<(Vec<u8>, LcaStats)> {
    run_mode(bytes, LcaMode::HighLeverage, false, 3, None)
}

fn run_mode(
    bytes: &[u8],
    mode: LcaMode,
    no_hoist: bool,
    min_occs: usize,
    gate_cap: Option<u32>,
) -> Option<(Vec<u8>, LcaStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let facts = analyze_fns(&w, &insts, &meta);
    let widths = gate_cap.map(|_| Widths::of(&w, &insts));
    let fns = find_functions(&insts);
    let mut stats = LcaStats::default();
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
        let (mut header, mut blocks) = split_fn(&w, &insts, fstart, fend);
        if blocks.len() < 2 {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let _ = &const_ids;
        let mut def_blk: HashMap<u32, usize> = HashMap::default();
        for (bi, b) in blocks.iter().enumerate() {
            for ins in &b.insts {
                if let Some(id) = def_id_of(ins) {
                    def_blk.insert(id, bi);
                }
            }
        }

        let cfg = build_cfg(&blocks);
        let alias = AliasInfo::build(
            &blocks,
            &cfg,
            &meta,
            &facts.read_only,
            facts.no_global_writes,
            &global_sc,
            &global_const_nw,
        );
        let mut gate = widths.as_ref().map(|ws| {
            let views: Vec<_> = blocks
                .iter()
                .map(|b| (b.label, b.insts.iter().map(Vec::as_slice)))
                .collect();
            Gate::new(ws, &views, cfg.preds.clone(), gate_cap)
        });
        // Group occurrences in RPO + instruction order so dependencies hoist in order.
        struct Occ {
            bi: usize,
            ii: usize,
            id: u32,
        }
        let mut order: Vec<LcaKey> = Vec::new();
        let mut groups: HashMap<LcaKey, (bool, Vec<Occ>)> = HashMap::default();
        for &bi in &cfg.rpo {
            if cfg.tin[bi] == 0 {
                continue;
            }
            for (ii, ins) in blocks[bi].insts.iter().enumerate() {
                if let Some((k, needs_wc)) =
                    key_of(ins, &meta, &alias, &facts.read_only, facts.no_global_writes, mode)
                    && let Some(id) = def_id_of(ins)
                {
                    let v = groups.entry(k.clone()).or_insert_with(|| {
                        order.push(k);
                        (needs_wc, Vec::new())
                    });
                    v.0 |= needs_wc;
                    v.1.push(Occ { bi, ii, id });
                }
            }
        }

        // Pressure-aware scheduling when `gate_cap` is active: admit high-leverage
        // descriptor loads / read-only calls / address ops & high fan-in before cheap ALU.
        if let Some(ws) = widths.as_ref() {
            order.sort_by_key(|k| {
                let (_, occs) = &groups[k];
                let tier = match k.op {
                    OP_CALL => 0u8,
                    OP_LOAD => 1,
                    OP_CONVERT_U_TO_PTR | OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => 2,
                    OP_COMPOSITE_EXTRACT | OP_COMPOSITE_CONSTRUCT => 3,
                    _ => 4,
                };
                let wd = ws.word_of(k.ty).max(1);
                let span = occs
                    .iter()
                    .map(|o| o.bi)
                    .max()
                    .unwrap_or(0)
                    .saturating_sub(occs.iter().map(|o| o.bi).min().unwrap_or(0));
                (tier, std::cmp::Reverse(occs.len()), wd, span)
            });
        }

        let mut repl: HashMap<u32, u32> = HashMap::default();
        let mut insert_at: Vec<Vec<Vec<u32>>> = vec![Vec::new(); blocks.len()];
        let mut drop_set: HashSet<(usize, usize)> = HashSet::default();
        let mut fn_changed = false;

        for k in order {
            let (needs_wc, occs) = &groups[&k];
            if occs.len() < min_occs {
                continue;
            }
            // Compute LCA of all reachable occurrences.
            let mut lca = occs[0].bi;
            let mut ok = true;
            for o in &occs[1..] {
                match cfg.lca(lca, o.bi) {
                    Some(x) => lca = x,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            if *needs_wc {
                let site_blks: Vec<usize> = occs.iter().map(|o| o.bi).collect();
                if !alias.can_hoist_read(lca, &site_blks, facts.no_global_writes) {
                    continue;
                }
            }
            // If an occurrence is already in `lca`, keep it in place and only rewrite others.
            let canon_idx = occs.iter().position(|o| o.bi == lca).unwrap_or(0);
            let canon = &occs[canon_idx];
            let mut canon_ins = blocks[canon.bi].insts[canon.ii].clone();
            if !repl.is_empty() {
                rewrite_inst(&mut canon_ins, &repl);
            }
            let need_move = canon.bi != lca;
            if need_move && no_hoist {
                continue;
            }
            if need_move {
                // Verify every value operand dominates `lca`.
                let mut ready = true;
                let op = canon_ins[0] & 0xffff;
                visit_value_uses(op as u16, &canon_ins[1..], |u| {
                    if let Some(&dbi) = def_blk.get(&u)
                        && !cfg.dominates(dbi, lca)
                    {
                        ready = false;
                    }
                });
                if !ready {
                    continue;
                }
            }
            // When `gate_cap` is set, re-check `lca` admission strictly with `need_move`
            // semantics; `HighLeverage`/`LoadsAndCalls` also avoid pulling in wide ALU ops.
            if let Some(g) = gate.as_mut() {
                let mut list: Vec<(usize, usize, u32)> = Vec::with_capacity(occs.len());
                for (idx, o) in occs.iter().enumerate() {
                    if idx == canon_idx || need_move || cfg.dominates(canon.bi, o.bi) {
                        list.push((o.bi, o.ii, o.id));
                    }
                }
                if list.len() < 2 {
                    continue;
                }
                let mut args: Vec<u32> = Vec::new();
                visit_value_uses((canon_ins[0] & 0xffff) as u16, &canon_ins[1..], |u| {
                    args.push(u);
                });
                let keep = (!need_move).then_some(canon.id);
                if !g.admit(lca, keep, &list, &args) {
                    continue;
                }
            }
            if need_move {
                insert_at[lca].push(canon_ins);
                drop_set.insert((canon.bi, canon.ii));
                def_blk.insert(canon.id, lca);
                stats.hoisted += 1;
            }
            for (idx, o) in occs.iter().enumerate() {
                if idx == canon_idx {
                    continue;
                }
                if need_move || cfg.dominates(canon.bi, o.bi) {
                    repl.insert(o.id, canon.id);
                    drop_set.insert((o.bi, o.ii));
                    stats.deduped += 1;
                    fn_changed = true;
                }
            }
            if need_move {
                fn_changed = true;
            }
        }

        if fn_changed {
            for (bi, b) in blocks.iter_mut().enumerate() {
                let mut i = 0;
                b.insts.retain(|_| {
                    let keep = !drop_set.contains(&(bi, i));
                    i += 1;
                    keep
                });
                if !insert_at[bi].is_empty() {
                    let mut at = b.insts.len().saturating_sub(1);
                    if at > 0
                        && matches!(
                            b.insts[at - 1][0] & 0xffff,
                            OP_SELECTION_MERGE | OP_LOOP_MERGE
                        )
                    {
                        at -= 1;
                    }
                    b.insts.splice(at..at, insert_at[bi].drain(..));
                }
            }
            for h in &mut header {
                rewrite_inst(h, &repl);
            }
            for b in &mut blocks {
                for ins in &mut b.insts {
                    rewrite_inst(ins, &repl);
                }
            }
            any_changed = true;
        }
        fn_words.push(serialize_fn(&header, &blocks));
    }

    if !any_changed {
        return None;
    }
    Some((rebuild_module(&w, &insts, meta.first_fn, &fns, &fn_words, meta.next_bound), stats))
}
