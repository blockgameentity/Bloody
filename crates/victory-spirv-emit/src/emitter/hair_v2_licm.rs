//! Sound Loop-Invariant Code Motion (LICM) for pure scalar/vector ops inside
//! structured loops with a unique preheader for [`super::hair_v2`].
//!
//! Only hoists pure, non-trapping ops whose operands are all constants or
//! defined strictly outside the loop. Leaves `OpLoad`, `OpStore`, atomics,
//! barriers, calls, and expensive partial-branch ops (`FDiv`/transcendentals)
//! in place to preserve zero-divergence cost and strict soundness.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::ir::{
    Cfg, FuncIr, GLSL_FABS, GLSL_NMAX, GLSL_NMIN, GLSL_SMAX, GLSL_SMIN, GLSL_UMAX, GLSL_UMIN,
    OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_CONVERT_STOF, OP_CONVERT_UTOF,
    OP_EXT_INST, OP_FADD, OP_FMUL, OP_FNEGATE, OP_FORD_EQ, OP_FORD_GE,
    OP_FORD_GT, OP_FORD_LE, OP_FORD_LT, OP_FORD_NE, OP_FSUB, OP_IADD, OP_IEQUAL, OP_IMUL,
    OP_INOT_EQUAL, OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_LOOP_MERGE,
    OP_SELECT, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, before_term, def_id, inst_op,
    visit_operands,
};

pub(super) fn run(f: &mut FuncIr, glsl_ext: u32, const_ids: &HashSet<u32>) -> usize {
    run_with_limit(f, glsl_ext, const_ids, usize::MAX)
}

pub(super) fn run_with_limit(
    f: &mut FuncIr,
    glsl_ext: u32,
    const_ids: &HashSet<u32>,
    limit: usize,
) -> usize {
    let n = f.blocks.len();
    if n <= 2 || limit == 0 {
        return 0;
    }
    let cfg = Cfg::build(f);
    let mut total = 0usize;
    let mut all_def_loc: HashMap<u32, usize> = HashMap::default();
    for (bi, b) in f.blocks.iter().enumerate() {
        for inst in &b.insts {
            if let Some(d) = def_id(inst) {
                all_def_loc.insert(d, bi);
            }
        }
    }

    // Collect candidate natural loops with a unique preheader.
    let mut loops: Vec<(usize, usize, HashSet<usize>)> = Vec::new();
    for h in 0..n {
        if cfg.rpo_idx[h] == usize::MAX {
            continue;
        }
        let has_merge = f.blocks[h].insts.iter().any(|i| inst_op(i) == OP_LOOP_MERGE);
        if !has_merge {
            continue;
        }
        let mut outside = Vec::new();
        let mut latches = Vec::new();
        for &p in &cfg.preds[h] {
            if cfg.rpo_idx[p] == usize::MAX {
                continue;
            }
            if cfg.dominates(h, p) {
                latches.push(p);
            } else {
                outside.push(p);
            }
        }
        if outside.len() != 1 || latches.is_empty() {
            continue;
        }
        let pre = outside[0];
        if !cfg.dominates(pre, h) {
            continue;
        }
        // Build natural loop body blocks.
        let mut body = HashSet::default();
        body.insert(h);
        let mut work = latches;
        while let Some(u) = work.pop() {
            if body.insert(u) {
                for &p in &cfg.preds[u] {
                    if cfg.rpo_idx[p] != usize::MAX && !body.contains(&p) {
                        work.push(p);
                    }
                }
            }
        }
        loops.push((h, pre, body));
    }

    // Hoist innermost loops first (largest loop depth).
    loops.sort_by_key(|&(h, _, _)| std::cmp::Reverse(cfg.loop_depth[h]));

    for (h, pre, body) in loops {
        if total >= limit {
            break;
        }
        let header_depth = cfg.loop_depth[h];
        let mut in_defs: HashSet<u32> = HashSet::default();
        for &bi in &body {
            for inst in &f.blocks[bi].insts {
                if let Some(d) = def_id(inst) {
                    in_defs.insert(d);
                }
            }
        }
        let mut hoisted_ids: HashSet<u32> = HashSet::default();
        let mut moved: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        let mut drop_set: HashSet<(usize, usize)> = HashSet::default();

        // Walk blocks in RPO so producers are hoisted before consumers.
        let loop_rpo: Vec<usize> = cfg
            .rpo
            .iter()
            .copied()
            .filter(|b| body.contains(b) && cfg.loop_depth[*b] == header_depth)
            .collect();
        if loop_rpo.is_empty() {
            continue;
        }
        // Keep iterating until fixed point (capped at 4 passes).
        for _ in 0..4 {
            let mut round = 0usize;
            for &bi in &loop_rpo {
                for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
                    if total + moved.len() >= limit {
                        break;
                    }
                    if drop_set.contains(&(bi, ii)) {
                        continue;
                    }
                    let op = inst_op(inst);
                    if !is_hoistable(inst, op, glsl_ext) {
                        continue;
                    }
                    let Some(d) = def_id(inst) else {
                        continue;
                    };
                    if hoisted_ids.contains(&d) {
                        continue;
                    }
                    let mut all_inv = true;
                    visit_operands(inst, op, |u| {
                        if !all_inv {
                            return;
                        }
                        if const_ids.contains(&u) || hoisted_ids.contains(&u) {
                            return;
                        }
                        if in_defs.contains(&u) {
                            all_inv = false;
                            return;
                        }
                        // Ensure any outside def actually dominates `pre`.
                        if let Some(&db) = all_def_loc.get(&u)
                            && !cfg.dominates(db, pre)
                        {
                            all_inv = false;
                        }
                    });
                    if all_inv {
                        hoisted_ids.insert(d);
                        drop_set.insert((bi, ii));
                        moved.push((bi, ii, inst.clone()));
                        round += 1;
                    }
                }
            }
            if round == 0 || total + moved.len() >= limit {
                break;
            }
        }
        if moved.is_empty() {
            continue;
        }
        total += moved.len();
        let mut by_blk: HashMap<usize, HashSet<usize>> = HashMap::default();
        for &(bi, ii, _) in &moved {
            by_blk.entry(bi).or_default().insert(ii);
        }
        for (bi, idxs) in by_blk {
            let mut ii = 0usize;
            f.blocks[bi].insts.retain(|_| {
                let keep = !idxs.contains(&ii);
                ii += 1;
                keep
            });
        }
        let pos = before_term(&f.blocks[pre]);
        let pre_insts = &mut f.blocks[pre].insts;
        for (k, (_, _, inst)) in moved.into_iter().enumerate() {
            pre_insts.insert(pos + k, inst);
        }
    }
    total
}

fn is_hoistable(inst: &[u32], op: u32, glsl_ext: u32) -> bool {
    if inst.len() < 3 {
        return false;
    }
    match op {
        OP_BITCAST
        | OP_CONVERT_UTOF
        | OP_CONVERT_STOF
        | OP_FNEGATE
        | OP_FADD
        | OP_FSUB
        | OP_FMUL
        | OP_IADD
        | OP_ISUB
        | OP_IMUL
        | OP_SHIFT_LEFT_LOGICAL
        | OP_SHIFT_RIGHT_LOGICAL
        | OP_BITWISE_OR
        | OP_BITWISE_XOR
        | OP_BITWISE_AND
        | OP_SELECT
        | OP_LOGICAL_OR
        | OP_LOGICAL_AND
        | OP_LOGICAL_NOT
        | OP_IEQUAL
        | OP_INOT_EQUAL
        | OP_FORD_EQ
        | OP_FORD_NE
        | OP_FORD_LT
        | OP_FORD_GT
        | OP_FORD_LE
        | OP_FORD_GE => true,
        OP_EXT_INST if inst.len() >= 5 && inst[3] == glsl_ext => matches!(
            inst[4],
            GLSL_FABS | GLSL_UMIN | GLSL_SMIN | GLSL_UMAX | GLSL_SMAX | GLSL_NMIN | GLSL_NMAX
        ),
        x if x == Op::UConvert as u32
            || x == Op::SConvert as u32
            || x == Op::ShiftRightArithmetic as u32
            || x == Op::Not as u32
            || x == Op::BitFieldUExtract as u32
            || (Op::UGreaterThan as u32..=Op::SLessThanEqual as u32).contains(&x) =>
        {
            true
        }
        _ => false,
    }
}
