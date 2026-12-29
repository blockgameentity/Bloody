//! Dominator-tree pure value numbering (GVN/CSE) with `NoContraction`
//! transfer and loop-depth-safe pure-op / read-only-load code sinking for
//! [`super::hair_v2`].

use victory_spirv::det::{HashMap, HashSet};

use super::ir::{
    Cfg, FuncIr, GLSL_CEIL, GLSL_COS, GLSL_EXP2, GLSL_FABS, GLSL_FLOOR, GLSL_FMA, GLSL_FRACT,
    GLSL_LOG2, GLSL_NMAX, GLSL_NMIN, GLSL_ROUND_EVEN, GLSL_RSQRT, GLSL_SIN, GLSL_SMAX, GLSL_SMIN,
    GLSL_SQRT, GLSL_TRUNC, GLSL_UMAX, GLSL_UMIN, ModuleIr, OP_BITWISE_AND, OP_BITWISE_OR,
    OP_BITWISE_XOR, OP_CONVERT_UTOPTR, OP_EXT_INST, OP_FADD, OP_FDIV, OP_FMUL, OP_FORD_EQ,
    OP_FORD_NE, OP_FUNORD_EQ, OP_FUNORD_NE, OP_IADD, OP_IEQUAL, OP_IMUL, OP_INOT_EQUAL, OP_LOAD,
    OP_LOGICAL_AND, OP_LOGICAL_OR, OP_PHI, after_phis, before_term, def_id, inst_op,
    is_pure_op, is_write_or_barrier, prune_dead_pure, remap_func, visit_operands,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GvnStats {
    pub(crate) merged: usize,
    pub(crate) sunk_pure: usize,
    pub(crate) sunk_loads: usize,
}

impl GvnStats {
    pub(crate) fn any(self) -> bool {
        self.merged > 0 || self.sunk_pure > 0 || self.sunk_loads > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.merged += o.merged;
        self.sunk_pure += o.sunk_pure;
        self.sunk_loads += o.sunk_loads;
    }
}

/// `sink_mode`: 0 = off, 1 = read-only PSB loads + expensive ops (`FDiv/Sqrt/RSqrt/Sin/Cos/Exp2/Log2`),
/// 2 = all pure ops + read-only PSB loads.
pub(super) fn run(m: &mut ModuleIr, cross_block: bool, sink_mode: u8) -> GvnStats {
    let mut stats = GvnStats::default();
    let glsl_ext = m.glsl_ext;
    let mut nc_transfers: Vec<(u32, u32)> = Vec::new();

    for f in &mut m.funcs {
        let cfg = Cfg::build(f);
        stats.merged += run_gvn_func(f, &cfg, glsl_ext, cross_block, &mut nc_transfers);
        if sink_mode > 0 {
            let (sp, sl) = sink_func(f, &cfg, glsl_ext, sink_mode == 2, true);
            stats.sunk_pure += sp;
            stats.sunk_loads += sl;
        }
        prune_dead_pure(f);
    }
    for (from, to) in nc_transfers {
        m.transfer_nc(from, to);
    }
    stats
}

fn path_has_write(f: &FuncIr, cfg: &Cfg, from_bi: usize, from_ii: usize, to_bi: usize, to_pos: usize) -> bool {
    if f.blocks[from_bi].insts[from_ii + 1..].iter().any(|i| is_write_or_barrier(inst_op(i))) {
        return true;
    }
    if f.blocks[to_bi].insts[..to_pos].iter().any(|i| is_write_or_barrier(inst_op(i))) {
        return true;
    }
    // Check all blocks reachable from `from_bi` that can reach `to_bi` without entering/leaving loops.
    let mut fwd = HashSet::default();
    let mut work: Vec<usize> = cfg.succs[from_bi].clone();
    while let Some(u) = work.pop() {
        if u == to_bi || !fwd.insert(u) {
            continue;
        }
        for &s in &cfg.succs[u] {
            if s != to_bi && cfg.rpo_idx[s] != usize::MAX && !fwd.contains(&s) {
                work.push(s);
            }
        }
    }
    if fwd.is_empty() {
        return false;
    }
    // Backward from `to_bi` restricted to `fwd`.
    let mut work_b: Vec<usize> = cfg.preds[to_bi].iter().copied().filter(|p| fwd.contains(p)).collect();
    let mut seen_b = HashSet::default();
    while let Some(u) = work_b.pop() {
        if !seen_b.insert(u) {
            continue;
        }
        if f.blocks[u].insts.iter().any(|i| is_write_or_barrier(inst_op(i))) {
            return true;
        }
        for &p in &cfg.preds[u] {
            if fwd.contains(&p) && !seen_b.contains(&p) {
                work_b.push(p);
            }
        }
    }
    false
}

fn canon_key(inst: &[u32], glsl_ext: u32) -> Option<Vec<u32>> {
    let op = inst_op(inst);
    if !is_pure_op(op) || inst.len() < 3 {
        return None;
    }
    if op == OP_EXT_INST {
        if inst.len() < 5 || inst[3] != glsl_ext {
            return None;
        }
        let ext_op = inst[4];
        // Only known pure GLSL.std.450 ops.
        if !matches!(
            ext_op,
            GLSL_ROUND_EVEN
                | GLSL_TRUNC
                | GLSL_FABS
                | GLSL_FLOOR
                | GLSL_CEIL
                | GLSL_FRACT
                | GLSL_SIN
                | GLSL_COS
                | GLSL_EXP2
                | GLSL_LOG2
                | GLSL_SQRT
                | GLSL_RSQRT
                | GLSL_UMIN
                | GLSL_SMIN
                | GLSL_UMAX
                | GLSL_SMAX
                | GLSL_FMA
                | GLSL_NMIN
                | GLSL_NMAX
                | 62 // UnpackHalf2x16
                | 58 // PackHalf2x16
        ) {
            return None;
        }
        let mut key = Vec::with_capacity(inst.len());
        key.push(op);
        key.push(inst[1]); // result type
        key.extend_from_slice(&inst[3..]);
        if ext_op == GLSL_FMA && key.len() == 7 {
            if key[4] > key[5] {
                key.swap(4, 5);
            }
        } else if matches!(
            ext_op,
            GLSL_UMIN | GLSL_SMIN | GLSL_UMAX | GLSL_SMAX | GLSL_NMIN | GLSL_NMAX
        ) && key.len() == 6
            && key[4] > key[5]
        {
            key.swap(4, 5);
        }
        return Some(key);
    }
    let mut key = Vec::with_capacity(inst.len());
    key.push(op);
    key.push(inst[1]); // result type
    key.extend_from_slice(&inst[3..]);
    if matches!(
        op,
        OP_IADD
            | OP_IMUL
            | OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_LOGICAL_AND
            | OP_LOGICAL_OR
            | OP_IEQUAL
            | OP_INOT_EQUAL
            | OP_FADD
            | OP_FMUL
            | OP_FORD_EQ
            | OP_FORD_NE
            | OP_FUNORD_EQ
            | OP_FUNORD_NE
    ) && key.len() == 4
        && key[2] > key[3]
    {
        key.swap(2, 3);
    }
    Some(key)
}

fn run_gvn_func(
    f: &mut FuncIr,
    cfg: &Cfg,
    glsl_ext: u32,
    cross_block: bool,
    nc_transfers: &mut Vec<(u32, u32)>,
) -> usize {
    if f.blocks.is_empty() {
        return 0;
    }
    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut drop_inst: Vec<HashSet<usize>> = vec![HashSet::default(); f.blocks.len()];
    let mut table: HashMap<Vec<u32>, u32> = HashMap::default();
    let mut merged = 0usize;

    let mut visit_stack: Vec<(usize, bool, Vec<Vec<u32>>)> = vec![(0, false, Vec::new())];
    while let Some((bi, exiting, mut pushed)) = visit_stack.pop() {
        if exiting {
            if cross_block {
                for k in pushed {
                    table.remove(&k);
                }
            }
            continue;
        }
        if !cross_block {
            table.clear();
        }
        for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
            if let Some(key) = canon_key(inst, glsl_ext) {
                let id = inst[2];
                if let Some(&prev) = table.get(&key) {
                    remap.insert(id, prev);
                    nc_transfers.push((id, prev));
                    drop_inst[bi].insert(ii);
                    merged += 1;
                } else {
                    table.insert(key.clone(), id);
                    pushed.push(key);
                }
            }
        }
        if cross_block {
            visit_stack.push((bi, true, pushed));
            for &c in cfg.dom_children[bi].iter().rev() {
                visit_stack.push((c, false, Vec::new()));
            }
        } else {
            for &c in cfg.dom_children[bi].iter().rev() {
                visit_stack.push((c, false, Vec::new()));
            }
        }
    }
    if merged > 0 {
        for (bi, b) in f.blocks.iter_mut().enumerate() {
            if !drop_inst[bi].is_empty() {
                let mut ii = 0usize;
                b.insts.retain(|_| {
                    let keep = !drop_inst[bi].contains(&ii);
                    ii += 1;
                    keep
                });
            }
        }
        remap_func(f, &remap);
    }
    merged
}

fn is_expensive_sink(inst: &[u32], glsl_ext: u32) -> bool {
    match inst_op(inst) {
        OP_FDIV => true,
        OP_EXT_INST if inst.len() >= 5 && inst[3] == glsl_ext => {
            matches!(inst[4], GLSL_SQRT | GLSL_RSQRT | GLSL_SIN | GLSL_COS | GLSL_EXP2 | GLSL_LOG2)
        }
        _ => false,
    }
}

/// Sinks pure instructions (and optionally read-only PSB loads when the entire
/// shader has zero stores/atomics/barriers) to the LCA of their uses whenever
/// that strictly decreases execution frequency (dominates strictly further down)
/// without increasing loop depth.
fn sink_func(
    f: &mut FuncIr,
    cfg: &Cfg,
    glsl_ext: u32,
    sink_ops: bool,
    sink_ro_loads: bool,
) -> (usize, usize) {
    let n = f.blocks.len();
    if n <= 1 {
        return (0, 0);
    }
    let lbl_to_idx: HashMap<u32, usize> =
        f.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let mut sunk_pure = 0usize;
    let mut sunk_loads = 0usize;

    // Up to 16 reverse-RPO passes sink whole producer->consumer chains (breaks on fixed point).
    for _ in 0..16 {
        let mut use_blocks: HashMap<u32, Vec<usize>> = HashMap::default();
        let mut u2p_defs: HashSet<u32> = HashSet::default();
        for (bi, b) in f.blocks.iter().enumerate() {
            if cfg.rpo_idx[bi] == usize::MAX {
                continue;
            }
            for inst in &b.insts {
                let op = inst_op(inst);
                if op == OP_CONVERT_UTOPTR
                    && let Some(d) = def_id(inst)
                {
                    u2p_defs.insert(d);
                }
                if op == OP_PHI {
                    let mut k = 3;
                    while k + 1 < inst.len() {
                        if let Some(&pred_bi) = lbl_to_idx.get(&inst[k + 1]) {
                            use_blocks.entry(inst[k]).or_default().push(pred_bi);
                        }
                        k += 2;
                    }
                } else {
                    visit_operands(inst, op, |u| {
                        use_blocks.entry(u).or_default().push(bi);
                    });
                }
            }
        }
        let mut moves: Vec<(usize, usize, usize, Vec<u32>)> = Vec::new(); // (from_bi, from_ii, to_bi, inst)
        for &bi in cfg.rpo.iter().rev() {
            for (ii, inst) in f.blocks[bi].insts.iter().enumerate().rev() {
                let op = inst_op(inst);
                let is_ro_ld = sink_ro_loads && op == OP_LOAD && inst.len() >= 4 && u2p_defs.contains(&inst[3]);
                let is_pure = is_pure_op(op)
                    && if sink_ops {
                        true
                    } else {
                        is_expensive_sink(inst, glsl_ext)
                    };
                if !is_ro_ld && !is_pure {
                    continue;
                }
                let Some(d) = def_id(inst) else {
                    continue;
                };
                let Some(ublks) = use_blocks.get(&d) else {
                    continue;
                };
                if ublks.is_empty() {
                    continue;
                }
                let mut target = ublks[0];
                for &u in &ublks[1..] {
                    target = cfg.lca(target, u);
                }
                if target == bi || target == usize::MAX {
                    continue;
                }
                if !cfg.dominates(bi, target) {
                    continue;
                }
                // Walk target up while inside a deeper loop than `bi`.
                while target != bi && cfg.loop_depth[target] > cfg.loop_depth[bi] {
                    let p = cfg.idom[target];
                    if p == target || p == usize::MAX {
                        target = bi;
                        break;
                    }
                    target = p;
                }
                if target == bi {
                    continue;
                }
                if is_ro_ld && path_has_write(f, cfg, bi, ii, target, before_term(&f.blocks[target])) {
                    continue;
                }
                moves.push((bi, ii, target, inst.clone()));
                visit_operands(inst, op, |u| {
                    use_blocks.entry(u).or_default().push(target);
                });
                if is_ro_ld {
                    sunk_loads += 1;
                } else {
                    sunk_pure += 1;
                }
            }
        }
        if moves.is_empty() {
            break;
        }
        let mut drop: Vec<HashSet<usize>> = vec![HashSet::default(); n];
        for (from_bi, from_ii, _, _) in &moves {
            drop[*from_bi].insert(*from_ii);
        }
        let mut insert_at: Vec<Vec<Vec<u32>>> = vec![Vec::new(); n];
        for (_, _, to_bi, inst) in moves {
            insert_at[to_bi].push(inst);
        }
        for (bi, b) in f.blocks.iter_mut().enumerate() {
            if !drop[bi].is_empty() {
                let mut ii = 0usize;
                b.insts.retain(|_| {
                    let keep = !drop[bi].contains(&ii);
                    ii += 1;
                    keep
                });
            }
            if !insert_at[bi].is_empty() {
                // Insert each sunk instruction right before its first use in `bi`
                // (or before the terminator if only used in descendants), preserving
                // producer-before-consumer order without inflating peak live ranges.
                for inst in insert_at[bi].drain(..).rev() {
                    let d = def_id(&inst).unwrap_or(0);
                    let bt = before_term(b);
                    let ap = after_phis(b).min(bt);
                    let mut pos = bt;
                    if d != 0 {
                        for (idx, existing) in b.insts.iter().enumerate().take(bt).skip(ap) {
                            let mut used = false;
                            visit_operands(existing, inst_op(existing), |u| {
                                if u == d {
                                    used = true;
                                }
                            });
                            if used {
                                pos = idx;
                                break;
                            }
                        }
                    }
                    b.insts.insert(pos, inst);
                }
            }
        }
    }
    (sunk_pure, sunk_loads)
}
