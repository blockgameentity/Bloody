//! Full dominance-frontier SSA construction (`mem2reg`) and DSE for scalar
//! `StorageClass::Function` variables (plus single-function scalar `Private`
//! variables) in [`super::hair_v2`].

use victory_spirv::det::{HashMap, HashSet};

use super::ir::{
    Cfg, FuncIr, ModuleIr, OP_LOAD, OP_PHI, OP_STORE, OP_VARIABLE, SC_FUNCTION, SC_PRIVATE,
    after_phis, enc, inst_op, remap_func,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FnStats {
    pub(crate) promoted_vars: usize,
    pub(crate) promoted_phis: usize,
    pub(crate) removed_loads: usize,
    pub(crate) removed_stores: usize,
    pub(crate) promoted_priv: usize,
}

impl FnStats {
    pub(crate) fn any(self) -> bool {
        self.promoted_vars > 0
            || self.removed_loads > 0
            || self.removed_stores > 0
            || self.promoted_priv > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.promoted_vars += o.promoted_vars;
        self.promoted_phis += o.promoted_phis;
        self.removed_loads += o.removed_loads;
        self.removed_stores += o.removed_stores;
        self.promoted_priv += o.promoted_priv;
    }
}

pub(super) fn run(m: &mut ModuleIr) -> FnStats {
    let mut stats = FnStats::default();
    let single_fn = m.funcs.len() == 1;
    let priv_cands = if single_fn {
        collect_scalar_priv_vars(m)
    } else {
        HashMap::default()
    };
    let mut next_id = m.word_header[3];
    let ptr_info = m.ptr_info.clone();
    let scalar_types = m.scalar_types.clone();
    let mut promoted_priv_ids = Vec::new();
    for f in &mut m.funcs {
        let mut cands = collect_scalar_fn_vars(f, &ptr_info, &scalar_types);
        let priv_keys: HashSet<u32> = priv_cands.keys().copied().collect();
        for (&v, &elem_ty) in &priv_cands {
            cands.insert(v, elem_ty);
        }
        if cands.is_empty() {
            continue;
        }
        let (st, promoted) = promote_func(f, &cands, &priv_keys, &mut next_id);
        stats.add(st);
        for v in promoted {
            if priv_keys.contains(&v) {
                promoted_priv_ids.push(v);
            }
        }
    }
    m.word_header[3] = next_id;
    for v in promoted_priv_ids {
        m.removed_globals.insert(v);
    }
    stats
}

fn collect_scalar_priv_vars(m: &ModuleIr) -> HashMap<u32, u32> {
    let mut cands: HashMap<u32, u32> = HashMap::default();
    for inst in &m.preamble {
        // Only plain uninitialized scalar Private OpVariables (len == 4).
        if inst_op(inst) == OP_VARIABLE
            && inst.len() == 4
            && inst[3] == SC_PRIVATE
            && let Some(&(sc, elem_ty)) = m.ptr_info.get(&inst[1])
            && sc == SC_PRIVATE
            && m.scalar_types.contains(&elem_ty)
        {
            cands.insert(inst[2], elem_ty);
        }
    }
    if cands.is_empty() {
        return cands;
    }
    let mut escaped: HashSet<u32> = HashSet::default();
    for f in &m.funcs {
        check_escapes(f, &cands, &mut escaped);
    }
    cands.retain(|id, _| !escaped.contains(id));
    cands
}

fn collect_scalar_fn_vars(
    f: &FuncIr,
    ptr_info: &HashMap<u32, (u32, u32)>,
    scalar_types: &HashSet<u32>,
) -> HashMap<u32, u32> {
    let mut cands: HashMap<u32, u32> = HashMap::default();
    for b in &f.blocks {
        for inst in &b.insts {
            if inst_op(inst) == OP_VARIABLE
                && inst.len() == 4
                && inst[3] == SC_FUNCTION
                && let Some(&(sc, elem_ty)) = ptr_info.get(&inst[1])
                && sc == SC_FUNCTION
                && scalar_types.contains(&elem_ty)
            {
                cands.insert(inst[2], elem_ty);
            }
        }
    }
    if cands.is_empty() {
        return cands;
    }
    let mut escaped: HashSet<u32> = HashSet::default();
    check_escapes(f, &cands, &mut escaped);
    cands.retain(|id, _| !escaped.contains(id));
    cands
}

fn check_escapes(f: &FuncIr, cands: &HashMap<u32, u32>, escaped: &mut HashSet<u32>) {
    for b in &f.blocks {
        for inst in &b.insts {
            let op = inst_op(inst);
            if op == OP_VARIABLE {
                continue;
            }
            if op == OP_LOAD && inst.len() == 4 && cands.contains_key(&inst[3]) {
                continue;
            }
            if op == OP_STORE && inst.len() == 3 && cands.contains_key(&inst[1]) {
                if cands.contains_key(&inst[2]) {
                    escaped.insert(inst[2]);
                }
                continue;
            }
            for &w in &inst[1..] {
                if cands.contains_key(&w) {
                    escaped.insert(w);
                }
            }
        }
    }
}

fn promote_func(
    f: &mut FuncIr,
    cands: &HashMap<u32, u32>,
    priv_keys: &HashSet<u32>,
    next_id: &mut u32,
) -> (FnStats, Vec<u32>) {
    let mut st = FnStats::default();
    let cfg = Cfg::build(f);
    let n = f.blocks.len();
    if n == 0 {
        return (st, Vec::new());
    }

    // Track per-variable defs and uses across blocks.
    let mut vars: Vec<u32> = cands.keys().copied().collect();
    vars.sort_unstable();
    let mut var_idx: HashMap<u32, usize> = HashMap::default();
    for (i, &v) in vars.iter().enumerate() {
        var_idx.insert(v, i);
    }
    let nv = vars.len();
    let mut def_blocks: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut blk_use: Vec<Vec<bool>> = vec![vec![false; nv]; n];
    let mut blk_def: Vec<Vec<bool>> = vec![vec![false; nv]; n];
    let mut has_unreach_pred = vec![false; n];
    for bi in 0..n {
        if cfg.rpo_idx[bi] == usize::MAX {
            continue;
        }
        for &p in &cfg.preds[bi] {
            if cfg.rpo_idx[p] == usize::MAX {
                has_unreach_pred[bi] = true;
            }
        }
        for inst in &f.blocks[bi].insts {
            let op = inst_op(inst);
            if op == OP_LOAD
                && inst.len() == 4
                && let Some(&vi) = var_idx.get(&inst[3])
                && !blk_def[bi][vi]
            {
                blk_use[bi][vi] = true;
            } else if op == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = var_idx.get(&inst[1])
                && !blk_def[bi][vi]
            {
                blk_def[bi][vi] = true;
                def_blocks[vi].push(bi);
            }
        }
    }

    // Reverse-CFG liveness (pruned SSA phi placement).
    let mut live_in = blk_use.clone();
    let mut live_out = vec![vec![false; nv]; n];
    let mut changed = true;
    while changed {
        changed = false;
        for &bi in cfg.rpo.iter().rev() {
            for &s in &cfg.succs[bi] {
                for vi in 0..nv {
                    if live_in[s][vi] && !live_out[bi][vi] {
                        live_out[bi][vi] = true;
                        changed = true;
                    }
                }
            }
            for vi in 0..nv {
                let want = blk_use[bi][vi] || (live_out[bi][vi] && !blk_def[bi][vi]);
                if want && !live_in[bi][vi] {
                    live_in[bi][vi] = true;
                    changed = true;
                }
            }
        }
    }

    // Compute phi placement blocks per variable; skip any var live-in at entry
    // or requiring a phi at a block with unreachable predecessors.
    let mut phi_blocks: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut promote = vec![true; nv];
    for vi in 0..nv {
        if live_in[0][vi] {
            promote[vi] = false;
            continue;
        }
        let mut added = vec![false; n];
        let mut work = def_blocks[vi].clone();
        let mut in_work = vec![false; n];
        for &b in &work {
            in_work[b] = true;
        }
        while let Some(b) = work.pop() {
            for &d in &cfg.df[b] {
                if !added[d] && live_in[d][vi] {
                    if has_unreach_pred[d] {
                        promote[vi] = false;
                        break;
                    }
                    added[d] = true;
                    phi_blocks[vi].push(d);
                    if !in_work[d] {
                        in_work[d] = true;
                        work.push(d);
                    }
                }
            }
            if !promote[vi] {
                break;
            }
        }
    }

    // Insert placeholder OpPhi nodes at the top of each phi block.
    // Record (block, vi) -> (phi_id, inst_pos).
    let mut phi_at: HashMap<(usize, usize), u32> = HashMap::default();
    let mut block_phis: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
    let mut promoted_vars = Vec::new();
    let mut promoted_set = vec![false; nv];
    for vi in 0..nv {
        if !promote[vi] {
            continue;
        }
        // Only count as promoted if there's at least one def or use, or it's an unused var.
        promoted_set[vi] = true;
        promoted_vars.push(vars[vi]);
        let elem_ty = cands[&vars[vi]];
        let mut pbs = phi_blocks[vi].clone();
        pbs.sort_unstable();
        for b in pbs {
            let pid = *next_id;
            *next_id += 1;
            phi_at.insert((b, vi), pid);
            block_phis[b].push((vi, pid));
            st.promoted_phis += 1;
            let _ = elem_ty;
        }
    }
    if promoted_vars.is_empty() {
        return (st, promoted_vars);
    }

    // Dominator-tree renaming pass with a safety check for missing reaching defs.
    let mut stacks: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut phi_operands: HashMap<(usize, usize), Vec<(u32, u32)>> = HashMap::default();
    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut drop_inst: Vec<HashSet<usize>> = vec![HashSet::default(); n];
    let mut missing_def = vec![false; nv];

    rename_block(
        0,
        f,
        &cfg,
        &var_idx,
        &promoted_set,
        &block_phis,
        &phi_at,
        &mut stacks,
        &mut phi_operands,
        &mut remap,
        &mut drop_inst,
        &mut missing_def,
        &mut st,
    );

    // If any variable hit a read/edge without a reaching def, bail out cleanly on just that var
    // by re-running without it (rare in structured shaders).
    if missing_def.iter().any(|&x| x) {
        let filtered: HashMap<u32, u32> = vars
            .iter()
            .enumerate()
            .filter(|&(i, _)| !missing_def[i] && promoted_set[i])
            .map(|(_, &v)| (v, cands[&v]))
            .collect();
        if filtered.len() == promoted_vars.len() || filtered.is_empty() {
            return (FnStats::default(), Vec::new());
        }
        return promote_func(f, &filtered, priv_keys, next_id);
    }

    // Drop replaced stores/loads and promoted OpVariables FIRST so insertion
    // of OpPhi nodes at the top of blocks never shifts `drop_inst` indices.
    let promoted_id_set: HashSet<u32> = promoted_vars.iter().copied().collect();
    for (bi, b) in f.blocks.iter_mut().enumerate() {
        let mut ii = 0usize;
        b.insts.retain(|inst| {
            let keep = !drop_inst[bi].contains(&ii)
                && !(inst_op(inst) == OP_VARIABLE
                    && inst.len() == 4
                    && promoted_id_set.contains(&inst[2]));
            ii += 1;
            keep
        });
    }

    // Materialize OpPhi instructions at the front of each block.
    for (bi, phis) in block_phis.iter().enumerate() {
        if phis.is_empty() {
            continue;
        }
        let mut new_phis = Vec::with_capacity(phis.len());
        for &(vi, pid) in phis {
            let elem_ty = cands[&vars[vi]];
            let mut ops = Vec::with_capacity(2 + cfg.preds[bi].len() * 2);
            ops.push(elem_ty);
            ops.push(pid);
            let entries = &phi_operands[&(bi, vi)];
            for &(val, pred_lbl) in entries {
                ops.push(val);
                ops.push(pred_lbl);
            }
            new_phis.push(enc(OP_PHI, &ops));
        }
        let pos = after_phis(&f.blocks[bi]);
        let mut rebuilt = Vec::with_capacity(f.blocks[bi].insts.len() + new_phis.len());
        rebuilt.extend_from_slice(&f.blocks[bi].insts[..pos]);
        rebuilt.extend(new_phis);
        rebuilt.extend_from_slice(&f.blocks[bi].insts[pos..]);
        f.blocks[bi].insts = rebuilt;
    }

    remap_func(f, &remap);
    // Prune trivial self/uniform OpPhis created by promotion.
    prune_trivial_phis(f);

    st.promoted_vars = promoted_vars.len();
    st.promoted_priv = promoted_vars.iter().filter(|id| priv_keys.contains(id)).count();
    (st, promoted_vars)
}

#[allow(clippy::too_many_arguments)]
fn rename_block(
    bi: usize,
    f: &FuncIr,
    cfg: &Cfg,
    var_idx: &HashMap<u32, usize>,
    promoted: &[bool],
    block_phis: &[Vec<(usize, u32)>],
    phi_at: &HashMap<(usize, usize), u32>,
    stacks: &mut [Vec<u32>],
    phi_operands: &mut HashMap<(usize, usize), Vec<(u32, u32)>>,
    remap: &mut HashMap<u32, u32>,
    drop_inst: &mut [HashSet<usize>],
    missing_def: &mut [bool],
    st: &mut FnStats,
) {
    let mut pushed: Vec<usize> = Vec::new();
    for &(vi, pid) in &block_phis[bi] {
        stacks[vi].push(pid);
        pushed.push(vi);
    }
    for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
        let op = inst_op(inst);
        if op == OP_STORE
            && inst.len() == 3
            && let Some(&vi) = var_idx.get(&inst[1])
            && promoted[vi]
        {
            let mut val = inst[2];
            while let Some(&n) = remap.get(&val) {
                if n == val {
                    break;
                }
                val = n;
            }
            stacks[vi].push(val);
            pushed.push(vi);
            drop_inst[bi].insert(ii);
            st.removed_stores += 1;
        } else if op == OP_LOAD
            && inst.len() == 4
            && let Some(&vi) = var_idx.get(&inst[3])
            && promoted[vi]
        {
            if let Some(&cur) = stacks[vi].last() {
                remap.insert(inst[2], cur);
                drop_inst[bi].insert(ii);
                st.removed_loads += 1;
            } else {
                missing_def[vi] = true;
            }
        }
    }
    let pred_lbl = f.blocks[bi].label;
    for &s in &cfg.succs[bi] {
        for &(vi, _pid) in &block_phis[s] {
            if let Some(&val) = stacks[vi].last() {
                phi_operands.entry((s, vi)).or_default().push((val, pred_lbl));
            } else if phi_at.contains_key(&(s, vi)) {
                missing_def[vi] = true;
            }
        }
    }
    for &child in &cfg.dom_children[bi] {
        rename_block(
            child,
            f,
            cfg,
            var_idx,
            promoted,
            block_phis,
            phi_at,
            stacks,
            phi_operands,
            remap,
            drop_inst,
            missing_def,
            st,
        );
    }
    for vi in pushed.into_iter().rev() {
        stacks[vi].pop();
    }
}

fn prune_trivial_phis(f: &mut FuncIr) {
    loop {
        let mut remap: HashMap<u32, u32> = HashMap::default();
        let mut drop: Vec<HashSet<usize>> = vec![HashSet::default(); f.blocks.len()];
        for (bi, b) in f.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                if inst_op(inst) != OP_PHI || inst.len() < 5 {
                    break;
                }
                let pid = inst[2];
                let mut uniq: Option<u32> = None;
                let mut trivial = true;
                let mut k = 3;
                while k + 1 < inst.len() {
                    let v = inst[k];
                    if v != pid {
                        match uniq {
                            None => uniq = Some(v),
                            Some(u) if u == v => {}
                            Some(_) => {
                                trivial = false;
                                break;
                            }
                        }
                    }
                    k += 2;
                }
                if trivial && let Some(u) = uniq {
                    remap.insert(pid, u);
                    drop[bi].insert(ii);
                }
            }
        }
        if remap.is_empty() {
            break;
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
        }
        remap_func(f, &remap);
    }
}
