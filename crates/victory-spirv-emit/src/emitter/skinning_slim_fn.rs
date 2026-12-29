//! Scalar `StorageClass::Function` variable optimization for [`super::skinning_slim`]:
//! - Same-block load forwarding (store->load and load->load) + redundant/overwritten DSE.
//! - **Cross-block single-reaching-definition forwarding**: iterative forward dataflow
//!   (meet = equal-value lattice `{Top, Val(id), Bottom}`) over `Function` variables.
//!   Whenever a load of `%v` is reached by exactly one unique SSA value `val` across
//!   ALL incoming paths (and `val`'s def dominates the load), the load is forwarded to
//!   `val`! This unlocks the 29 waterfall loops in `fbbc5d5f` (`PedVelocity`) whose
//!   descriptor index `%2164` was bitcast-stored to `%129` and reloaded later.
//! - Simple diamond SSA promotion (`OpStore` in both arms, `OpLoad` at merge -> `OpPhi`).
//! - Reverse-CFG bitset liveness dead-store elimination across loops and branches.
//! - Write-only / unused `Function` variable cleanup.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::guard_spv::find_functions;
use super::ir::{
    FnBlocks, ModMeta, OP_CONTROL_BARRIER, OP_FUNCTION_CALL, OP_KILL, OP_LOAD,
    OP_MEMORY_BARRIER, OP_PHI, OP_STORE, OP_VARIABLE, compute_idom, dominates, enc, inst_def,
    inst_op, inst_ref_ids, remap_inst, term_succs,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FnStats {
    pub(crate) fwd: usize,
    pub(crate) cross_fwd: usize,
    pub(crate) diamond_phi: usize,
    pub(crate) dse: usize,
    pub(crate) dead_vars: usize,
}

impl FnStats {
    pub(crate) fn any(self) -> bool {
        self.fwd > 0
            || self.cross_fwd > 0
            || self.diamond_phi > 0
            || self.dse > 0
            || self.dead_vars > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.fwd += o.fwd;
        self.cross_fwd += o.cross_fwd;
        self.diamond_phi += o.diamond_phi;
        self.dse += o.dse;
        self.dead_vars += o.dead_vars;
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, FnStats)> {
    let (w, insts, mut meta) = ModMeta::parse(bytes)?;
    let funcs = find_functions(&insts);
    let mut stats = FnStats::default();
    let mut fn_words = Vec::with_capacity(funcs.len());
    for &(fs, fe) in &funcs {
        let mut fb = FnBlocks::split(&w, &insts[fs..=fe])?;
        let mut next_id = meta.header[3];
        stats.add(opt_fn(&mut fb, &meta, &mut next_id));
        meta.header[3] = next_id;
        fn_words.push(fb.into_words());
    }
    stats.any().then(|| (meta.finish(fn_words), stats))
}

fn non_escaping_fn_vars(fb: &FnBlocks, meta: &ModMeta) -> Vec<(u32, u32)> {
    let mut cands: HashMap<u32, u32> = HashMap::default();
    for (_, body) in &fb.blocks {
        for inst in body {
            if inst_op(inst) == OP_VARIABLE
                && inst.len() == 4
                && inst[3] == StorageClass::Function as u32
                && let Some(&(_, elem_ty)) = meta.ptr_sc.get(&inst[1])
            {
                cands.insert(inst[2], elem_ty);
            }
        }
    }
    if cands.is_empty() {
        return Vec::new();
    }
    let mut escaped: HashSet<u32> = HashSet::default();
    for (_, body) in &fb.blocks {
        for inst in body {
            let op = inst_op(inst);
            match op {
                OP_VARIABLE => {}
                OP_LOAD if inst.len() == 4 && cands.contains_key(&inst[3]) => {}
                OP_STORE if inst.len() == 3 && cands.contains_key(&inst[1]) => {
                    if cands.contains_key(&inst[2]) {
                        escaped.insert(inst[2]);
                    }
                }
                _ => inst_ref_ids(inst, |id| {
                    if cands.contains_key(&id) {
                        escaped.insert(id);
                    }
                }),
            }
        }
    }
    let mut out: Vec<(u32, u32)> = cands
        .into_iter()
        .filter(|(id, _)| !escaped.contains(id))
        .collect();
    out.sort_unstable_by_key(|&(id, _)| id);
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lat {
    Top,
    Val(u32),
    Bot,
}

#[inline]
fn lat_meet(a: Lat, b: Lat) -> Lat {
    match (a, b) {
        (Lat::Top, x) | (x, Lat::Top) => x,
        (Lat::Val(x), Lat::Val(y)) if x == y => Lat::Val(x),
        _ => Lat::Bot,
    }
}

fn is_clobber(op: u32) -> bool {
    matches!(op, OP_FUNCTION_CALL | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_KILL | 5380 | 4416)
}

fn opt_fn(fb: &mut FnBlocks, meta: &ModMeta, next_id: &mut u32) -> FnStats {
    let mut st = FnStats::default();
    let vars = non_escaping_fn_vars(fb, meta);
    if vars.is_empty() {
        return st;
    }
    let nv = vars.len();
    let v2i: HashMap<u32, usize> = vars.iter().enumerate().map(|(i, &(id, _))| (id, i)).collect();
    let var_ty: HashMap<u32, u32> = vars.iter().copied().collect();

    // 1. Same-block load forwarding + redundant/overwritten DSE.
    let mut fwd_map: HashMap<u32, u32> = HashMap::default();
    for (_, body) in &mut fb.blocks {
        let mut cur_val: HashMap<u32, u32> = HashMap::default();
        let mut last_store_idx: HashMap<u32, usize> = HashMap::default();
        let mut dead_insts: HashSet<usize> = HashSet::default();
        for (idx, inst) in body.iter_mut().enumerate() {
            remap_inst(inst, &fwd_map);
            let op = inst_op(inst);
            if is_clobber(op) {
                cur_val.clear();
                last_store_idx.clear();
                continue;
            }
            if op == OP_STORE && inst.len() == 3 && var_ty.contains_key(&inst[1]) {
                let (v, val) = (inst[1], inst[2]);
                if cur_val.get(&v) == Some(&val) {
                    dead_insts.insert(idx);
                    st.dse += 1;
                    continue;
                }
                if let Some(prev) = last_store_idx.insert(v, idx) {
                    dead_insts.insert(prev);
                    st.dse += 1;
                }
                cur_val.insert(v, val);
            } else if op == OP_LOAD && inst.len() == 4 && var_ty.contains_key(&inst[3]) {
                let v = inst[3];
                if let Some(&val) = cur_val.get(&v) {
                    fwd_map.insert(inst[2], val);
                    dead_insts.insert(idx);
                    st.fwd += 1;
                } else {
                    cur_val.insert(v, inst[2]);
                    last_store_idx.remove(&v);
                }
            }
        }
        if !dead_insts.is_empty() {
            let mut keep = Vec::with_capacity(body.len() - dead_insts.len());
            for (idx, inst) in std::mem::take(body).into_iter().enumerate() {
                if !dead_insts.contains(&idx) {
                    keep.push(inst);
                }
            }
            *body = keep;
        }
    }
    if !fwd_map.is_empty() {
        super::ir::flatten_remap(&mut fwd_map);
        for (_, body) in &mut fb.blocks {
            for inst in body {
                remap_inst(inst, &fwd_map);
            }
        }
    }

    // 2. Cross-block single-reaching-definition forwarding (fast lattice dataflow).
    let n = fb.blocks.len();
    if n <= 4096 && nv <= 128 {
        let (idom, preds) = compute_idom(&fb.blocks);
        let mut def_blk: HashMap<u32, usize> = HashMap::default();
        for (bi, (_, body)) in fb.blocks.iter().enumerate() {
            for inst in body {
                if let Some(d) = inst_def(inst) {
                    def_blk.insert(d, bi);
                }
            }
        }
        // Per-block transfer summary: last stored value (if any) and whether clobbered.
        let mut out_set: Vec<Vec<Option<u32>>> = vec![vec![None; nv]; n];
        let mut kill_all: Vec<bool> = vec![false; n];
        for (bi, (_, body)) in fb.blocks.iter().enumerate() {
            for inst in body {
                let op = inst_op(inst);
                if is_clobber(op) {
                    kill_all[bi] = true;
                    out_set[bi].fill(None);
                } else if op == OP_STORE
                    && inst.len() == 3
                    && let Some(&vi) = v2i.get(&inst[1])
                {
                    out_set[bi][vi] = Some(inst[2]);
                }
            }
        }
        let mut in_lat = vec![vec![Lat::Top; nv]; n];
        let mut out_lat = vec![vec![Lat::Top; nv]; n];
        if n > 0 {
            in_lat[0].fill(Lat::Bot);
        }
        // Compute initial out_lat.
        for bi in 0..n {
            for vi in 0..nv {
                out_lat[bi][vi] = if let Some(val) = out_set[bi][vi] {
                    Lat::Val(val)
                } else if kill_all[bi] {
                    Lat::Bot
                } else {
                    in_lat[bi][vi]
                };
            }
        }
        let mut iter = 0;
        let mut changed = true;
        while changed && iter < 16 {
            changed = false;
            iter += 1;
            for bi in 1..n {
                if idom[bi] == usize::MAX {
                    continue;
                }
                for vi in 0..nv {
                    let mut m = Lat::Top;
                    for &p in &preds[bi] {
                        if idom[p] != usize::MAX {
                            m = lat_meet(m, out_lat[p][vi]);
                        }
                    }
                    if m == Lat::Top {
                        m = Lat::Bot;
                    }
                    if in_lat[bi][vi] != m {
                        in_lat[bi][vi] = m;
                        let new_out = if let Some(val) = out_set[bi][vi] {
                            Lat::Val(val)
                        } else if kill_all[bi] {
                            Lat::Bot
                        } else {
                            m
                        };
                        if out_lat[bi][vi] != new_out {
                            out_lat[bi][vi] = new_out;
                            changed = true;
                        }
                    }
                }
            }
        }
        // Forward any load whose reaching value is a unique `Lat::Val(val)` dominating `bi`.
        let mut cfwd: HashMap<u32, u32> = HashMap::default();
        for (bi, (_, body)) in fb.blocks.iter_mut().enumerate() {
            if idom[bi] == usize::MAX {
                continue;
            }
            let mut cur = in_lat[bi].clone();
            let mut dead = HashSet::default();
            for (ii, inst) in body.iter().enumerate() {
                let op = inst_op(inst);
                if is_clobber(op) {
                    cur.fill(Lat::Bot);
                } else if op == OP_STORE
                    && inst.len() == 3
                    && let Some(&vi) = v2i.get(&inst[1])
                {
                    cur[vi] = Lat::Val(inst[2]);
                } else if op == OP_LOAD
                    && inst.len() == 4
                    && let Some(&vi) = v2i.get(&inst[3])
                    && let Lat::Val(val) = cur[vi]
                    && def_blk.get(&val).is_none_or(|&db| dominates(&idom, db, bi))
                {
                    // Guard against self-reference if `val` is defined in the same block later.
                    if def_blk.get(&val) != Some(&bi) {
                        cfwd.insert(inst[2], val);
                        dead.insert(ii);
                        st.cross_fwd += 1;
                    }
                }
            }
            if !dead.is_empty() {
                let mut keep = Vec::with_capacity(body.len() - dead.len());
                for (ii, inst) in std::mem::take(body).into_iter().enumerate() {
                    if !dead.contains(&ii) {
                        keep.push(inst);
                    }
                }
                *body = keep;
            }
        }
        if !cfwd.is_empty() {
            super::ir::flatten_remap(&mut cfwd);
            for (_, body) in &mut fb.blocks {
                for inst in body {
                    remap_inst(inst, &cfwd);
                }
            }
        }
    }

    // 3. Simple diamond SSA promotion (`OpStore` in both preds, `OpLoad` at merge -> `OpPhi`).
    let (_, preds) = compute_idom(&fb.blocks);
    let mut phi_remap: HashMap<u32, u32> = HashMap::default();
    let mut new_phis: Vec<(usize, Vec<u32>)> = Vec::new();
    let mut drop_loads: Vec<(usize, usize)> = Vec::new();
    let mut pred_end_store: Vec<HashMap<u32, u32>> = Vec::with_capacity(n);
    for (_, body) in &fb.blocks {
        let mut m = HashMap::default();
        for inst in body {
            let op = inst_op(inst);
            if is_clobber(op) {
                m.clear();
            } else if op == OP_STORE && inst.len() == 3 && var_ty.contains_key(&inst[1]) {
                m.insert(inst[1], inst[2]);
            }
        }
        pred_end_store.push(m);
    }
    // Check that each predecessor branches only to the merge block (safe single-exit arms).
    let single_exit: Vec<bool> = fb
        .blocks
        .iter()
        .map(|(_, body)| body.last().is_some_and(|t| term_succs(t).len() == 1))
        .collect();
    for mi in 0..n {
        if preds[mi].len() != 2 {
            continue;
        }
        let (p0, p1) = (preds[mi][0], preds[mi][1]);
        if p0 == p1 || !single_exit[p0] || !single_exit[p1] {
            continue;
        }
        let (l0, l1) = (fb.blocks[p0].0, fb.blocks[p1].0);
        let mut promoted_var: HashMap<u32, u32> = HashMap::default();
        let mut clobbered: HashSet<u32> = HashSet::default();
        for (ii, inst) in fb.blocks[mi].1.iter().enumerate() {
            let op = inst_op(inst);
            if is_clobber(op) {
                break;
            }
            if op == OP_STORE && inst.len() == 3 && var_ty.contains_key(&inst[1]) {
                clobbered.insert(inst[1]);
                continue;
            }
            if op == OP_LOAD
                && inst.len() == 4
                && let Some(&elem_ty) = var_ty.get(&inst[3])
                && !clobbered.contains(&inst[3])
                && let (Some(&v0), Some(&v1)) =
                    (pred_end_store[p0].get(&inst[3]), pred_end_store[p1].get(&inst[3]))
            {
                let v = inst[3];
                let pid = if let Some(&existing) = promoted_var.get(&v) {
                    existing
                } else {
                    let id = *next_id;
                    *next_id += 1;
                    new_phis.push((mi, enc(OP_PHI, &[elem_ty, id, v0, l0, v1, l1])));
                    promoted_var.insert(v, id);
                    id
                };
                phi_remap.insert(inst[2], pid);
                drop_loads.push((mi, ii));
                st.diamond_phi += 1;
            }
        }
    }
    if !new_phis.is_empty() {
        let mut drop_set: HashMap<usize, HashSet<usize>> = HashMap::default();
        for (bi, ii) in drop_loads {
            drop_set.entry(bi).or_default().insert(ii);
        }
        for (bi, ds) in drop_set {
            let body = &mut fb.blocks[bi].1;
            let mut keep = Vec::with_capacity(body.len() - ds.len());
            for (ii, inst) in std::mem::take(body).into_iter().enumerate() {
                if !ds.contains(&ii) {
                    keep.push(inst);
                }
            }
            *body = keep;
        }
        let mut ins_map: HashMap<usize, Vec<Vec<u32>>> = HashMap::default();
        for (mi, phi) in new_phis {
            ins_map.entry(mi).or_default().push(phi);
        }
        for (mi, phis) in ins_map {
            let body = &mut fb.blocks[mi].1;
            body.splice(0..0, phis);
        }
        super::ir::flatten_remap(&mut phi_remap);
        for (_, body) in &mut fb.blocks {
            for inst in body {
                remap_inst(inst, &phi_remap);
            }
        }
    }

    // 4. Reverse-CFG bitset liveness dead-store elimination.
    let words = nv.div_ceil(64);
    let mut use_b = vec![vec![0u64; words]; n];
    let mut def_b = vec![vec![0u64; words]; n];
    let mut succs = vec![Vec::new(); n];
    let l2i: HashMap<u32, usize> =
        fb.blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
    for (bi, (_, body)) in fb.blocks.iter().enumerate() {
        if let Some(t) = body.last() {
            for s in term_succs(t) {
                if let Some(&si) = l2i.get(&s) {
                    succs[bi].push(si);
                }
            }
        }
        // Scan backwards to build exact use/def bitsets for block `bi`.
        for inst in body.iter().rev() {
            let op = inst_op(inst);
            if op == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = v2i.get(&inst[1])
            {
                let (w, bit) = (vi / 64, 1u64 << (vi % 64));
                def_b[bi][w] |= bit;
                use_b[bi][w] &= !bit;
            } else if op == OP_LOAD
                && inst.len() == 4
                && let Some(&vi) = v2i.get(&inst[3])
            {
                let (w, bit) = (vi / 64, 1u64 << (vi % 64));
                use_b[bi][w] |= bit;
            } else if is_clobber(op) {
                // Conservatively treat clobbers as using all Function vars? No, scalar
                // non-escaping Function vars cannot be observed by calls/barriers; keep exact.
            }
        }
    }
    let mut live_in = vec![vec![0u64; words]; n];
    let mut live_out = vec![vec![0u64; words]; n];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n).rev() {
            for w in 0..words {
                let mut out_w = 0u64;
                for &si in &succs[bi] {
                    out_w |= live_in[si][w];
                }
                live_out[bi][w] = out_w;
                let in_w = use_b[bi][w] | (out_w & !def_b[bi][w]);
                if in_w != live_in[bi][w] {
                    live_in[bi][w] = in_w;
                    changed = true;
                }
            }
        }
    }
    for (bi, (_, body)) in fb.blocks.iter_mut().enumerate() {
        let mut live = live_out[bi].clone();
        let mut dead: HashSet<usize> = HashSet::default();
        for (ii, inst) in body.iter().enumerate().rev() {
            let op = inst_op(inst);
            if op == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = v2i.get(&inst[1])
            {
                let (w, bit) = (vi / 64, 1u64 << (vi % 64));
                if (live[w] & bit) == 0 {
                    dead.insert(ii);
                    st.dse += 1;
                } else {
                    live[w] &= !bit;
                }
            } else if op == OP_LOAD
                && inst.len() == 4
                && let Some(&vi) = v2i.get(&inst[3])
            {
                let (w, bit) = (vi / 64, 1u64 << (vi % 64));
                live[w] |= bit;
            }
        }
        if !dead.is_empty() {
            let mut keep = Vec::with_capacity(body.len() - dead.len());
            for (ii, inst) in std::mem::take(body).into_iter().enumerate() {
                if !dead.contains(&ii) {
                    keep.push(inst);
                }
            }
            *body = keep;
        }
    }

    // 5. Remove write-only / dead Function variables completely.
    let mut loaded: HashSet<u32> = HashSet::default();
    for (_, body) in &fb.blocks {
        for inst in body {
            if inst_op(inst) == OP_LOAD && inst.len() >= 4 && var_ty.contains_key(&inst[3]) {
                loaded.insert(inst[3]);
            }
        }
    }
    let write_only: HashSet<u32> =
        var_ty.keys().copied().filter(|v| !loaded.contains(v)).collect();
    if !write_only.is_empty() {
        st.dead_vars += write_only.len();
        for (_, body) in &mut fb.blocks {
            body.retain(|inst| {
                let op = inst_op(inst);
                if op == OP_VARIABLE && inst_def(inst).is_some_and(|d| write_only.contains(&d)) {
                    return false;
                }
                if op == OP_STORE && inst.len() >= 2 && write_only.contains(&inst[1]) {
                    st.dse += 1;
                    return false;
                }
                true
            });
        }
    }
    st
}
