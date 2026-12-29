//! Scalar `StorageClass::Function` variable optimization for [`super::hair_sim_slim`]:
//! - Reverse-CFG liveness dead-store elimination (handles loops and nested branches)
//! - Same-block load forwarding (store->load and load->load)
//! - Simple diamond SSA promotion (`OpStore` in both arms, `OpLoad` at merge -> `OpPhi`)
//! - Dead (write-only) `Function` variable cleanup.

use std::collections::{HashMap, HashSet};

use super::ir::{
    Cfg, FuncIr, ModuleIr, OP_LOAD, OP_PHI, OP_STORE, OP_VARIABLE, SC_FUNCTION, after_phis,
    def_id, enc, inst_op, remap_func,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FnStats {
    pub(crate) fwd: usize,
    pub(crate) dse: usize,
    pub(crate) diamond_phi: usize,
    pub(crate) dead_vars: usize,
}

impl FnStats {
    pub(crate) fn any(self) -> bool {
        self.fwd > 0 || self.dse > 0 || self.diamond_phi > 0 || self.dead_vars > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.fwd += o.fwd;
        self.dse += o.dse;
        self.diamond_phi += o.diamond_phi;
        self.dead_vars += o.dead_vars;
    }
}

pub(super) fn run(m: &mut ModuleIr) -> FnStats {
    let mut stats = FnStats::default();
    let fn_ptr_elem = m.fn_ptr_elem.clone();
    let mut next_id = m.word_header[3];
    for f in &mut m.funcs {
        stats.add(run_func(f, &fn_ptr_elem, &mut next_id));
    }
    m.word_header[3] = next_id;
    stats
}

fn collect_scalar_fn_vars(f: &FuncIr, fn_ptr_elem: &HashMap<u32, u32>) -> Vec<(u32, u32)> {
    // Only scalar Function vars (no OpAccessChain / OpCopyObject / pointer escapes).
    let mut cands: HashMap<u32, u32> = HashMap::new();
    for b in &f.blocks {
        for inst in &b.insts {
            if inst_op(inst) == OP_VARIABLE
                && inst.len() == 4
                && inst[3] == SC_FUNCTION
                && let Some(&elem_ty) = fn_ptr_elem.get(&inst[1])
            {
                cands.insert(inst[2], elem_ty);
            }
        }
    }
    if cands.is_empty() {
        return Vec::new();
    }
    let mut escaped: HashSet<u32> = HashSet::new();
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
    let mut vars: Vec<(u32, u32)> = cands
        .into_iter()
        .filter(|(id, _)| !escaped.contains(id))
        .collect();
    vars.sort_unstable_by_key(|&(id, _)| id);
    vars
}

fn run_func(f: &mut FuncIr, fn_ptr_elem: &HashMap<u32, u32>, next_id: &mut u32) -> FnStats {
    let mut st = FnStats::default();
    let vars = collect_scalar_fn_vars(f, fn_ptr_elem);
    if vars.is_empty() {
        return st;
    }
    let var_ty: HashMap<u32, u32> = vars.iter().copied().collect();

    // 1. Same-block load forwarding + immediate overwritten-store elimination.
    let mut remap: HashMap<u32, u32> = HashMap::new();
    for b in &mut f.blocks {
        let mut known: HashMap<u32, u32> = HashMap::new();
        let mut last_store: HashMap<u32, usize> = HashMap::new();
        let mut drop_idx: HashSet<usize> = HashSet::new();
        for (ii, inst) in b.insts.iter().enumerate() {
            let op = inst_op(inst);
            if op == OP_STORE && inst.len() == 3 && var_ty.contains_key(&inst[1]) {
                let v = inst[1];
                let mut val = inst[2];
                while let Some(&n) = remap.get(&val) {
                    val = n;
                }
                if let Some(&prev_val) = known.get(&v)
                    && prev_val == val
                {
                    drop_idx.insert(ii);
                    st.dse += 1;
                    continue;
                }
                if let Some(prev_si) = last_store.insert(v, ii) {
                    drop_idx.insert(prev_si);
                    st.dse += 1;
                }
                known.insert(v, val);
            } else if op == OP_LOAD && inst.len() == 4 && var_ty.contains_key(&inst[3]) {
                let v = inst[3];
                if let Some(&val) = known.get(&v) {
                    remap.insert(inst[2], val);
                    drop_idx.insert(ii);
                    st.fwd += 1;
                } else {
                    known.insert(v, inst[2]);
                    last_store.remove(&v);
                }
            }
        }
        if !drop_idx.is_empty() {
            let mut keep = Vec::with_capacity(b.insts.len() - drop_idx.len());
            for (ii, inst) in b.insts.drain(..).enumerate() {
                if !drop_idx.contains(&ii) {
                    keep.push(inst);
                }
            }
            b.insts = keep;
        }
    }
    if !remap.is_empty() {
        remap_func(f, &remap);
    }

    // 2. Simple diamond SSA promotion:
    // If merge block `m` has exactly 2 predecessors `p1, p2` (each with no other
    // loads/stores after the store to `v` and unique outgoing branch to `m`),
    // and both `p1` and `p2` end by storing a value to `v`, then any `OpLoad %v`
    // at `m` before any `OpStore %v` can be replaced by `OpPhi(val1, p1, val2, p2)`.
    let cfg = Cfg::build(&f.blocks);
    let mut phi_remap: HashMap<u32, u32> = HashMap::new();
    let mut phi_drops: Vec<(usize, usize)> = Vec::new();
    let mut phi_inserts: Vec<(usize, Vec<u32>)> = Vec::new();
    let mut promoted_pair: HashMap<(usize, u32), u32> = HashMap::new();

    for (bi, b) in f.blocks.iter().enumerate() {
        if cfg.preds[bi].len() != 2 {
            continue;
        }
        let (p1, p2) = (cfg.preds[bi][0], cfg.preds[bi][1]);
        if p1 == bi || p2 == bi || cfg.succs[p1].len() != 1 || cfg.succs[p2].len() != 1 {
            continue;
        }
        // Only promote if `m` isn't a loop header (no existing backedge).
        if cfg.dominates(bi, p1) || cfg.dominates(bi, p2) {
            continue;
        }
        // Find trailing stored value in a predecessor for each var.
        let tail_val = |pred: usize, var: u32| -> Option<u32> {
            for inst in f.blocks[pred].insts.iter().rev() {
                let op = inst_op(inst);
                if op == OP_STORE && inst.len() == 3 && inst[1] == var {
                    return Some(inst[2]);
                }
                if op == OP_LOAD && inst.len() == 4 && inst[3] == var {
                    return Some(inst[2]);
                }
            }
            None
        };
        let mut overwritten: HashSet<u32> = HashSet::new();
        for (ii, inst) in b.insts.iter().enumerate() {
            let op = inst_op(inst);
            if op == OP_STORE && inst.len() == 3 && var_ty.contains_key(&inst[1]) {
                overwritten.insert(inst[1]);
            } else if op == OP_LOAD && inst.len() == 4 && var_ty.contains_key(&inst[3]) {
                let v = inst[3];
                if overwritten.contains(&v) {
                    continue;
                }
                let ty = var_ty[&v];
                if let (Some(v1), Some(v2)) = (tail_val(p1, v), tail_val(p2, v)) {
                    let phi_id = if let Some(&existing) = promoted_pair.get(&(bi, v)) {
                        existing
                    } else {
                        let id = *next_id;
                        *next_id += 1;
                        let phi = enc(
                            OP_PHI,
                            &[ty, id, v1, f.blocks[p1].label, v2, f.blocks[p2].label],
                        );
                        phi_inserts.push((bi, phi));
                        promoted_pair.insert((bi, v), id);
                        st.diamond_phi += 1;
                        id
                    };
                    phi_remap.insert(inst[2], phi_id);
                    phi_drops.push((bi, ii));
                }
            }
        }
    }
    if !phi_remap.is_empty() {
        for (bi, ii) in phi_drops.into_iter().rev() {
            f.blocks[bi].insts.remove(ii);
        }
        let mut by_blk: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
        for (bi, phi) in phi_inserts {
            by_blk.entry(bi).or_default().push(phi);
        }
        for (bi, phis) in by_blk {
            let pos = after_phis(&f.blocks[bi]);
            f.blocks[bi].insts.splice(pos..pos, phis);
        }
        remap_func(f, &phi_remap);
    }

    // 3. Reverse-CFG liveness dead-store elimination for up to 64 scalar Function vars.
    let cfg = Cfg::build(&f.blocks);
    let nvars = vars.len().min(64);
    let v_idx: HashMap<u32, usize> = vars[..nvars]
        .iter()
        .enumerate()
        .map(|(i, &(id, _))| (id, i))
        .collect();
    let nblk = f.blocks.len();
    let mut use_gen = vec![0u64; nblk];
    let mut def_kill = vec![0u64; nblk];
    for (bi, b) in f.blocks.iter().enumerate() {
        let mut g = 0u64;
        let mut k = 0u64;
        for inst in &b.insts {
            let op = inst_op(inst);
            if op == OP_LOAD
                && inst.len() == 4
                && let Some(&vi) = v_idx.get(&inst[3])
            {
                let bit = 1u64 << vi;
                if (k & bit) == 0 {
                    g |= bit;
                }
            } else if op == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = v_idx.get(&inst[1])
            {
                k |= 1u64 << vi;
            }
        }
        use_gen[bi] = g;
        def_kill[bi] = k;
    }

    let mut live_in = vec![0u64; nblk];
    let mut live_out = vec![0u64; nblk];
    for _ in 0..64 {
        let mut changed = false;
        for bi in (0..nblk).rev() {
            let mut out = 0u64;
            for &s in &cfg.succs[bi] {
                out |= live_in[s];
            }
            let inn = use_gen[bi] | (out & !def_kill[bi]);
            if out != live_out[bi] || inn != live_in[bi] {
                live_out[bi] = out;
                live_in[bi] = inn;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    for (bi, b) in f.blocks.iter_mut().enumerate() {
        let mut live = live_out[bi];
        let mut drop = Vec::new();
        for (ii, inst) in b.insts.iter().enumerate().rev() {
            let op = inst_op(inst);
            if op == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = v_idx.get(&inst[1])
            {
                let bit = 1u64 << vi;
                if (live & bit) == 0 {
                    drop.push(ii);
                    st.dse += 1;
                } else {
                    live &= !bit;
                }
            } else if op == OP_LOAD
                && inst.len() == 4
                && let Some(&vi) = v_idx.get(&inst[3])
            {
                live |= 1u64 << vi;
            }
        }
        for ii in drop {
            b.insts.remove(ii);
        }
    }

    // 4. Delete unused (0-load, 0-store) scalar Function variable declarations.
    let mut still_used: HashSet<u32> = HashSet::new();
    for b in &f.blocks {
        for inst in &b.insts {
            let op = inst_op(inst);
            if op == OP_LOAD && inst.len() == 4 {
                still_used.insert(inst[3]);
            } else if op == OP_STORE && inst.len() == 3 {
                still_used.insert(inst[1]);
            }
        }
    }
    let dead: HashSet<u32> = vars
        .iter()
        .map(|&(id, _)| id)
        .filter(|id| !still_used.contains(id))
        .collect();
    if !dead.is_empty() {
        for b in &mut f.blocks {
            b.insts.retain(|inst| {
                !(inst_op(inst) == OP_VARIABLE
                    && def_id(inst).is_some_and(|id| dead.contains(&id)))
            });
        }
        st.dead_vars += dead.len();
    }
    let _ = OP_PHI;
    st
}
