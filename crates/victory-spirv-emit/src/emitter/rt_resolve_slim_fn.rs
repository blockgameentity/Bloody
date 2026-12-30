//! O(N) non-escaping `StorageClass::Function` scalar/vector variable optimizer
//! for [`super::rt_resolve_slim`]:
//! 1. Same-block store->load forwarding and overwritten dead-store elimination.
//! 2. Cross-block **forward reaching-value propagation**: replaces `OpLoad` of
//!    a non-escaping `Function` variable with the unique reaching SSA value (or
//!    module constant) when every reachable incoming path agrees on that exact
//!    value (and it dominates the load).
//! 3. Cross-block **backward liveness dead-store elimination (DSE)** using
//!    64-var word-packed bitsets.
//! 4. Write-only / unused `Function` variable removal.
//!
//! Strictly skips escaping variables whose pointer is used outside plain
//! non-volatile `OpLoad`/`OpStore` of matching element type.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::ir::{
    FnIr, ModIr, OP_LOAD, OP_STORE, OP_VARIABLE, build_cfg, compute_idom, inst_def, inst_op,
    rewrite_map, visit_inst_values,
};
use super::meta::{compute_dom_depth, dominates};

#[path = "rt_resolve_slim_fn_gate.rs"]
mod gate;
pub(super) use self::gate::{run_dse_only, run_gated};

const MAX_FWD_ROUNDS: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FnMemStats {
    pub(crate) loads_fwd: usize,
    pub(crate) stores_dse: usize,
    pub(crate) dead_vars: usize,
}

impl FnMemStats {
    pub(crate) fn any(self) -> bool {
        self.loads_fwd > 0 || self.stores_dse > 0 || self.dead_vars > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.loads_fwd += o.loads_fwd;
        self.stores_dse += o.stores_dse;
        self.dead_vars += o.dead_vars;
    }
}

pub(super) fn run(bytes: &[u8], do_fwd: bool) -> Option<(Vec<u8>, FnMemStats)> {
    let mut m = ModIr::parse(bytes)?;
    let mut stats = FnMemStats::default();
    let mut fns = std::mem::take(&mut m.funcs);
    for f in &mut fns {
        stats.add(opt_fn(f, &m, do_fwd));
    }
    m.funcs = fns;
    stats.any().then(|| (m.finish(), stats))
}

fn opt_fn(f: &mut FnIr, m: &ModIr, do_fwd: bool) -> FnMemStats {
    let mut st = FnMemStats::default();
    // Collect local Function variables (strictly non-escaping, matching elem type).
    let mut fn_vars: HashSet<u32> = HashSet::default();
    let mut var_elem: HashMap<u32, u32> = HashMap::default();
    let mut var_init: HashMap<u32, u32> = HashMap::default();
    for (_, body) in &f.blocks {
        for inst in body {
            if inst_op(inst) == OP_VARIABLE
                && inst.len() >= 4
                && inst[3] == StorageClass::Function as u32
            {
                let elem = m.ptr_tys.get(&inst[1]).map_or(0, |&(_, e)| e);
                if elem != 0 {
                    fn_vars.insert(inst[2]);
                    var_elem.insert(inst[2], elem);
                    if let Some(&init) = inst.get(4) {
                        var_init.insert(inst[2], init);
                    }
                }
            }
        }
    }
    if fn_vars.is_empty() {
        return st;
    }
    // Disqualify any variable whose pointer escapes or has volatile/mismatched loads/stores.
    let mut escaped: HashSet<u32> = HashSet::default();
    for (_, body) in &f.blocks {
        for inst in body {
            let op = inst_op(inst);
            if op == OP_LOAD && inst.len() == 4 && fn_vars.contains(&inst[3]) {
                if var_elem.get(&inst[3]).copied() != Some(inst[1]) {
                    escaped.insert(inst[3]);
                }
                continue;
            }
            if op == OP_STORE && inst.len() == 3 && fn_vars.contains(&inst[1]) {
                if fn_vars.contains(&inst[2]) {
                    escaped.insert(inst[2]);
                }
                continue;
            }
            visit_inst_values(inst, |u| {
                if fn_vars.contains(&u) {
                    escaped.insert(u);
                }
            });
        }
    }
    fn_vars.retain(|v| !escaped.contains(v));
    if fn_vars.is_empty() {
        return st;
    }

    // 1. Same-block store->load forwarding and overwritten dead-store elimination.
    let mut remap: HashMap<u32, u32> = HashMap::default();
    for (_, body) in &mut f.blocks {
        let mut last_val: HashMap<u32, u32> = HashMap::default();
        let mut last_store_idx: HashMap<u32, usize> = HashMap::default();
        let mut kill: HashSet<usize> = HashSet::default();
        for (ii, inst) in body.iter_mut().enumerate() {
            rewrite_map(inst, &remap);
            let op = inst_op(inst);
            if op == OP_STORE && inst.len() == 3 && fn_vars.contains(&inst[1]) {
                let v = inst[1];
                if let Some(prev_ii) = last_store_idx.insert(v, ii) {
                    kill.insert(prev_ii);
                    st.stores_dse += 1;
                }
                last_val.insert(v, inst[2]);
            } else if op == OP_LOAD && inst.len() == 4 && fn_vars.contains(&inst[3]) {
                let v = inst[3];
                if let Some(&val) = last_val.get(&v) {
                    remap.insert(inst[2], val);
                    kill.insert(ii);
                    st.loads_fwd += 1;
                } else {
                    last_store_idx.remove(&v);
                }
            }
        }
        if !kill.is_empty() {
            let mut idx = 0usize;
            body.retain(|_| {
                let keep = !kill.contains(&idx);
                idx += 1;
                keep
            });
        }
    }
    if !remap.is_empty() {
        for (_, body) in &mut f.blocks {
            for inst in body {
                rewrite_map(inst, &remap);
            }
        }
    }

    // 2. Cross-block forward reaching-value load propagation (fixed-point, bounded).
    if do_fwd {
        for _ in 0..MAX_FWD_ROUNDS {
            let f_n = cross_block_fn_fwd(f, &fn_vars, &var_init);
            st.loads_fwd += f_n;
            if f_n == 0 {
                break;
            }
        }
    }

    // 3. Cross-block backward liveness dead-store elimination.
    st.stores_dse += cross_block_fn_dse(f, &fn_vars);

    // 4. Remove write-only / completely unused Function variables (and their dead stores).
    let mut loaded: HashSet<u32> = HashSet::default();
    for (_, body) in &f.blocks {
        for inst in body {
            if inst_op(inst) == OP_LOAD && inst.len() >= 4 && fn_vars.contains(&inst[3]) {
                loaded.insert(inst[3]);
            }
        }
    }
    let dead_vars: HashSet<u32> = fn_vars.into_iter().filter(|v| !loaded.contains(v)).collect();
    if !dead_vars.is_empty() {
        for (_, body) in &mut f.blocks {
            body.retain(|inst| {
                let op = inst_op(inst);
                if op == OP_STORE && inst.len() >= 2 && dead_vars.contains(&inst[1]) {
                    st.stores_dse += 1;
                    return false;
                }
                if op == OP_VARIABLE && inst.len() >= 3 && dead_vars.contains(&inst[2]) {
                    st.dead_vars += 1;
                    return false;
                }
                true
            });
        }
    }
    st
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lat {
    Bot,
    Val(u32),
    Top,
}

#[inline]
fn lat_meet(a: Lat, b: Lat) -> Lat {
    match (a, b) {
        (Lat::Bot, x) | (x, Lat::Bot) => x,
        (Lat::Val(x), Lat::Val(y)) if x == y => Lat::Val(x),
        _ => Lat::Top,
    }
}

/// Cross-block forward reaching-value propagation for non-escaping `Function`
/// variables. Replaces `OpLoad %v` with `val` when every reachable incoming path
/// stores the exact same SSA value `val` and `val` dominates the load.
fn cross_block_fn_fwd(
    f: &mut FnIr,
    fn_vars: &HashSet<u32>,
    var_init: &HashMap<u32, u32>,
) -> usize {
    let n = f.blocks.len();
    if n < 2 || fn_vars.is_empty() {
        return 0;
    }
    let mut has_st: HashSet<u32> = HashSet::default();
    let mut has_ld: HashSet<u32> = HashSet::default();
    let mut def_blk: HashMap<u32, usize> = HashMap::default();
    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        for inst in body {
            if let Some(d) = inst_def(inst) {
                def_blk.insert(d, bi);
            }
            let op = inst_op(inst);
            if op == OP_STORE && inst.len() == 3 && fn_vars.contains(&inst[1]) {
                has_st.insert(inst[1]);
            } else if op == OP_LOAD && inst.len() == 4 && fn_vars.contains(&inst[3]) {
                has_ld.insert(inst[3]);
            }
        }
    }
    let vars: Vec<u32> = has_ld
        .into_iter()
        .filter(|v| has_st.contains(v) || var_init.contains_key(v))
        .collect();
    if vars.is_empty() {
        return 0;
    }
    let (succs, preds) = build_cfg(&f.blocks);
    let (idom, _) = compute_idom(&f.blocks);
    let dom_d = compute_dom_depth(&idom);
    let v_cnt = vars.len();
    // Bound state table size for ultra-giant shaders (prevents quadratic RAM spikes).
    if n.saturating_mul(v_cnt) > 650_000 {
        return 0;
    }
    let mut var_idx: HashMap<u32, usize> = HashMap::default();
    for (i, &v) in vars.iter().enumerate() {
        var_idx.insert(v, i);
    }

    // Precompute block transfer: kill/gen per block (last store wins).
    let mut gen_val = vec![Lat::Bot; n * v_cnt];
    let mut block_stores_var = vec![false; n * v_cnt];
    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        let base = bi * v_cnt;
        for inst in body {
            if inst_op(inst) == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = var_idx.get(&inst[1])
            {
                block_stores_var[base + vi] = true;
                gen_val[base + vi] = Lat::Val(inst[2]);
            }
        }
    }

    // Order reachable blocks in RPO (using dom_d == usize::MAX as unreachable).
    let mut seen = vec![false; n];
    let mut rpo = Vec::with_capacity(n);
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some((u, next)) = stack.last_mut() {
        if *next < succs[*u].len() {
            let v = succs[*u][*next];
            *next += 1;
            if !seen[v] {
                seen[v] = true;
                stack.push((v, 0));
            }
        } else {
            rpo.push(*u);
            stack.pop();
        }
    }
    rpo.reverse();

    let mut in_lat = vec![Lat::Bot; n * v_cnt];
    let mut out_lat = vec![Lat::Bot; n * v_cnt];
    // Seed entry block with initializers (Top if uninitialized).
    for (vi, &v) in vars.iter().enumerate() {
        in_lat[vi] = var_init.get(&v).map_or(Lat::Top, |&iv| Lat::Val(iv));
        out_lat[vi] = if block_stores_var[vi] {
            gen_val[vi]
        } else {
            in_lat[vi]
        };
    }

    for _ in 0..n.saturating_add(4) {
        let mut changed = false;
        for &bi in rpo.iter().skip(1) {
            let base = bi * v_cnt;
            for vi in 0..v_cnt {
                let mut m_in = Lat::Bot;
                for &p in &preds[bi] {
                    if dom_d[p] != usize::MAX {
                        m_in = lat_meet(m_in, out_lat[p * v_cnt + vi]);
                        if m_in == Lat::Top {
                            break;
                        }
                    }
                }
                let m_out = if block_stores_var[base + vi] {
                    gen_val[base + vi]
                } else {
                    m_in
                };
                if m_in != in_lat[base + vi] || m_out != out_lat[base + vi] {
                    in_lat[base + vi] = m_in;
                    out_lat[base + vi] = m_out;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Rewrite loads where reaching value is a dominating SSA value or module constant.
    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut fwd = 0usize;
    for (bi, (_, body)) in f.blocks.iter_mut().enumerate() {
        if dom_d[bi] == usize::MAX {
            continue;
        }
        let base = bi * v_cnt;
        let mut cur = in_lat[base..base + v_cnt].to_vec();
        let mut kill = HashSet::default();
        for (ii, inst) in body.iter_mut().enumerate() {
            rewrite_map(inst, &remap);
            let op = inst_op(inst);
            if op == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = var_idx.get(&inst[1])
            {
                cur[vi] = Lat::Val(inst[2]);
            } else if op == OP_LOAD
                && inst.len() == 4
                && let Some(&vi) = var_idx.get(&inst[3])
                && let Lat::Val(val) = cur[vi]
            {
                let val_ok = match def_blk.get(&val) {
                    None => true, // module-level constant / param
                    Some(&db) if db == bi => true,
                    Some(&db) => dominates(db, bi, &idom, &dom_d),
                };
                if val_ok && val != inst[2] {
                    remap.insert(inst[2], val);
                    kill.insert(ii);
                    fwd += 1;
                }
            }
        }
        if !kill.is_empty() {
            let mut idx = 0usize;
            body.retain(|_| {
                let keep = !kill.contains(&idx);
                idx += 1;
                keep
            });
        }
    }
    if !remap.is_empty() {
        for (_, body) in &mut f.blocks {
            for inst in body {
                rewrite_map(inst, &remap);
            }
        }
    }
    fwd
}

/// Backward liveness DSE for non-escaping `StorageClass::Function` variables.
fn cross_block_fn_dse(f: &mut FnIr, fn_vars: &HashSet<u32>) -> usize {
    let n = f.blocks.len();
    if n == 0 || fn_vars.is_empty() {
        return 0;
    }
    let (succs, _) = build_cfg(&f.blocks);
    let mut has_st: HashSet<u32> = HashSet::default();
    let mut has_ld: HashSet<u32> = HashSet::default();
    for (_, body) in &f.blocks {
        for inst in body {
            let op = inst_op(inst);
            if op == OP_STORE && inst.len() == 3 && fn_vars.contains(&inst[1]) {
                has_st.insert(inst[1]);
            } else if op == OP_LOAD && inst.len() == 4 && fn_vars.contains(&inst[3]) {
                has_ld.insert(inst[3]);
            }
        }
    }
    let vars: Vec<u32> = has_st.into_iter().filter(|v| has_ld.contains(v)).collect();
    if vars.is_empty() {
        return 0;
    }
    let words = vars.len().div_ceil(64);
    let mut var_idx: HashMap<u32, usize> = HashMap::default();
    for (i, &v) in vars.iter().enumerate() {
        var_idx.insert(v, i);
    }
    let mut use_b = vec![0u64; n * words];
    let mut def_b = vec![0u64; n * words];
    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        let base = bi * words;
        for inst in body {
            let op = inst_op(inst);
            if op == OP_LOAD
                && inst.len() == 4
                && let Some(&vi) = var_idx.get(&inst[3])
            {
                let (wi, bm) = (vi / 64, 1u64 << (vi % 64));
                if (def_b[base + wi] & bm) == 0 {
                    use_b[base + wi] |= bm;
                }
            } else if op == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = var_idx.get(&inst[1])
            {
                let (wi, bm) = (vi / 64, 1u64 << (vi % 64));
                def_b[base + wi] |= bm;
            }
        }
    }
    let mut live_in = vec![0u64; n * words];
    let mut live_out = vec![0u64; n * words];
    for _ in 0..n.saturating_add(4) {
        let mut changed = false;
        for bi in (0..n).rev() {
            let base = bi * words;
            for wi in 0..words {
                let mut lo = 0u64;
                for &s in &succs[bi] {
                    lo |= live_in[s * words + wi];
                }
                let li = use_b[base + wi] | (lo & !def_b[base + wi]);
                if lo != live_out[base + wi] || li != live_in[base + wi] {
                    live_out[base + wi] = lo;
                    live_in[base + wi] = li;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut removed = 0usize;
    let mut live = vec![0u64; words];
    for (bi, (_, body)) in f.blocks.iter_mut().enumerate() {
        let base = bi * words;
        live.copy_from_slice(&live_out[base..base + words]);
        let mut kill = HashSet::default();
        for (ii, inst) in body.iter().enumerate().rev() {
            let op = inst_op(inst);
            if op == OP_STORE
                && inst.len() == 3
                && let Some(&vi) = var_idx.get(&inst[1])
            {
                let (wi, bm) = (vi / 64, 1u64 << (vi % 64));
                if (live[wi] & bm) == 0 {
                    kill.insert(ii);
                } else {
                    live[wi] &= !bm;
                }
            } else if op == OP_LOAD
                && inst.len() == 4
                && let Some(&vi) = var_idx.get(&inst[3])
            {
                live[vi / 64] |= 1u64 << (vi % 64);
            }
        }
        if !kill.is_empty() {
            removed += kill.len();
            let mut idx = 0usize;
            body.retain(|_| {
                let keep = !kill.contains(&idx);
                idx += 1;
                keep
            });
        }
    }
    removed
}
