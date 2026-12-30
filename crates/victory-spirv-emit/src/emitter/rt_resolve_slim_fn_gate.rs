//! Per-candidate `hoist_gate::Gate::admit` pressure-gated `Function`-variable
//! forwarding and unconditional DSE for [`super::rt_resolve_slim`].
//!
//! Unlocks dead stores and scalar forwards in `CS_RaytracingResolve` shaders
//! (where all-at-once forwarding blew `initial_peak` by a few dwords and threw
//! away every safe DSE and constant forward):
//! 1. Unconditionally removes dead/overwritten stores and write-only variables
//!    (never increases peak live dwords).
//! 2. Unconditionally forwards module-constant reaching values (0 live dwords).
//! 3. Prices each non-constant `(var, reaching_val)` forward group with
//!    `hoist_gate::Gate::admit` (prioritizing high-count narrow scalars first),
//!    then runs DSE again to reclaim stores made dead by forwarding.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::super::hoist_gate::{Gate, Widths};
use super::super::ir::{
    FnIr, ModIr, OP_LOAD, OP_STORE, OP_VARIABLE, build_cfg, compute_idom, inst_def, inst_op,
    rewrite_map, visit_inst_values,
};
use super::super::meta::{compute_dom_depth, dominates};
use super::{FnMemStats, Lat, cross_block_fn_dse, lat_meet};

pub(in super::super) fn run_dse_only(bytes: &[u8]) -> Option<(Vec<u8>, FnMemStats)> {
    let mut m = ModIr::parse(bytes)?;
    let mut stats = FnMemStats::default();
    let mut fns = std::mem::take(&mut m.funcs);
    for f in &mut fns {
        let (fn_vars, _) = collect_non_escaping_fn_vars(f, &m);
        if fn_vars.is_empty() {
            continue;
        }
        stats.stores_dse += same_block_dse_only(f, &fn_vars);
        stats.stores_dse += cross_block_fn_dse(f, &fn_vars);
        let (ds, dv) = drop_dead_fn_vars(f, &fn_vars);
        stats.stores_dse += ds;
        stats.dead_vars += dv;
    }
    m.funcs = fns;
    stats.any().then(|| (m.finish(), stats))
}

pub(in super::super) fn run_gated(bytes: &[u8], cap: u32) -> Option<(Vec<u8>, FnMemStats)> {
    let (w, insts) = super::super::super::guard_spv::to_words(bytes)?;
    let widths = Widths::of(&w, &insts);
    let mut m = ModIr::parse(bytes)?;
    let mut stats = FnMemStats::default();
    let mut fns = std::mem::take(&mut m.funcs);
    for f in &mut fns {
        stats.add(opt_fn_gated(f, &m, &widths, cap));
    }
    m.funcs = fns;
    stats.any().then(|| (m.finish(), stats))
}

fn collect_non_escaping_fn_vars(f: &FnIr, m: &ModIr) -> (HashSet<u32>, HashMap<u32, u32>) {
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
        return (fn_vars, var_init);
    }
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
    (fn_vars, var_init)
}

fn same_block_dse_only(f: &mut FnIr, fn_vars: &HashSet<u32>) -> usize {
    let mut removed = 0usize;
    for (_, body) in &mut f.blocks {
        let mut last_store_idx: HashMap<u32, usize> = HashMap::default();
        let mut kill: HashSet<usize> = HashSet::default();
        for (ii, inst) in body.iter().enumerate() {
            let op = inst_op(inst);
            if op == OP_STORE && inst.len() == 3 && fn_vars.contains(&inst[1]) {
                if let Some(prev_ii) = last_store_idx.insert(inst[1], ii) {
                    kill.insert(prev_ii);
                    removed += 1;
                }
            } else if op == OP_LOAD && inst.len() == 4 && fn_vars.contains(&inst[3]) {
                last_store_idx.remove(&inst[3]);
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
    removed
}

fn drop_dead_fn_vars(f: &mut FnIr, fn_vars: &HashSet<u32>) -> (usize, usize) {
    let mut loaded: HashSet<u32> = HashSet::default();
    for (_, body) in &f.blocks {
        for inst in body {
            if inst_op(inst) == OP_LOAD && inst.len() >= 4 && fn_vars.contains(&inst[3]) {
                loaded.insert(inst[3]);
            }
        }
    }
    let dead_vars: HashSet<u32> =
        fn_vars.iter().copied().filter(|v| !loaded.contains(v)).collect();
    if dead_vars.is_empty() {
        return (0, 0);
    }
    let (mut ds, mut dv) = (0usize, 0usize);
    for (_, body) in &mut f.blocks {
        body.retain(|inst| {
            let op = inst_op(inst);
            if op == OP_STORE && inst.len() >= 2 && dead_vars.contains(&inst[1]) {
                ds += 1;
                return false;
            }
            if op == OP_VARIABLE && inst.len() >= 3 && dead_vars.contains(&inst[2]) {
                dv += 1;
                return false;
            }
            true
        });
    }
    (ds, dv)
}

fn opt_fn_gated(f: &mut FnIr, m: &ModIr, widths: &Widths, cap: u32) -> FnMemStats {
    let mut st = FnMemStats::default();
    let (fn_vars, var_init) = collect_non_escaping_fn_vars(f, m);
    if fn_vars.is_empty() {
        return st;
    }

    // 1. Always safe: eliminate overwritten/dead stores and write-only vars first.
    st.stores_dse += same_block_dse_only(f, &fn_vars);
    st.stores_dse += cross_block_fn_dse(f, &fn_vars);
    let (ds0, dv0) = drop_dead_fn_vars(f, &fn_vars);
    st.stores_dse += ds0;
    st.dead_vars += dv0;

    // 2. Compute reaching values (for both same-block and cross-block loads).
    let n = f.blocks.len();
    let mut has_st: HashSet<u32> = HashSet::default();
    let mut has_ld: HashSet<u32> = HashSet::default();
    let mut def_loc: HashMap<u32, (usize, usize)> = HashMap::default();
    let mut val_ty: HashMap<u32, u32> = HashMap::default();
    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        for (ii, inst) in body.iter().enumerate() {
            if let Some(d) = inst_def(inst) {
                def_loc.insert(d, (bi, ii));
                if inst.len() >= 3 {
                    val_ty.insert(d, inst[1]);
                }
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
        return st;
    }
    let (succs, preds) = build_cfg(&f.blocks);
    let (idom, _) = compute_idom(&f.blocks);
    let dom_d = compute_dom_depth(&idom);
    let v_cnt = vars.len();
    if n.saturating_mul(v_cnt) > 650_000 {
        return st;
    }
    let mut var_idx: HashMap<u32, usize> = HashMap::default();
    for (i, &v) in vars.iter().enumerate() {
        var_idx.insert(v, i);
    }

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
    for (vi, &v) in vars.iter().enumerate() {
        in_lat[vi] = var_init.get(&v).map_or(Lat::Top, |&iv| Lat::Val(iv));
        out_lat[vi] = if block_stores_var[vi] { gen_val[vi] } else { in_lat[vi] };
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
                let m_out = if block_stores_var[base + vi] { gen_val[base + vi] } else { m_in };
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

    // 3. Collect candidate forwards `(val) -> Vec<(load_bi, load_ii, load_id)>`.
    let mut const_fwds: Vec<(usize, usize, u32, u32)> = Vec::new();
    let mut ssa_groups: HashMap<u32, Vec<(usize, usize, u32)>> = HashMap::default();
    let mut ssa_order: Vec<u32> = Vec::new();

    for (bi, (_, body)) in f.blocks.iter().enumerate() {
        if dom_d[bi] == usize::MAX {
            continue;
        }
        let base = bi * v_cnt;
        let mut cur = in_lat[base..base + v_cnt].to_vec();
        for (ii, inst) in body.iter().enumerate() {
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
                && val != inst[2]
            {
                match def_loc.get(&val) {
                    None => {
                        const_fwds.push((bi, ii, inst[2], val));
                    }
                    Some(&(db, di)) if (db == bi && di < ii) || (db != bi && dominates(db, bi, &idom, &dom_d)) => {
                        let e = ssa_groups.entry(val).or_insert_with(|| {
                            ssa_order.push(val);
                            Vec::new()
                        });
                        e.push((bi, ii, inst[2]));
                    }
                    _ => {}
                }
            }
        }
    }

    let mut remap: HashMap<u32, u32> = HashMap::default();
    let mut kill: HashSet<(usize, usize)> = HashSet::default();

    // Forward all module constants unconditionally (zero live-range cost).
    for (bi, ii, lid, val) in const_fwds {
        remap.insert(lid, val);
        kill.insert((bi, ii));
        st.loads_fwd += 1;
    }

    // Gate non-constant SSA forwards individually using `hoist_gate::Gate::admit`.
    if !ssa_order.is_empty() {
        let views: Vec<_> = f
            .blocks
            .iter()
            .map(|(l, body)| (*l, body.iter().map(Vec::as_slice)))
            .collect();
        let mut gate = Gate::new(widths, &views, preds, Some(cap));
        // Prioritize high load count, then narrow scalar width, then short span.
        ssa_order.sort_by_key(|&val| {
            let loads = &ssa_groups[&val];
            let (db, _) = def_loc[&val];
            let w = val_ty.get(&val).map_or(1, |&t| widths.word_of(t)).max(1);
            let span = loads.iter().map(|&(bi, _, _)| bi.abs_diff(db)).max().unwrap_or(0);
            (std::cmp::Reverse(loads.len()), w, span, val)
        });
        for val in ssa_order {
            let Some(&(db, di)) = def_loc.get(&val) else { continue };
            let loads = &ssa_groups[&val];
            // Include `(db, di, val)` so `SlowGate::admit` keeps `val`'s existing uses.
            let mut whole = Vec::with_capacity(loads.len() + 1);
            whole.push((db, di, val));
            whole.extend(loads.iter().copied());
            if gate.admit(db, Some(val), &whole, &[]) {
                for &(bi, ii, lid) in loads {
                    remap.insert(lid, val);
                    kill.insert((bi, ii));
                    st.loads_fwd += 1;
                }
            } else {
                // Fall back to admitting individual load sites that fit in slack.
                for &(bi, ii, lid) in loads {
                    let pair = [(db, di, val), (bi, ii, lid)];
                    if gate.admit(db, Some(val), &pair, &[]) {
                        remap.insert(lid, val);
                        kill.insert((bi, ii));
                        st.loads_fwd += 1;
                    }
                }
            }
        }
    }

    if !kill.is_empty() {
        for (bi, (_, body)) in f.blocks.iter_mut().enumerate() {
            let mut idx = 0usize;
            body.retain(|_| {
                let keep = !kill.contains(&(bi, idx));
                idx += 1;
                keep
            });
        }
        for (_, body) in &mut f.blocks {
            for inst in body {
                rewrite_map(inst, &remap);
            }
        }
        // Re-run DSE and drop any variables freed by forwarding.
        st.stores_dse += same_block_dse_only(f, &fn_vars);
        st.stores_dse += cross_block_fn_dse(f, &fn_vars);
        let (ds, dv) = drop_dead_fn_vars(f, &fn_vars);
        st.stores_dse += ds;
        st.dead_vars += dv;
    }
    st
}
