//! Multi-block non-escaping `StorageClass::Function` scalar/vector variable
//! optimizer for [`super::screenprobes_slim`]:
//! 1. **Backward liveness Dead-Store Elimination (DSE)**: removes any `OpStore`
//!    to a non-escaping `Function` variable that is overwritten along all
//!    outgoing paths or never read again before return/unreachable.
//! 2. **Forward reaching-value load propagation**: replaces `OpLoad` of a
//!    non-escaping `Function` variable with the unique reaching value when every
//!    reachable incoming path holds the exact same dominating SSA value (or
//!    module constant).
//! 3. **Write-only / unused variable removal**: deletes `OpVariable` declarations
//!    and remaining `OpStore`s for variables with zero `OpLoad`s.
//!
//! Strictly sound across wave32/wave64, `OpFunctionCall`, barriers, atomics,
//! and `OpRayQueryKHR` (any variable whose ID is referenced outside a plain
//! `OpLoad`/`OpStore` is excluded automatically).

use victory_spirv::det::{HashMap, HashSet};

use super::ir::{
    FnBlocks, ModInfo, OP_LOAD, OP_STORE, OP_VARIABLE, SC_FUNCTION, for_each_ref_id, inst_def,
    inst_op, remap_value_ids,
};

const MAX_ROUNDS: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FnVarStats {
    pub(crate) fwd_loads: usize,
    pub(crate) dead_stores: usize,
    pub(crate) dead_vars: usize,
}

impl FnVarStats {
    pub(crate) fn any(self) -> bool {
        self.fwd_loads + self.dead_stores + self.dead_vars > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.fwd_loads += o.fwd_loads;
        self.dead_stores += o.dead_stores;
        self.dead_vars += o.dead_vars;
    }
}

pub(super) fn run(bytes: &[u8], do_fwd: bool) -> Option<(Vec<u8>, FnVarStats)> {
    let (info, ranges) = ModInfo::parse(bytes)?;
    let mut fn_words = Vec::with_capacity(ranges.len());
    let mut total = FnVarStats::default();
    for (s, e) in ranges {
        let mut fb = FnBlocks::split(&info.words[s..e])?;
        if !fb.blocks.is_empty() {
            total.add(opt_fn(&mut fb, &info, do_fwd));
        }
        fn_words.push(fb.into_words());
    }
    total.any().then(|| (info.finish(fn_words), total))
}

struct VarMeta {
    id: u32,
    init: Option<u32>,
    elem_ty: u32,
}

fn collect_non_escaping(fb: &FnBlocks, info: &ModInfo) -> Vec<VarMeta> {
    let mut cands: Vec<VarMeta> = Vec::new();
    let mut id_set: HashSet<u32> = HashSet::default();
    let mut scan = |iw: &[u32]| {
        if inst_op(iw) == OP_VARIABLE && iw.len() >= 4 && iw[3] == SC_FUNCTION {
            let elem_ty = info.ptr_elem_ty.get(&iw[1]).copied().unwrap_or(0);
            if elem_ty != 0 && !id_set.contains(&iw[2]) {
                id_set.insert(iw[2]);
                cands.push(VarMeta { id: iw[2], init: iw.get(4).copied(), elem_ty });
            }
        }
    };
    for iw in &fb.prefix {
        scan(iw);
    }
    if let Some((_, entry)) = fb.blocks.first() {
        for iw in entry {
            scan(iw);
        }
    }
    if cands.is_empty() {
        return cands;
    }
    let mut escaped: HashSet<u32> = HashSet::default();
    for (_, body) in &fb.blocks {
        for iw in body {
            let op = inst_op(iw);
            match op {
                OP_VARIABLE => {}
                OP_LOAD if iw.len() == 4 => {
                    // Only plain non-volatile loads of exact element type stay eligible.
                }
                OP_STORE if iw.len() == 3 => {
                    if id_set.contains(&iw[2]) {
                        escaped.insert(iw[2]);
                    }
                }
                _ => {
                    for_each_ref_id(iw, |rid| {
                        if id_set.contains(&rid) {
                            escaped.insert(rid);
                        }
                    });
                }
            }
        }
    }
    cands.retain(|v| !escaped.contains(&v.id));
    // Verify load types match variable element type (skip any mismatched type).
    let ty_by_id: HashMap<u32, u32> = cands.iter().map(|v| (v.id, v.elem_ty)).collect();
    let mut bad: HashSet<u32> = HashSet::default();
    for (_, body) in &fb.blocks {
        for iw in body {
            if inst_op(iw) == OP_LOAD
                && iw.len() == 4
                && let Some(&ety) = ty_by_id.get(&iw[3])
                && iw[1] != ety
            {
                bad.insert(iw[3]);
            }
        }
    }
    cands.retain(|v| !bad.contains(&v.id));
    cands
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lat {
    Unset,
    Val(u32),
    Over,
}

#[inline]
fn bit_set(bs: &mut [u64], i: usize) {
    bs[i >> 6] |= 1u64 << (i & 63);
}

#[inline]
fn bit_clr(bs: &mut [u64], i: usize) {
    bs[i >> 6] &= !(1u64 << (i & 63));
}

#[inline]
fn bit_get(bs: &[u64], i: usize) -> bool {
    (bs[i >> 6] >> (i & 63)) & 1 != 0
}

fn opt_fn(fb: &mut FnBlocks, info: &ModInfo, do_fwd: bool) -> FnVarStats {
    let mut st = FnVarStats::default();
    let mut vars = collect_non_escaping(fb, info);
    if vars.is_empty() {
        return st;
    }

    for _ in 0..MAX_ROUNDS {
        if vars.is_empty() {
            break;
        }
        let nvars = vars.len();
        let words = nvars.div_ceil(64);
        let vmap: HashMap<u32, usize> =
            vars.iter().enumerate().map(|(i, v)| (v.id, i)).collect();

        let lmap = fb.label_map();
        let succs = fb.succs(&lmap);
        let preds = FnBlocks::preds(&succs);
        let (idom, rpo) = fb.idom(&succs);
        let nb = fb.blocks.len();

        let mut def_blk: HashMap<u32, usize> = HashMap::default();
        for (bi, (_, body)) in fb.blocks.iter().enumerate() {
            if idom[bi] == usize::MAX {
                continue;
            }
            for iw in body {
                if let Some(d) = inst_def(iw) {
                    def_blk.insert(d, bi);
                }
            }
        }
        let param_ids: HashSet<u32> =
            fb.prefix.iter().filter_map(|iw| inst_def(iw)).collect();
        let is_dom = |val: u32, bi: usize| -> bool {
            if info.const_ids.contains(&val) || param_ids.contains(&val) {
                return true;
            }
            match def_blk.get(&val) {
                Some(&db) => FnBlocks::dominates(&idom, db, bi),
                None => false,
            }
        };

        let mut round_changed = false;
        let mut fwd_dead_loads: HashSet<(usize, usize)> = HashSet::default();
        if do_fwd {
        // 0. Fast single-store dominator forwarding (handles loop-invariant Function vars
        //    written once before a loop and read inside, bypassing backedge pessimism).
        let mut store_sites: Vec<Vec<(usize, usize, u32)>> = vec![Vec::new(); nvars];
        for &bi in &rpo {
            for (ii, iw) in fb.blocks[bi].1.iter().enumerate() {
                if inst_op(iw) == OP_STORE
                    && iw.len() == 3
                    && let Some(&vi) = vmap.get(&iw[1])
                {
                    store_sites[vi].push((bi, ii, iw[2]));
                }
            }
        }
        let mut single_alias: HashMap<u32, u32> = HashMap::default();
        let mut single_dead_loads: HashSet<(usize, usize)> = HashSet::default();
        for (vi, sites) in store_sites.iter().enumerate() {
            let (def_bi, def_ii, val) = if sites.is_empty() {
                let Some(init) = vars[vi].init else { continue };
                (0usize, usize::MAX, init)
            } else if sites.len() == 1 && vars[vi].init.is_none() {
                sites[0]
            } else {
                continue;
            };
            let vid = vars[vi].id;
            for &bi in &rpo {
                let strictly_dom = def_bi == bi || FnBlocks::dominates(&idom, def_bi, bi);
                if !strictly_dom {
                    continue;
                }
                for (ii, iw) in fb.blocks[bi].1.iter().enumerate() {
                    if inst_op(iw) != OP_LOAD || iw.len() != 4 || iw[3] != vid {
                        continue;
                    }
                    if def_bi == bi && def_ii != usize::MAX && ii <= def_ii {
                        continue;
                    }
                    if iw[2] != val && is_dom(val, bi) {
                        single_alias.insert(iw[2], val);
                        single_dead_loads.insert((bi, ii));
                        st.fwd_loads += 1;
                    }
                }
            }
        }
        if !single_dead_loads.is_empty() {
            round_changed = true;
            for (bi, (_, body)) in fb.blocks.iter_mut().enumerate() {
                let mut out = Vec::with_capacity(body.len());
                for (ii, mut iw) in body.drain(..).enumerate() {
                    if single_dead_loads.contains(&(bi, ii)) {
                        continue;
                    }
                    remap_value_ids(&mut iw, &single_alias);
                    out.push(iw);
                }
                *body = out;
            }
        }

        // 1. Forward reaching-value propagation (strictly conservative at merges).
        let mut out_lat: Vec<Option<Vec<Lat>>> = vec![None; nb];
        let mut alias: HashMap<u32, u32> = HashMap::default();

        let mut entry_in = vec![Lat::Unset; nvars];
        for (vi, v) in vars.iter().enumerate() {
            if let Some(init) = v.init {
                entry_in[vi] = Lat::Val(init);
            }
        }
        for _iter in 0..8 {
            let mut lat_changed = false;
            for &bi in &rpo {
                let mut cur = if bi == 0 {
                    entry_in.clone()
                } else {
                    let mut m = vec![Lat::Over; nvars];
                    let rpreds: Vec<usize> =
                        preds[bi].iter().copied().filter(|&p| idom[p] != usize::MAX).collect();
                    if !rpreds.is_empty() && rpreds.iter().all(|&p| out_lat[p].is_some()) {
                        for (vi, slot) in m.iter_mut().enumerate().take(nvars) {
                            let first = out_lat[rpreds[0]].as_ref().unwrap()[vi];
                            if let Lat::Val(x) = first
                                && rpreds[1..]
                                    .iter()
                                    .all(|&p| out_lat[p].as_ref().unwrap()[vi] == Lat::Val(x))
                                && is_dom(x, bi)
                            {
                                *slot = Lat::Val(x);
                            }
                        }
                    }
                    m
                };
                for iw in &fb.blocks[bi].1 {
                    let op = inst_op(iw);
                    if op == OP_STORE
                        && iw.len() == 3
                        && let Some(&vi) = vmap.get(&iw[1])
                    {
                        cur[vi] = Lat::Val(iw[2]);
                    }
                }
                if out_lat[bi].as_ref() != Some(&cur) {
                    out_lat[bi] = Some(cur);
                    lat_changed = true;
                }
            }
            if !lat_changed {
                break;
            }
        }

        for &bi in &rpo {
            let mut cur = if bi == 0 {
                entry_in.clone()
            } else {
                let mut m = vec![Lat::Over; nvars];
                let rpreds: Vec<usize> =
                    preds[bi].iter().copied().filter(|&p| idom[p] != usize::MAX).collect();
                if !rpreds.is_empty() && rpreds.iter().all(|&p| out_lat[p].is_some()) {
                    for (vi, slot) in m.iter_mut().enumerate().take(nvars) {
                        let first = out_lat[rpreds[0]].as_ref().unwrap()[vi];
                        if let Lat::Val(x) = first
                            && rpreds[1..]
                                .iter()
                                .all(|&p| out_lat[p].as_ref().unwrap()[vi] == Lat::Val(x))
                            && is_dom(x, bi)
                        {
                            *slot = Lat::Val(x);
                        }
                    }
                }
                m
            };
            for (ii, iw) in fb.blocks[bi].1.iter().enumerate() {
                let op = inst_op(iw);
                if op == OP_STORE
                    && iw.len() == 3
                    && let Some(&vi) = vmap.get(&iw[1])
                {
                    let mut val = iw[2];
                    for _ in 0..8 {
                        match alias.get(&val) {
                            Some(&n) if n != val => val = n,
                            _ => break,
                        }
                    }
                    cur[vi] = Lat::Val(val);
                } else if op == OP_LOAD
                    && iw.len() == 4
                    && let Some(&vi) = vmap.get(&iw[3])
                    && let Lat::Val(val) = cur[vi]
                    && val != iw[2]
                    && is_dom(val, bi)
                {
                    alias.insert(iw[2], val);
                    fwd_dead_loads.insert((bi, ii));
                    st.fwd_loads += 1;
                    round_changed = true;
                }
            }
        }

        if !fwd_dead_loads.is_empty() {
            for (bi, (_, body)) in fb.blocks.iter_mut().enumerate() {
                let mut out = Vec::with_capacity(body.len());
                for (ii, mut iw) in body.drain(..).enumerate() {
                    if fwd_dead_loads.contains(&(bi, ii)) {
                        continue;
                    }
                    remap_value_ids(&mut iw, &alias);
                    out.push(iw);
                }
                *body = out;
            }
        }
        } // if do_fwd

        // 2. Backward liveness DSE over reachable blocks.
        let mut use_bd = vec![vec![0u64; words]; nb];
        let mut def_b = vec![vec![0u64; words]; nb];
        for (bi, (_, body)) in fb.blocks.iter().enumerate() {
            if idom[bi] == usize::MAX {
                continue;
            }
            for iw in body {
                let op = inst_op(iw);
                if op == OP_LOAD
                    && iw.len() == 4
                    && let Some(&vi) = vmap.get(&iw[3])
                {
                    if !bit_get(&def_b[bi], vi) {
                        bit_set(&mut use_bd[bi], vi);
                    }
                } else if op == OP_STORE
                    && iw.len() == 3
                    && let Some(&vi) = vmap.get(&iw[1])
                {
                    bit_set(&mut def_b[bi], vi);
                }
            }
        }
        let mut live_in = vec![vec![0u64; words]; nb];
        let mut live_out = vec![vec![0u64; words]; nb];
        loop {
            let mut ch = false;
            for &bi in rpo.iter().rev() {
                let mut lo = vec![0u64; words];
                for &s in &succs[bi] {
                    if idom[s] != usize::MAX {
                        for k in 0..words {
                            lo[k] |= live_in[s][k];
                        }
                    }
                }
                let mut li = vec![0u64; words];
                for k in 0..words {
                    li[k] = use_bd[bi][k] | (lo[k] & !def_b[bi][k]);
                }
                if lo != live_out[bi] || li != live_in[bi] {
                    live_out[bi] = lo;
                    live_in[bi] = li;
                    ch = true;
                }
            }
            if !ch {
                break;
            }
        }
        let mut dead_stores: HashSet<(usize, usize)> = HashSet::default();
        for &bi in &rpo {
            let mut live = live_out[bi].clone();
            let body = &fb.blocks[bi].1;
            for ii in (0..body.len()).rev() {
                let iw = &body[ii];
                let op = inst_op(iw);
                if op == OP_STORE
                    && iw.len() == 3
                    && let Some(&vi) = vmap.get(&iw[1])
                {
                    if !bit_get(&live, vi) {
                        dead_stores.insert((bi, ii));
                        st.dead_stores += 1;
                        round_changed = true;
                    } else {
                        bit_clr(&mut live, vi);
                    }
                } else if op == OP_LOAD
                    && iw.len() == 4
                    && let Some(&vi) = vmap.get(&iw[3])
                {
                    bit_set(&mut live, vi);
                }
            }
        }
        if !dead_stores.is_empty() {
            for (bi, (_, body)) in fb.blocks.iter_mut().enumerate() {
                let mut out = Vec::with_capacity(body.len());
                for (ii, iw) in body.drain(..).enumerate() {
                    if !dead_stores.contains(&(bi, ii)) {
                        out.push(iw);
                    }
                }
                *body = out;
            }
        }

        // 3. Remove any non-escaping Function variable with zero remaining loads.
        let mut has_load = vec![false; nvars];
        for (_, body) in &fb.blocks {
            for iw in body {
                if inst_op(iw) == OP_LOAD
                    && iw.len() == 4
                    && let Some(&vi) = vmap.get(&iw[3])
                {
                    has_load[vi] = true;
                }
            }
        }
        let dead_ids: HashSet<u32> = vars
            .iter()
            .enumerate()
            .filter(|&(vi, _)| !has_load[vi])
            .map(|(_, v)| v.id)
            .collect();
        if !dead_ids.is_empty() {
            st.dead_vars += dead_ids.len();
            round_changed = true;
            fb.prefix.retain(|iw| !(inst_op(iw) == OP_VARIABLE && iw.len() >= 4 && dead_ids.contains(&iw[2])));
            for (_, body) in &mut fb.blocks {
                body.retain(|iw| {
                    let op = inst_op(iw);
                    !(op == OP_VARIABLE && iw.len() >= 4 && dead_ids.contains(&iw[2]))
                        && !(op == OP_STORE && iw.len() >= 2 && dead_ids.contains(&iw[1]))
                });
            }
            vars.retain(|v| !dead_ids.contains(&v.id));
        }

        if !round_changed {
            break;
        }
    }
    st
}
