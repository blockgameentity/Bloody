//! Memory & `Function`-variable sub-passes for [`super::cull_mesh_slim`]:
//! - `fn_var_fwd_and_dse`: same-block and all-preds-agree store-to-load forwarding + exact
//!   backward-liveness dead-store elimination on scalar non-escaping `Function` variables.
//! - `scoped_mem_gvn`: per-variable `NonWritable` `StorageBuffer` GVN + kill-aware
//!   `PhysicalStorageBuffer` dominator GVN + `OpUMulExtended`/`OpAccessChain`/pure GVN.
//! - `hoist_lca_safe`: `hoist_gate`-gated non-speculative LCA hoisting of `NonWritable` SB
//!   root loads (const indices) and nested `zero_redirect`-safe PSB loads.

use std::collections::{HashMap, HashSet, VecDeque};

use victory_shader::guard_flat::{ZEROS_AT, ZEROS_BYTES};
use victory_spirv::enums::{StorageClass, memory_access};

use super::cull_mesh_slim::{
    Block, Cfg, ModMeta, OP_ACCESS_CHAIN, OP_CONTROL_BARRIER, OP_CONVERT_U_TO_PTR, OP_COPY_MEM,
    OP_COPY_MEM_SIZED, OP_COPY_OBJECT, OP_FUNCTION_CALL, OP_IADD, OP_IMAGE_WRITE, OP_IN_BOUNDS_AC,
    OP_LOAD, OP_MEMORY_BARRIER, OP_STORE, OP_UMUL_EXT, OP_VARIABLE, apply_remove, def_id_w, gate,
    lca, resolve, rewrite_all,
};
use super::guard_spv::{OP_EXT_INST, OP_SELECT, rewrite_values};
use super::late_gvn::{is_commutative_exact, is_cse_eligible, is_literal_tail};

const SC_FN: u32 = StorageClass::Function as u32;
const SC_PRIV: u32 = StorageClass::Private as u32;
const SC_OUT: u32 = StorageClass::Output as u32;
const SC_WG: u32 = StorageClass::Workgroup as u32;
const SC_SB: u32 = StorageClass::StorageBuffer as u32;
const SC_PSB: u32 = StorageClass::PhysicalStorageBuffer as u32;
const SEM_NON_WG_MASK: u32 = 0x2 | 0x40 | 0x80 | 0x800 | 0x1000 | 0x2000 | 0x4000 | 0x8000;
const MEM_UNSAFE_FLAGS: u32 = 0x1 | 0x8 | 0x10;
const MAX_ZERO_OFF: u64 = (ZEROS_BYTES - 1) as u64;

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key { op: u32, ty: u32, dec: u8, args: Vec<u32> }

#[inline]
fn plain_mem(flags: &[u32]) -> bool {
    matches!(flags, [] | [memory_access::ALIGNED, _])
}

fn is_ac(op: u32) -> bool { op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC }

/// Scalar/vector non-escaping `Function` variable forwarding and dead-store elimination.
pub(super) fn fn_var_fwd_and_dse(
    blocks: &mut [Block], cfg: &Cfg, meta: &ModMeta,
    protected: &victory_spirv::det::HashSet<u32>,
    deleted: &mut HashSet<u32>, dse_out: &mut usize,
) -> usize {
    let mut vars: HashMap<u32, u32> = HashMap::new(); // var_id -> elem_ty
    for iw in blocks.iter().flat_map(|b| &b.insts) {
        if (iw[0] & 0xffff) == OP_VARIABLE && iw.len() >= 4 && iw[3] == SC_FN
            && meta.dec_state.get(&iw[2]).copied().unwrap_or(0) == 0
            && !meta.bad_vars.contains(&iw[2])
            && let Some(&et) = meta.ptr_elem.get(&iw[1])
            && meta.scalar_tys.contains(&et)
        { vars.insert(iw[2], et); }
    }
    if vars.is_empty() { return 0; }
    // Drop any variable that escapes beyond direct plain OpLoad/OpStore.
    let mut escaped = HashSet::new();
    for iw in blocks.iter().flat_map(|b| &b.insts) {
        let op = iw[0] & 0xffff;
        if op == OP_VARIABLE { continue; }
        if op == OP_LOAD && iw.len() >= 4 && plain_mem(&iw[4..]) { continue; }
        if op == OP_STORE && iw.len() >= 3 && plain_mem(&iw[3..]) {
            if vars.contains_key(&iw[2]) { escaped.insert(iw[2]); }
            continue;
        }
        let mut tmp = iw[1..].to_vec();
        rewrite_values(op, &mut tmp, |id| {
            if vars.contains_key(&id) { escaped.insert(id); }
            id
        });
    }
    for v in escaped { vars.remove(&v); }
    if vars.is_empty() { return 0; }
    let mut def_ty: HashMap<u32, u32> = meta.const_u64.iter().map(|(&id, &(t, _))| (id, t)).collect();
    if meta.true_id != 0 { def_ty.insert(meta.true_id, meta.bool_ty); }
    if meta.false_id != 0 { def_ty.insert(meta.false_id, meta.bool_ty); }
    let mut def_blk: HashMap<u32, usize> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for iw in &b.insts {
            if let Some(id) = def_id_w(iw) && iw.len() >= 2 { def_ty.insert(id, iw[1]); def_blk.insert(id, bi); }
        }
    }
    let n = blocks.len();
    // Forward dataflow: same-block always; cross-block only when all reachable preds agree
    // and the stored value dominates the block entry (prevents invalid SSA uses).
    let mut in_avail: Vec<HashMap<u32, u32>> = vec![HashMap::new(); n];
    let mut out_avail: Vec<HashMap<u32, u32>> = vec![HashMap::new(); n];
    let mut fwd_alias: HashMap<u32, u32> = HashMap::new();
    let mut fwd_remove: HashSet<(usize, usize)> = HashSet::new();
    let mut rpo = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut st = vec![(0usize, 0usize)];
    if cfg.reachable[0] { seen[0] = true; }
    while let Some((u, i)) = st.pop() {
        if i < cfg.succs[u].len() {
            st.push((u, i + 1));
            let v = cfg.succs[u][i];
            if cfg.reachable[v] && !seen[v] { seen[v] = true; st.push((v, 0)); }
        } else { rpo.push(u); }
    }
    rpo.reverse();
    // One conservative pass in RPO: loop headers start empty (unless only entry feeds them).
    let loop_hdrs: HashSet<usize> = blocks.iter().enumerate()
        .filter(|(_, b)| b.insts.iter().any(|iw| (iw[0] & 0xffff) == 246))
        .map(|(bi, _)| bi).collect();
    for &bi in &rpo {
        let mut avail = HashMap::new();
        if bi != 0 && !loop_hdrs.contains(&bi) {
            let rpreds: Vec<usize> = cfg.preds[bi].iter().copied().filter(|&p| cfg.reachable[p]).collect();
            if let Some((&first, rest)) = rpreds.split_first() {
                for (&var, &val) in &out_avail[first] {
                    if rest.iter().all(|&p| out_avail[p].get(&var) == Some(&val))
                        && def_blk.get(&val).is_none_or(|&db| cfg.iv.contains(db, bi))
                    { avail.insert(var, val); }
                }
            }
        }
        in_avail[bi] = avail.clone();
        for (ii, iw) in blocks[bi].insts.iter().enumerate() {
            let op = iw[0] & 0xffff;
            if op == OP_STORE && iw.len() >= 3 && vars.contains_key(&iw[1]) {
                let v = resolve(&fwd_alias, iw[2]);
                if def_ty.get(&v) == vars.get(&iw[1]) { avail.insert(iw[1], v); }
                else { avail.remove(&iw[1]); }
            } else if op == OP_LOAD && iw.len() >= 4 && vars.contains_key(&iw[3])
                && meta.dec_state.get(&iw[2]).copied().unwrap_or(0) == 0
                && let Some(&val) = avail.get(&iw[3])
                && def_ty.get(&val) == Some(&iw[1])
                && def_blk.get(&val).is_none_or(|&db| cfg.iv.contains(db, bi))
            {
                fwd_alias.insert(iw[2], val);
                deleted.insert(iw[2]);
                fwd_remove.insert((bi, ii));
            }
        }
        out_avail[bi] = avail;
    }
    let fwd_count = fwd_alias.len();
    if fwd_count > 0 {
        apply_remove(blocks, &fwd_remove);
        rewrite_all(blocks, &fwd_alias);
    }
    // Exact backward liveness DSE on non-escaping unprotected Function variables (chunked in 64-var groups).
    let var_list: Vec<u32> = vars.keys().copied().filter(|v| !protected.contains(v)).collect();
    let mut dse_remove: HashSet<(usize, usize)> = HashSet::new();
    for chunk in var_list.chunks(64) {
        let idx_of: HashMap<u32, u32> = chunk.iter().enumerate().map(|(k, &v)| (v, k as u32)).collect();
        let mut live_in = vec![0u64; n];
        loop {
            let mut changed = false;
            for &bi in rpo.iter().rev() {
                let mut live = 0u64;
                for &s in &cfg.succs[bi] { if cfg.reachable[s] { live |= live_in[s]; } }
                for iw in blocks[bi].insts.iter().rev() {
                    let op = iw[0] & 0xffff;
                    if op == OP_STORE && iw.len() >= 3 && let Some(&k) = idx_of.get(&iw[1]) {
                        live &= !(1u64 << k);
                    } else if op == OP_LOAD && iw.len() >= 4 && let Some(&k) = idx_of.get(&iw[3]) {
                        live |= 1u64 << k;
                    }
                }
                if live != live_in[bi] { live_in[bi] = live; changed = true; }
            }
            if !changed { break; }
        }
        for &bi in &rpo {
            let mut live = 0u64;
            for &s in &cfg.succs[bi] { if cfg.reachable[s] { live |= live_in[s]; } }
            for (ii, iw) in blocks[bi].insts.iter().enumerate().rev() {
                let op = iw[0] & 0xffff;
                if op == OP_STORE && iw.len() >= 3 && let Some(&k) = idx_of.get(&iw[1]) {
                    if (live & (1u64 << k)) == 0 { dse_remove.insert((bi, ii)); }
                    else { live &= !(1u64 << k); }
                } else if op == OP_LOAD && iw.len() >= 4 && let Some(&k) = idx_of.get(&iw[3]) {
                    live |= 1u64 << k;
                }
            }
        }
    }
    *dse_out = dse_remove.len();
    apply_remove(blocks, &dse_remove);
    fwd_count
}

struct PtrInfo {
    sc_of: HashMap<u32, u32>,
    sb_ro_ptr: HashMap<u32, u32>,
    const_sb_ro_ac: HashSet<u32>,
    u2p_addr: HashMap<u32, u32>,
    bad_ptrs: HashSet<u32>,
    non_buf_imgs: HashSet<u32>,
    defs: HashMap<u32, Vec<u32>>,
    zero_pages: HashSet<u32>,
}

fn build_ptr_info(blocks: &[Block], meta: &ModMeta) -> PtrInfo {
    let mut pi = PtrInfo {
        sc_of: meta.var_sc.clone(),
        sb_ro_ptr: meta.sb_ro_vars.iter().map(|&v| (v, v)).collect(),
        const_sb_ro_ac: HashSet::new(),
        u2p_addr: HashMap::new(),
        bad_ptrs: meta.bad_vars.clone(),
        non_buf_imgs: HashSet::new(),
        defs: HashMap::new(),
        zero_pages: HashSet::new(),
    };
    let mut priv_slot62_stores: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut slot62_acs: HashSet<u32> = HashSet::new();
    let mut slot62_hdrs: HashSet<u32> = HashSet::new();
    for iw in blocks.iter().flat_map(|b| &b.insts) {
        let op = iw[0] & 0xffff;
        if let Some(id) = def_id_w(iw) && iw.len() >= 2 {
            pi.defs.insert(id, iw.clone());
            if let Some(&sc) = meta.ptr_sc.get(&iw[1]) { pi.sc_of.insert(id, sc); }
            if meta.non_buf_img_tys.contains(&iw[1]) { pi.non_buf_imgs.insert(id); }
            if is_ac(op) && iw.len() >= 4 {
                if pi.bad_ptrs.contains(&iw[3]) { pi.bad_ptrs.insert(id); }
                if let Some(&v) = pi.sb_ro_ptr.get(&iw[3]) { pi.sb_ro_ptr.insert(id, v); }
                if meta.sb_ro_vars.contains(&iw[3])
                    && iw[4..].iter().all(|a| meta.const_u64.contains_key(a))
                { pi.const_sb_ro_ac.insert(id); }
                if meta.var_sc.get(&iw[3]).copied() == Some(SC_SB) && iw.len() == 6
                    && meta.const_u64.get(&iw[4]).is_some_and(|&(_, v)| v == 0)
                    && meta.const_u64.get(&iw[5]).is_some_and(|&(_, v)| v == 62)
                { slot62_acs.insert(id); }
            } else if op == OP_COPY_OBJECT && iw.len() == 4 {
                if let Some(&v) = pi.sb_ro_ptr.get(&iw[3]) { pi.sb_ro_ptr.insert(id, v); }
                if let Some(&a) = pi.u2p_addr.get(&iw[3]) { pi.u2p_addr.insert(id, a); }
                if pi.bad_ptrs.contains(&iw[3]) { pi.bad_ptrs.insert(id); }
            } else if op == OP_CONVERT_U_TO_PTR && iw.len() == 4 {
                pi.u2p_addr.insert(id, iw[3]);
            } else if op == OP_LOAD && iw.len() >= 4 && iw[1] == meta.u64_ty && slot62_acs.contains(&iw[3]) {
                slot62_hdrs.insert(id);
            }
        }
        if op == OP_STORE && iw.len() >= 3 && meta.var_sc.get(&iw[1]).copied() == Some(SC_PRIV) {
            priv_slot62_stores.entry(iw[1]).or_default().push(iw[2]);
        }
    }
    // Trace slot-62 header through uniquely-stored Private variables (e.g. %60 in 682e3ecc).
    let mut priv_hdrs: HashSet<u32> = HashSet::new();
    for (pv, vals) in priv_slot62_stores {
        if vals.len() == 1 && slot62_hdrs.contains(&vals[0]) { priv_hdrs.insert(pv); }
    }
    for iw in blocks.iter().flat_map(|b| &b.insts) {
        if (iw[0] & 0xffff) == OP_LOAD && iw.len() >= 4 && iw[1] == meta.u64_ty && priv_hdrs.contains(&iw[3]) {
            slot62_hdrs.insert(iw[2]);
        }
    }
    for iw in blocks.iter().flat_map(|b| &b.insts) {
        if (iw[0] & 0xffff) == OP_IADD && iw.len() == 5 && iw[1] == meta.u64_ty {
            let is_zp = |x: u32| meta.const_u64.get(&x).is_some_and(|&(_, v)| v == ZEROS_AT as u64);
            if (slot62_hdrs.contains(&iw[3]) && is_zp(iw[4])) || (slot62_hdrs.contains(&iw[4]) && is_zp(iw[3])) {
                pi.zero_pages.insert(iw[2]);
            }
        }
    }
    pi
}

fn is_psb_kill(iw: &[u32], meta: &ModMeta, pi: &PtrInfo) -> bool {
    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
    match op {
        OP_STORE => o.len() < 2 || !plain_mem(&o[2..]) || !pi.sc_of.get(&o[0]).is_some_and(|&sc| {
            sc == SC_FN || sc == SC_PRIV || sc == SC_OUT || sc == SC_WG
        }),
        OP_IMAGE_WRITE => !o.first().is_some_and(|img| pi.non_buf_imgs.contains(img)),
        OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => {
            let sem = if op == OP_CONTROL_BARRIER { o.get(2) } else { o.get(1) };
            sem.and_then(|id| meta.const_u64.get(id)).is_none_or(|&(_, s)| (s as u32 & SEM_NON_WG_MASK) != 0)
        }
        OP_EXT_INST => o.len() < 4 || o[2] != meta.glsl_id || matches!(o[3], 35 | 51),
        OP_FUNCTION_CALL => true,
        OP_COPY_MEM | OP_COPY_MEM_SIZED => true,
        227..=242 | 98..=99 => true,
        _ => false,
    }
}

fn compute_psb_dirty_entry(blocks: &[Block], cfg: &Cfg, meta: &ModMeta, pi: &PtrInfo) -> Vec<bool> {
    let n = blocks.len();
    let mut dirty = vec![false; n];
    let mut q = VecDeque::new();
    for (bi, b) in blocks.iter().enumerate() {
        if !cfg.reachable[bi] { continue; }
        if b.insts.iter().any(|iw| is_psb_kill(iw, meta, pi)) {
            for &s in &cfg.succs[bi] {
                if cfg.reachable[s] && !dirty[s] { dirty[s] = true; q.push_back(s); }
            }
        }
    }
    while let Some(u) = q.pop_front() {
        for &v in &cfg.succs[u] {
            if cfg.reachable[v] && !dirty[v] { dirty[v] = true; q.push_back(v); }
        }
    }
    dirty
}

fn is_unsafe_load(iw: &[u32], pi: &PtrInfo) -> bool {
    iw.len() < 4 || pi.bad_ptrs.contains(&iw[3]) || iw.get(4).is_some_and(|&m| (m & MEM_UNSAFE_FLAGS) != 0)
}

fn compute_bar_dirty_entry(blocks: &[Block], cfg: &Cfg) -> Vec<bool> {
    let n = blocks.len();
    let mut dirty = vec![false; n];
    let mut q = VecDeque::new();
    for (bi, b) in blocks.iter().enumerate() {
        if !cfg.reachable[bi] { continue; }
        if b.insts.iter().any(|iw| (iw[0] & 0xffff) == OP_CONTROL_BARRIER) {
            for &s in &cfg.succs[bi] {
                if cfg.reachable[s] && !dirty[s] { dirty[s] = true; q.push_back(s); }
            }
        }
    }
    while let Some(u) = q.pop_front() {
        for &v in &cfg.succs[u] {
            if cfg.reachable[v] && !dirty[v] { dirty[v] = true; q.push_back(v); }
        }
    }
    dirty
}

/// Kill-aware dominator-tree GVN over NonWritable SB loads, kill-free PSB loads,
/// `OpUMulExtended`, `OpAccessChain`, and `late_gvn::is_cse_eligible` pure ops.
/// Respects `OpControlBarrier` phases and `hoist_gate::Gate` so peak live dwords
/// never regress across warp sync points in large culling/mesh kernels.
pub(super) fn scoped_mem_gvn(
    blocks: &mut [Block], cfg: &Cfg, meta: &ModMeta, cap: u32, deleted: &mut HashSet<u32>,
) -> (usize, usize, usize) {
    let pi = build_ptr_info(blocks, meta);
    let dirty_entry = compute_psb_dirty_entry(blocks, cfg, meta, &pi);
    let bar_dirty = compute_bar_dirty_entry(blocks, cfg);
    let mut g = gate(blocks, cfg, meta, Some(cap));
    let (mut sb_cnt, mut psb_cnt, mut pure_cnt) = (0usize, 0usize, 0usize);
    let (mut alias, mut remove) = (HashMap::<u32, u32>::new(), HashSet::new());
    let (mut pure_tbl, mut sb_tbl, mut psb_tbl) = (
        HashMap::<Key, (u32, usize, usize)>::new(),
        HashMap::<Key, (u32, usize, usize)>::new(),
        HashMap::<Key, (u32, usize, usize)>::new(),
    );
    type Frame = (
        Vec<Key>, Vec<Key>, Vec<Key>,
        Option<HashMap<Key, (u32, usize, usize)>>,
        Option<HashMap<Key, (u32, usize, usize)>>,
        Option<HashMap<Key, (u32, usize, usize)>>,
    );
    let mut stack: Vec<(usize, Option<Frame>)> = vec![(0, None)];
    while let Some((bi, undo)) = stack.pop() {
        if let Some((pk, sk, bk, saved_psb, saved_sb, saved_pure)) = undo {
            if let Some(prev) = saved_pure { pure_tbl = prev; } else { for k in pk { pure_tbl.remove(&k); } }
            if let Some(prev) = saved_sb { sb_tbl = prev; } else { for k in sk { sb_tbl.remove(&k); } }
            if let Some(prev) = saved_psb { psb_tbl = prev; } else { for k in bk { psb_tbl.remove(&k); } }
            continue;
        }
        let has_kill = blocks[bi].insts.iter().any(|iw| is_psb_kill(iw, meta, &pi));
        let has_bar = blocks[bi].insts.iter().any(|iw| (iw[0] & 0xffff) == OP_CONTROL_BARRIER);
        let clear_all = bar_dirty[bi];
        let saved_psb = if dirty_entry[bi] || has_kill || clear_all || has_bar { Some(psb_tbl.clone()) } else { None };
        let saved_sb = if clear_all || has_bar { Some(sb_tbl.clone()) } else { None };
        let saved_pure = if clear_all || has_bar { Some(pure_tbl.clone()) } else { None };
        if clear_all { pure_tbl.clear(); sb_tbl.clear(); psb_tbl.clear(); }
        else if dirty_entry[bi] { psb_tbl.clear(); }
        let (mut p_add, mut s_add, mut b_add) = (Vec::new(), Vec::new(), Vec::new());
        for (ii, iw) in blocks[bi].insts.iter().enumerate() {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if op == OP_CONTROL_BARRIER {
                pure_tbl.clear(); sb_tbl.clear(); psb_tbl.clear();
                p_add.clear(); s_add.clear(); b_add.clear();
                continue;
            }
            if is_psb_kill(iw, meta, &pi) {
                psb_tbl.clear();
                b_add.clear();
                continue;
            }
            if o.len() < 2 { continue; }
            let dec = meta.dec_state.get(&o[1]).copied().unwrap_or(0);
            if dec == 2 { continue; }
            let (kind, comm, mut args) = if is_ac(op) && o.len() >= 3 {
                (0u8, false, o[2..].to_vec())
            } else if op == OP_UMUL_EXT && o.len() == 4 {
                (0, true, o[2..].to_vec())
            } else if op == OP_LOAD && !is_unsafe_load(iw, &pi) {
                let ptr = resolve(&alias, o[2]);
                let mem = o[3..].to_vec();
                if pi.sb_ro_ptr.contains_key(&o[2]) {
                    let mut a = vec![ptr]; a.extend(mem);
                    (1, false, a)
                } else if pi.sc_of.get(&o[2]).copied() == Some(SC_PSB) {
                    let addr = pi.u2p_addr.get(&o[2]).copied().unwrap_or(o[2]);
                    let mut a = vec![resolve(&alias, addr)]; a.extend(mem);
                    (2, false, a)
                } else { continue; }
            } else if is_cse_eligible(op, &o[2..], meta.glsl_id) {
                (0, is_commutative_exact(op), o[2..].to_vec())
            } else { continue; };
            for (p, a) in args.iter_mut().enumerate() {
                if kind == 0 && !is_literal_tail(op, p) { *a = resolve(&alias, *a); }
            }
            if comm && args.len() == 2 && args[0] > args[1] { args.swap(0, 1); }
            let key = Key { op, ty: o[0], dec, args };
            let tbl = match kind { 1 => &mut sb_tbl, 2 => &mut psb_tbl, _ => &mut pure_tbl };
            if let Some(&(prev, prev_bi, prev_ii)) = tbl.get(&key) {
                let same_blk = prev_bi == bi;
                let admit = if same_blk {
                    true
                } else if blocks.len() <= 200 && !bar_dirty[bi] && !has_bar {
                    true
                } else if kind == 0 && meta.widths.cheap_address(op, o[0], &key.args) {
                    false
                } else if cfg.nests[prev_bi] != cfg.nests[bi] {
                    false
                } else if kind != 0 && meta.type_bytes.get(&o[0]).copied().unwrap_or(0) >= 8 && blocks.len() > 200 {
                    // On huge multi-branch culling/mesh shaders, avoid keeping wide (>= 8 B) loads
                    // live across distant blocks unless in the same block or gated strictly.
                    false
                } else {
                    g.admit(prev_bi, Some(prev), &[(prev_bi, prev_ii, prev), (bi, ii, o[1])], &[])
                };
                if admit {
                    alias.insert(o[1], prev);
                    deleted.insert(o[1]);
                    remove.insert((bi, ii));
                    match kind { 1 => sb_cnt += 1, 2 => psb_cnt += 1, _ => pure_cnt += 1 }
                }
            } else {
                tbl.insert(key.clone(), (o[1], bi, ii));
                match kind { 1 => s_add.push(key), 2 => b_add.push(key), _ => p_add.push(key) }
            }
        }
        stack.push((bi, Some((p_add, s_add, b_add, saved_psb, saved_sb, saved_pure))));
        for &c in cfg.children[bi].iter().rev() {
            if cfg.reachable[c] { stack.push((c, None)); }
        }
    }
    if !alias.is_empty() { apply_remove(blocks, &remove); rewrite_all(blocks, &alias); }
    (sb_cnt, psb_cnt, pure_cnt)
}

fn peel_base_off(addr: u32, elem_bytes: u64, pi: &PtrInfo, meta: &ModMeta) -> (u32, u64, Option<u32>) {
    if let Some(iw) = pi.defs.get(&addr) && (iw[0] & 0xffff) == OP_IADD && iw.len() == 5 {
        if let Some(&(_, c)) = meta.const_u64.get(&iw[4]) && c.saturating_add(elem_bytes) <= MAX_ZERO_OFF {
            return (iw[3], c, Some(iw[4]));
        }
        if let Some(&(_, c)) = meta.const_u64.get(&iw[3]) && c.saturating_add(elem_bytes) <= MAX_ZERO_OFF {
            return (iw[4], c, Some(iw[3]));
        }
    }
    (addr, 0, None)
}

fn is_nested_zero_redir(addr: u32, elem_bytes: u64, pi: &PtrInfo, meta: &ModMeta, depth: u32) -> bool {
    if depth == 0 { return false; }
    let Some(iw) = pi.defs.get(&addr) else { return false };
    let op = iw[0] & 0xffff;
    if op == OP_IADD && iw.len() == 5 {
        if let Some(&(_, c)) = meta.const_u64.get(&iw[4]) && c.saturating_add(elem_bytes) <= MAX_ZERO_OFF {
            return is_nested_zero_redir(iw[3], c.saturating_add(elem_bytes), pi, meta, depth - 1);
        }
        if let Some(&(_, c)) = meta.const_u64.get(&iw[3]) && c.saturating_add(elem_bytes) <= MAX_ZERO_OFF {
            return is_nested_zero_redir(iw[4], c.saturating_add(elem_bytes), pi, meta, depth - 1);
        }
        return false;
    }
    if op == OP_SELECT && iw.len() == 6 {
        let ok = |arm: u32| pi.zero_pages.contains(&arm) || is_nested_zero_redir(arm, elem_bytes, pi, meta, depth - 1);
        return ok(iw[5]) && (pi.zero_pages.contains(&iw[4]) || elem_bytes <= MAX_ZERO_OFF);
    }
    false
}

/// Non-speculative LCA hoisting for `NonWritable` SB root loads (const indices) and
/// kill-free nested `zero_redirect`-safe PSB loads (keyed by `(base, const_off)` so
/// sibling branches with separate `OpIAdd`/`OpConvertUToPtr` merge), gated by `hoist_gate::Gate`.
pub(super) fn hoist_lca_safe(
    blocks: &mut [Block], cfg: &Cfg, meta: &ModMeta,
    bound: &mut u32, _new_consts: &mut Vec<Vec<u32>>, cap: u32, deleted: &mut HashSet<u32>,
) -> usize {
    let pi = build_ptr_info(blocks, meta);
    let dirty_entry = compute_psb_dirty_entry(blocks, cfg, meta, &pi);
    let mut def_blk = HashMap::new();
    let mut groups: HashMap<Key, Vec<(usize, usize, u32)>> = HashMap::new();
    let mut psb_meta: HashMap<(usize, usize), (u32, Option<u32>, u32)> = HashMap::new(); // (base, off_const_id, ptr_ty)
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, iw) in b.insts.iter().enumerate() {
            if let Some(id) = def_id_w(iw) { def_blk.insert(id, bi); }
            if !cfg.reachable[bi] || (iw[0] & 0xffff) != OP_LOAD || is_unsafe_load(iw, &pi) { continue; }
            let dec = meta.dec_state.get(&iw[2]).copied().unwrap_or(0);
            if dec == 2 { continue; }
            if pi.const_sb_ro_ac.contains(&iw[3]) {
                let mut args = vec![iw[3]]; args.extend_from_slice(&iw[4..]);
                groups.entry(Key { op: OP_LOAD, ty: iw[1], dec, args }).or_default().push((bi, ii, iw[2]));
            } else if pi.sc_of.get(&iw[3]).copied() == Some(SC_PSB) && !dirty_entry[bi]
                && !b.insts[..ii].iter().any(|x| is_psb_kill(x, meta, &pi))
                && let Some(&addr) = pi.u2p_addr.get(&iw[3])
                && let Some(&eb) = meta.type_bytes.get(&iw[1])
                && (blocks.len() <= 200 || eb < 16)
                && is_nested_zero_redir(addr, eb, &pi, meta, 4)
                && let Some(ptr_iw) = pi.defs.get(&iw[3])
                && (ptr_iw[0] & 0xffff) == OP_CONVERT_U_TO_PTR
            {
                let (base, off, off_id) = peel_base_off(addr, eb, &pi, meta);
                let mut args = vec![base, off as u32, (off >> 32) as u32];
                args.extend_from_slice(&iw[4..]);
                groups.entry(Key { op: OP_CONVERT_U_TO_PTR, ty: iw[1], dec, args }).or_default().push((bi, ii, iw[2]));
                psb_meta.insert((bi, ii), (base, off_id, ptr_iw[1]));
            }
        }
    }
    let mut order: Vec<_> = groups.into_iter().filter(|(_, v)| v.len() >= 2)
        .map(|(k, v)| (v[0].0, v[0].1, k, v)).collect();
    order.sort_by_key(|(b, i, _, _)| (*b, *i));
    let mut g = gate(blocks, cfg, meta, Some(cap));
    let (mut remove, mut insert, mut alias) = (HashSet::new(), HashMap::<usize, Vec<Vec<u32>>>::new(), HashMap::new());
    let mut elim = 0usize;
    for (_, _, key, list) in order {
        let cur = list[1..].iter().fold(list[0].0, |a, &(bi, _, _)| lca(cfg, a, bi));
        let is_psb = key.op == OP_CONVERT_U_TO_PTR;
        if is_psb && dirty_entry[cur] { continue; }
        if list.iter().any(|&(bi, _, _)| cfg.nests[bi] != cfg.nests[cur]) { continue; }
        let src_arg = key.args[0];
        if def_blk.get(&src_arg).is_some_and(|&db| !cfg.iv.contains(db, cur)) { continue; }
        let chosen = list.iter().position(|&(bi, _, _)| bi == cur)
            .unwrap_or_else(|| list.iter().enumerate().min_by_key(|(_, (_, ii, _))| *ii).unwrap().0);
        let (cbi, cii, cid) = list[chosen];
        if is_psb && blocks[cur].insts.iter().any(|x| is_psb_kill(x, meta, &pi)) && cbi != cur { continue; }
        let orig_ptr = blocks[cbi].insts[cii][3];
        if !is_psb && cbi != cur && def_blk.get(&orig_ptr).is_some_and(|&db| !cfg.iv.contains(db, cur)) { continue; }
        let gate_args: &[u32] = if is_psb { &[src_arg] } else { &[orig_ptr] };
        if !g.admit(cur, (cbi == cur).then_some(cid), &list, gate_args) { continue; }
        if cbi != cur {
            let mut ld = blocks[cbi].insts[cii].clone();
            if is_psb && def_blk.get(&orig_ptr).is_some_and(|&db| !cfg.iv.contains(db, cur)) {
                let &(base, off_id, ptr_ty) = psb_meta.get(&(cbi, cii)).unwrap();
                let addr_id = if let Some(oid) = off_id {
                    let nid = *bound; *bound += 1;
                    insert.entry(cur).or_default().push(vec![(5u32 << 16) | OP_IADD, meta.u64_ty, nid, base, oid]);
                    nid
                } else { base };
                let np = *bound; *bound += 1;
                insert.entry(cur).or_default().push(vec![(4u32 << 16) | OP_CONVERT_U_TO_PTR, ptr_ty, np, addr_id]);
                ld[3] = np;
            }
            remove.insert((cbi, cii));
            insert.entry(cur).or_default().push(ld);
        }
        for (k, &(bi, ii, res)) in list.iter().enumerate() {
            if k != chosen { remove.insert((bi, ii)); alias.insert(res, cid); deleted.insert(res); elim += 1; }
        }
    }
    if elim == 0 { return 0; }
    apply_remove(blocks, &remove);
    for (bi, h) in insert {
        let b = &mut blocks[bi];
        let mut pos = b.insts.len();
        while pos > 0 && matches!(b.insts[pos - 1][0] & 0xffff, 246..=255 | 4416) { pos -= 1; }
        b.insts.splice(pos..pos, h);
    }
    rewrite_all(blocks, &alias);
    elim
}
