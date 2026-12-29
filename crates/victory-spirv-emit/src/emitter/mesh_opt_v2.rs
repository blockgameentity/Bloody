//! `VICTORY_MESH_OPT_V2=1` (default on; keyed in both shader caches): general post-`mesh_opt`
//! optimization pass targeting remaining bloat in mesh & pixel skinning/depth pipelines.
//!
//! Sub-passes (all strict, fail-closed, pure SPIR-V 1.4, bounded fixpoint):
//! 1. `fold_nonneg_minmax`: exact 32-bit sign-bit-zero (`[0, 0x7fff_ffff]`) dataflow folding:
//!    `SMax(x, 0) / SMax(0, x) -> x` when `x` is provably non-negative, plus bit-exact identities.
//! 2. `dom_gvn` + `hoist_lca_ext`: read-only-proven dominating GVN (zero motion) and gated LCA hoist
//!    covering `OpAccessChain`, `OpUMulExtended`, read-only non-Coherent/non-Volatile `StorageBuffer`
//!    loads (constant-index root loads may also LCA-hoist), read-only non-Volatile
//!    `PhysicalStorageBuffer` loads (strict domination only; never speculatively hoisted), and
//!    cascading `late_gvn::is_cse_eligible` pure ops.
//! 3. `sweep_dce`: fail-closed reachability mark-and-sweep DCE (dead pure ops, dead read-only
//!    loads, and disconnected dead `OpPhi` cycles).

use victory_spirv::det::HashMap;
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;
use victory_spirv::opt::visit_uses;

#[path = "mesh_opt_v2_tbl.rs"]
mod tbl;
#[path = "mesh_opt_v2_blood.rs"]
mod blood;
use tbl::{Block, Cfg, ModMeta, Scratch, Span, build_cfg_lut, compute_readonly, scan_meta, views};

use super::guard_spv::{
    GLSL_SMAX, GLSL_UMAX, GLSL_UMIN, OP_EXT_INST, OP_LABEL, OP_SWITCH,
    find_functions, is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};
use super::hoist_gate::Gate;
use super::late_gvn::{expr_hash, is_commutative_exact, is_cse_eligible, is_literal_tail};
use crate::module::Stage;

const OP_LOAD: u32 = Op::Load as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_IN_BOUNDS_AC: u32 = Op::InBoundsAccessChain as u32; const OP_UMUL_EXT: u32 = Op::UMulExtended as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32; const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32; const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_SELECT: u32 = Op::Select as u32; const OP_BITCAST: u32 = Op::Bitcast as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32; const OP_PHI: u32 = Op::Phi as u32;
const GLSL_SMIN: u32 = 39; const GLSL_UCLAMP: u32 = 44; const GLSL_SCLAMP: u32 = 45;
const MEM_ACCESS_UNSAFE: u32 = 0x1 | 0x8 | 0x10;
const MAX_ITERS: usize = 8; const MAX_LCA_ROUNDS: usize = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) minmax_folded: usize, pub(super) gvn_elim: usize, pub(super) sb_loads_elim: usize,
    pub(super) psb_loads_elim: usize, pub(super) lca_elim: usize, pub(super) dce_removed: usize,
}
impl Stats {
    fn any(self) -> bool {
        self.minmax_folded + self.gvn_elim + self.sb_loads_elim + self.psb_loads_elim + self.lca_elim + self.dce_removed > 0
    }
    fn add(&mut self, o: Stats) {
        self.minmax_folded += o.minmax_folded; self.gvn_elim += o.gvn_elim;
        self.sb_loads_elim += o.sb_loads_elim; self.psb_loads_elim += o.psb_loads_elim;
        self.lca_elim += o.lca_elim; self.dce_removed += o.dce_removed;
    }
}

pub(crate) fn enabled() -> bool {
    !std::env::var_os("VICTORY_MESH_OPT_V2").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "0" | "off" | "false" | "OFF" | "FALSE")
    })
}
pub(crate) fn apply(_stage: Stage, spirv: &mut Vec<u8>) {
    if enabled() && let Some((out, _)) = run(spirv) { *spirv = out; }
}

/// Runs all sub-passes on `bytes`, returning `None` if nothing changed.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    if let Some(res) = blood::run(bytes) {
        return res;
    }
    run_rust(bytes)
}

pub(super) fn run_rust(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts);
    if meta.has_group_dec { return None; }
    let funcs = find_functions(&insts);
    compute_readonly(&w, &insts, &funcs, &mut meta);
    let (mut total, mut deleted, mut blobs) = (Stats::default(), vec![false; meta.bound], Vec::new());
    let mut sc = Scratch::new(meta.bound, insts.len() / 2);
    for &(fs, fe) in &funcs {
        if let Some((words, st)) = optimize_fn(&w, &insts[fs..=fe], &meta, &mut deleted, &mut sc) {
            total.add(st); blobs.push((fs, fe, words));
        }
    }
    if !total.any() { return None; }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    let (mut bi, mut idx) = (0usize, 0usize);
    while idx < insts.len() {
        if bi < blobs.len() && idx == blobs[bi].0 { out.extend_from_slice(&blobs[bi].2); idx = blobs[bi].1 + 1; bi += 1; continue; }
        let inst = insts[idx];
        let keep = !(is_id_annotation(inst.op) && ops_of(&w, inst).first().is_some_and(|&t| (t as usize) < meta.bound && deleted[t as usize]));
        if keep { out.extend_from_slice(&w[inst.at..inst.at + inst.len]); }
        idx += 1;
    }
    let mut res = to_bytes(&out);
    if let Some(dced) = super::guard_coalesce::pure_dce(&res) { res = dced; }
    Some((res, total))
}

#[inline] pub(super) fn is_access_chain(op: u32) -> bool { op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC }

fn optimize_fn(w: &[u32], slice: &[super::guard_spv::Inst], meta: &ModMeta, deleted: &mut [bool], sc: &mut Scratch) -> Option<(Vec<u32>, Stats)> {
    let base = slice.first()?.at;
    let end = slice.last().map(|i| i.at + i.len)?;
    let mut pool = w[base..end].to_vec();
    let (mut prefix, mut blocks, mut fn_end, mut in_body) = (Vec::new(), Vec::<Block>::new(), None, false);
    for &i in slice {
        let sp = Span { off: (i.at - base) as u32, len: i.len as u16, op: i.op as u16 };
        if i.op == OP_LABEL { in_body = true; blocks.push(Block { label: pool[sp.off as usize + 1], label_span: sp, insts: Vec::new() }); }
        else if !in_body { prefix.push(sp); }
        else if i.op == Op::FunctionEnd as u32 { fn_end = Some(sp); }
        else if let Some(b) = blocks.last_mut() { b.insts.push(sp); }
    }
    let fn_end = fn_end?;
    if blocks.is_empty() { return None; }
    let cfg = build_cfg_lut(&blocks, &pool, &mut sc.lbl_to_bi, &mut sc.lbl_touched);
    let mut initial_gate = (blocks.len() > 1).then(|| gate(&blocks, &pool, &cfg, meta, None));
    let cap = initial_gate.as_ref().map_or(0, Gate::cap);
    let mut total = Stats::default();
    let mut lca_clean = false;
    for _ in 0..MAX_ITERS {
        let mut st = Stats { minmax_folded: fold_nonneg_minmax(&mut blocks, &mut pool, meta, deleted, sc), ..Stats::default() };
        (st.gvn_elim, st.sb_loads_elim, st.psb_loads_elim) = dom_gvn(&mut blocks, &mut pool, &cfg, meta, deleted, sc);
        let pre_chg = st.minmax_folded + st.gvn_elim + st.sb_loads_elim + st.psb_loads_elim;
        if pre_chg > 0 {
            lca_clean = false;
            initial_gate = None;
        }
        if !lca_clean && blocks.len() > 1 {
            let reuse = initial_gate.take();
            st.lca_elim = hoist_lca_ext(&mut blocks, &mut pool, &cfg, meta, cap, reuse, deleted, sc);
            // If hoist_lca_ext ended with r_elim == 0, it will also do 0 unless mm/gvn/dce change the IR.
            lca_clean = true;
        }
        st.dce_removed = sweep_dce(&mut blocks, &pool, meta, deleted, sc);
        if st.dce_removed > 0 {
            lca_clean = false;
        }
        total.add(st);
        if !st.any() { break; }
    }
    if !total.any() { return None; }
    let mut out = Vec::with_capacity(pool.len());
    for s in prefix { out.extend_from_slice(s.slice(&pool)); }
    for b in blocks {
        out.extend_from_slice(b.label_span.slice(&pool));
        for s in b.insts { out.extend_from_slice(s.slice(&pool)); }
    }
    out.extend_from_slice(fn_end.slice(&pool));
    Some((out, total))
}

#[inline]
fn is_unsafe_load(iw: &[u32], bad_ptrs: &[bool]) -> bool {
    iw.len() < 4 || (iw[3] as usize) >= bad_ptrs.len() || bad_ptrs[iw[3] as usize]
        || iw.get(4).is_some_and(|&m| (m & MEM_ACCESS_UNSAFE) != 0)
}

fn fold_nonneg_minmax(blocks: &mut [Block], pool: &mut [u32], meta: &ModMeta, deleted: &mut [bool], sc: &mut Scratch) -> usize {
    let bound = meta.bound;
    for &id in &sc.nn_touched { sc.nonneg[id as usize] = false; }
    sc.nn_touched.clear();
    for &id in &sc.ty_touched { sc.def_ty[id as usize] = 0; }
    sc.ty_touched.clear();
    let mut cands: Vec<Span> = Vec::new();
    let mut minmax_cands: Vec<(usize, usize)> = Vec::new();
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, &s) in b.insts.iter().enumerate() {
            let iw = s.slice(pool);
            if let Some(id) = s.def_id(pool) && (id as usize) < bound && iw.len() >= 2 {
                if sc.def_ty[id as usize] == 0 { sc.ty_touched.push(id); }
                sc.def_ty[id as usize] = iw[1];
            }
            let (op, o) = (s.op as u32, &iw[1..]);
            if o.len() < 2 || (o[0] as usize) >= bound || !meta.i32_tys[o[0] as usize] { continue; }
            if op == OP_EXT_INST && meta.glsl_id != 0 && o.len() >= 6 && o[2] == meta.glsl_id
                && (o[1] as usize) < bound && meta.dec_state[o[1] as usize] == 0
                && matches!(o[3], GLSL_SMAX | GLSL_SMIN | GLSL_UMIN | GLSL_UMAX)
            { minmax_cands.push((bi, ii)); }
            if (o[1] as usize) < bound
                && matches!(op, OP_EXT_INST | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR | OP_SHR_L | OP_SELECT | OP_BITCAST | OP_UCONVERT | OP_PHI)
            { cands.push(s); }
        }
    }
    if minmax_cands.is_empty() { return 0; }
    let nn = |id: u32, nonneg: &[bool]| -> bool {
        let u = id as usize;
        u < bound && (nonneg[u] || (meta.const_u32_ty[u] != 0 && meta.const_u32_val[u] <= 0x7fff_ffff))
    };
    let mut next_cands = Vec::with_capacity(cands.len());
    loop {
        let mut added = false;
        next_cands.clear();
        for &s in &cands {
            let (op, o) = (s.op as u32, &s.slice(pool)[1..]);
            let res = o[1] as usize;
            if sc.nonneg[res] || (meta.const_u32_ty[res] != 0 && meta.const_u32_val[res] <= 0x7fff_ffff) { continue; }
            let ok = match op {
                OP_EXT_INST if meta.glsl_id != 0 && o.len() >= 6 && o[2] == meta.glsl_id => match o[3] {
                    GLSL_SMAX | GLSL_UMIN => nn(o[4], &sc.nonneg) || nn(o[5], &sc.nonneg),
                    GLSL_SMIN | GLSL_UMAX => nn(o[4], &sc.nonneg) && nn(o[5], &sc.nonneg),
                    GLSL_UCLAMP if o.len() >= 7 => nn(o[6], &sc.nonneg),
                    GLSL_SCLAMP if o.len() >= 7 => nn(o[5], &sc.nonneg),
                    _ => false,
                },
                OP_BITWISE_AND if o.len() == 4 => nn(o[2], &sc.nonneg) || nn(o[3], &sc.nonneg),
                OP_BITWISE_OR | OP_BITWISE_XOR if o.len() == 4 => nn(o[2], &sc.nonneg) && nn(o[3], &sc.nonneg),
                OP_SHR_L if o.len() == 4 => (o[3] as usize) < bound && meta.const_u32_ty[o[3] as usize] != 0 && (meta.const_u32_val[o[3] as usize] & 31) >= 1,
                OP_SELECT if o.len() == 5 => nn(o[3], &sc.nonneg) && nn(o[4], &sc.nonneg),
                OP_BITCAST if o.len() == 3 => nn(o[2], &sc.nonneg),
                OP_UCONVERT if o.len() == 3 => {
                    let st = if (o[2] as usize) < bound { let t = sc.def_ty[o[2] as usize]; if t != 0 { t } else { meta.const_u32_ty[o[2] as usize] } } else { 0 };
                    (st as usize) < bound && meta.narrow_u_tys[st as usize]
                }
                OP_PHI if o.len() >= 4 && (o.len() - 2) % 2 == 0 => o[2..].as_chunks::<2>().0.iter().all(|p| nn(p[0], &sc.nonneg)),
                _ => false,
            };
            if ok { sc.nonneg[res] = true; sc.nn_touched.push(res as u32); added = true; } else { next_cands.push(s); }
        }
        std::mem::swap(&mut cands, &mut next_cands);
        if !added { break; }
    }
    sc.clear_alias();
    let cv = |id: u32, ty: u32| -> Option<u32> {
        let u = id as usize;
        (u < bound && meta.const_u32_ty[u] == ty).then(|| meta.const_u32_val[u])
    };
    let mt = |x: u32, ty: u32| -> bool {
        let u = x as usize;
        u < bound && (sc.def_ty[u] == ty || (sc.def_ty[u] == 0 && meta.const_u32_ty[u] == ty))
    };
    for (bi, ii) in minmax_cands {
        let o = &blocks[bi].insts[ii].slice(pool)[1..];
        let (ty, res, ext, a, c) = (o[0], o[1], o[3], o[4], o[5]);
        let repl = match ext {
            GLSL_SMAX | GLSL_SMIN | GLSL_UMIN | GLSL_UMAX if a == c && mt(a, ty) => Some(a),
            GLSL_SMAX if (cv(c, ty) == Some(0) && nn(a, &sc.nonneg) || cv(c, ty) == Some(0x8000_0000)) && mt(a, ty) => Some(a),
            GLSL_SMAX if (cv(a, ty) == Some(0) && nn(c, &sc.nonneg) || cv(a, ty) == Some(0x8000_0000)) && mt(c, ty) => Some(c),
            GLSL_SMIN if cv(c, ty) == Some(0x7fff_ffff) && mt(a, ty) => Some(a),
            GLSL_SMIN if cv(a, ty) == Some(0x7fff_ffff) && mt(c, ty) => Some(c),
            GLSL_UMIN if cv(c, ty) == Some(u32::MAX) && mt(a, ty) => Some(a),
            GLSL_UMIN if cv(a, ty) == Some(u32::MAX) && mt(c, ty) => Some(c),
            GLSL_UMIN if cv(c, ty) == Some(0) => Some(c),
            GLSL_UMIN if cv(a, ty) == Some(0) => Some(a),
            GLSL_UMAX if cv(c, ty) == Some(0) && mt(a, ty) => Some(a),
            GLSL_UMAX if cv(a, ty) == Some(0) && mt(c, ty) => Some(c),
            GLSL_UMAX if cv(c, ty) == Some(u32::MAX) => Some(c),
            GLSL_UMAX if cv(a, ty) == Some(u32::MAX) => Some(a),
            _ => None,
        };
        if let Some(t) = repl {
            sc.alias[res as usize] = t; sc.alias_touched.push(res);
            deleted[res as usize] = true; blocks[bi].insts[ii].len = 0;
        }
    }
    let count = sc.alias_touched.len();
    if count == 0 { return 0; }
    compact_blocks(blocks);
    rewrite_all(blocks, pool, &sc.alias);
    count
}

#[inline]
fn expr_kind(op: u32, iw: &[u32], meta: &ModMeta, sc_of: &[u32], bad_ptrs: &[bool]) -> Option<(u8, u8, bool)> {
    let o = &iw[1..];
    if o.len() < 2 || (o[1] as usize) >= meta.bound { return None; }
    let dec = meta.dec_state[o[1] as usize];
    if dec == 2 { return None; }
    let (kind, comm) = if is_access_chain(op) && o.len() >= 3 { (0u8, false) }
    else if op == OP_UMUL_EXT && o.len() == 4 { (0, true) }
    else if op == OP_LOAD && !is_unsafe_load(iw, bad_ptrs) {
        let sc = sc_of[o[2] as usize];
        if meta.sb_readonly && sc == StorageClass::StorageBuffer as u32 { (1, false) }
        else if meta.psb_readonly && sc == StorageClass::PhysicalStorageBuffer as u32 { (2, false) }
        else { return None; }
    } else if is_cse_eligible(op, o, meta.glsl_id) { (0, is_commutative_exact(op)) }
    else { return None; };
    Some((dec, kind, comm))
}

fn dom_gvn(blocks: &mut [Block], pool: &mut [u32], cfg: &Cfg, meta: &ModMeta, deleted: &mut [bool], sc: &mut Scratch) -> (usize, usize, usize) {
    sc.fill_ptr_info(blocks, pool, meta);
    sc.clear_alias();
    sc.expr_tbl.pop_to((0, 0));
    let (mut gvn, mut sb, mut psb) = (0usize, 0usize, 0usize);
    let mut stack: Vec<(usize, Option<(usize, usize)>)> = vec![(0, None)];
    while let Some((bi, undo)) = stack.pop() {
        if let Some(mark) = undo { sc.expr_tbl.pop_to(mark); continue; }
        let mark = sc.expr_tbl.mark();
        for ii in 0..blocks[bi].insts.len() {
            let s = blocks[bi].insts[ii];
            let iw = s.slice(pool);
            let op = s.op as u32;
            let Some((dec, kind, comm)) = expr_kind(op, iw, meta, &sc.sc_of, &sc.bad_ptrs) else { continue };
            let (ty, res) = (iw[1], iw[2]);
            let args_off = sc.expr_tbl.args_pool.len();
            for (p, &a) in iw[3..].iter().enumerate() {
                let ra = if is_literal_tail(op, p) { a } else { resolve_alias(&sc.alias, a) };
                sc.expr_tbl.args_pool.push(ra);
            }
            let args_len = iw.len() - 3;
            if (comm || op == OP_UMUL_EXT) && args_len == 2 && sc.expr_tbl.args_pool[args_off] > sc.expr_tbl.args_pool[args_off + 1] {
                sc.expr_tbl.args_pool.swap(args_off, args_off + 1);
            }
            let hash = expr_hash(op, ty, dec, &sc.expr_tbl.args_pool[args_off..args_off + args_len]);
            if let Some(existing) = sc.expr_tbl.find_pooled(hash, op, ty, dec, args_off, args_len) {
                sc.expr_tbl.args_pool.truncate(args_off);
                sc.alias[res as usize] = existing; sc.alias_touched.push(res);
                deleted[res as usize] = true; blocks[bi].insts[ii].len = 0;
                match kind { 1 => sb += 1, 2 => psb += 1, _ => gvn += 1 }
            } else {
                sc.expr_tbl.insert_pooled(hash, op, ty, dec, args_off, args_len, res);
            }
        }
        stack.push((bi, Some(mark)));
        for &c in cfg.children[bi].iter().rev() { if cfg.reachable[c] { stack.push((c, None)); } }
    }
    sc.expr_tbl.pop_to((0, 0));
    if !sc.alias_touched.is_empty() { compact_blocks(blocks); rewrite_all(blocks, pool, &sc.alias); }
    (gvn, sb, psb)
}

#[allow(clippy::too_many_arguments)]
fn hoist_lca_ext(blocks: &mut [Block], pool: &mut [u32], cfg: &Cfg, meta: &ModMeta, cap: u32, mut first_gate: Option<Gate>, deleted: &mut [bool], sc: &mut Scratch) -> usize {
    let mut elim = 0usize;
    let mut order: Vec<(u32, u32, usize)> = Vec::new();
    let mut elig: Vec<(usize, usize)> = Vec::new();
    let mut list: Vec<(usize, usize, u32)> = Vec::new();
    let mut moved_touched: Vec<u32> = Vec::new();
    let mut insert: HashMap<usize, Vec<Span>> = HashMap::default();
    for _ in 0..MAX_LCA_ROUNDS {
        sc.fill_ptr_info(blocks, pool, meta);
        for &id in &sc.def_touched { sc.def_blk[id as usize] = u32::MAX; }
        sc.def_touched.clear();
        sc.group_tbl.clear();
        for (bi, b) in blocks.iter().enumerate() {
            for (ii, &s) in b.insts.iter().enumerate() {
                if let Some(id) = s.def_id(pool) && (id as usize) < meta.bound {
                    if sc.def_blk[id as usize] == u32::MAX { sc.def_touched.push(id); }
                    sc.def_blk[id as usize] = bi as u32;
                }
                if !cfg.reachable[bi] { continue; }
                let iw = s.slice(pool);
                let op = s.op as u32;
                let Some((dec, kind, comm)) = expr_kind(op, iw, meta, &sc.sc_of, &sc.bad_ptrs) else { continue };
                if kind == 2 || (kind == 1 && !sc.const_sb_ac[iw[3] as usize]) { continue; }
                sc.args.clear(); sc.args.extend_from_slice(&iw[3..]);
                if comm && sc.args.len() == 2 && sc.args[0] > sc.args[1] { sc.args.swap(0, 1); }
                sc.group_tbl.push_site(op, iw[1], dec, &sc.args, bi as u32, ii as u32, iw[2]);
            }
        }
        order.clear();
        for (ei, e) in sc.group_tbl.entries.iter().enumerate() {
            if e.count >= 2 { order.push((e.first_bi, e.first_ii, ei)); }
        }
        if order.is_empty() { break; }
        order.sort_unstable_by_key(|&(b, i, _)| (b, i));
        elig.clear();
        for &(_, _, ei) in &order {
            let e = &sc.group_tbl.entries[ei];
            let args = &sc.group_tbl.args_pool[e.args_off as usize..e.args_off as usize + e.args_len as usize];
            let first = &sc.group_tbl.sites[e.head as usize];
            let mut cur = first.bi as usize;
            let mut sn = first.next;
            let mut nest_ok = true;
            while sn != u32::MAX {
                let node = &sc.group_tbl.sites[sn as usize];
                cur = lca(cfg, cur, node.bi as usize);
                sn = node.next;
            }
            let args_dom = args.iter().enumerate().all(|(p, &a)| {
                is_literal_tail(e.op, p) || {
                    let au = a as usize;
                    au >= meta.bound || sc.def_blk[au] == u32::MAX || cfg.iv.contains(sc.def_blk[au] as usize, cur)
                }
            });
            if !args_dom { continue; }
            sn = e.head;
            while sn != u32::MAX {
                let node = &sc.group_tbl.sites[sn as usize];
                if cfg.nests[node.bi as usize] != cfg.nests[cur] { nest_ok = false; break; }
                sn = node.next;
            }
            if !nest_ok { continue; }
            let mut has_cur = false;
            let mut s = e.head;
            while s != u32::MAX {
                if sc.group_tbl.sites[s as usize].bi as usize == cur { has_cur = true; break; }
                s = sc.group_tbl.sites[s as usize].next;
            }
            if !has_cur && meta.widths.cheap_address(e.op, e.ty, args) { continue; }
            elig.push((ei, cur));
        }
        if elig.is_empty() { break; }
        sc.clear_alias();
        for &id in &moved_touched { sc.moved_to[id as usize] = false; }
        moved_touched.clear();
        insert.clear();
        let mut gate = first_gate.take().unwrap_or_else(|| gate(blocks, pool, cfg, meta, Some(cap)));
        let mut r_elim = 0usize;
        for &(ei, cur) in &elig {
            let e = &sc.group_tbl.entries[ei];
            let args = &sc.group_tbl.args_pool[e.args_off as usize..e.args_off as usize + e.args_len as usize];
            if !moved_touched.is_empty() && !args.iter().enumerate().all(|(p, &a)| {
                is_literal_tail(e.op, p) || {
                    let au = a as usize;
                    (au >= meta.bound || !sc.moved_to[au]) && (au >= meta.bound || sc.def_blk[au] == u32::MAX || cfg.iv.contains(sc.def_blk[au] as usize, cur))
                }
            }) { continue; }
            list.clear();
            let mut sn = e.head;
            while sn != u32::MAX {
                let node = &sc.group_tbl.sites[sn as usize];
                list.push((node.bi as usize, node.ii as usize, node.res));
                sn = node.next;
            }
            let chosen = list.iter().position(|&(bi, _, _)| bi == cur)
                .unwrap_or_else(|| list.iter().enumerate().min_by_key(|(_, (_, ii, _))| *ii).unwrap().0);
            let (cbi, cii, cid) = list[chosen];
            if !gate.admit(cur, (cbi == cur).then_some(cid), &list, args) { continue; }
            if cbi != cur {
                let sp = blocks[cbi].insts[cii];
                blocks[cbi].insts[cii].len = 0;
                insert.entry(cur).or_default().push(sp);
                sc.def_blk[cid as usize] = cur as u32;
                sc.moved_to[cid as usize] = true;
                moved_touched.push(cid);
            }
            for (k, &(bi, ii, res)) in list.iter().enumerate() {
                if k != chosen {
                    blocks[bi].insts[ii].len = 0;
                    sc.alias[res as usize] = cid; sc.alias_touched.push(res);
                    deleted[res as usize] = true; r_elim += 1;
                }
            }
        }
        if r_elim == 0 { break; }
        elim += r_elim;
        compact_blocks(blocks);
        for (bi, h) in insert.drain() {
            let b = &mut blocks[bi];
            let mut pos = b.insts.len();
            while pos > 0 && matches!(b.insts[pos - 1].op as u32, 246..=255 | 4416) { pos -= 1; }
            b.insts.splice(pos..pos, h);
        }
        rewrite_all(blocks, pool, &sc.alias);
    }
    for &id in &moved_touched { sc.moved_to[id as usize] = false; }
    elim
}

fn is_dce_removable(s: Span, pool: &[u32], meta: &ModMeta, sc_of: &[u32], bad_ptrs: &[bool]) -> bool {
    let iw = s.slice(pool);
    let (op, o) = (s.op as u32, &iw[1..]);
    if o.len() < 2 || (o[1] as usize) >= meta.bound || meta.dec_state[o[1] as usize] == 2 { return false; }
    if op == OP_PHI || is_access_chain(op) || op == OP_UMUL_EXT || super::guard_coalesce::pure_dce_op(op) { return true; }
    if op == OP_EXT_INST { return is_cse_eligible(op, o, meta.glsl_id); }
    if op == OP_LOAD && !is_unsafe_load(iw, bad_ptrs) && (o[2] as usize) < meta.bound {
        let sc = sc_of[o[2] as usize];
        return (meta.sb_readonly && sc == StorageClass::StorageBuffer as u32)
            || (meta.psb_readonly && sc == StorageClass::PhysicalStorageBuffer as u32)
            || sc == StorageClass::UniformConstant as u32;
    }
    false
}

fn sweep_dce(blocks: &mut [Block], pool: &[u32], meta: &ModMeta, deleted: &mut [bool], sc: &mut Scratch) -> usize {
    sc.fill_ptr_info(blocks, pool, meta);
    let mut blk_off = Vec::with_capacity(blocks.len() + 1);
    let mut total_insts = 0usize;
    for b in blocks.iter() { blk_off.push(total_insts); total_insts += b.insts.len(); }
    blk_off.push(total_insts);
    for &id in &sc.dat_touched { sc.def_at[id as usize] = (u32::MAX, u32::MAX); }
    sc.dat_touched.clear();
    let mut live = vec![false; total_insts];
    let mut work = Vec::with_capacity(total_insts / 2);
    for (bi, b) in blocks.iter().enumerate() {
        let base = blk_off[bi];
        for (ii, &s) in b.insts.iter().enumerate() {
            if let Some(id) = s.def_id(pool) && (id as usize) < meta.bound {
                if sc.def_at[id as usize].0 == u32::MAX { sc.dat_touched.push(id); }
                sc.def_at[id as usize] = (bi as u32, ii as u32);
            }
            if !is_dce_removable(s, pool, meta, &sc.sc_of, &sc.bad_ptrs) {
                live[base + ii] = true; work.push((bi as u32, ii as u32));
            }
        }
    }
    while let Some((bi, ii)) = work.pop() {
        let s = blocks[bi as usize].insts[ii as usize];
        let ops = &s.slice(pool)[1..];
        let mut mark = |id: u32| {
            let u = id as usize;
            if u < meta.bound {
                let (db, di) = sc.def_at[u];
                if db != u32::MAX {
                    let li = blk_off[db as usize] + di as usize;
                    if !live[li] { live[li] = true; work.push((db, di)); }
                }
            }
        };
        if s.op as u32 == OP_SWITCH {
            if let Some(&sel) = ops.first() { mark(sel); }
        } else {
            visit_uses(s.op, ops, mark);
        }
    }
    let mut removed = 0usize;
    for (bi, b) in blocks.iter_mut().enumerate() {
        let base = blk_off[bi];
        let mut kept = 0usize;
        for ii in 0..b.insts.len() {
            let s = b.insts[ii];
            if live[base + ii] { b.insts[kept] = s; kept += 1; }
            else { if let Some(id) = s.def_id(pool) && (id as usize) < meta.bound { deleted[id as usize] = true; } removed += 1; }
        }
        b.insts.truncate(kept);
    }
    removed
}

fn gate(blocks: &[Block], pool: &[u32], cfg: &Cfg, meta: &ModMeta, cap: Option<u32>) -> Gate {
    Gate::new(&meta.widths, &views(blocks, pool), cfg.preds.clone(), cap)
}

#[inline]
fn resolve_alias(alias: &[u32], mut id: u32) -> u32 {
    while (id as usize) < alias.len() {
        let n = alias[id as usize];
        if n == 0 || n == id { break; }
        id = n;
    }
    id
}

fn compact_blocks(blocks: &mut [Block]) {
    for b in blocks.iter_mut() { b.insts.retain(|s| s.len != 0); }
}

fn rewrite_all(blocks: &[Block], pool: &mut [u32], alias: &[u32]) {
    for b in blocks {
        for &s in &b.insts {
            let iw = s.slice_mut(pool);
            rewrite_values(s.op as u32, &mut iw[1..], |id| resolve_alias(alias, id));
        }
    }
}

fn lca(cfg: &Cfg, mut a: usize, b: usize) -> usize {
    while a != b && !cfg.iv.contains(a, b) {
        let p = cfg.idom[a];
        if p == usize::MAX || p == a { return 0; }
        a = p;
    }
    a
}
