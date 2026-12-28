//! `VICTORY_MESH_OPT_V2=1` (default off; keyed in both shader caches): general post-`mesh_opt`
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

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::cfg_dom::{Intervals, dom_children};
use super::guard_spv::{
    GLSL_SMAX, GLSL_UMAX, GLSL_UMIN, Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT,
    OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FUNCTION,
    OP_LABEL, OP_SWITCH, find_functions, is_id_annotation,
    ops_of, rewrite_values, to_bytes, to_words,
};
use super::hoist_gate::{Gate, Widths, loop_nests};
use super::late_gvn::{is_commutative_exact, is_cse_eligible, is_literal_tail};
use crate::module::Stage;

const OP_TYPE_INT: u32 = Op::TypeInt as u32; const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32; const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32; const OP_COPY_MEM: u32 = Op::CopyMemory as u32;
const OP_COPY_MEM_SIZED: u32 = Op::CopyMemorySized as u32; const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_IN_BOUNDS_AC: u32 = Op::InBoundsAccessChain as u32; const OP_UMUL_EXT: u32 = Op::UMulExtended as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32; const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32; const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_SELECT: u32 = Op::Select as u32; const OP_BITCAST: u32 = Op::Bitcast as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32; const OP_PHI: u32 = Op::Phi as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32; const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
const GLSL_SMIN: u32 = 39; const GLSL_UCLAMP: u32 = 44; const GLSL_SCLAMP: u32 = 45;
const MEM_UNSAFE_SEMANTICS: u32 = 0x40 | 0x200 | 0x2000 | 0x4000 | 0x8000;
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

#[derive(Default)]
struct ModMeta {
    glsl_id: u32, dec_state: HashMap<u32, u8>, has_group_dec: bool,
    ptr_sc: HashMap<u32, u32>, var_sc: HashMap<u32, u32>, bad_vars: HashSet<u32>,
    i32_tys: HashSet<u32>, narrow_u_tys: HashSet<u32>, const_u32: HashMap<u32, (u32, u32)>,
    sb_readonly: bool, psb_readonly: bool, widths: Widths,
}
struct Block { label: u32, label_words: Vec<u32>, insts: Vec<Vec<u32>> }
struct Cfg {
    preds: Vec<Vec<usize>>, reachable: Vec<bool>, iv: Intervals,
    idom: Vec<usize>, children: Vec<Vec<usize>>, nests: Vec<Vec<usize>>,
}
#[derive(Clone, PartialEq, Eq, Hash)]
struct ExprKey { op: u32, ty: u32, dec: u8, args: Vec<u32> }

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
    let (w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts);
    if meta.has_group_dec { return None; }
    let funcs = find_functions(&insts);
    compute_readonly(&w, &insts, &funcs, &mut meta);
    let (mut total, mut deleted, mut blobs) = (Stats::default(), HashSet::new(), Vec::new());
    for &(fs, fe) in &funcs {
        if let Some((words, st)) = optimize_fn(&w, &insts[fs..=fe], &meta, &mut deleted) {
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
        if !(is_id_annotation(inst.op) && ops_of(&w, inst).first().is_some_and(|t| deleted.contains(t))) {
            out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        }
        idx += 1;
    }
    let mut res = to_bytes(&out);
    if let Some(dced) = super::guard_coalesce::pure_dce(&res) { res = dced; }
    Some((res, total))
}

fn scan_meta(w: &[u32], insts: &[Inst]) -> ModMeta {
    let mut m = ModMeta { widths: Widths::of(w, insts), ..ModMeta::default() };
    for &i in insts {
        let o = ops_of(w, i);
        match i.op {
            OP_FUNCTION => break,
            OP_EXT_INST_IMPORT if o.len() >= 5 && o[1..5] == [0x4c534c47, 0x6474732e, 0x3035342e, 0] => m.glsl_id = o[0],
            OP_DECORATE if o.len() >= 2 => {
                if o[1] == Decoration::Coherent as u32 || o[1] == Decoration::Volatile as u32 { m.bad_vars.insert(o[0]); }
                let s = m.dec_state.entry(o[0]).or_insert(0);
                *s = if o[1] == Decoration::NoContraction as u32 && *s <= 1 { 1 } else { 2 };
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => { m.dec_state.insert(o[0], 2); }
            74 | 75 => m.has_group_dec = true,
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 => { m.i32_tys.insert(o[0]); }
            OP_TYPE_INT if o.len() == 3 && o[1] < 32 && o[2] == 0 => { m.narrow_u_tys.insert(o[0]); }
            OP_TYPE_POINTER if o.len() >= 3 => { m.ptr_sc.insert(o[0], o[1]); }
            OP_VARIABLE if o.len() >= 3 => { m.var_sc.insert(o[1], o[2]); }
            OP_CONSTANT if o.len() == 3 && m.i32_tys.contains(&o[0]) => { m.const_u32.insert(o[1], (o[0], o[2])); }
            _ => {}
        }
    }
    m
}

fn is_access_chain(op: u32) -> bool { op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC }
fn is_local_sc(sc: u32) -> bool {
    sc == StorageClass::Private as u32 || sc == StorageClass::Function as u32
        || sc == StorageClass::Output as u32 || sc == StorageClass::Workgroup as u32
}

fn compute_readonly(w: &[u32], insts: &[Inst], funcs: &[(usize, usize)], meta: &mut ModMeta) {
    let mut ptr_ty = HashMap::new();
    for &i in insts {
        let o = ops_of(w, i);
        if let Some(id) = defined_id_index(i.op as u16).flatten().and_then(|k| o.get(k).copied())
            && let Some(&t) = o.first() { ptr_ty.insert(id, t); }
    }
    let defined_funcs: HashSet<u32> = funcs.iter().filter_map(|&(fs, _)| ops_of(w, insts[fs]).get(1).copied()).collect();
    let (mut sb_ok, mut psb_ok) = (true, true);
    let sc_of = |ptr: u32| ptr_ty.get(&ptr).and_then(|t| meta.ptr_sc.get(t)).copied();
    let mark = |sc: Option<u32>, sb: &mut bool, psb: &mut bool| match sc {
        Some(x) if is_local_sc(x) => {}
        Some(x) if x == StorageClass::PhysicalStorageBuffer as u32 => *psb = false,
        Some(x) if x == StorageClass::StorageBuffer as u32 => *sb = false,
        _ => { *sb = false; *psb = false; }
    };
    for &(fs, fe) in funcs {
        for &i in &insts[fs..=fe] {
            let o = ops_of(w, i);
            match i.op {
                OP_STORE | OP_COPY_MEM | OP_COPY_MEM_SIZED => mark(o.first().copied().and_then(sc_of), &mut sb_ok, &mut psb_ok),
                227..=242 => mark(o.get(2).copied().and_then(sc_of), &mut sb_ok, &mut psb_ok),
                OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => {
                    let sem = if i.op == OP_CONTROL_BARRIER { o.get(2) } else { o.get(1) };
                    if !sem.and_then(|id| meta.const_u32.get(id)).is_some_and(|&(_, v)| (v & MEM_UNSAFE_SEMANTICS) == 0) {
                        sb_ok = false; psb_ok = false;
                    }
                }
                OP_FUNCTION_CALL if !o.get(2).is_some_and(|c| defined_funcs.contains(c)) => { sb_ok = false; psb_ok = false; }
                _ => {}
            }
        }
    }
    meta.sb_readonly = sb_ok; meta.psb_readonly = psb_ok;
}

fn optimize_fn(w: &[u32], slice: &[Inst], meta: &ModMeta, deleted: &mut HashSet<u32>) -> Option<(Vec<u32>, Stats)> {
    let (mut prefix, mut blocks, mut fn_end, mut in_body) = (Vec::new(), Vec::<Block>::new(), Vec::new(), false);
    for &i in slice {
        let words = w[i.at..i.at + i.len].to_vec();
        if i.op == OP_LABEL { in_body = true; blocks.push(Block { label: words[1], label_words: words, insts: Vec::new() }); }
        else if !in_body { prefix.push(words); }
        else if i.op == Op::FunctionEnd as u32 { fn_end = words; }
        else if let Some(b) = blocks.last_mut() { b.insts.push(words); }
    }
    if blocks.is_empty() || fn_end.is_empty() { return None; }
    let cfg = build_cfg(&blocks);
    let cap = gate(&blocks, &cfg, meta, None).cap();
    let mut total = Stats::default();
    for _ in 0..MAX_ITERS {
        let mut st = Stats { minmax_folded: fold_nonneg_minmax(&mut blocks, meta, deleted), ..Stats::default() };
        (st.gvn_elim, st.sb_loads_elim, st.psb_loads_elim) = dom_gvn(&mut blocks, &cfg, meta, deleted);
        st.lca_elim = hoist_lca_ext(&mut blocks, &cfg, meta, cap, deleted);
        st.dce_removed = sweep_dce(&mut blocks, meta, deleted);
        total.add(st);
        if !st.any() { break; }
    }
    if !total.any() { return None; }
    let mut out = Vec::new();
    for p in prefix { out.extend_from_slice(&p); }
    for b in blocks { out.extend_from_slice(&b.label_words); for iw in b.insts { out.extend_from_slice(&iw); } }
    out.extend_from_slice(&fn_end);
    Some((out, total))
}

fn is_unsafe_load(iw: &[u32], bad_ptrs: &HashSet<u32>) -> bool {
    iw.len() < 4 || bad_ptrs.contains(&iw[3]) || iw.get(4).is_some_and(|&m| (m & MEM_ACCESS_UNSAFE) != 0)
}

fn build_ptr_info(blocks: &[Block], meta: &ModMeta) -> (HashMap<u32, u32>, HashSet<u32>, HashSet<u32>) {
    let (mut sc_of, mut const_sb_ac, mut bad_ptrs) = (meta.var_sc.clone(), HashSet::new(), meta.bad_vars.clone());
    for iw in blocks.iter().flat_map(|b| &b.insts) {
        let op = iw[0] & 0xffff;
        if let Some(id) = def_id_w(iw) && iw.len() >= 2 {
            if let Some(&sc) = meta.ptr_sc.get(&iw[1]) { sc_of.insert(id, sc); }
            if is_access_chain(op) && iw.len() >= 4 {
                if bad_ptrs.contains(&iw[3]) { bad_ptrs.insert(id); }
                if meta.var_sc.get(&iw[3]).copied() == Some(StorageClass::StorageBuffer as u32)
                    && !bad_ptrs.contains(&iw[3]) && iw[4..].iter().all(|a| meta.const_u32.contains_key(a))
                { const_sb_ac.insert(id); }
            }
        }
    }
    (sc_of, const_sb_ac, bad_ptrs)
}

fn fold_nonneg_minmax(blocks: &mut [Block], meta: &ModMeta, deleted: &mut HashSet<u32>) -> usize {
    let mut nonneg: HashSet<u32> = meta.const_u32.iter().filter(|&(_, &(_, v))| v <= 0x7fff_ffff).map(|(&id, _)| id).collect();
    let mut def_ty: HashMap<u32, u32> = meta.const_u32.iter().map(|(&id, &(ty, _))| (id, ty)).collect();
    for iw in blocks.iter().flat_map(|b| &b.insts) {
        if let Some(id) = def_id_w(iw) && iw.len() >= 2 { def_ty.insert(id, iw[1]); }
    }
    loop {
        let mut added = false;
        for iw in blocks.iter().flat_map(|b| &b.insts) {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if o.len() < 2 || !meta.i32_tys.contains(&o[0]) || nonneg.contains(&o[1]) { continue; }
            let ok = match op {
                OP_EXT_INST if meta.glsl_id != 0 && o.len() >= 6 && o[2] == meta.glsl_id => match o[3] {
                    GLSL_SMAX | GLSL_UMIN => nonneg.contains(&o[4]) || nonneg.contains(&o[5]),
                    GLSL_SMIN | GLSL_UMAX => nonneg.contains(&o[4]) && nonneg.contains(&o[5]),
                    GLSL_UCLAMP if o.len() >= 7 => nonneg.contains(&o[6]),
                    GLSL_SCLAMP if o.len() >= 7 => nonneg.contains(&o[5]),
                    _ => false,
                },
                OP_BITWISE_AND if o.len() == 4 => nonneg.contains(&o[2]) || nonneg.contains(&o[3]),
                OP_BITWISE_OR | OP_BITWISE_XOR if o.len() == 4 => nonneg.contains(&o[2]) && nonneg.contains(&o[3]),
                OP_SHR_L if o.len() == 4 => meta.const_u32.get(&o[3]).is_some_and(|&(_, s)| (s & 31) >= 1),
                OP_SELECT if o.len() == 5 => nonneg.contains(&o[3]) && nonneg.contains(&o[4]),
                OP_BITCAST if o.len() == 3 => nonneg.contains(&o[2]),
                OP_UCONVERT if o.len() == 3 => def_ty.get(&o[2]).is_some_and(|t| meta.narrow_u_tys.contains(t)),
                OP_PHI if o.len() >= 4 && (o.len() - 2) % 2 == 0 => o[2..].as_chunks::<2>().0.iter().all(|p| nonneg.contains(&p[0])),
                _ => false,
            };
            if ok && nonneg.insert(o[1]) { added = true; }
        }
        if !added { break; }
    }
    let cv = |id: u32, ty: u32| meta.const_u32.get(&id).filter(|&&(ct, _)| ct == ty).map(|&(_, v)| v);
    let (mut alias, mut remove) = (HashMap::new(), HashSet::new());
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, iw) in b.insts.iter().enumerate() {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if op != OP_EXT_INST || meta.glsl_id == 0 || o.len() < 6 || o[2] != meta.glsl_id
                || !meta.i32_tys.contains(&o[0]) || meta.dec_state.get(&o[1]).copied().unwrap_or(0) != 0
            { continue; }
            let (ty, res, ext, a, c) = (o[0], o[1], o[3], o[4], o[5]);
            let mt = |x: u32| def_ty.get(&x) == Some(&ty);
            let repl = match ext {
                GLSL_SMAX | GLSL_SMIN | GLSL_UMIN | GLSL_UMAX if a == c && mt(a) => Some(a),
                GLSL_SMAX if (cv(c, ty) == Some(0) && nonneg.contains(&a) || cv(c, ty) == Some(0x8000_0000)) && mt(a) => Some(a),
                GLSL_SMAX if (cv(a, ty) == Some(0) && nonneg.contains(&c) || cv(a, ty) == Some(0x8000_0000)) && mt(c) => Some(c),
                GLSL_SMIN if cv(c, ty) == Some(0x7fff_ffff) && mt(a) => Some(a),
                GLSL_SMIN if cv(a, ty) == Some(0x7fff_ffff) && mt(c) => Some(c),
                GLSL_UMIN if cv(c, ty) == Some(u32::MAX) && mt(a) => Some(a),
                GLSL_UMIN if cv(a, ty) == Some(u32::MAX) && mt(c) => Some(c),
                GLSL_UMIN if cv(c, ty) == Some(0) => Some(c),
                GLSL_UMIN if cv(a, ty) == Some(0) => Some(a),
                GLSL_UMAX if cv(c, ty) == Some(0) && mt(a) => Some(a),
                GLSL_UMAX if cv(a, ty) == Some(0) && mt(c) => Some(c),
                GLSL_UMAX if cv(c, ty) == Some(u32::MAX) => Some(c),
                GLSL_UMAX if cv(a, ty) == Some(u32::MAX) => Some(a),
                _ => None,
            };
            if let Some(t) = repl { alias.insert(res, t); deleted.insert(res); remove.insert((bi, ii)); }
        }
    }
    if alias.is_empty() { return 0; }
    let count = alias.len();
    apply_remove(blocks, &remove); rewrite_all(blocks, &alias);
    count
}

fn expr_key(iw: &[u32], meta: &ModMeta, sc_of: &HashMap<u32, u32>, bad_ptrs: &HashSet<u32>) -> Option<(ExprKey, u8)> {
    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
    if o.len() < 2 { return None; }
    let dec = meta.dec_state.get(&o[1]).copied().unwrap_or(0);
    if dec == 2 { return None; }
    let (kind, comm) = if is_access_chain(op) && o.len() >= 3 { (0u8, false) }
    else if op == OP_UMUL_EXT && o.len() == 4 { (0, true) }
    else if op == OP_LOAD && !is_unsafe_load(iw, bad_ptrs) {
        let sc = sc_of.get(&o[2]).copied()?;
        if meta.sb_readonly && sc == StorageClass::StorageBuffer as u32 { (1, false) }
        else if meta.psb_readonly && sc == StorageClass::PhysicalStorageBuffer as u32 { (2, false) }
        else { return None; }
    } else if is_cse_eligible(op, o, meta.glsl_id) { (0, is_commutative_exact(op)) }
    else { return None; };
    let mut args = o[2..].to_vec();
    if comm && args.len() == 2 && args[0] > args[1] { args.swap(0, 1); }
    Some((ExprKey { op, ty: o[0], dec, args }, kind))
}

fn dom_gvn(blocks: &mut [Block], cfg: &Cfg, meta: &ModMeta, deleted: &mut HashSet<u32>) -> (usize, usize, usize) {
    let (sc_of, _, bad_ptrs) = build_ptr_info(blocks, meta);
    let (mut gvn, mut sb, mut psb) = (0usize, 0usize, 0usize);
    let (mut alias, mut remove, mut table) = (HashMap::<u32, u32>::new(), HashSet::new(), HashMap::<ExprKey, u32>::new());
    let mut stack: Vec<(usize, Option<Vec<ExprKey>>)> = vec![(0, None)];
    while let Some((bi, undo)) = stack.pop() {
        if let Some(keys) = undo { for k in keys { table.remove(&k); } continue; }
        let mut added = Vec::new();
        for (ii, iw) in blocks[bi].insts.iter().enumerate() {
            let Some((mut key, kind)) = expr_key(iw, meta, &sc_of, &bad_ptrs) else { continue };
            let comm = is_commutative_exact(key.op) || key.op == OP_UMUL_EXT;
            for (p, a) in key.args.iter_mut().enumerate() {
                if !is_literal_tail(key.op, p) {
                    while let Some(&n) = alias.get(a) { if n == *a { break; } *a = n; }
                }
            }
            if comm && key.args.len() == 2 && key.args[0] > key.args[1] { key.args.swap(0, 1); }
            let res = iw[2];
            if let Some(&existing) = table.get(&key) {
                alias.insert(res, existing); deleted.insert(res); remove.insert((bi, ii));
                match kind { 1 => sb += 1, 2 => psb += 1, _ => gvn += 1 }
            } else { table.insert(key.clone(), res); added.push(key); }
        }
        stack.push((bi, Some(added)));
        for &c in cfg.children[bi].iter().rev() { if cfg.reachable[c] { stack.push((c, None)); } }
    }
    if !alias.is_empty() { apply_remove(blocks, &remove); rewrite_all(blocks, &alias); }
    (gvn, sb, psb)
}

fn hoist_lca_ext(blocks: &mut [Block], cfg: &Cfg, meta: &ModMeta, cap: u32, deleted: &mut HashSet<u32>) -> usize {
    let mut elim = 0usize;
    for _ in 0..MAX_LCA_ROUNDS {
        let (sc_of, const_sb_ac, bad_ptrs) = build_ptr_info(blocks, meta);
        let (mut def_blk, mut groups) = (HashMap::new(), HashMap::<ExprKey, Vec<(usize, usize, u32)>>::new());
        for (bi, b) in blocks.iter().enumerate() {
            for (ii, iw) in b.insts.iter().enumerate() {
                if let Some(id) = def_id_w(iw) { def_blk.insert(id, bi); }
                if !cfg.reachable[bi] { continue; }
                let Some((key, kind)) = expr_key(iw, meta, &sc_of, &bad_ptrs) else { continue };
                if kind == 2 || (kind == 1 && !const_sb_ac.contains(&iw[3])) { continue; }
                groups.entry(key).or_default().push((bi, ii, iw[2]));
            }
        }
        let mut order: Vec<_> = groups.into_iter().filter(|(_, v)| v.len() >= 2).map(|(k, v)| (v[0].0, v[0].1, k, v)).collect();
        order.sort_by_key(|(b, i, _, _)| (*b, *i));
        let (mut remove, mut insert, mut alias, mut moved_to) = (HashSet::new(), HashMap::<usize, Vec<Vec<u32>>>::new(), HashMap::new(), HashMap::<u32, usize>::new());
        let mut gate = gate(blocks, cfg, meta, Some(cap));
        let mut r_elim = 0usize;
        for (_, _, key, list) in order {
            let cur = list[1..].iter().fold(list[0].0, |a, &(bi, _, _)| lca(cfg, a, bi));
            let args_dom = key.args.iter().enumerate().all(|(p, &a)| {
                is_literal_tail(key.op, p) || (!moved_to.contains_key(&a) && def_blk.get(&a).is_none_or(|&db| cfg.iv.contains(db, cur)))
            });
            if !args_dom || list.iter().any(|&(bi, _, _)| cfg.nests[bi] != cfg.nests[cur]) { continue; }
            let chosen = list.iter().position(|&(bi, _, _)| bi == cur)
                .unwrap_or_else(|| list.iter().enumerate().min_by_key(|(_, (_, ii, _))| *ii).unwrap().0);
            let (cbi, cii, cid) = list[chosen];
            if (cbi != cur && meta.widths.cheap_address(key.op, key.ty, &key.args))
                || !gate.admit(cur, (cbi == cur).then_some(cid), &list, &key.args) { continue; }
            if cbi != cur {
                remove.insert((cbi, cii)); insert.entry(cur).or_default().push(blocks[cbi].insts[cii].clone());
                def_blk.insert(cid, cur); moved_to.insert(cid, cur);
            }
            for (k, &(bi, ii, res)) in list.iter().enumerate() {
                if k != chosen { remove.insert((bi, ii)); alias.insert(res, cid); deleted.insert(res); r_elim += 1; }
            }
        }
        if r_elim == 0 { break; }
        elim += r_elim; apply_remove(blocks, &remove);
        for (bi, h) in insert {
            let b = &mut blocks[bi];
            let mut pos = b.insts.len();
            while pos > 0 && matches!(b.insts[pos - 1][0] & 0xffff, 246..=255 | 4416) { pos -= 1; }
            b.insts.splice(pos..pos, h);
        }
        rewrite_all(blocks, &alias);
    }
    elim
}

fn is_dce_removable(iw: &[u32], meta: &ModMeta, sc_of: &HashMap<u32, u32>, bad_ptrs: &HashSet<u32>) -> bool {
    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
    if o.len() < 2 || meta.dec_state.get(&o[1]).copied().unwrap_or(0) == 2 { return false; }
    if op == OP_PHI || is_access_chain(op) || op == OP_UMUL_EXT || super::guard_coalesce::pure_dce_op(op) { return true; }
    if op == OP_EXT_INST { return is_cse_eligible(op, o, meta.glsl_id); }
    if op == OP_LOAD && !is_unsafe_load(iw, bad_ptrs) && let Some(&sc) = sc_of.get(&o[2]) {
        return (meta.sb_readonly && sc == StorageClass::StorageBuffer as u32)
            || (meta.psb_readonly && sc == StorageClass::PhysicalStorageBuffer as u32)
            || sc == StorageClass::UniformConstant as u32;
    }
    false
}

fn sweep_dce(blocks: &mut [Block], meta: &ModMeta, deleted: &mut HashSet<u32>) -> usize {
    let (sc_of, _, bad_ptrs) = build_ptr_info(blocks, meta);
    let (mut def_at, mut live, mut work) = (HashMap::new(), HashSet::new(), VecDeque::new());
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, iw) in b.insts.iter().enumerate() {
            if let Some(id) = def_id_w(iw) { def_at.insert(id, (bi, ii)); }
            if !is_dce_removable(iw, meta, &sc_of, &bad_ptrs) && live.insert((bi, ii)) { work.push_back((bi, ii)); }
        }
    }
    while let Some((bi, ii)) = work.pop_front() {
        let mut iw = blocks[bi].insts[ii].clone();
        rewrite_values(iw[0] & 0xffff, &mut iw[1..], |id| {
            if let Some(&pos) = def_at.get(&id) && live.insert(pos) { work.push_back(pos); }
            id
        });
    }
    let mut removed = 0usize;
    for (bi, b) in blocks.iter_mut().enumerate() {
        let mut kept = Vec::with_capacity(b.insts.len());
        for (ii, iw) in b.insts.drain(..).enumerate() {
            if live.contains(&(bi, ii)) { kept.push(iw); }
            else { if let Some(id) = def_id_w(&iw) { deleted.insert(id); } removed += 1; }
        }
        b.insts = kept;
    }
    removed
}

fn views(blocks: &[Block]) -> Vec<(u32, impl Clone + DoubleEndedIterator<Item = &[u32]> + ExactSizeIterator)> {
    blocks.iter().map(|b| (b.label, b.insts.iter().map(Vec::as_slice))).collect()
}
fn gate(blocks: &[Block], cfg: &Cfg, meta: &ModMeta, cap: Option<u32>) -> Gate {
    Gate::new(&meta.widths, &views(blocks), cfg.preds.clone(), cap)
}

fn build_cfg(blocks: &[Block]) -> Cfg {
    let n = blocks.len();
    let lbl_to_bi: HashMap<u32, usize> = blocks.iter().enumerate().map(|(k, b)| (b.label, k)).collect();
    let (mut preds, mut succs) = (vec![Vec::new(); n], vec![Vec::new(); n]);
    for (k, b) in blocks.iter().enumerate() {
        let Some(t) = b.insts.last() else { continue };
        let mut add = |lbl: u32| { if let Some(&to) = lbl_to_bi.get(&lbl) { succs[k].push(to); preds[to].push(k); } };
        match t[0] & 0xffff {
            OP_BRANCH if t.len() >= 2 => add(t[1]),
            OP_BRANCH_CONDITIONAL if t.len() >= 4 => { add(t[2]); add(t[3]); }
            OP_SWITCH if t.len() >= 3 => { add(t[2]); for p in t[3..].as_chunks::<2>().0.iter() { add(p[1]); } }
            _ => {}
        }
    }
    let (mut reachable, mut q) = (vec![false; n], VecDeque::from([0usize]));
    reachable[0] = true;
    while let Some(u) = q.pop_front() { for &v in &succs[u] { if !reachable[v] { reachable[v] = true; q.push_back(v); } } }
    let (iv, _, idom) = Intervals::build(&reachable, &preds);
    let children = dom_children(&idom);
    let nests = loop_nests(&views(blocks), &iv, &idom);
    Cfg { preds, reachable, iv, idom, children, nests }
}

fn apply_remove(blocks: &mut [Block], remove: &HashSet<(usize, usize)>) {
    if remove.is_empty() { return; }
    for (bi, b) in blocks.iter_mut().enumerate() {
        let mut kept = Vec::with_capacity(b.insts.len());
        for (ii, iw) in b.insts.drain(..).enumerate() { if !remove.contains(&(bi, ii)) { kept.push(iw); } }
        b.insts = kept;
    }
}

fn rewrite_all(blocks: &mut [Block], alias: &HashMap<u32, u32>) {
    for iw in blocks.iter_mut().flat_map(|b| &mut b.insts) {
        rewrite_values(iw[0] & 0xffff, &mut iw[1..], |mut id| {
            while let Some(&n) = alias.get(&id) { if n == id { break; } id = n; }
            id
        });
    }
}

fn lca(cfg: &Cfg, mut a: usize, b: usize) -> usize {
    while a != b && !cfg.iv.contains(a, b) { let p = cfg.idom[a]; if p == usize::MAX || p == a { return 0; } a = p; }
    a
}

fn def_id_w(iw: &[u32]) -> Option<u32> {
    defined_id_index((iw[0] & 0xffff) as u16).flatten().and_then(|i| iw.get(1 + i).copied())
}
