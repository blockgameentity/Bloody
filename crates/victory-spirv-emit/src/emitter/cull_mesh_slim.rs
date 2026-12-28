//! `VICTORY_CULL_MESH_SLIM=1` (default off; keyed in both shader caches): general post-emit
//! optimization pass targeting remaining bloat in culling computes, fixup kernels, and
//! mesh/pixel skinning-depth pipelines.

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::cfg_dom::{Intervals, dom_children};
use super::cull_mesh_slim_fold::{dedup_consts, fold_consts, fold_nonneg_minmax};
use super::cull_mesh_slim_mem::{fn_var_fwd_and_dse, hoist_lca_safe, scoped_mem_gvn};
use super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID,
    OP_DECORATE_STRING, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_LABEL, OP_SWITCH,
    find_functions, is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};
use super::hoist_gate::{Gate, Widths, loop_nests};
use super::late_gvn::is_cse_eligible;
use crate::module::Stage;

pub(super) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
pub(super) const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
pub(super) const OP_TYPE_ARRAY: u32 = Op::TypeArray as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_TYPE_IMAGE: u32 = Op::TypeImage as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(super) const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_COPY_MEM: u32 = Op::CopyMemory as u32;
pub(super) const OP_COPY_MEM_SIZED: u32 = Op::CopyMemorySized as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_IN_BOUNDS_AC: u32 = Op::InBoundsAccessChain as u32;
pub(super) const OP_EXECUTION_MODE: u32 = Op::ExecutionMode as u32;
pub(super) const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_IMUL: u32 = Op::IMul as u32;
pub(super) const OP_UMUL_EXT: u32 = Op::UMulExtended as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
pub(super) const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_SHR_A: u32 = Op::ShiftRightArithmetic as u32;
pub(super) const OP_BFE_U: u32 = Op::BitFieldUExtract as u32;
pub(super) const OP_UCONVERT: u32 = Op::UConvert as u32;
pub(super) const OP_SCONVERT: u32 = Op::SConvert as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_COPY_OBJECT: u32 = Op::CopyObject as u32;
pub(super) const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
pub(super) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
pub(super) const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
pub(super) const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
pub(super) const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
pub(super) const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_UCLAMP: u32 = 44;
pub(super) const GLSL_SCLAMP: u32 = 45;
const GROUPS: std::ops::RangeInclusive<u32> = 73..=75;
const INTERLOCK_MODES: std::ops::RangeInclusive<u32> = 5366..=5371;
const MAX_ROUNDS: usize = 6;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) const_dedup: usize,
    pub(super) const_folded: usize,
    pub(super) minmax_folded: usize,
    pub(super) fn_fwd: usize,
    pub(super) fn_dse: usize,
    pub(super) sb_gvn: usize,
    pub(super) psb_gvn: usize,
    pub(super) pure_gvn: usize,
    pub(super) lca_hoisted: usize,
    pub(super) dce_removed: usize,
}
impl Stats {
    pub(super) fn any(self) -> bool {
        self.const_dedup + self.const_folded + self.minmax_folded + self.fn_fwd + self.fn_dse
            + self.sb_gvn + self.psb_gvn + self.pure_gvn + self.lca_hoisted + self.dce_removed > 0
    }
    pub(super) fn add(&mut self, o: Stats) {
        self.const_dedup += o.const_dedup; self.const_folded += o.const_folded;
        self.minmax_folded += o.minmax_folded; self.fn_fwd += o.fn_fwd;
        self.fn_dse += o.fn_dse; self.sb_gvn += o.sb_gvn; self.psb_gvn += o.psb_gvn;
        self.pure_gvn += o.pure_gvn; self.lca_hoisted += o.lca_hoisted;
        self.dce_removed += o.dce_removed;
    }
}

#[derive(Default)]
pub(super) struct ModMeta {
    pub(super) glsl_id: u32, pub(super) bool_ty: u32, pub(super) true_id: u32,
    pub(super) false_id: u32, pub(super) u64_ty: u32,
    pub(super) dec_state: HashMap<u32, u8>, pub(super) unsafe_mod: bool,
    pub(super) ptr_sc: HashMap<u32, u32>, pub(super) ptr_elem: HashMap<u32, u32>,
    pub(super) var_sc: HashMap<u32, u32>, pub(super) var_ty: HashMap<u32, u32>,
    pub(super) bad_vars: HashSet<u32>, pub(super) nw_vars: HashSet<u32>,
    pub(super) nw_members: HashSet<(u32, u32)>, pub(super) struct_members: HashMap<u32, Vec<u32>>,
    pub(super) int_width: HashMap<u32, u32>, pub(super) narrow_u_tys: HashSet<u32>,
    pub(super) scalar_tys: HashSet<u32>, pub(super) non_buf_img_tys: HashSet<u32>,
    pub(super) type_bytes: HashMap<u32, u64>, pub(super) const_u64: HashMap<u32, (u32, u64)>,
    pub(super) const_key: HashMap<(u32, u64), u32>, pub(super) sb_ro_vars: HashSet<u32>,
    pub(super) defined_funcs: HashSet<u32>, pub(super) widths: Widths,
}

pub(super) struct Block { pub(super) label: u32, pub(super) label_words: Vec<u32>, pub(super) insts: Vec<Vec<u32>> }
pub(super) struct Cfg {
    pub(super) preds: Vec<Vec<usize>>, pub(super) succs: Vec<Vec<usize>>,
    pub(super) reachable: Vec<bool>, pub(super) iv: Intervals, pub(super) idom: Vec<usize>,
    pub(super) children: Vec<Vec<usize>>, pub(super) nests: Vec<Vec<usize>>,
}

/// Whether `VICTORY_CULL_MESH_SLIM` is enabled (default on; `=0|off|false` disables).
pub(crate) fn enabled() -> bool {
    !std::env::var_os("VICTORY_CULL_MESH_SLIM").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "0" | "off" | "false" | "OFF" | "FALSE")
    })
}

/// Applies [`run`] in place when `VICTORY_CULL_MESH_SLIM=1`.
/// Variables in `protected` (e.g. guest register variables observed directly by `archdiff`)
/// keep their stores intact during dead-store elimination.
pub(crate) fn apply(_stage: Stage, spirv: &mut Vec<u8>, protected: &victory_spirv::det::HashSet<u32>) {
    if enabled() && let Some((out, _)) = run_excluding(spirv, protected) { *spirv = out; }
}

/// Runs all sub-passes on `bytes`, returning `None` if nothing changed or module is unsafe.
#[cfg(test)]
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    run_excluding(bytes, &victory_spirv::det::HashSet::default())
}

pub(super) fn run_excluding(bytes: &[u8], protected: &victory_spirv::det::HashSet<u32>) -> Option<(Vec<u8>, Stats)> {
    let mut total = Stats::default();
    let cur = if let Some((dedup, n)) = dedup_consts(bytes) { total.const_dedup += n; dedup }
    else { bytes.to_vec() };
    let (w, insts) = to_words(&cur)?;
    let mut meta = scan_meta(&w, &insts);
    if meta.unsafe_mod { return None; }
    let funcs = find_functions(&insts);
    compute_sb_ro(&w, &insts, &funcs, &mut meta);
    let (mut bound, mut new_consts, mut deleted, mut blobs) = (w[3], Vec::new(), HashSet::new(), Vec::new());
    for &(fs, fe) in &funcs {
        if let Some((words, st)) = optimize_fn(&w, &insts[fs..=fe], &mut meta, protected, &mut bound, &mut new_consts, &mut deleted) {
            total.add(st); blobs.push((fs, fe, words));
        }
    }
    if !total.any() { return None; }
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    let (mut bi, mut idx) = (0usize, 0usize);
    while idx < insts.len() {
        if idx == first_fn { for c in &new_consts { out.extend_from_slice(c); } }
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
        if GROUPS.contains(&i.op) { m.unsafe_mod = true; return m; }
        match i.op {
            OP_FUNCTION => break,
            OP_EXECUTION_MODE if o.get(1).is_some_and(|mode| INTERLOCK_MODES.contains(mode)) => m.unsafe_mod = true,
            OP_EXT_INST_IMPORT if o.len() >= 5 && o[1..5] == [0x4c534c47, 0x6474732e, 0x3035342e, 0] => m.glsl_id = o[0],
            OP_DECORATE if o.len() >= 2 => {
                if o[1] == Decoration::Coherent as u32 || o[1] == Decoration::Volatile as u32 { m.bad_vars.insert(o[0]); }
                if o[1] == Decoration::NonWritable as u32 { m.nw_vars.insert(o[0]); }
                let s = m.dec_state.entry(o[0]).or_insert(0);
                *s = if o[1] == Decoration::NoContraction as u32 && *s <= 1 { 1 } else { 2 };
            }
            OP_MEMBER_DECORATE if o.len() >= 3 => {
                if o[2] == Decoration::NonWritable as u32 { m.nw_members.insert((o[0], o[1])); }
                if o[2] == Decoration::Coherent as u32 || o[2] == Decoration::Volatile as u32 { m.unsafe_mod = true; }
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => { m.dec_state.insert(o[0], 2); }
            OP_TYPE_BOOL if !o.is_empty() => { m.bool_ty = o[0]; m.scalar_tys.insert(o[0]); }
            OP_TYPE_INT if o.len() == 3 => {
                m.int_width.insert(o[0], o[1]);
                m.type_bytes.insert(o[0], u64::from(o[1] / 8));
                if o[1] == 32 || o[1] == 64 { m.scalar_tys.insert(o[0]); }
                if o[1] < 32 && o[2] == 0 { m.narrow_u_tys.insert(o[0]); }
                if o[1] == 64 && o[2] == 0 { m.u64_ty = o[0]; }
            }
            OP_TYPE_FLOAT if o.len() == 2 => { m.type_bytes.insert(o[0], u64::from(o[1] / 8)); m.scalar_tys.insert(o[0]); }
            OP_TYPE_VECTOR if o.len() == 3 => {
                if let Some(&b) = m.type_bytes.get(&o[1]) { m.type_bytes.insert(o[0], b * u64::from(o[2])); }
                if m.scalar_tys.contains(&o[1]) { m.scalar_tys.insert(o[0]); }
            }
            op if op == Op::TypeStruct as u32 && !o.is_empty() => { m.struct_members.insert(o[0], o[1..].to_vec()); }
            OP_TYPE_IMAGE if o.len() >= 3 && o[2] != victory_spirv::enums::Dim::Buffer as u32 => { m.non_buf_img_tys.insert(o[0]); }
            OP_TYPE_POINTER if o.len() >= 3 => { m.ptr_sc.insert(o[0], o[1]); m.ptr_elem.insert(o[0], o[2]); }
            OP_VARIABLE if o.len() >= 3 => { m.var_sc.insert(o[1], o[2]); m.var_ty.insert(o[1], o[0]); }
            OP_CONSTANT_TRUE if o.len() == 2 && o[0] == m.bool_ty => m.true_id = o[1],
            OP_CONSTANT_FALSE if o.len() == 2 && o[0] == m.bool_ty => m.false_id = o[1],
            OP_CONSTANT if o.len() >= 3 => {
                if let Some(&bits) = m.int_width.get(&o[0]) {
                    let v = if bits <= 32 { u64::from(o[2]) } else if o.len() >= 4 { u64::from(o[2]) | (u64::from(o[3]) << 32) } else { continue };
                    m.const_u64.insert(o[1], (o[0], v));
                    if m.dec_state.get(&o[1]).copied().unwrap_or(0) == 0 { m.const_key.entry((o[0], v)).or_insert(o[1]); }
                }
            }
            _ => {}
        }
    }
    m
}

fn compute_sb_ro(w: &[u32], insts: &[Inst], funcs: &[(usize, usize)], meta: &mut ModMeta) {
    for &(fs, _) in funcs {
        if let Some(&id) = ops_of(w, insts[fs]).get(1) { meta.defined_funcs.insert(id); }
    }
    let mut cands: HashSet<u32> = meta.var_sc.iter().filter_map(|(&v, &sc)| {
        if sc != StorageClass::StorageBuffer as u32 || meta.bad_vars.contains(&v) { return None; }
        let st = meta.var_ty.get(&v).and_then(|pt| meta.ptr_elem.get(pt)).copied()?;
        let mems = meta.struct_members.get(&st)?;
        let ro = meta.nw_vars.contains(&v) || (0..mems.len()).all(|k| meta.nw_members.contains(&(st, k as u32)));
        ro.then_some(v)
    }).collect();
    let mut ptr_to_var: HashMap<u32, u32> = cands.iter().map(|&v| (v, v)).collect();
    for &(fs, fe) in funcs {
        for &i in &insts[fs..=fe] {
            let o = ops_of(w, i);
            match i.op {
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC if o.len() >= 3 => { if let Some(&v) = ptr_to_var.get(&o[2]) { ptr_to_var.insert(o[1], v); } }
                OP_COPY_OBJECT if o.len() == 3 => { if let Some(&v) = ptr_to_var.get(&o[2]) { ptr_to_var.insert(o[1], v); } }
                OP_LOAD if o.len() >= 3 => { if o.get(3).is_some_and(|&m| (m & 0x19) != 0) && let Some(&v) = ptr_to_var.get(&o[2]) { cands.remove(&v); } }
                _ => {
                    let mut tmp = o.to_vec();
                    rewrite_values(i.op, &mut tmp, |id| { if let Some(&v) = ptr_to_var.get(&id) { cands.remove(&v); } id });
                }
            }
        }
    }
    meta.sb_ro_vars = cands;
}

fn optimize_fn(
    w: &[u32], slice: &[Inst], meta: &mut ModMeta, protected: &victory_spirv::det::HashSet<u32>,
    bound: &mut u32, new_consts: &mut Vec<Vec<u32>>, deleted: &mut HashSet<u32>,
) -> Option<(Vec<u32>, Stats)> {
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
    for _ in 0..MAX_ROUNDS {
        let mut st = Stats::default();
        st.fn_fwd = fn_var_fwd_and_dse(&mut blocks, &cfg, meta, protected, deleted, &mut st.fn_dse);
        st.const_folded = fold_consts(&mut blocks, meta, bound, new_consts, deleted);
        st.minmax_folded = fold_nonneg_minmax(&mut blocks, meta, deleted);
        (st.sb_gvn, st.psb_gvn, st.pure_gvn) = scoped_mem_gvn(&mut blocks, &cfg, meta, cap, deleted);
        st.lca_hoisted = hoist_lca_safe(&mut blocks, &cfg, meta, bound, new_consts, cap, deleted);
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

fn sweep_dce(blocks: &mut [Block], meta: &ModMeta, deleted: &mut HashSet<u32>) -> usize {
    let mut ptr_var = HashMap::<u32, u32>::new();
    let mut bad_ptrs = meta.bad_vars.clone();
    for iw in blocks.iter().flat_map(|b| &b.insts) {
        let op = iw[0] & 0xffff;
        if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC || op == OP_COPY_OBJECT) && iw.len() >= 4 {
            if let Some(&v) = ptr_var.get(&iw[3]) { ptr_var.insert(iw[2], v); }
            else if meta.sb_ro_vars.contains(&iw[3]) { ptr_var.insert(iw[2], iw[3]); }
            if bad_ptrs.contains(&iw[3]) { bad_ptrs.insert(iw[2]); }
        }
    }
    let is_rem = |iw: &[u32]| {
        let (op, o) = (iw[0] & 0xffff, &iw[1..]);
        if o.len() < 2 || meta.dec_state.get(&o[1]).copied().unwrap_or(0) == 2 { return false; }
        if op == OP_PHI || op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_AC || op == OP_UMUL_EXT
            || super::guard_coalesce::pure_dce_op(op)
        { return true; }
        if op == OP_EXT_INST { return is_cse_eligible(op, &o[2..], meta.glsl_id); }
        if op == OP_LOAD && iw.len() >= 4 && !bad_ptrs.contains(&o[2]) && !iw.get(4).is_some_and(|&m| (m & 0x19) != 0) {
            if meta.sb_ro_vars.contains(&o[2]) || ptr_var.get(&o[2]).is_some_and(|v| meta.sb_ro_vars.contains(v)) {
                return true;
            }
            if let Some(&sc) = meta.var_sc.get(&o[2]) && sc == StorageClass::UniformConstant as u32 { return true; }
        }
        false
    };
    let (mut def_at, mut live, mut work) = (HashMap::new(), HashSet::new(), VecDeque::new());
    for (bi, b) in blocks.iter().enumerate() {
        for (ii, iw) in b.insts.iter().enumerate() {
            if let Some(id) = def_id_w(iw) { def_at.insert(id, (bi, ii)); }
            if !is_rem(iw) && live.insert((bi, ii)) { work.push_back((bi, ii)); }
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

pub(super) fn views(blocks: &[Block]) -> Vec<(u32, impl Clone + DoubleEndedIterator<Item = &[u32]> + ExactSizeIterator)> {
    blocks.iter().map(|b| (b.label, b.insts.iter().map(Vec::as_slice))).collect()
}
pub(super) fn gate(blocks: &[Block], cfg: &Cfg, meta: &ModMeta, cap: Option<u32>) -> Gate {
    Gate::new(&meta.widths, &views(blocks), cfg.preds.clone(), cap)
}
pub(super) fn build_cfg(blocks: &[Block]) -> Cfg {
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
    Cfg { preds, succs, reachable, iv, idom, children, nests }
}
pub(super) fn apply_remove(blocks: &mut [Block], remove: &HashSet<(usize, usize)>) {
    if remove.is_empty() { return; }
    for (bi, b) in blocks.iter_mut().enumerate() {
        let mut kept = Vec::with_capacity(b.insts.len());
        for (ii, iw) in b.insts.drain(..).enumerate() { if !remove.contains(&(bi, ii)) { kept.push(iw); } }
        b.insts = kept;
    }
}
pub(super) fn rewrite_all(blocks: &mut [Block], alias: &HashMap<u32, u32>) {
    for iw in blocks.iter_mut().flat_map(|b| &mut b.insts) {
        rewrite_values(iw[0] & 0xffff, &mut iw[1..], |id| resolve(alias, id));
    }
}
pub(super) fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    while let Some(&n) = alias.get(&id) { if n == id { break; } id = n; }
    id
}
pub(super) fn lca(cfg: &Cfg, mut a: usize, b: usize) -> usize {
    while a != b && !cfg.iv.contains(a, b) { let p = cfg.idom[a]; if p == usize::MAX || p == a { return 0; } a = p; }
    a
}
pub(super) fn def_id_w(iw: &[u32]) -> Option<u32> {
    defined_id_index((iw[0] & 0xffff) as u16).flatten().and_then(|i| iw.get(1 + i).copied())
}

#[cfg(test)]
#[path = "tests_cull_mesh_slim.rs"]
mod tests;
