//! `VICTORY_MESH_GBUF_4K_SLIM=1` (default off; keyed in both shader caches):
//! general, strictly sound post-emit SPIR-V optimization pass targeting remaining
//! translator bloat in culling computes (`CS_Tree_BatchCull`, `CS_Prop_BatchCull`,
//! `CS_BatchCullMeshlets_ParaboloidShadows`), native-4K G-buffer/deferred pixel
//! shaders (`PS_Deferred*`, `TL_PS_*`, `PS_Textured_Eight`,
//! `ps_light_proxy_conservative`), and meshlet shaders (`MSNC_VS_*`).

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::cfg_dom::{Intervals, dom_children};
use super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID,
    OP_DECORATE_STRING, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_LABEL, OP_SWITCH, find_functions,
    is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};
use super::hoist_gate::{Widths, loop_nests};
use crate::module::Stage;

#[path = "mesh_gbuf_4k_slim_alg.rs"]
mod alg;
#[path = "mesh_gbuf_4k_slim_gvn.rs"]
mod gvn;
#[path = "mesh_gbuf_4k_slim_nonneg.rs"]
mod nonneg;

pub(super) const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
pub(super) const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
pub(super) const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
pub(super) const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
pub(super) const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
pub(super) const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
pub(super) const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
pub(super) const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_IN_BOUNDS_AC: u32 = Op::InBoundsAccessChain as u32;
pub(super) const OP_EXT_INST: u32 = Op::ExtInst as u32;
pub(super) const OP_BITCAST: u32 = Op::Bitcast as u32;
pub(super) const OP_COPY_OBJECT: u32 = Op::CopyObject as u32;
pub(super) const OP_UCONVERT: u32 = Op::UConvert as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_PHI: u32 = Op::Phi as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_ISUB: u32 = Op::ISub as u32;
pub(super) const OP_FMUL: u32 = Op::FMul as u32;
pub(super) const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
pub(super) const OP_BITWISE_OR: u32 = Op::BitwiseOr as u32;
pub(super) const OP_BITWISE_XOR: u32 = Op::BitwiseXor as u32;
pub(super) const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
pub(super) const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
pub(super) const OP_LOGICAL_AND: u32 = Op::LogicalAnd as u32;
pub(super) const OP_LOGICAL_OR: u32 = Op::LogicalOr as u32;
pub(super) const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
pub(super) const OP_ULT: u32 = Op::ULessThan as u32;
pub(super) const OP_ULE: u32 = Op::ULessThanEqual as u32;
pub(super) const OP_UGT: u32 = Op::UGreaterThan as u32;
pub(super) const OP_UGE: u32 = Op::UGreaterThanEqual as u32;
pub(super) const OP_FORD_LT: u32 = Op::FOrdLessThan as u32;

pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_SQRT: u32 = 31;
pub(super) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_SMAX: u32 = 42;
pub(super) const GLSL_UCLAMP: u32 = 44;
pub(super) const GLSL_SCLAMP: u32 = 45;
pub(super) const GLSL_FMA: u32 = 50;

const GROUPS: std::ops::RangeInclusive<u32> = 73..=75;
const MAX_ROUNDS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) nonneg_folded: usize,
    pub(crate) sel_sub_smax: usize,
    pub(crate) bitcast_collapsed: usize,
    pub(crate) select_folded: usize,
    pub(crate) alg_folded: usize,
    pub(crate) fabs_dropped: usize,
    pub(crate) phi_collapsed: usize,
    pub(crate) guard_folded: usize,
    pub(crate) gvn_elim: usize,
    pub(crate) hoisted: usize,
}

impl Stats {
    pub(crate) fn any(self) -> bool {
        self.nonneg_folded + self.sel_sub_smax + self.bitcast_collapsed + self.select_folded
            + self.alg_folded + self.fabs_dropped + self.phi_collapsed + self.guard_folded
            + self.gvn_elim + self.hoisted > 0
    }
    pub(super) fn add(&mut self, o: Stats) {
        self.nonneg_folded += o.nonneg_folded;
        self.sel_sub_smax += o.sel_sub_smax;
        self.bitcast_collapsed += o.bitcast_collapsed;
        self.select_folded += o.select_folded;
        self.alg_folded += o.alg_folded;
        self.fabs_dropped += o.fabs_dropped;
        self.phi_collapsed += o.phi_collapsed;
        self.guard_folded += o.guard_folded;
        self.gvn_elim += o.gvn_elim;
        self.hoisted += o.hoisted;
    }
}

#[derive(Default)]
pub(super) struct ModMeta {
    pub(super) glsl_id: u32,
    pub(super) bool_ty: u32,
    pub(super) true_id: u32,
    pub(super) false_id: u32,
    pub(super) unsafe_mod: bool,
    pub(super) dec_state: HashMap<u32, u8>,
    pub(super) int_width: HashMap<u32, u32>,
    pub(super) float_width: HashMap<u32, u32>,
    pub(super) vec_info: HashMap<u32, (u32, u32)>,
    pub(super) ptr_tys: HashSet<u32>,
    pub(super) const_u64: HashMap<u32, (u32, u64)>,
    pub(super) const_key: HashMap<(u32, u64), u32>,
    pub(super) const_f32: HashMap<u32, u32>,
    pub(super) nonneg_scalar_ret: HashSet<u32>,
    pub(super) nonneg_field_ret: HashMap<u32, HashSet<u32>>,
    pub(super) widths: Widths,
}

impl ModMeta {
    pub(super) fn scalar_or_vec_bits(&self, ty: u32) -> Option<u32> {
        if self.ptr_tys.contains(&ty) { return None; }
        if let Some(&w) = self.int_width.get(&ty) { return Some(w); }
        if let Some(&w) = self.float_width.get(&ty) { return Some(w); }
        let &(elem, count) = self.vec_info.get(&ty)?;
        self.scalar_or_vec_bits(elem)?.checked_mul(count)
    }
    pub(super) fn is_int_or_float_ty(&self, ty: u32) -> bool { self.scalar_or_vec_bits(ty).is_some() }
    pub(super) fn ensure_bool_const(&mut self, val: bool, bound: &mut u32, nc: &mut Vec<Vec<u32>>) -> Option<u32> {
        if self.bool_ty == 0 { return None; }
        let slot = if val { &mut self.true_id } else { &mut self.false_id };
        if *slot == 0 {
            let id = *bound; *bound += 1;
            let op = if val { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
            nc.push(vec![(3u32 << 16) | op, self.bool_ty, id]);
            *slot = id;
        }
        Some(*slot)
    }
    pub(super) fn get_or_make_int_const(&mut self, ty: u32, raw: u64, bound: &mut u32, nc: &mut Vec<Vec<u32>>) -> Option<u32> {
        let bits = self.int_width.get(&ty).copied()?;
        let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let val = raw & mask;
        if let Some(&id) = self.const_key.get(&(ty, val)) { return Some(id); }
        let id = *bound; *bound += 1;
        let inst = if bits <= 32 { vec![(4u32 << 16) | OP_CONSTANT, ty, id, val as u32] }
        else { vec![(5u32 << 16) | OP_CONSTANT, ty, id, val as u32, (val >> 32) as u32] };
        nc.push(inst);
        self.const_u64.insert(id, (ty, val));
        self.const_key.insert((ty, val), id);
        Some(id)
    }
}

pub(super) struct Block { pub(super) label: u32, pub(super) label_words: Vec<u32>, pub(super) insts: Vec<Vec<u32>> }
pub(super) struct Cfg {
    pub(super) preds: Vec<Vec<usize>>, pub(super) succs: Vec<Vec<usize>>,
    pub(super) reachable: Vec<bool>, pub(super) iv: Intervals, pub(super) idom: Vec<usize>,
    pub(super) children: Vec<Vec<usize>>, pub(super) nests: Vec<Vec<usize>>,
}

#[inline]
pub(super) fn def_id_w(iw: &[u32]) -> Option<u32> {
    let idx = defined_id_index((iw[0] & 0xffff) as u16)??;
    iw.get(1 + idx).copied()
}
#[inline]
pub(super) fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..64 {
        match alias.get(&id) { Some(&n) if n != id => id = n, _ => break }
    }
    id
}
pub(super) fn rewrite_all(blocks: &mut [Block], alias: &HashMap<u32, u32>) {
    if alias.is_empty() { return; }
    for iw in blocks.iter_mut().flat_map(|b| &mut b.insts) {
        rewrite_values(iw[0] & 0xffff, &mut iw[1..], |id| resolve(alias, id));
    }
}
pub(super) fn apply_remove(blocks: &mut [Block], remove: &HashSet<(usize, usize)>) {
    if remove.is_empty() { return; }
    for (bi, b) in blocks.iter_mut().enumerate() {
        let mut ii = 0usize;
        b.insts.retain(|_| { let keep = !remove.contains(&(bi, ii)); ii += 1; keep });
    }
}
pub(super) fn lca(cfg: &Cfg, mut a: usize, mut b: usize) -> usize {
    while !cfg.iv.contains(a, b) {
        let p = cfg.idom[a]; if p == a || p == usize::MAX { return 0; } a = p;
    }
    while !cfg.iv.contains(a, b) {
        let p = cfg.idom[b]; if p == b || p == usize::MAX { return 0; } b = p;
    }
    a
}

pub(super) fn build_blocks(w: &[u32], fn_insts: &[Inst]) -> Option<(Vec<u32>, Vec<Block>, Vec<u32>)> {
    let (mut header, mut blocks, mut end_words, mut cur) = (Vec::new(), Vec::new(), Vec::new(), None::<Block>);
    for &i in fn_insts {
        let slice = &w[i.at..i.at + i.len];
        match i.op {
            OP_LABEL => { if let Some(b) = cur.take() { blocks.push(b); } cur = Some(Block { label: slice[1], label_words: slice.to_vec(), insts: Vec::new() }); }
            56 => { if let Some(b) = cur.take() { blocks.push(b); } end_words = slice.to_vec(); }
            _ => if let Some(b) = cur.as_mut() { b.insts.push(slice.to_vec()); } else { header.extend_from_slice(slice); },
        }
    }
    (!blocks.is_empty()).then_some((header, blocks, end_words))
}

pub(super) fn build_cfg(blocks: &[Block]) -> Cfg {
    let n = blocks.len();
    let label_to_idx: HashMap<u32, usize> = blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let (mut succs, mut preds) = (vec![Vec::new(); n], vec![Vec::new(); n]);
    for (bi, b) in blocks.iter().enumerate() {
        let Some(t) = b.insts.last() else { continue };
        let targets: Vec<u32> = match t[0] & 0xffff {
            OP_BRANCH if t.len() >= 2 => vec![t[1]],
            OP_BRANCH_CONDITIONAL if t.len() >= 4 => vec![t[2], t[3]],
            OP_SWITCH if t.len() >= 3 => {
                let mut v = vec![t[2]]; for p in t[3..].as_chunks::<2>().0 { v.push(p[1]); } v
            }
            _ => Vec::new(),
        };
        for lbl in targets {
            if let Some(&ti) = label_to_idx.get(&lbl) { succs[bi].push(ti); preds[ti].push(bi); }
        }
    }
    let (mut reachable, mut q) = (vec![false; n], VecDeque::from([0usize]));
    reachable[0] = true;
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] { if !reachable[v] { reachable[v] = true; q.push_back(v); } }
    }
    let rpreds: Vec<Vec<usize>> = (0..n).map(|v| if reachable[v] { preds[v].iter().copied().filter(|&p| reachable[p]).collect() } else { Vec::new() }).collect();
    let (iv, _, idom) = Intervals::build(&reachable, &rpreds);
    let children = dom_children(&idom);
    let views: Vec<(u32, _)> = blocks.iter().map(|b| (b.label, b.insts.iter().map(Vec::as_slice))).collect();
    let nests = loop_nests(&views, &iv, &idom);
    Cfg { preds, succs, reachable, iv, idom, children, nests }
}

pub(super) fn scan_meta(w: &[u32], insts: &[Inst]) -> ModMeta {
    let mut m = ModMeta { widths: Widths::of(w, insts), ..ModMeta::default() };
    for &i in insts {
        let o = ops_of(w, i);
        if GROUPS.contains(&i.op) { m.unsafe_mod = true; return m; }
        match i.op {
            OP_FUNCTION => break,
            OP_EXT_INST_IMPORT if o.len() >= 5 && o[1..5] == [0x4c534c47, 0x6474732e, 0x3035342e, 0] => m.glsl_id = o[0],
            OP_DECORATE if o.len() >= 2 => {
                let s = m.dec_state.entry(o[0]).or_insert(0);
                *s = if o[1] == Decoration::NoContraction as u32 && *s <= 1 { 1 } else { 2 };
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => { m.dec_state.insert(o[0], 2); }
            OP_TYPE_BOOL if !o.is_empty() => m.bool_ty = o[0],
            OP_TYPE_INT if o.len() == 3 => { m.int_width.insert(o[0], o[1]); }
            OP_TYPE_FLOAT if o.len() == 2 => { m.float_width.insert(o[0], o[1]); }
            OP_TYPE_VECTOR if o.len() == 3 => { m.vec_info.insert(o[0], (o[1], o[2])); }
            OP_TYPE_POINTER if !o.is_empty() => { m.ptr_tys.insert(o[0]); }
            OP_CONSTANT_TRUE if o.len() == 2 && o[0] == m.bool_ty => m.true_id = o[1],
            OP_CONSTANT_FALSE if o.len() == 2 && o[0] == m.bool_ty => m.false_id = o[1],
            OP_CONSTANT_NULL if o.len() == 2 && m.int_width.contains_key(&o[0]) => {
                m.const_u64.insert(o[1], (o[0], 0)); m.const_key.entry((o[0], 0)).or_insert(o[1]);
            }
            OP_CONSTANT_NULL if o.len() == 2 && m.float_width.get(&o[0]) == Some(&32) => { m.const_f32.insert(o[1], 0); }
            OP_CONSTANT if o.len() >= 3 && m.int_width.contains_key(&o[0]) => {
                let raw = if o.len() == 3 { u64::from(o[2]) } else { u64::from(o[2]) | (u64::from(o[3]) << 32) };
                m.const_u64.insert(o[1], (o[0], raw)); m.const_key.entry((o[0], raw)).or_insert(o[1]);
            }
            OP_CONSTANT if o.len() == 3 && m.float_width.get(&o[0]) == Some(&32) => { m.const_f32.insert(o[1], o[2]); }
            _ => {}
        }
    }
    m
}

/// Whether `VICTORY_MESH_GBUF_4K_SLIM` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_MESH_GBUF_4K_SLIM").is_some_and(|v| {
        matches!(v.to_string_lossy().trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place when `VICTORY_MESH_GBUF_4K_SLIM=1`.
pub(crate) fn apply(_stage: Stage, spirv: &mut Vec<u8>, _protected: &victory_spirv::det::HashSet<u32>) {
    if enabled() && let Some((out, _)) = run(spirv) { *spirv = out; }
}

/// Runs the full `mesh_gbuf_4k_slim` pass pipeline on raw SPIR-V bytes.
pub(crate) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let initial_peak = super::pbr_slim::max_peak_dwords(bytes)?;
    let (mut cur, mut cur_peak, mut total) = (bytes.to_vec(), initial_peak, Stats::default());
    for _ in 0..MAX_ROUNDS {
        let mut round_changed = false;
        for phase in [Phase::AlgLocal, Phase::SelSubSmax, Phase::Guards, Phase::DomGvn, Phase::HoistGated] {
            if let Some((next, st)) = run_phase(&cur, phase, cur_peak)
                && let Some(np) = super::pbr_slim::max_peak_dwords(&next)
                && np <= cur_peak
            {
                cur = next; cur_peak = np; total.add(st); round_changed = true;
            }
        }
        if !round_changed { break; }
    }
    (total.any() && cur != bytes).then_some((cur, total))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Phase { AlgLocal, SelSubSmax, Guards, DomGvn, HoistGated }

#[cfg(test)]
pub(super) fn run_phase_diag(bytes: &[u8], phase: Phase) -> Option<(Vec<u8>, Stats, u32)> {
    let cap = super::pbr_slim::max_peak_dwords(bytes)?;
    let (out, st) = run_phase(bytes, phase, cap)?;
    let pk = super::pbr_slim::max_peak_dwords(&out)?;
    Some((out, st, pk))
}

fn run_phase(bytes: &[u8], phase: Phase, cap: u32) -> Option<(Vec<u8>, Stats)> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts);
    if meta.unsafe_mod { return None; }
    let funcs = find_functions(&insts);
    if funcs.is_empty() { return None; }
    if phase == Phase::AlgLocal { nonneg::compute_nonneg_summaries(&w, &insts, &funcs, &mut meta); }
    let (mut bound, mut new_consts, mut deleted, mut blobs, mut total) = (w[3], Vec::new(), HashSet::new(), Vec::new(), Stats::default());
    for &(fs, fe) in &funcs {
        let Some((header, mut blocks, end_words)) = build_blocks(&w, &insts[fs..=fe]) else { continue };
        let cfg = build_cfg(&blocks);
        let mut st = Stats::default();
        let changed = match phase {
            Phase::AlgLocal => alg::run_fn(&mut blocks, &mut meta, &mut bound, &mut new_consts, &mut deleted, &mut st),
            Phase::SelSubSmax => nonneg::run_sel_sub_smax(&mut blocks, &cfg, &meta, &mut bound, &mut st),
            Phase::Guards => gvn::fold_guard_facts(&mut blocks, &cfg, &mut meta, &mut bound, &mut new_consts, &mut deleted, &mut st),
            Phase::DomGvn => gvn::dom_gvn(&mut blocks, &cfg, &meta, &mut deleted, &mut st),
            Phase::HoistGated => gvn::sibling_lca_hoist(&mut blocks, &cfg, &meta, cap, &mut deleted, &mut st),
        };
        if changed {
            total.add(st);
            let mut fn_words = header;
            for b in &blocks {
                fn_words.extend_from_slice(&b.label_words);
                for iw in &b.insts { fn_words.extend_from_slice(iw); }
            }
            fn_words.extend_from_slice(&end_words);
            blobs.push((fs, fe, fn_words));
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
        if bi < blobs.len() && idx == blobs[bi].0 {
            out.extend_from_slice(&blobs[bi].2); idx = blobs[bi].1 + 1; bi += 1; continue;
        }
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

#[cfg(test)]
#[path = "tests_mesh_gbuf_4k_slim.rs"]
mod tests;
