//! `VICTORY_REG_SINK_COMPUTE=1` (default off; keyed in both shader caches): general compute
//! register-pressure reduction pass (`emitter/reg_sink_compute.rs`).
//!
//! 1. Folds all-constant `OpCompositeConstruct` into deduplicated `OpConstantComposite`
//!    (eliminating 9-dword constant sentinel structs held live across entire loops).
//! 2. Sinks pure SSA defs down to the dominator-tree LCA of their uses when crossing a
//!    high-pressure peak (`> 96` dwords) without pushing work into deeper loops.
//! 3. Rematerializes cheap pure expression trees (address arithmetic, `OpConvertUToPtr`,
//!    `OpBitcast`, `OpLogicalNot`, `OpCompositeExtract`, and depth-bounded pure chains) into
//!    their use blocks only when exact CFG liveness confirms the peak strictly drops.
//! 4. Eliminates dead pure instructions (and annotations targeting deleted IDs).

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::Decoration;
use victory_spirv::ops::Op;

use super::guard_spv::{
    Inst, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID, OP_EXT_INST_IMPORT, OP_FUNCTION,
    OP_FUNCTION_END, find_functions, is_id_annotation, ops_of, to_bytes, to_words,
};
use super::hoist_gate::Widths;
use super::reg_sink_compute_live::{FnIr, def_of, for_each_use};
use super::reg_sink_compute_remat::remat_pure;
use super::reg_sink_compute_sink::{HIGH_PRESSURE, SinkStats, classify_pure, sink_pure};
use crate::module::Stage;

const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_MATRIX: u32 = Op::TypeMatrix as u32;
const OP_TYPE_ARRAY: u32 = Op::TypeArray as u32;
const OP_TYPE_STRUCT: u32 = Op::TypeStruct as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) const_composites: usize,
    pub(super) sunk: usize,
    pub(super) remat: usize,
    pub(super) clones: usize,
    pub(super) dce_removed: usize,
}

impl Stats {
    pub(super) fn any(self) -> bool {
        self.const_composites + self.sunk + self.remat + self.dce_removed > 0
    }
}

pub(super) struct Meta {
    pub(super) glsl_id: u32,
    pub(super) widths: Widths,
    /// Non-spec constant IDs (`OpConstant*`, `OpConstantNull`, `OpConstantComposite`).
    pub(super) const_ids: HashSet<u32>,
    /// Floating-point zero constant IDs (`0.0` / `-0.0` / `OpConstantNull` of float).
    pub(super) fzero_ids: HashSet<u32>,
    /// Deduplication map `(ty, constituent_ids)` -> `OpConstantComposite` ID.
    pub(super) const_comp_map: HashMap<(u32, Vec<u32>), u32>,
    /// Composite types legal for `OpConstantComposite` (vector, matrix, array, struct).
    pub(super) comp_tys: HashSet<u32>,
    /// IDs carrying `NoContraction` (must be copied onto any clone).
    pub(super) no_contraction: HashSet<u32>,
    /// IDs carrying any other decoration or `OpName` that prevents safe folding/cloning.
    pub(super) other_decorated: HashSet<u32>,
    /// Pointer type id -> StorageClass.
    pub(super) ptr_sc: HashMap<u32, u32>,
}

/// Whether `VICTORY_REG_SINK_COMPUTE` is enabled (default off; `=1|on|true` enables).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_REG_SINK_COMPUTE").is_some_and(|v| {
        let s = v.to_string_lossy();
        matches!(s.trim(), "1" | "on" | "true" | "ON" | "TRUE")
    })
}

/// Applies [`run`] in place for compute modules when `VICTORY_REG_SINK_COMPUTE=1`.
pub(crate) fn apply(stage: Stage, spirv: &mut Vec<u8>) {
    if stage == Stage::Compute
        && enabled()
        && let Some((out, _)) = run(spirv)
    {
        *spirv = out;
    }
}

fn scan_meta(w: &[u32], insts: &[Inst]) -> Meta {
    let widths = Widths::of(w, insts);
    let mut glsl_id = 0u32;
    let mut const_ids = HashSet::new();
    let mut fzero_ids = HashSet::new();
    let mut float_tys = HashSet::new();
    let mut const_comp_map = HashMap::new();
    let mut comp_tys = HashSet::new();
    let mut no_contraction = HashSet::new();
    let mut other_decorated = HashSet::new();
    let mut ptr_sc = HashMap::new();
    for &i in insts.iter().take_while(|i| i.op != OP_FUNCTION) {
        let o = ops_of(w, i);
        match i.op {
            OP_EXT_INST_IMPORT => {
                // Match "GLSL.std.450" (0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000)
                if o.len() >= 4 && o[1] == 0x4c53_4c47 && o[2] == 0x6474_732e {
                    glsl_id = o[0];
                }
            }
            op if op == Op::TypePointer as u32 && o.len() >= 2 => {
                ptr_sc.insert(o[0], o[1]);
            }
            op if op == Op::TypeFloat as u32 => {
                float_tys.insert(o[0]);
            }
            OP_TYPE_VECTOR | OP_TYPE_MATRIX | OP_TYPE_ARRAY | OP_TYPE_STRUCT => {
                comp_tys.insert(o[0]);
            }
            OP_CONSTANT => {
                const_ids.insert(o[1]);
                if float_tys.contains(&o[0]) && o[2..].iter().all(|&b| b == 0) {
                    fzero_ids.insert(o[1]);
                }
            }
            OP_CONSTANT_NULL => {
                const_ids.insert(o[1]);
                if float_tys.contains(&o[0]) {
                    fzero_ids.insert(o[1]);
                }
            }
            OP_CONSTANT_TRUE | OP_CONSTANT_FALSE => {
                const_ids.insert(o[1]);
            }
            OP_CONSTANT_COMPOSITE => {
                const_ids.insert(o[1]);
                const_comp_map.insert((o[0], o[2..].to_vec()), o[1]);
            }
            OP_DECORATE => {
                if o.len() >= 2 && o[1] == Decoration::NoContraction as u32 {
                    no_contraction.insert(o[0]);
                } else if !o.is_empty() {
                    other_decorated.insert(o[0]);
                }
            }
            OP_DECORATE_ID => {
                if !o.is_empty() {
                    other_decorated.insert(o[0]);
                }
            }
            op if is_id_annotation(op) => {
                if !o.is_empty() {
                    other_decorated.insert(o[0]);
                }
            }
            _ => {}
        }
    }
    Meta {
        glsl_id,
        widths,
        const_ids,
        fzero_ids,
        const_comp_map,
        comp_tys,
        no_contraction,
        other_decorated,
        ptr_sc,
    }
}

/// Folds all-constant `OpCompositeConstruct` instructions in `fi` into deduplicated
/// `OpConstantComposite` declarations appended to `new_consts`.
fn fold_const_composites(
    fi: &mut FnIr,
    meta: &mut Meta,
    bound: &mut u32,
    new_consts: &mut Vec<Vec<u32>>,
) -> usize {
    let mut folded = 0usize;
    loop {
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut remove_list: Vec<(usize, usize)> = Vec::new();
        for (b, blk) in fi.blocks.iter().enumerate() {
            for (k, inst) in blk.insts.iter().enumerate() {
                if (inst[0] & 0xffff) != OP_COMPOSITE_CONSTRUCT || inst.len() < 4 {
                    continue;
                }
                let ty = inst[1];
                let res = inst[2];
                let args = &inst[3..];
                if !meta.comp_tys.contains(&ty)
                    || meta.other_decorated.contains(&res)
                    || meta.no_contraction.contains(&res)
                {
                    continue;
                }
                if !args.iter().all(|a| meta.const_ids.contains(a)) {
                    continue;
                }
                let key = (ty, args.to_vec());
                let cid = if let Some(&existing) = meta.const_comp_map.get(&key) {
                    existing
                } else {
                    let id = *bound;
                    *bound += 1;
                    let mut decl = Vec::with_capacity(3 + args.len());
                    decl.push((((3 + args.len()) as u32) << 16) | OP_CONSTANT_COMPOSITE);
                    decl.push(ty);
                    decl.push(id);
                    decl.extend_from_slice(args);
                    new_consts.push(decl);
                    meta.const_ids.insert(id);
                    meta.const_comp_map.insert(key, id);
                    id
                };
                remap.insert(res, cid);
                remove_list.push((b, k));
            }
        }
        if remap.is_empty() {
            break;
        }
        // Rewrite uses across the entire function.
        for blk in &mut fi.blocks {
            for inst in &mut blk.insts {
                let op = inst[0] & 0xffff;
                let mut ops = inst[1..].to_vec();
                if super::guard_spv::rewrite_values(op, &mut ops, |id| {
                    remap.get(&id).copied().unwrap_or(id)
                }) {
                    inst[1..].copy_from_slice(&ops);
                }
            }
        }
        for (b, k) in remove_list.into_iter().rev() {
            fi.blocks[b].insts.remove(k);
        }
        folded += remap.len();
    }
    folded
}

/// Removes dead pure instructions inside `fi` (reverse fixed-point), returning `(count, removed_ids)`.
fn pure_dce(fi: &mut FnIr, meta: &Meta, deleted: &mut HashSet<u32>) -> usize {
    let mut removed = 0usize;
    loop {
        let mut used: HashSet<u32> = HashSet::new();
        for blk in &fi.blocks {
            for inst in &blk.insts {
                for_each_use(inst, |id| {
                    used.insert(id);
                });
            }
        }
        let mut pass = 0usize;
        for blk in &mut fi.blocks {
            let mut k = blk.insts.len();
            while k > 0 {
                k -= 1;
                let Some(id) = def_of(&blk.insts[k]) else { continue };
                if used.contains(&id) {
                    continue;
                }
                if classify_pure(&blk.insts[k], meta).is_some()
                    || (blk.insts[k][0] & 0xffff) == Op::FDiv as u32
                {
                    deleted.insert(id);
                    blk.insts.remove(k);
                    pass += 1;
                }
            }
        }
        removed += pass;
        if pass == 0 {
            break;
        }
    }
    removed
}

/// Runs `VICTORY_REG_SINK_COMPUTE` on a SPIR-V module. Returns `None` if nothing changed.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = scan_meta(&w, &insts);
    let funcs = find_functions(&insts);
    if funcs.is_empty() {
        return None;
    }
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    // Find end of annotations section (right before first type/const/var/function instruction).
    let ann_end = insts[..first_fn]
        .iter()
        .rposition(|i| is_id_annotation(i.op))
        .map_or(first_fn, |idx| idx + 1);

    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut new_no_contraction: Vec<u32> = Vec::new();
    let mut deleted: HashSet<u32> = HashSet::new();
    let mut fn_blobs: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    let mut stats = Stats::default();
    let widths_ro = Widths::of(&w, &insts);

    for &(fs, fe) in &funcs {
        let fn_words: Vec<Vec<u32>> = insts[fs..=fe]
            .iter()
            .filter(|i| i.op != OP_FUNCTION_END)
            .map(|i| w[i.at..i.at + i.len].to_vec())
            .collect();
        let Some(mut fi) = FnIr::parse(&fn_words, &widths_ro) else { continue };
        let orig_insts = fi.inst_count();
        let init_peak = fi.max_peak();
        let cc = fold_const_composites(&mut fi, &mut meta, &mut bound, &mut new_consts);
        let mut sstats = SinkStats::default();
        let mut dce = 0usize;
        if cc > 0 {
            fi.rebuild_defs_uses(&widths_ro);
            fi.rebuild_all_live();
        }
        if init_peak > HIGH_PRESSURE || fi.max_peak() > HIGH_PRESSURE {
            sstats.sunk = sink_pure(&mut fi, &meta, &widths_ro);
            let op_budget = (orig_insts / 10).max(512);
            let rs = remat_pure(
                &mut fi,
                &mut meta,
                &widths_ro,
                &mut bound,
                &mut new_no_contraction,
                &mut deleted,
                op_budget,
            );
            sstats.remat = rs.remat;
            sstats.clones = rs.clones;
        }
        if cc > 0 || sstats.sunk > 0 || sstats.remat > 0 {
            dce = pure_dce(&mut fi, &meta, &mut deleted);
        }
        let fn_changed = cc + sstats.sunk + sstats.remat + dce > 0;
        if fn_changed {
            stats.const_composites += cc;
            stats.sunk += sstats.sunk;
            stats.remat += sstats.remat;
            stats.clones += sstats.clones;
            stats.dce_removed += dce;
            fn_blobs.push((fs, fe, fi.emit_words()));
        }
    }
    if !stats.any() {
        return None;
    }
    // Emit module, dropping any annotation targeting a deleted ID.
    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 8 + new_no_contraction.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    for &i in &insts[..ann_end] {
        if is_id_annotation(i.op) && ops_of(&w, i).first().is_some_and(|id| deleted.contains(id)) {
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    for id in new_no_contraction {
        if deleted.contains(&id) {
            continue;
        }
        out.push((3u32 << 16) | OP_DECORATE);
        out.push(id);
        out.push(Decoration::NoContraction as u32);
    }
    let ann_end_word = insts[ann_end].at;
    let first_fn_word = insts[first_fn].at;
    out.extend_from_slice(&w[ann_end_word..first_fn_word]);
    for c in new_consts {
        out.extend_from_slice(&c);
    }
    let mut cursor = first_fn;
    for (fs, fe, blob) in fn_blobs {
        while cursor < fs {
            let i = insts[cursor];
            out.extend_from_slice(&w[i.at..i.at + i.len]);
            cursor += 1;
        }
        out.extend_from_slice(&blob);
        cursor = fe + 1;
    }
    while cursor < insts.len() {
        let i = insts[cursor];
        out.extend_from_slice(&w[i.at..i.at + i.len]);
        cursor += 1;
    }
    Some((to_bytes(&out), stats))
}

#[cfg(test)]
#[path = "tests_reg_sink_compute.rs"]
mod tests;
