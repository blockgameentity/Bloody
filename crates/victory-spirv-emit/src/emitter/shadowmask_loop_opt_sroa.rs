//! Struct `OpPhi` SROA and all-constant `OpCompositeConstruct` folding for
//! [`super::shadowmask_loop_opt`] (`VICTORY_SHADOWMASK_LOOP_OPT=1`).
//!
//! Shadowmask compute shaders carry 26–28 7–9-dword descriptor-resolve structs
//! through `OpPhi` nodes across ~20,000-line light loops while only extracting
//! 3–5 fields via `OpCompositeExtract` (and keeping 9-dword all-constant
//! sentinel structs live across the entire loop). Scalarizing each eligible
//! struct `OpPhi` cluster down to only the demanded fields eliminates dead
//! field computations, sentinel live ranges, and oversized struct phis.

use std::collections::{BTreeSet, HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::guard_spv::{
    OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_FUNCTION, encode, find_functions, is_id_annotation,
    ops_of, rewrite_values, to_bytes, to_words,
};

const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_TYPE_BOOL: u32 = Op::TypeBool as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_TYPE_MATRIX: u32 = Op::TypeMatrix as u32;
const OP_TYPE_ARRAY: u32 = Op::TypeArray as u32;
const OP_TYPE_STRUCT: u32 = Op::TypeStruct as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_FALSE: u32 = Op::ConstantFalse as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_CONSTANT_COMPOSITE: u32 = Op::ConstantComposite as u32;
const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
const OP_UNDEF: u32 = Op::Undef as u32;
const OP_PHI: u32 = Op::Phi as u32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SroaStats {
    pub(crate) struct_phis: usize,
    pub(crate) scalar_phis: usize,
    pub(crate) extracts_removed: usize,
    pub(crate) const_composites: usize,
}

impl SroaStats {
    pub(crate) fn any(self) -> bool {
        self.struct_phis > 0 || self.const_composites > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.struct_phis += o.struct_phis;
        self.scalar_phis += o.scalar_phis;
        self.extracts_removed += o.extracts_removed;
        self.const_composites += o.const_composites;
    }
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&n) if n != id => id = n,
            _ => break,
        }
    }
    id
}

type PhiInfo = (usize, u32, Vec<(u32, u32)>);

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, SroaStats)> {
    let (w, insts) = to_words(bytes)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;

    let mut struct_fields: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut comp_tys: HashSet<u32> = HashSet::new();
    let mut nullable_tys: HashSet<u32> = HashSet::new();
    let mut non_spec_consts: HashSet<u32> = HashSet::new();
    let mut const_null_by_ty: HashMap<u32, u32> = HashMap::new();
    let mut undef_by_ty: HashMap<u32, u32> = HashMap::new();
    let mut const_comp_args: HashMap<u32, (u32, Vec<u32>)> = HashMap::new();
    let mut const_comp_map: HashMap<(u32, Vec<u32>), u32> = HashMap::new();
    let mut const_null_tys: HashMap<u32, u32> = HashMap::new();
    let mut undef_tys: HashMap<u32, u32> = HashMap::new();
    let mut pinned: HashSet<u32> = HashSet::new();

    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_BOOL | OP_TYPE_POINTER if !o.is_empty() => {
                nullable_tys.insert(o[0]);
            }
            OP_TYPE_VECTOR | OP_TYPE_MATRIX | OP_TYPE_ARRAY if !o.is_empty() => {
                comp_tys.insert(o[0]);
                nullable_tys.insert(o[0]);
            }
            OP_TYPE_STRUCT if !o.is_empty() => {
                comp_tys.insert(o[0]);
                nullable_tys.insert(o[0]);
                struct_fields.insert(o[0], o[1..].to_vec());
            }
            OP_CONSTANT | OP_CONSTANT_TRUE | OP_CONSTANT_FALSE if o.len() >= 2 => {
                non_spec_consts.insert(o[1]);
            }
            OP_CONSTANT_NULL if o.len() == 2 => {
                non_spec_consts.insert(o[1]);
                const_null_by_ty.insert(o[0], o[1]);
                const_null_tys.insert(o[1], o[0]);
            }
            OP_CONSTANT_COMPOSITE if o.len() >= 3 => {
                non_spec_consts.insert(o[1]);
                const_comp_args.insert(o[1], (o[0], o[2..].to_vec()));
                const_comp_map.insert((o[0], o[2..].to_vec()), o[1]);
            }
            OP_UNDEF if o.len() == 2 => {
                undef_by_ty.insert(o[0], o[1]);
                undef_tys.insert(o[1], o[0]);
            }
            op if is_id_annotation(op) && !o.is_empty() => {
                pinned.insert(o[0]);
            }
            _ => {}
        }
    }

    if struct_fields.is_empty() && comp_tys.is_empty() {
        return None;
    }

    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut remove: HashSet<usize> = HashSet::new();
    let mut replace: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut stats = SroaStats::default();

    let ensure_null = |ty: u32,
                       bound: &mut u32,
                       by_ty: &mut HashMap<u32, u32>,
                       non_spec: &mut HashSet<u32>,
                       new_c: &mut Vec<Vec<u32>>|
     -> u32 {
        if let Some(&id) = by_ty.get(&ty) {
            return id;
        }
        let id = *bound;
        *bound += 1;
        new_c.push(encode(OP_CONSTANT_NULL, &[ty, id]));
        by_ty.insert(ty, id);
        non_spec.insert(id);
        id
    };
    let ensure_undef = |ty: u32,
                        bound: &mut u32,
                        by_ty: &mut HashMap<u32, u32>,
                        new_c: &mut Vec<Vec<u32>>|
     -> u32 {
        if let Some(&id) = by_ty.get(&ty) {
            return id;
        }
        let id = *bound;
        *bound += 1;
        new_c.push(encode(OP_UNDEF, &[ty, id]));
        by_ty.insert(ty, id);
        id
    };

    for (fstart, fend) in find_functions(&insts) {
        // Collect OpCompositeConstruct defs and struct OpPhi defs in this function.
        let mut cc_args: HashMap<u32, (u32, Vec<u32>)> = HashMap::new();
        let mut phi_info: HashMap<u32, PhiInfo> = HashMap::new();
        let mut phi_order: Vec<u32> = Vec::new();
        // Record all uses of every ID in this function: (inst_idx, is_extract, is_phi_val_idx).
        let mut uses: HashMap<u32, Vec<(usize, u32)>> = HashMap::new();
        let mut ex_info: HashMap<usize, (u32, u32, u32, u32)> = HashMap::new(); // idx -> (ty, id, agg, field)

        for (offset, &i) in insts[fstart..=fend].iter().enumerate() {
            let idx = fstart + offset;
            let o = ops_of(&w, i);
            match i.op {
                OP_COMPOSITE_CONSTRUCT if o.len() >= 3 => {
                    cc_args.insert(o[1], (o[0], o[2..].to_vec()));
                }
                OP_PHI if o.len() >= 4 && (o.len() - 2) % 2 == 0 => {
                    let (ty, id) = (o[0], o[1]);
                    if struct_fields.contains_key(&ty) {
                        let pairs: Vec<(u32, u32)> =
                            o[2..].as_chunks::<2>().0.iter().map(|p| (p[0], p[1])).collect();
                        phi_info.insert(id, (idx, ty, pairs));
                        phi_order.push(id);
                    }
                }
                OP_COMPOSITE_EXTRACT if o.len() == 4 => {
                    ex_info.insert(idx, (o[0], o[1], o[2], o[3]));
                }
                _ => {}
            }
            if i.op == OP_PHI && o.len() >= 4 && (o.len() - 2) % 2 == 0 {
                let def_id = o[1];
                for p in o[2..].as_chunks::<2>().0.iter() {
                    uses.entry(p[0]).or_default().push((idx, def_id));
                }
            } else if i.op != OP_FUNCTION {
                let mut tmp = o.to_vec();
                let ok = rewrite_values(i.op, &mut tmp, |v| {
                    uses.entry(v).or_default().push((idx, 0));
                    v
                });
                if !ok {
                    // Fail closed on unknown operand layout: pin every word appearing in it.
                    for &v in o {
                        pinned.insert(v);
                    }
                }
            }
        }

        // Initial candidate set of struct OpPhis whose incoming values are all decomposable.
        let mut cands: HashSet<u32> = HashSet::new();
        for &pid in &phi_order {
            if pinned.contains(&pid) {
                continue;
            }
            let &(_, ty, ref pairs) = &phi_info[&pid];
            let Some(fields) = struct_fields.get(&ty) else { continue };
            if fields.is_empty() || !fields.iter().all(|ft| nullable_tys.contains(ft)) {
                continue;
            }
            let incoming_ok = pairs.iter().all(|&(val, _)| {
                if let Some((cty, args)) = cc_args.get(&val) {
                    *cty == ty && args.len() == fields.len()
                } else if let Some((cty, args)) = const_comp_args.get(&val) {
                    *cty == ty && args.len() == fields.len()
                } else if const_null_tys.get(&val).copied() == Some(ty)
                    || undef_tys.get(&val).copied() == Some(ty)
                {
                    true
                } else {
                    phi_info.get(&val).is_some_and(|(_, pty, _)| *pty == ty)
                }
            });
            if incoming_ok {
                cands.insert(pid);
            }
        }

        // Fixed-point prune: keep only phis whose incoming phi operands are in `cands`
        // and whose uses are exclusively single-index OpCompositeExtract or incoming edges
        // of other phis in `cands`.
        loop {
            let mut drop = Vec::new();
            for &pid in &cands {
                let &(_, ty, ref pairs) = &phi_info[&pid];
                let nfields = struct_fields[&ty].len();
                let incoming_ok = pairs.iter().all(|&(val, _)| {
                    if phi_info.contains_key(&val) {
                        cands.contains(&val)
                    } else {
                        true
                    }
                });
                if !incoming_ok {
                    drop.push(pid);
                    continue;
                }
                let uses_ok = uses.get(&pid).is_none_or(|ulist| {
                    ulist.iter().all(|&(uidx, phi_dst)| {
                        if phi_dst != 0 {
                            // Used as an incoming operand of a struct phi.
                            cands.contains(&phi_dst)
                        } else if let Some(&(_, ex_id, agg, fidx)) = ex_info.get(&uidx) {
                            agg == pid
                                && (fidx as usize) < nfields
                                && !pinned.contains(&ex_id)
                        } else {
                            false
                        }
                    })
                });
                if !uses_ok {
                    drop.push(pid);
                }
            }
            if drop.is_empty() {
                break;
            }
            for d in drop {
                cands.remove(&d);
            }
        }

        if !cands.is_empty() {
            // Compute demanded fields per candidate phi.
            let mut demand: HashMap<u32, BTreeSet<u32>> =
                cands.iter().map(|&pid| (pid, BTreeSet::new())).collect();
            for &pid in &cands {
                if let Some(ulist) = uses.get(&pid) {
                    for &(uidx, phi_dst) in ulist {
                        if phi_dst == 0
                            && let Some(&(_, _, _, fidx)) = ex_info.get(&uidx)
                        {
                            demand.entry(pid).or_default().insert(fidx);
                        }
                    }
                }
            }
            // Propagate demand backward through phi edges to fixpoint.
            loop {
                let mut grew = false;
                for &pid in &phi_order {
                    if !cands.contains(&pid) {
                        continue;
                    }
                    let dst_dem: Vec<u32> = demand[&pid].iter().copied().collect();
                    if dst_dem.is_empty() {
                        continue;
                    }
                    let (_, _, pairs) = &phi_info[&pid];
                    for &(val, _) in pairs {
                        if cands.contains(&val) {
                            let src_dem = demand.entry(val).or_default();
                            for &f in &dst_dem {
                                if src_dem.insert(f) {
                                    grew = true;
                                }
                            }
                        }
                    }
                }
                if !grew {
                    break;
                }
            }

            // Allocate scalar phi IDs deterministically.
            let mut scalar_phi_id: HashMap<(u32, u32), u32> = HashMap::new();
            for &pid in &phi_order {
                if !cands.contains(&pid) {
                    continue;
                }
                for &f in &demand[&pid] {
                    scalar_phi_id.insert((pid, f), bound);
                    bound += 1;
                }
            }

            // Emit scalar OpPhis in place of each scalarized struct OpPhi.
            for &pid in &phi_order {
                if !cands.contains(&pid) {
                    continue;
                }
                let &(pidx, ty, ref pairs) = &phi_info[&pid];
                let fields = &struct_fields[&ty];
                let mut repl = Vec::with_capacity(demand[&pid].len());
                for &f in &demand[&pid] {
                    let fty = fields[f as usize];
                    let new_id = scalar_phi_id[&(pid, f)];
                    let mut ops = Vec::with_capacity(2 + pairs.len() * 2);
                    ops.push(fty);
                    ops.push(new_id);
                    for &(val, pred_lbl) in pairs {
                        let fval = if cands.contains(&val) {
                            scalar_phi_id[&(val, f)]
                        } else if let Some((_, args)) = cc_args.get(&val) {
                            args[f as usize]
                        } else if let Some((_, args)) = const_comp_args.get(&val) {
                            args[f as usize]
                        } else if const_null_tys.get(&val).copied() == Some(ty) {
                            ensure_null(
                                fty,
                                &mut bound,
                                &mut const_null_by_ty,
                                &mut non_spec_consts,
                                &mut new_consts,
                            )
                        } else {
                            debug_assert_eq!(undef_tys.get(&val).copied(), Some(ty));
                            ensure_undef(fty, &mut bound, &mut undef_by_ty, &mut new_consts)
                        };
                        ops.push(fval);
                        ops.push(pred_lbl);
                    }
                    repl.push(encode(OP_PHI, &ops));
                    stats.scalar_phis += 1;
                }
                replace.insert(pidx, repl);
                stats.struct_phis += 1;
            }

            // Remove extracts reading scalarized phis and alias them to the scalar phis.
            for &pid in &phi_order {
                if !cands.contains(&pid) {
                    continue;
                }
                if let Some(ulist) = uses.get(&pid) {
                    for &(uidx, phi_dst) in ulist {
                        if phi_dst == 0
                            && let Some(&(_, ex_id, _, fidx)) = ex_info.get(&uidx)
                        {
                            alias.insert(ex_id, scalar_phi_id[&(pid, fidx)]);
                            remove.insert(uidx);
                            stats.extracts_removed += 1;
                        }
                    }
                }
            }
        }

        // Fold any remaining all-constant OpCompositeConstruct into deduplicated OpConstantComposite.
        for (offset, &i) in insts[fstart..=fend].iter().enumerate() {
            let idx = fstart + offset;
            if remove.contains(&idx) || replace.contains_key(&idx) {
                continue;
            }
            if i.op != OP_COMPOSITE_CONSTRUCT {
                continue;
            }
            let o = ops_of(&w, i);
            if o.len() < 3 {
                continue;
            }
            let (ty, res) = (o[0], o[1]);
            let args = &o[2..];
            if !comp_tys.contains(&ty)
                || pinned.contains(&res)
                || !args.iter().all(|a| non_spec_consts.contains(a))
            {
                continue;
            }
            let key = (ty, args.to_vec());
            let cid = if let Some(&existing) = const_comp_map.get(&key) {
                existing
            } else {
                let id = bound;
                bound += 1;
                let mut ops = Vec::with_capacity(2 + args.len());
                ops.push(ty);
                ops.push(id);
                ops.extend_from_slice(args);
                new_consts.push(encode(OP_CONSTANT_COMPOSITE, &ops));
                non_spec_consts.insert(id);
                const_comp_map.insert(key, id);
                id
            };
            alias.insert(res, cid);
            remove.insert(idx);
            stats.const_composites += 1;
        }
    }

    if !stats.any() {
        return None;
    }

    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 6);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == first_fn {
            for c in &new_consts {
                out.extend_from_slice(c);
            }
        }
        if remove.contains(&idx) {
            continue;
        }
        if let Some(repl) = replace.get(&idx) {
            for rw in repl {
                let mut tmp = rw.clone();
                let op = tmp[0] & 0xffff;
                if !alias.is_empty() {
                    rewrite_values(op, &mut tmp[1..], |v| resolve(&alias, v));
                }
                out.extend_from_slice(&tmp);
            }
        } else {
            let mut tmp = w[i.at..i.at + i.len].to_vec();
            if idx >= first_fn && !alias.is_empty() {
                rewrite_values(i.op, &mut tmp[1..], |v| resolve(&alias, v));
            }
            out.extend_from_slice(&tmp);
        }
    }
    Some((to_bytes(&out), stats))
}
