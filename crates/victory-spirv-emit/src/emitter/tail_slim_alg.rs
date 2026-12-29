//! Exact, type-safe, `NoContraction`-safe algebraic & peephole folds for
//! [`super::tail_slim`].
//!
//! Safety guarantees:
//! - Every constant fold strictly checks `type_of(c) == result_ty` and
//!   `type_of(x) == result_ty` (never folds across `%int`/`%uint` or widths).
//! - Floating-point ops are NEVER reassociated or relaxed; only exact IEEE
//!   bitwise identities (`FNegate(FNegate(x))`, `FAbs(FAbs(x))`,
//!   `FAbs(FNegate(x))`) and trivial `OpSelect` folds are performed.
//! - `OpCompositeExtract(OpCompositeConstruct(...), idx)` checks exact
//!   component type equality.

use victory_spirv::det::HashMap;

use super::ir::{
    ModIr, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_EXT_INST, OP_FNEGATE, OP_IADD, OP_IEQUAL, OP_IMUL, OP_INOT_EQUAL,
    OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_NOT, OP_SCONVERT, OP_SELECT,
    OP_SHL, OP_SHR_A, OP_SHR_L, OP_UCONVERT, OP_UGREATER_EQUAL, OP_ULESS_THAN, apply_replacements,
    def_id_of, enc, inst_op, resolve_id,
};

const GLSL_FABS: u32 = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct AlgStats {
    pub(super) folded: usize,
}

#[derive(Clone)]
struct DefInfo {
    op: u32,
    ty: u32,
    words: Vec<u32>,
}

fn mask_for_width(bw: u32) -> Option<u64> {
    match bw {
        1..=63 => Some((1u64 << bw) - 1),
        64 => Some(u64::MAX),
        _ => None,
    }
}

pub(super) fn run(m: &mut ModIr) -> AlgStats {
    let glsl = m.glsl_ext;
    let mut stats = AlgStats::default();
    let mut repl: HashMap<u32, u32> = HashMap::default();
    let mut nc_promotes: Vec<(u32, u32)> = Vec::new();
    let mut const_cache: HashMap<(u32, u64), u32> = HashMap::default();
    for (&cid, &val) in &m.const_u64 {
        if let Some(&ty) = m.type_of.get(&cid) {
            const_cache.entry((ty, val)).or_insert(cid);
        }
    }
    let true_id = m
        .bool_ty
        .and_then(|bt| m.const_bool.iter().find(|&(&id, &v)| v && m.type_of.get(&id) == Some(&bt)).map(|(&id, _)| id));
    let false_id = m
        .bool_ty
        .and_then(|bt| m.const_bool.iter().find(|&(&id, &v)| !v && m.type_of.get(&id) == Some(&bt)).map(|(&id, _)| id));

    for f in &mut m.funcs {
        let mut defs: HashMap<u32, DefInfo> = HashMap::default();
        for b in &f.blocks {
            for ins in &b.insts {
                if let Some(d) = def_id_of(ins)
                    && ins.len() >= 3
                {
                    defs.insert(d, DefInfo { op: inst_op(ins), ty: ins[1], words: ins.clone() });
                }
            }
        }
        for b in &mut f.blocks {
            for ins in &mut b.insts {
                let op = inst_op(ins);
                if ins.len() < 3 {
                    continue;
                }
                let ty = ins[1];
                let res = ins[2];
                let mut replacement: Option<u32> = None;
                let mut rewrite_to: Option<Vec<u32>> = None;

                fn get_def<'a>(
                    id: u32,
                    defs: &'a HashMap<u32, DefInfo>,
                    repl: &HashMap<u32, u32>,
                ) -> Option<(u32, &'a DefInfo)> {
                    let r = resolve_id(repl, id);
                    defs.get(&r).map(|d| (r, d))
                }
                let get_u64 = |id: u32, repl: &HashMap<u32, u32>| -> Option<u64> {
                    let r = resolve_id(repl, id);
                    if m.type_of.get(&r) == Some(&ty) {
                        m.const_u64.get(&r).copied()
                    } else {
                        None
                    }
                };
                let get_bool = |id: u32, repl: &HashMap<u32, u32>| -> Option<bool> {
                    let r = resolve_id(repl, id);
                    if Some(ty) == m.bool_ty || m.type_of.get(&r) == m.bool_ty.as_ref() {
                        m.const_bool.get(&r).copied()
                    } else {
                        None
                    }
                };

                match op {
                    OP_BITCAST | OP_UCONVERT | OP_SCONVERT if ins.len() == 4 => {
                        let src = resolve_id(&repl, ins[3]);
                        if m.type_of.get(&src) == Some(&ty) {
                            replacement = Some(src);
                        } else if op == OP_BITCAST
                            && let Some((_, sd)) = get_def(src, &defs, &repl)
                            && sd.op == OP_BITCAST
                            && sd.words.len() == 4
                        {
                            let inner = resolve_id(&repl, sd.words[3]);
                            if m.type_of.get(&inner) == Some(&ty) {
                                replacement = Some(inner);
                            } else {
                                rewrite_to = Some(enc(OP_BITCAST, &[ty, res, inner]));
                            }
                        }
                    }
                    OP_COMPOSITE_EXTRACT if ins.len() == 5 => {
                        let comp = resolve_id(&repl, ins[3]);
                        let idx = ins[4] as usize;
                        if let Some((_, cd)) = get_def(comp, &defs, &repl)
                            && cd.op == OP_COMPOSITE_CONSTRUCT
                            && cd.words.len() > 3 + idx
                        {
                            let elem = resolve_id(&repl, cd.words[3 + idx]);
                            if m.type_of.get(&elem) == Some(&ty) {
                                replacement = Some(elem);
                            }
                        }
                    }
                    OP_FNEGATE if ins.len() == 4 => {
                        let src = resolve_id(&repl, ins[3]);
                        if let Some((_, sd)) = get_def(src, &defs, &repl)
                            && sd.op == OP_FNEGATE
                            && sd.words.len() == 4
                            && sd.ty == ty
                        {
                            let inner = resolve_id(&repl, sd.words[3]);
                            if m.type_of.get(&inner) == Some(&ty) {
                                replacement = Some(inner);
                            }
                        }
                    }
                    OP_EXT_INST if ins.len() == 6 && ins[3] == glsl && ins[4] == GLSL_FABS => {
                        let src = resolve_id(&repl, ins[5]);
                        if let Some((_, sd)) = get_def(src, &defs, &repl) {
                            if sd.op == OP_FNEGATE && sd.words.len() == 4 && sd.ty == ty {
                                let inner = resolve_id(&repl, sd.words[3]);
                                rewrite_to = Some(enc(OP_EXT_INST, &[ty, res, glsl, GLSL_FABS, inner]));
                            } else if sd.op == OP_EXT_INST
                                && sd.words.len() == 6
                                && sd.words[3] == glsl
                                && sd.words[4] == GLSL_FABS
                                && sd.ty == ty
                            {
                                replacement = Some(src);
                            }
                        }
                    }
                    OP_NOT if ins.len() == 4 => {
                        let src = resolve_id(&repl, ins[3]);
                        if let Some((_, sd)) = get_def(src, &defs, &repl)
                            && sd.op == OP_NOT
                            && sd.words.len() == 4
                            && sd.ty == ty
                        {
                            let inner = resolve_id(&repl, sd.words[3]);
                            if m.type_of.get(&inner) == Some(&ty) {
                                replacement = Some(inner);
                            }
                        }
                    }
                    OP_LOGICAL_NOT if ins.len() == 4 => {
                        let src = resolve_id(&repl, ins[3]);
                        if let Some((_, sd)) = get_def(src, &defs, &repl)
                            && sd.op == OP_LOGICAL_NOT
                            && sd.words.len() == 4
                            && sd.ty == ty
                        {
                            let inner = resolve_id(&repl, sd.words[3]);
                            if m.type_of.get(&inner) == Some(&ty) {
                                replacement = Some(inner);
                            }
                        }
                    }
                    OP_SELECT if ins.len() == 6 => {
                        let cond = resolve_id(&repl, ins[3]);
                        let tv = resolve_id(&repl, ins[4]);
                        let fv = resolve_id(&repl, ins[5]);
                        if tv == fv && m.type_of.get(&tv) == Some(&ty) {
                            replacement = Some(tv);
                        } else if let Some(cv) = get_bool(cond, &repl) {
                            let chosen = if cv { tv } else { fv };
                            if m.type_of.get(&chosen) == Some(&ty) {
                                replacement = Some(chosen);
                            }
                        } else if Some(ty) == m.bool_ty
                            && m.type_of.get(&cond) == Some(&ty)
                            && let (Some(tb), Some(fb)) = (get_bool(tv, &repl), get_bool(fv, &repl))
                        {
                            if tb && !fb {
                                replacement = Some(cond);
                            } else if !tb && fb {
                                rewrite_to = Some(enc(OP_LOGICAL_NOT, &[ty, res, cond]));
                            }
                        } else if let Some((_, cd)) = get_def(cond, &defs, &repl)
                            && cd.op == OP_LOGICAL_NOT
                            && cd.words.len() == 4
                            && cd.ty == m.bool_ty.unwrap_or(0)
                        {
                            let inner_c = resolve_id(&repl, cd.words[3]);
                            if m.type_of.get(&inner_c) == m.bool_ty.as_ref() {
                                rewrite_to = Some(enc(OP_SELECT, &[ty, res, inner_c, fv, tv]));
                            }
                        } else if let Some((_, td)) = get_def(tv, &defs, &repl)
                            && td.op == OP_SELECT
                            && td.words.len() == 6
                            && td.ty == ty
                            && resolve_id(&repl, td.words[3]) == cond
                        {
                            let inner_t = resolve_id(&repl, td.words[4]);
                            rewrite_to = Some(enc(OP_SELECT, &[ty, res, cond, inner_t, fv]));
                        } else if let Some((_, fd)) = get_def(fv, &defs, &repl)
                            && fd.op == OP_SELECT
                            && fd.words.len() == 6
                            && fd.ty == ty
                            && resolve_id(&repl, fd.words[3]) == cond
                        {
                            let inner_f = resolve_id(&repl, fd.words[5]);
                            rewrite_to = Some(enc(OP_SELECT, &[ty, res, cond, tv, inner_f]));
                        }
                    }
                    OP_IADD if ins.len() == 5 => {
                        let a = resolve_id(&repl, ins[3]);
                        let c = resolve_id(&repl, ins[4]);
                        let ca = get_u64(a, &repl);
                        let cc = get_u64(c, &repl);
                        if ca == Some(0) && m.type_of.get(&c) == Some(&ty) {
                            replacement = Some(c);
                        } else if cc == Some(0) && m.type_of.get(&a) == Some(&ty) {
                            replacement = Some(a);
                        } else if let (Some(bw), Some(c2)) = (m.int_width.get(&ty).copied(), cc)
                            && let Some(mask) = mask_for_width(bw)
                            && let Some((_, ad)) = get_def(a, &defs, &repl)
                            && ad.op == OP_IADD
                            && ad.words.len() == 5
                            && ad.ty == ty
                            && let Some(c1) = get_u64(ad.words[4], &repl)
                            && let Some(&cid) = const_cache.get(&(ty, c1.wrapping_add(c2) & mask))
                        {
                            let base = resolve_id(&repl, ad.words[3]);
                            if m.type_of.get(&base) == Some(&ty) {
                                rewrite_to = Some(enc(OP_IADD, &[ty, res, base, cid]));
                            }
                        }
                    }
                    OP_ISUB if ins.len() == 5 => {
                        let a = resolve_id(&repl, ins[3]);
                        let c = resolve_id(&repl, ins[4]);
                        if get_u64(c, &repl) == Some(0) && m.type_of.get(&a) == Some(&ty) {
                            replacement = Some(a);
                        } else if a == c
                            && let Some(&zero) = const_cache.get(&(ty, 0))
                        {
                            replacement = Some(zero);
                        }
                    }
                    OP_IMUL if ins.len() == 5 => {
                        let a = resolve_id(&repl, ins[3]);
                        let c = resolve_id(&repl, ins[4]);
                        let ca = get_u64(a, &repl);
                        let cc = get_u64(c, &repl);
                        if (ca == Some(1) && m.type_of.get(&c) == Some(&ty)) || cc == Some(0) {
                            replacement = Some(c);
                        } else if (cc == Some(1) && m.type_of.get(&a) == Some(&ty)) || ca == Some(0)
                        {
                            replacement = Some(a);
                        }
                    }
                    OP_BITWISE_AND if ins.len() == 5 => {
                        let a = resolve_id(&repl, ins[3]);
                        let c = resolve_id(&repl, ins[4]);
                        let mask = m.int_width.get(&ty).copied().and_then(mask_for_width);
                        let ca = get_u64(a, &repl);
                        let cc = get_u64(c, &repl);
                        if ca == Some(0) {
                            replacement = Some(a);
                        } else if cc == Some(0)
                            || (mask.is_some() && ca == mask && m.type_of.get(&c) == Some(&ty))
                        {
                            replacement = Some(c);
                        } else if (mask.is_some() && cc == mask || a == c)
                            && m.type_of.get(&a) == Some(&ty)
                        {
                            replacement = Some(a);
                        } else if let Some(c2) = cc
                            && let Some((_, ad)) = get_def(a, &defs, &repl)
                            && ad.op == OP_BITWISE_AND
                            && ad.words.len() == 5
                            && ad.ty == ty
                            && let Some(c1) = get_u64(ad.words[4], &repl)
                            && let Some(&cid) = const_cache.get(&(ty, c1 & c2))
                        {
                            let base = resolve_id(&repl, ad.words[3]);
                            if m.type_of.get(&base) == Some(&ty) {
                                rewrite_to = Some(enc(OP_BITWISE_AND, &[ty, res, base, cid]));
                            }
                        }
                    }
                    OP_BITWISE_OR if ins.len() == 5 => {
                        let a = resolve_id(&repl, ins[3]);
                        let c = resolve_id(&repl, ins[4]);
                        let mask = m.int_width.get(&ty).copied().and_then(mask_for_width);
                        let ca = get_u64(a, &repl);
                        let cc = get_u64(c, &repl);
                        if (ca == Some(0) && m.type_of.get(&c) == Some(&ty))
                            || (mask.is_some() && cc == mask)
                        {
                            replacement = Some(c);
                        } else if ((cc == Some(0) || a == c) && m.type_of.get(&a) == Some(&ty))
                            || (mask.is_some() && ca == mask)
                        {
                            replacement = Some(a);
                        } else if let Some(c2) = cc
                            && let Some((_, ad)) = get_def(a, &defs, &repl)
                            && ad.op == OP_BITWISE_OR
                            && ad.words.len() == 5
                            && ad.ty == ty
                            && let Some(c1) = get_u64(ad.words[4], &repl)
                            && let Some(&cid) = const_cache.get(&(ty, c1 | c2))
                        {
                            let base = resolve_id(&repl, ad.words[3]);
                            if m.type_of.get(&base) == Some(&ty) {
                                rewrite_to = Some(enc(OP_BITWISE_OR, &[ty, res, base, cid]));
                            }
                        }
                    }
                    OP_BITWISE_XOR if ins.len() == 5 => {
                        let a = resolve_id(&repl, ins[3]);
                        let c = resolve_id(&repl, ins[4]);
                        if get_u64(a, &repl) == Some(0) && m.type_of.get(&c) == Some(&ty) {
                            replacement = Some(c);
                        } else if get_u64(c, &repl) == Some(0) && m.type_of.get(&a) == Some(&ty) {
                            replacement = Some(a);
                        } else if a == c
                            && let Some(&zero) = const_cache.get(&(ty, 0))
                        {
                            replacement = Some(zero);
                        }
                    }
                    OP_SHL | OP_SHR_L | OP_SHR_A if ins.len() == 5 => {
                        let a = resolve_id(&repl, ins[3]);
                        let sh = resolve_id(&repl, ins[4]);
                        if m.const_u64.get(&sh).copied() == Some(0)
                            && m.type_of.get(&a) == Some(&ty)
                        {
                            replacement = Some(a);
                        }
                    }
                    OP_LOGICAL_AND if ins.len() == 5 => {
                        let a = resolve_id(&repl, ins[3]);
                        let c = resolve_id(&repl, ins[4]);
                        let ba = get_bool(a, &repl);
                        let bc = get_bool(c, &repl);
                        if (ba == Some(true) && m.type_of.get(&c) == Some(&ty)) || bc == Some(false)
                        {
                            replacement = Some(c);
                        } else if ((bc == Some(true) || a == c) && m.type_of.get(&a) == Some(&ty))
                            || ba == Some(false)
                        {
                            replacement = Some(a);
                        }
                    }
                    OP_LOGICAL_OR if ins.len() == 5 => {
                        let a = resolve_id(&repl, ins[3]);
                        let c = resolve_id(&repl, ins[4]);
                        let ba = get_bool(a, &repl);
                        let bc = get_bool(c, &repl);
                        if (ba == Some(false) && m.type_of.get(&c) == Some(&ty)) || bc == Some(true)
                        {
                            replacement = Some(c);
                        } else if ((bc == Some(false) || a == c) && m.type_of.get(&a) == Some(&ty))
                            || ba == Some(true)
                        {
                            replacement = Some(a);
                        }
                    }
                    OP_IEQUAL | OP_INOT_EQUAL if ins.len() == 5 && Some(ty) == m.bool_ty => {
                        let a = resolve_id(&repl, ins[3]);
                        let c = resolve_id(&repl, ins[4]);
                        if a == c {
                            replacement = if op == OP_IEQUAL { true_id } else { false_id };
                        } else if let Some(cmp_zero) = |lhs: u32, rhs: u32| -> Option<Vec<u32>> {
                            let r_ty = m.type_of.get(&rhs).copied()?;
                            if m.const_u64.get(&rhs).copied() != Some(0) {
                                return None;
                            }
                            let (_, ld) = get_def(lhs, &defs, &repl)?;
                            if ld.op != OP_SELECT || ld.words.len() != 6 || ld.ty != r_ty {
                                return None;
                            }
                            let cond = resolve_id(&repl, ld.words[3]);
                            if m.type_of.get(&cond) != Some(&ty) {
                                return None;
                            }
                            let t_val = m.const_u64.get(&resolve_id(&repl, ld.words[4])).copied()?;
                            let f_val = m.const_u64.get(&resolve_id(&repl, ld.words[5])).copied()?;
                            if m.type_of.get(&resolve_id(&repl, ld.words[4])) != Some(&r_ty)
                                || m.type_of.get(&resolve_id(&repl, ld.words[5])) != Some(&r_ty)
                            {
                                return None;
                            }
                            if t_val != 0 && f_val == 0 {
                                Some(if op == OP_INOT_EQUAL {
                                    vec![cond]
                                } else {
                                    enc(OP_LOGICAL_NOT, &[ty, res, cond])
                                })
                            } else if t_val == 0 && f_val != 0 {
                                Some(if op == OP_IEQUAL {
                                    vec![cond]
                                } else {
                                    enc(OP_LOGICAL_NOT, &[ty, res, cond])
                                })
                            } else {
                                None
                            }
                        }(a, c)
                        {
                            if cmp_zero.len() == 1 {
                                replacement = Some(cmp_zero[0]);
                            } else {
                                rewrite_to = Some(cmp_zero);
                            }
                        }
                    }
                    OP_ULESS_THAN if ins.len() == 5 && Some(ty) == m.bool_ty => {
                        let rhs = resolve_id(&repl, ins[4]);
                        if m.const_u64.get(&rhs).copied() == Some(0) {
                            replacement = false_id;
                        }
                    }
                    OP_UGREATER_EQUAL if ins.len() == 5 && Some(ty) == m.bool_ty => {
                        let rhs = resolve_id(&repl, ins[4]);
                        if m.const_u64.get(&rhs).copied() == Some(0) {
                            replacement = true_id;
                        }
                    }
                    _ => {}
                }

                if let Some(target) = replacement {
                    if target != res {
                        repl.insert(res, target);
                        nc_promotes.push((res, target));
                        stats.folded += 1;
                    }
                } else if let Some(new_ins) = rewrite_to {
                    defs.insert(
                        res,
                        DefInfo { op: inst_op(&new_ins), ty, words: new_ins.clone() },
                    );
                    *ins = new_ins;
                    stats.folded += 1;
                }
            }
        }
    }

    for (from, to) in nc_promotes {
        m.promote_no_contraction(from, to);
    }
    apply_replacements(&mut m.funcs, &repl);
    stats
}
