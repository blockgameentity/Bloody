//! Exact `NoContraction`-respecting FP/FTZ/algebraic folds and pressure-gated
//! dominator-tree pure GVN for [`super::tiled_taa_slim`].

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{find_functions, rewrite_values, to_words};
use super::super::hoist_gate::{Gate, Widths};
use super::super::late_gvn::is_cse_eligible;
use super::ir::{
    Block, Cfg, FnIr, GLSL_EXP2, GLSL_FABS, GLSL_FMA, GLSL_INV_SQRT, GLSL_NMAX, GLSL_NMIN,
    GLSL_SQRT, GLSL_UNPACK_HALF2X16, ModMeta, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR,
    OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_EXT_INST, OP_FADD, OP_FMUL, OP_FNEGATE,
    OP_IADD, OP_ISUB, OP_LOGICAL_NOT, OP_SELECT, OP_SHL, OP_SHR_L, build_cfg, encode_inst,
    inst_def, is_comm, rebuild_module, scan_mod_meta, serialize_fn, split_fn,
};

#[derive(Clone, Copy, Default)]
pub(super) struct FpStats {
    pub(super) folds: usize,
    pub(super) gvn_elim: usize,
}

impl FpStats {
    pub(super) fn any(self) -> bool {
        self.folds + self.gvn_elim > 0
    }
}

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&next) if next != id => id = next,
            _ => return id,
        }
    }
    id
}

fn is_nonneg_f32(id: u32, nonneg: &HashSet<u32>, meta: &ModMeta) -> bool {
    if nonneg.contains(&id) {
        return true;
    }
    if let Some(&bits) = meta.const_f32.get(&id) {
        let f = f32::from_bits(bits);
        return !f.is_nan() && (bits & 0x8000_0000) == 0;
    }
    false
}

fn is_finite_f32_const(id: u32, meta: &ModMeta) -> bool {
    meta.const_f32.get(&id).is_some_and(|&bits| f32::from_bits(bits).is_finite())
}

fn fold_fn(fn_ir: &mut FnIr, meta: &ModMeta) -> (usize, HashSet<u32>) {
    let mut folds = 0usize;
    let mut alias: HashMap<u32, u32> = HashMap::default();
    let mut strip_nc: HashSet<u32> = HashSet::default();
    let mut nonneg: HashSet<u32> = HashSet::default();
    let mut fneg_of: HashMap<u32, u32> = HashMap::default();
    let mut fabs_of: HashMap<u32, u32> = HashMap::default();
    let mut bc_of: HashMap<u32, (u32, u32)> = HashMap::default(); // id -> (dst_ty, src)
    let mut not_of: HashMap<u32, u32> = HashMap::default();
    let mut ctor_of: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut shr_of: HashMap<u32, (u32, u32)> = HashMap::default();
    let mut unpack_of: HashMap<u32, u32> = HashMap::default();
    let mut nmax_xx: HashMap<u32, u32> = HashMap::default();
    let mut nmin_xx: HashMap<u32, u32> = HashMap::default();
    let mut and_of: HashMap<u32, (u32, u32)> = HashMap::default();
    let mut iadd_of: HashMap<u32, (u32, u32)> = HashMap::default();
    let mut id_ty: HashMap<u32, u32> = meta.type_of.clone();

    let cfg = build_cfg(&fn_ir.blocks);
    let mut stack: Vec<usize> = vec![0];
    let mut order: Vec<usize> = Vec::with_capacity(fn_ir.blocks.len());
    while let Some(bi) = stack.pop() {
        if !cfg.reachable[bi] {
            continue;
        }
        order.push(bi);
        for &ch in cfg.children[bi].iter().rev() {
            stack.push(ch);
        }
    }

    for bi in order {
        let b = &mut fn_ir.blocks[bi];
        for iw in &mut b.insts {
            let op = iw[0] & 0xffff;
            let mut buf = iw[1..].to_vec();
            let _ = rewrite_values(op, &mut buf, |id| resolve(&alias, id));
            iw[1..].copy_from_slice(&buf);
            let Some(dst) = inst_def(iw) else { continue };
            let is_nc = meta.nc_ids.contains(&dst);

            match op {
                OP_FNEGATE if iw.len() == 4 => {
                    let x = iw[3];
                    if let Some(&orig) = fneg_of.get(&x) {
                        alias.insert(dst, orig);
                        folds += 1;
                    } else {
                        fneg_of.insert(dst, x);
                    }
                }
                OP_FMUL if iw.len() == 5 => {
                    let (a, c) = (iw[3], iw[4]);
                    // IEEE x*x is always +0.0 or positive (never -0.0); NaN stays NaN.
                    if a == c && !meta.const_f32.get(&a).is_some_and(|&b| f32::from_bits(b).is_nan()) {
                        nonneg.insert(dst);
                    }
                }
                OP_LOGICAL_NOT if iw.len() == 4 => {
                    let x = iw[3];
                    if let Some(&orig) = not_of.get(&x) {
                        alias.insert(dst, orig);
                        folds += 1;
                    } else {
                        not_of.insert(dst, x);
                    }
                }
                OP_BITCAST if iw.len() == 4 => {
                    let (ty, x) = (iw[1], iw[3]);
                    if id_ty.get(&x) == Some(&ty) {
                        alias.insert(dst, x);
                        folds += 1;
                    } else if let Some(&(_, orig)) = bc_of.get(&x) {
                        if id_ty.get(&orig) == Some(&ty) {
                            alias.insert(dst, orig);
                            folds += 1;
                        } else {
                            iw[3] = orig;
                            bc_of.insert(dst, (ty, orig));
                            id_ty.insert(dst, ty);
                            folds += 1;
                        }
                    } else {
                        bc_of.insert(dst, (ty, x));
                        id_ty.insert(dst, ty);
                    }
                }
                OP_COMPOSITE_CONSTRUCT if iw.len() >= 4 => {
                    ctor_of.insert(dst, iw[3..].to_vec());
                }
                OP_COMPOSITE_EXTRACT if iw.len() == 5 => {
                    let (src, idx) = (iw[3], iw[4] as usize);
                    if let Some(elems) = ctor_of.get(&src)
                        && let Some(&el) = elems.get(idx)
                    {
                        alias.insert(dst, el);
                        folds += 1;
                    } else if idx == 0
                        && let Some(&packed) = unpack_of.get(&src)
                        && let Some(&(u, sh)) = shr_of.get(&packed)
                        && meta.const_int.get(&sh).is_some_and(|&(_, v)| v == 16)
                    {
                        // Wait: only rewrite if UnpackHalf2x16(u) is already computed? Leave to fp_gvn.
                        let _ = u;
                    }
                }
                OP_SHR_L if iw.len() == 5 => {
                    if meta.const_int.get(&iw[4]).is_some_and(|&(_, v)| v == 0) {
                        alias.insert(dst, iw[3]);
                        folds += 1;
                    } else {
                        shr_of.insert(dst, (iw[3], iw[4]));
                    }
                }
                OP_SHL if iw.len() == 5 => {
                    if meta.const_int.get(&iw[4]).is_some_and(|&(_, v)| v == 0) {
                        alias.insert(dst, iw[3]);
                        folds += 1;
                    }
                }
                OP_SELECT if iw.len() == 6 => {
                    let (c, t, f) = (iw[3], iw[4], iw[5]);
                    if t == f {
                        alias.insert(dst, t);
                        folds += 1;
                    } else if let Some(&bv) = meta.const_bool.get(&c) {
                        alias.insert(dst, if bv { t } else { f });
                        folds += 1;
                    } else if let Some(&nc) = not_of.get(&c) {
                        iw[3] = nc;
                        iw[4] = f;
                        iw[5] = t;
                        folds += 1;
                    }
                }
                OP_IADD if iw.len() == 5 => {
                    let (a, c) = (iw[3], iw[4]);
                    if meta.const_int.get(&a).is_some_and(|&(_, v)| v == 0) {
                        alias.insert(dst, c);
                        folds += 1;
                    } else if meta.const_int.get(&c).is_some_and(|&(_, v)| v == 0) {
                        alias.insert(dst, a);
                        folds += 1;
                    } else {
                        iadd_of.insert(dst, (a, c));
                    }
                }
                OP_ISUB if iw.len() == 5 => {
                    if meta.const_int.get(&iw[4]).is_some_and(|&(_, v)| v == 0) {
                        alias.insert(dst, iw[3]);
                        folds += 1;
                    }
                }
                OP_BITWISE_AND if iw.len() == 5 => {
                    let (a, c) = (iw[3], iw[4]);
                    if a == c {
                        alias.insert(dst, a);
                        folds += 1;
                    } else if meta.const_int.get(&c).is_some_and(|&(_, v)| v == 0) {
                        alias.insert(dst, c);
                        folds += 1;
                    } else if meta.const_int.get(&a).is_some_and(|&(_, v)| v == 0) {
                        alias.insert(dst, a);
                        folds += 1;
                    } else if let Some(&(ty, v)) = meta.const_int.get(&c)
                        && ((meta.int_width.get(&ty) == Some(&32) && v == 0xffff_ffff)
                            || (meta.int_width.get(&ty) == Some(&64) && v == u64::MAX))
                    {
                        alias.insert(dst, a);
                        folds += 1;
                    } else if let Some(&(pa, pc)) = and_of.get(&a)
                        && let (Some(&(_, v1)), Some(&(_, v2))) =
                            (meta.const_int.get(&pc), meta.const_int.get(&c))
                        && (v1 & v2) == v2
                    {
                        iw[3] = pa;
                        and_of.insert(dst, (pa, c));
                        folds += 1;
                    } else {
                        and_of.insert(dst, (a, c));
                    }
                }
                OP_BITWISE_OR if iw.len() == 5 => {
                    let (a, c) = (iw[3], iw[4]);
                    if a == c || meta.const_int.get(&c).is_some_and(|&(_, v)| v == 0) {
                        alias.insert(dst, a);
                        folds += 1;
                    } else if meta.const_int.get(&a).is_some_and(|&(_, v)| v == 0) {
                        alias.insert(dst, c);
                        folds += 1;
                    }
                }
                OP_EXT_INST if iw.len() >= 6 && iw[3] == meta.glsl_id => {
                    let ext = iw[4];
                    match ext {
                        GLSL_UNPACK_HALF2X16 if iw.len() == 6 => {
                            unpack_of.insert(dst, iw[5]);
                        }
                        GLSL_FABS if iw.len() == 6 => {
                            let x = iw[5];
                            if let Some(&orig) = fneg_of.get(&x) {
                                iw[5] = orig;
                                fabs_of.insert(dst, orig);
                                nonneg.insert(dst);
                                folds += 1;
                            } else if let Some(&orig) = fabs_of.get(&x) {
                                alias.insert(dst, orig);
                                folds += 1;
                            } else if is_nonneg_f32(x, &nonneg, meta) {
                                alias.insert(dst, x);
                                folds += 1;
                            } else {
                                fabs_of.insert(dst, x);
                                nonneg.insert(dst);
                            }
                        }
                        GLSL_SQRT | GLSL_INV_SQRT | GLSL_EXP2 if iw.len() == 6 => {
                            nonneg.insert(dst);
                        }
                        GLSL_NMAX if iw.len() == 7 => {
                            let (a, c) = (iw[5], iw[6]);
                            if a == c {
                                nmax_xx.insert(dst, a);
                            } else if let Some(&orig) = nmax_xx.get(&a)
                                && is_finite_f32_const(c, meta)
                            {
                                iw[5] = orig;
                                folds += 1;
                            } else if let Some(&orig) = nmax_xx.get(&c)
                                && is_finite_f32_const(a, meta)
                            {
                                iw[6] = orig;
                                folds += 1;
                            }
                            if is_nonneg_f32(iw[5], &nonneg, meta)
                                || is_nonneg_f32(iw[6], &nonneg, meta)
                            {
                                nonneg.insert(dst);
                            }
                        }
                        GLSL_NMIN if iw.len() == 7 => {
                            let (a, c) = (iw[5], iw[6]);
                            if a == c {
                                nmin_xx.insert(dst, a);
                            } else if let Some(&orig) = nmin_xx.get(&a)
                                && is_finite_f32_const(c, meta)
                            {
                                iw[5] = orig;
                                folds += 1;
                            } else if let Some(&orig) = nmin_xx.get(&c)
                                && is_finite_f32_const(a, meta)
                            {
                                iw[6] = orig;
                                folds += 1;
                            }
                            if is_nonneg_f32(iw[5], &nonneg, meta)
                                && is_nonneg_f32(iw[6], &nonneg, meta)
                            {
                                nonneg.insert(dst);
                            }
                        }
                        GLSL_FMA if iw.len() == 8 => {
                            let (a, c, add) = (iw[5], iw[6], iw[7]);
                            // Fma(-a, -b, c) -> Fma(a, b, c) (exact bits in IEEE 754).
                            if let (Some(&na), Some(&nc)) = (fneg_of.get(&a), fneg_of.get(&c)) {
                                iw[5] = na;
                                iw[6] = nc;
                                folds += 1;
                            } else if !is_nc {
                                if meta.const_f32.get(&c) == Some(&0x3f80_0000) {
                                    // Fma(a, 1.0, add) -> FAdd(a, add) (non-NoContraction).
                                    *iw = encode_inst(OP_FADD, &[iw[1], dst, a, add]);
                                    strip_nc.insert(dst);
                                    folds += 1;
                                } else if meta.const_f32.get(&a) == Some(&0x3f80_0000) {
                                    *iw = encode_inst(OP_FADD, &[iw[1], dst, c, add]);
                                    strip_nc.insert(dst);
                                    folds += 1;
                                }
                            }
                            if a == c && is_nonneg_f32(add, &nonneg, meta) {
                                nonneg.insert(dst);
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }

    if !alias.is_empty() {
        for b in &mut fn_ir.blocks {
            for iw in &mut b.insts {
                let op = iw[0] & 0xffff;
                let mut buf = iw[1..].to_vec();
                let _ = rewrite_values(op, &mut buf, |id| resolve(&alias, id));
                iw[1..].copy_from_slice(&buf);
            }
        }
    }
    let _ = (iadd_of, Op::ExtInst);
    (folds, strip_nc)
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct GvnKey {
    op: u32,
    ty: u32,
    nc: bool,
    args: Vec<u32>,
}

fn is_gvn_ok(op: u32, iw: &[u32], glsl_id: u32) -> bool {
    if op == OP_EXT_INST {
        return iw.len() >= 6
            && iw[3] == glsl_id
            && matches!(iw[4], GLSL_FABS | GLSL_NMAX | GLSL_NMIN | GLSL_FMA | GLSL_UNPACK_HALF2X16 | GLSL_SQRT | GLSL_INV_SQRT | GLSL_EXP2);
    }
    is_cse_eligible(op, &iw[1..], glsl_id)
        || matches!(op, OP_FNEGATE | OP_BITCAST | OP_SELECT | OP_COMPOSITE_EXTRACT)
}

fn gvn_fn(blocks: &mut [Block], cfg: &Cfg, meta: &ModMeta, widths: &Widths) -> (usize, HashSet<u32>) {
    let mut gate = {
        let view: Vec<(u32, _)> = blocks
            .iter()
            .map(|b| (b.label, b.insts.iter().map(Vec::as_slice)))
            .collect();
        Gate::new(widths, &view, cfg.preds.clone(), None)
    };
    let mut alias: HashMap<u32, u32> = HashMap::default();
    let mut strip_decs: HashSet<u32> = HashSet::default();
    let mut env: HashMap<GvnKey, (usize, u32)> = HashMap::default();
    let mut elim = 0usize;
    let mut stack: Vec<(usize, bool, Vec<GvnKey>)> = vec![(0, false, Vec::new())];

    while let Some((bi, exit, added)) = stack.pop() {
        if exit {
            for k in added {
                env.remove(&k);
            }
            continue;
        }
        if !cfg.reachable[bi] {
            continue;
        }
        let mut my_added = Vec::new();
        let mut kept: Vec<Vec<u32>> = Vec::with_capacity(blocks[bi].insts.len());

        for mut iw in blocks[bi].insts.drain(..) {
            let op = iw[0] & 0xffff;
            let mut buf = iw[1..].to_vec();
            let _ = rewrite_values(op, &mut buf, |id| resolve(&alias, id));
            iw[1..].copy_from_slice(&buf);

            if matches!(defined_id_index(op as u16), Some(Some(1)))
                && iw.len() >= 4
                && is_gvn_ok(op, &iw, meta.glsl_id)
                && !meta.other_dec.contains(&iw[2])
            {
                let (ty, dst) = (iw[1], iw[2]);
                let mut args = iw[3..].to_vec();
                if is_comm(op) && args.len() == 2 && args[0] > args[1] {
                    args.swap(0, 1);
                } else if op == OP_EXT_INST
                    && iw[3] == meta.glsl_id
                    && matches!(iw[4], GLSL_NMAX | GLSL_NMIN)
                    && args.len() == 4
                    && args[2] > args[3]
                {
                    args.swap(2, 3);
                }
                let key = GvnKey { op, ty, nc: meta.nc_ids.contains(&dst), args };
                if let Some(&(def_bi, first_id)) = env.get(&key) {
                    if def_bi == bi || gate.admit(def_bi, Some(first_id), &[(bi, kept.len(), dst)], &iw[3..]) {
                        alias.insert(dst, first_id);
                        strip_decs.insert(dst);
                        elim += 1;
                        continue;
                    }
                } else {
                    env.insert(key.clone(), (bi, dst));
                    my_added.push(key);
                }
            }
            kept.push(iw);
        }
        blocks[bi].insts = kept;
        stack.push((bi, true, my_added));
        for &ch in cfg.children[bi].iter().rev() {
            stack.push((ch, false, Vec::new()));
        }
    }

    if !alias.is_empty() {
        for b in blocks.iter_mut() {
            for iw in &mut b.insts {
                let op = iw[0] & 0xffff;
                let mut buf = iw[1..].to_vec();
                let _ = rewrite_values(op, &mut buf, |id| resolve(&alias, id));
                iw[1..].copy_from_slice(&buf);
            }
        }
    }
    (elim, strip_decs)
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, FpStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let fns = find_functions(&insts);
    let widths = Widths::of(&w, &insts);
    let mut total = FpStats::default();
    let mut strip_decs: HashSet<u32> = HashSet::default();
    let mut repl = Vec::new();
    for (fstart, fend) in fns {
        let Some(mut fn_ir) = split_fn(&w, &insts, fstart, fend) else { continue };
        let (f, snc) = fold_fn(&mut fn_ir, &meta);
        strip_decs.extend(snc);
        let cfg = build_cfg(&fn_ir.blocks);
        let (g, g_snc) = gvn_fn(&mut fn_ir.blocks, &cfg, &meta, &widths);
        strip_decs.extend(g_snc);
        if f + g > 0 {
            total.folds += f;
            total.gvn_elim += g;
            repl.push((fstart, fend, serialize_fn(&fn_ir)));
        }
    }
    if !total.any() || repl.is_empty() {
        return None;
    }
    let out = rebuild_module(&w, &insts, w[3], &[], meta.first_const, &repl, &strip_decs);
    (out != bytes).then_some((out, total))
}
