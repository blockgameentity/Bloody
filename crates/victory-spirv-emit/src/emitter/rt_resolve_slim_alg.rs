//! Strictly bit-exact, `NoContraction`-safe algebraic, alignment-hoist,
//! 32-bit compare narrowing, and 7-op `med3`/`SClamp` collapse sub-pass for
//! [`super::rt_resolve_slim`].

use victory_spirv::det::{HashMap, HashSet};

use super::ir::{
    FnIr, GLSL_SMAX, ModIr, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR,
    OP_EXT_INST, OP_IADD, OP_IEQ, OP_INEQ, OP_ISUB, OP_LOG_AND, OP_LOG_NOT, OP_LOG_OR, OP_PHI,
    OP_SELECT, OP_UCONVERT, OP_UGE, OP_UGT, OP_ULE, OP_ULT, enc, inst_def, inst_op, resolve_id,
    rewrite_map,
};
use super::med3::try_fold_med3;

#[path = "rt_resolve_slim_alg_extra.rs"]
mod extra;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AlgStats {
    pub(super) med3_folded: usize,
    pub(super) ucmp64_narrowed: usize,
    pub(super) add_and_hoisted: usize,
    pub(super) identities: usize,
}

impl AlgStats {
    pub(super) fn any(self) -> bool {
        self.med3_folded > 0
            || self.ucmp64_narrowed > 0
            || self.add_and_hoisted > 0
            || self.identities > 0
    }

    pub(super) fn add(&mut self, o: Self) {
        self.med3_folded += o.med3_folded;
        self.ucmp64_narrowed += o.ucmp64_narrowed;
        self.add_and_hoisted += o.add_and_hoisted;
        self.identities += o.identities;
    }
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, AlgStats)> {
    let mut m = ModIr::parse(bytes)?;
    let mut stats = AlgStats::default();
    let true_id = m.ensure_bool_const(true).unwrap_or(0);
    let false_id = m.ensure_bool_const(false).unwrap_or(0);
    // Collect defs across each function (O(N)) and apply safe rewrites.
    let mut fns = std::mem::take(&mut m.funcs);
    for f in &mut fns {
        stats.add(opt_fn(f, &mut m, true_id, false_id));
    }
    m.funcs = fns;
    stats.any().then(|| (m.finish(), stats))
}

#[inline]
fn is_low_zero_mask(mask: u64, width: u32) -> Option<u64> {
    let all = if width == 32 { 0xffff_ffff } else { u64::MAX };
    let low = (!mask) & all;
    if low == 0 || low == all {
        return None;
    }
    ((low & low.wrapping_add(1)) == 0).then_some(low)
}

fn opt_fn(f: &mut FnIr, m: &mut ModIr, true_id: u32, false_id: u32) -> AlgStats {
    let mut st = AlgStats::default();
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut val_ty: HashMap<u32, u32> = HashMap::default();
    for (&cid, &(ty, _)) in &m.const_u64 {
        val_ty.insert(cid, ty);
    }
    for &cid in m.const_bool.keys() {
        val_ty.insert(cid, m.bool_ty);
    }
    for inst in &f.header {
        if let Some(d) = inst_def(inst)
            && inst.len() >= 3
        {
            val_ty.insert(d, inst[1]);
        }
    }
    for (_, body) in &f.blocks {
        for inst in body {
            if let Some(d) = inst_def(inst) {
                defs.insert(d, inst.clone());
                if inst.len() >= 3 {
                    val_ty.insert(d, inst[1]);
                }
            }
        }
    }

    let mut remap: HashMap<u32, u32> = HashMap::default();
    let glsl = m.glsl_ext;
    let mut aligned_base_cache: HashMap<(u32, u64), u32> = HashMap::default();
    let mut newly_emitted_blocks: HashMap<(usize, usize), Vec<Vec<u32>>> = HashMap::default();
    let mut use_cnt: HashMap<u32, u32> = HashMap::default();
    for (_, body) in &f.blocks {
        for inst in body {
            super::ir::visit_inst_values(inst, |u| *use_cnt.entry(u).or_insert(0) += 1);
        }
    }
    let mut nonneg_ids: HashSet<u32> = HashSet::default();
    // Seed obvious non-negative i32 values (constants >= 0 and UMin/UMax/UExtract-like).
    for (&cid, &(ty, v)) in &m.const_u64 {
        if m.int_tys.get(&ty).is_some_and(|&(w, _)| w == 32) && (v as i32) >= 0 {
            nonneg_ids.insert(cid);
        }
    }
    for (&id, inst) in &defs {
        let op = inst_op(inst);
        if op == OP_EXT_INST && inst.len() == 7 && inst[3] == glsl && inst[4] == GLSL_SMAX
            && (nonneg_ids.contains(&inst[5]) || nonneg_ids.contains(&inst[6]))
        {
            nonneg_ids.insert(id);
        }
    }

    // Track single-step rewrites (applied immediately per instruction).
    for (bi, (_, body)) in f.blocks.iter_mut().enumerate() {
        // Pre-count `(base, mask)` alignment-hoist candidates in this block so we ONLY
        // hoist when `base & mask` is shared by >= 2 sites (strictly reduces OpBitwiseAnd).
        let mut align_cnt: HashMap<(u32, u64), u32> = HashMap::default();
        for inst in body.iter() {
            if inst_op(inst) == OP_BITWISE_AND
                && inst.len() == 5
                && let Some(&(w, _)) = m.int_tys.get(&inst[1])
            {
                let all = if w == 32 { 0xffff_ffff } else { u64::MAX };
                for (x, c_id) in [(inst[3], inst[4]), (inst[4], inst[3])] {
                    if let Some(&(_, cv)) = m.const_u64.get(&c_id)
                        && let Some(low) = is_low_zero_mask(cv, w)
                        && let Some(inner) = defs.get(&x)
                        && inst_op(inner) == OP_IADD
                        && inner.len() == 5
                    {
                        for (base, k_id) in [(inner[3], inner[4]), (inner[4], inner[3])] {
                            if let Some(&(_, kv)) = m.const_u64.get(&k_id)
                                && (kv & low) == 0
                                && kv != 0
                            {
                                *align_cnt.entry((base, cv & all)).or_insert(0) += 1;
                                break;
                            }
                        }
                        break;
                    }
                }
            }
        }
        for (ii, inst) in body.iter_mut().enumerate() {
            let op = inst_op(inst);
            // 1. Single-unique-value OpPhi collapse.
            if op == OP_PHI && inst.len() >= 5 {
                let rid = inst[2];
                let mut uniq = None;
                let mut multi = false;
                let mut k = 3;
                while k + 1 < inst.len() {
                    let v = resolve_id(&remap, inst[k]);
                    if v != rid {
                        match uniq {
                            None => uniq = Some(v),
                            Some(u) if u != v => {
                                multi = true;
                                break;
                            }
                            _ => {}
                        }
                    }
                    k += 2;
                }
                if !multi
                    && let Some(u) = uniq
                {
                    remap.insert(rid, u);
                    st.identities += 1;
                    continue;
                }
            }
            let Some(rid) = inst_def(inst) else { continue };
            let ty = if inst.len() >= 3 { inst[1] } else { 0 };
            match op {
                // 2. OpBitcast roundtrip & chain collapse.
                OP_BITCAST if inst.len() == 4 => {
                    let x = resolve_id(&remap, inst[3]);
                    if val_ty.get(&x).copied() == Some(ty) {
                        remap.insert(rid, x);
                        st.identities += 1;
                    } else if let Some(inner) = defs.get(&x)
                        && inst_op(inner) == OP_BITCAST
                        && inner.len() == 4
                    {
                        let root = resolve_id(&remap, inner[3]);
                        if val_ty.get(&root).copied() == Some(ty) {
                            remap.insert(rid, root);
                        } else {
                            inst[3] = root;
                        }
                        st.identities += 1;
                    }
                }
                // 3. OpUConvert widen-then-narrow roundtrip (u32 -> u64 -> u32).
                OP_UCONVERT if inst.len() == 4 => {
                    let x = resolve_id(&remap, inst[3]);
                    if let Some(&(dst_w, _)) = m.int_tys.get(&ty)
                        && let Some(inner) = defs.get(&x)
                        && inst_op(inner) == OP_UCONVERT
                        && inner.len() == 4
                        && let Some(&(mid_w, _)) = m.int_tys.get(&inner[1])
                    {
                        let root = resolve_id(&remap, inner[3]);
                        if let Some(&src_ty) = val_ty.get(&root)
                            && let Some(&(src_w, _)) = m.int_tys.get(&src_ty)
                            && mid_w >= src_w
                            && src_ty == ty
                            && dst_w == src_w
                        {
                            remap.insert(rid, root);
                            st.identities += 1;
                        }
                    }
                }
                // 4. 64-bit OpUConvert compare narrowing (ucmp64).
                OP_ULT | OP_ULE | OP_UGT | OP_UGE | OP_IEQ | OP_INEQ if inst.len() == 5 => {
                    let a = resolve_id(&remap, inst[3]);
                    let b = resolve_id(&remap, inst[4]);
                    let a_uc = defs.get(&a).filter(|d| inst_op(d) == OP_UCONVERT && d.len() == 4);
                    let b_uc = defs.get(&b).filter(|d| inst_op(d) == OP_UCONVERT && d.len() == 4);
                    let narrow_ok = |id: u32| -> Option<(u32, u32)> {
                        let d = defs.get(&id)?;
                        if inst_op(d) != OP_UCONVERT || d.len() != 4 {
                            return None;
                        }
                        let src = resolve_id(&remap, d[3]);
                        let src_ty = *val_ty.get(&src)?;
                        let &(sw, _) = m.int_tys.get(&src_ty)?;
                        let &(dw, _) = m.int_tys.get(&d[1])?;
                        (sw == 32 && dw == 64).then_some((src, src_ty))
                    };
                    if let (Some((sa, sty_a)), Some((sb, sty_b))) = (narrow_ok(a), narrow_ok(b))
                        && sty_a == sty_b
                    {
                        inst[3] = sa;
                        inst[4] = sb;
                        st.ucmp64_narrowed += 1;
                    } else if let Some((sa, sty_a)) = narrow_ok(a)
                        && let Some(&(cty, cv)) = m.const_u64.get(&b)
                        && m.int_tys.get(&cty).is_some_and(|&(w, _)| w == 64)
                        && b_uc.is_none()
                    {
                        if cv <= u32::MAX as u64 {
                            if let Some(c32) = m.ensure_int_const(sty_a, cv) {
                                inst[3] = sa;
                                inst[4] = c32;
                                st.ucmp64_narrowed += 1;
                            }
                        } else if true_id != 0 && false_id != 0 {
                            let res = matches!(op, OP_ULT | OP_ULE | OP_INEQ);
                            remap.insert(rid, if res { true_id } else { false_id });
                            st.ucmp64_narrowed += 1;
                        }
                    } else if let Some((sb, sty_b)) = narrow_ok(b)
                        && let Some(&(cty, cv)) = m.const_u64.get(&a)
                        && m.int_tys.get(&cty).is_some_and(|&(w, _)| w == 64)
                        && a_uc.is_none()
                    {
                        if cv <= u32::MAX as u64 {
                            if let Some(c32) = m.ensure_int_const(sty_b, cv) {
                                inst[3] = c32;
                                inst[4] = sb;
                                st.ucmp64_narrowed += 1;
                            }
                        } else if true_id != 0 && false_id != 0 {
                            let res = matches!(op, OP_UGT | OP_UGE | OP_INEQ);
                            remap.insert(rid, if res { true_id } else { false_id });
                            st.ucmp64_narrowed += 1;
                        }
                    }
                }
                // 5. Alignment hoisting: `(base + aligned_k) & ~mask` -> `(base & ~mask) + aligned_k`.
                OP_BITWISE_AND if inst.len() == 5 => {
                    let a = resolve_id(&remap, inst[3]);
                    let b = resolve_id(&remap, inst[4]);
                    let mut folded = false;
                    if let (Some(&(_, c1)), Some(&(_, c2))) = (m.const_u64.get(&a), m.const_u64.get(&b))
                        && let Some(cv) = m.ensure_int_const(ty, c1 & c2)
                    {
                        remap.insert(rid, cv);
                        st.identities += 1;
                        continue;
                    }
                    if let Some(&(w, _)) = m.int_tys.get(&ty) {
                        let all = if w == 32 { 0xffff_ffff } else { u64::MAX };
                        for (x, c_id) in [(a, b), (b, a)] {
                            if let Some(&(_, cv)) = m.const_u64.get(&c_id) {
                                if (cv & all) == all {
                                    remap.insert(rid, x);
                                    st.identities += 1;
                                    folded = true;
                                    break;
                                }
                                if (cv & all) == 0 {
                                    remap.insert(rid, c_id);
                                    st.identities += 1;
                                    folded = true;
                                    break;
                                }
                                if let Some(inner) = defs.get(&x)
                                    && inst_op(inner) == OP_BITWISE_AND
                                    && inner.len() == 5
                                {
                                    let ia = resolve_id(&remap, inner[3]);
                                    let ib = resolve_id(&remap, inner[4]);
                                    for (ix, ic) in [(ia, ib), (ib, ia)] {
                                        if let Some(&(_, icv)) = m.const_u64.get(&ic)
                                            && let Some(mc) = m.ensure_int_const(ty, cv & icv)
                                        {
                                            inst[3] = ix;
                                            inst[4] = mc;
                                            st.identities += 1;
                                            folded = true;
                                            break;
                                        }
                                    }
                                    if folded {
                                        break;
                                    }
                                }
                                // `(base + aligned_k) & mask` -> `(base & mask) + aligned_k`
                                // ONLY when shared by >= 2 sites in this block AND the inner
                                // `OpIAdd` has a single use (strictly net-negative ops!).
                                if let Some(low) = is_low_zero_mask(cv, w)
                                    && use_cnt.get(&x).copied().unwrap_or(0) == 1
                                    && let Some(inner) = defs.get(&x)
                                    && inst_op(inner) == OP_IADD
                                    && inner.len() == 5
                                {
                                    let ia = resolve_id(&remap, inner[3]);
                                    let ib = resolve_id(&remap, inner[4]);
                                    for (base, k_id) in [(ia, ib), (ib, ia)] {
                                        let key = (base, cv & all);
                                        if let Some(&(_, kv)) = m.const_u64.get(&k_id)
                                            && (kv & low) == 0
                                            && kv != 0
                                            && align_cnt.get(&key).copied().unwrap_or(0) >= 2
                                        {
                                            let aligned_id = if let Some(&cached) = aligned_base_cache.get(&key) {
                                                cached
                                            } else {
                                                let nid = m.fresh_id();
                                                aligned_base_cache.insert(key, nid);
                                                newly_emitted_blocks
                                                    .entry((bi, ii))
                                                    .or_default()
                                                    .push(enc(OP_BITWISE_AND, &[ty, nid, base, c_id]));
                                                nid
                                            };
                                            *inst = enc(OP_IADD, &[ty, rid, aligned_id, k_id]);
                                            st.add_and_hoisted += 1;
                                            folded = true;
                                            break;
                                        }
                                    }
                                    if folded {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    let _ = folded;
                }
                OP_BITWISE_OR | OP_BITWISE_XOR if inst.len() == 5 => {
                    let a = resolve_id(&remap, inst[3]);
                    let b = resolve_id(&remap, inst[4]);
                    if a == b {
                        if op == OP_BITWISE_OR {
                            remap.insert(rid, a);
                            st.identities += 1;
                        } else if let Some(z) = m.ensure_int_const(ty, 0) {
                            remap.insert(rid, z);
                            st.identities += 1;
                        }
                    } else if m.const_u64.get(&a).is_some_and(|&(_, v)| v == 0) {
                        remap.insert(rid, b);
                        st.identities += 1;
                    } else if m.const_u64.get(&b).is_some_and(|&(_, v)| v == 0) {
                        remap.insert(rid, a);
                        st.identities += 1;
                    }
                }
                OP_IADD | OP_ISUB if inst.len() == 5 => {
                    let a = resolve_id(&remap, inst[3]);
                    let b = resolve_id(&remap, inst[4]);
                    if m.const_u64.get(&b).is_some_and(|&(_, v)| v == 0) {
                        remap.insert(rid, a);
                        st.identities += 1;
                    } else if op == OP_IADD && m.const_u64.get(&a).is_some_and(|&(_, v)| v == 0) {
                        remap.insert(rid, b);
                        st.identities += 1;
                    } else if op == OP_IADD
                        && let Some(&(_, c2)) = m.const_u64.get(&b)
                        && let Some(inner) = defs.get(&a)
                        && inst_op(inner) == OP_IADD
                        && inner.len() == 5
                        && let Some(&(_, c1)) = m.const_u64.get(&inner[4])
                        && let Some(sum) = m.ensure_int_const(ty, c1.wrapping_add(c2))
                    {
                        inst[3] = resolve_id(&remap, inner[3]);
                        inst[4] = sum;
                        st.identities += 1;
                    }
                }
                OP_LOG_AND if inst.len() == 5 => {
                    let a = resolve_id(&remap, inst[3]);
                    let b = resolve_id(&remap, inst[4]);
                    if a == b || m.const_bool.get(&b) == Some(&true) {
                        remap.insert(rid, a);
                        st.identities += 1;
                    } else if m.const_bool.get(&a) == Some(&true) {
                        remap.insert(rid, b);
                        st.identities += 1;
                    } else if false_id != 0
                        && (m.const_bool.get(&a) == Some(&false) || m.const_bool.get(&b) == Some(&false))
                    {
                        remap.insert(rid, false_id);
                        st.identities += 1;
                    }
                }
                OP_LOG_OR if inst.len() == 5 => {
                    let a = resolve_id(&remap, inst[3]);
                    let b = resolve_id(&remap, inst[4]);
                    if a == b || m.const_bool.get(&b) == Some(&false) {
                        remap.insert(rid, a);
                        st.identities += 1;
                    } else if m.const_bool.get(&a) == Some(&false) {
                        remap.insert(rid, b);
                        st.identities += 1;
                    } else if true_id != 0
                        && (m.const_bool.get(&a) == Some(&true) || m.const_bool.get(&b) == Some(&true))
                    {
                        remap.insert(rid, true_id);
                        st.identities += 1;
                    }
                }
                OP_LOG_NOT if inst.len() == 4 => {
                    let x = resolve_id(&remap, inst[3]);
                    if true_id != 0 && false_id != 0
                        && let Some(&bv) = m.const_bool.get(&x)
                    {
                        remap.insert(rid, if bv { false_id } else { true_id });
                        st.identities += 1;
                    } else if let Some(inner) = defs.get(&x)
                        && inst_op(inner) == OP_LOG_NOT
                        && inner.len() == 4
                    {
                        remap.insert(rid, resolve_id(&remap, inner[3]));
                        st.identities += 1;
                    }
                }
                // 6. OpSelect identities & 7-op `med3` / `SClamp` collapse.
                OP_SELECT if inst.len() == 6 => {
                    let c = resolve_id(&remap, inst[3]);
                    let t = resolve_id(&remap, inst[4]);
                    let fl = resolve_id(&remap, inst[5]);
                    if t == fl {
                        remap.insert(rid, t);
                        st.identities += 1;
                        continue;
                    }
                    if let Some(&cv) = m.const_bool.get(&c) {
                        remap.insert(rid, if cv { t } else { fl });
                        st.identities += 1;
                        continue;
                    }
                    if m.const_bool.get(&t) == Some(&true) && m.const_bool.get(&fl) == Some(&false) {
                        remap.insert(rid, c);
                        st.identities += 1;
                        continue;
                    }
                    if let Some(ci) = defs.get(&c)
                        && inst_op(ci) == OP_LOG_NOT
                        && ci.len() == 4
                    {
                        inst[3] = resolve_id(&remap, ci[3]);
                        inst[4] = fl;
                        inst[5] = t;
                        st.identities += 1;
                        continue;
                    }
                    if let Some(ti) = defs.get(&t)
                        && inst_op(ti) == OP_SELECT
                        && ti.len() == 6
                        && resolve_id(&remap, ti[3]) == c
                    {
                        inst[4] = resolve_id(&remap, ti[4]);
                        st.identities += 1;
                        continue;
                    }
                    if let Some(fi) = defs.get(&fl)
                        && inst_op(fi) == OP_SELECT
                        && fi.len() == 6
                        && resolve_id(&remap, fi[3]) == c
                    {
                        inst[5] = resolve_id(&remap, fi[5]);
                        st.identities += 1;
                        continue;
                    }
                    let prefix = newly_emitted_blocks.entry((bi, ii)).or_default();
                    let mctx = super::med3::Med3Ctx {
                        glsl,
                        defs: &defs,
                        nonneg_ids: &nonneg_ids,
                    };
                    if try_fold_med3(inst, rid, ty, &mctx, m, prefix) {
                        st.med3_folded += 1;
                    } else if prefix.is_empty() {
                        newly_emitted_blocks.remove(&(bi, ii));
                    }
                }
                _ => {}
            }
            if !remap.contains_key(&rid)
                && matches!(
                    op,
                    OP_BITWISE_AND
                        | OP_BITWISE_OR
                        | OP_ISUB
                        | OP_LOG_AND
                        | OP_LOG_OR
                        | OP_EXT_INST
                        | super::ir::OP_SHL
                        | super::ir::OP_SHR_L
                        | super::ir::OP_SHR_A
                        | super::ir::OP_IMUL
                        | super::ir::OP_COMPOSITE_EXTRACT
                )
            {
                let prefix = newly_emitted_blocks.entry((bi, ii)).or_default();
                if extra::try_fold_extra(inst, rid, ty, glsl, &defs, &use_cnt, &mut remap, m, prefix) {
                    st.identities += 1;
                }
                if prefix.is_empty() {
                    newly_emitted_blocks.remove(&(bi, ii));
                }
            }
        }
        // Reset per-block alignment cache at every block boundary to guarantee dominance.
        aligned_base_cache.clear();
    }

    if !newly_emitted_blocks.is_empty() {
        for (bi, (_, body)) in f.blocks.iter_mut().enumerate() {
            let mut rebuilt = Vec::with_capacity(body.len() + 4);
            for (ii, inst) in body.drain(..).enumerate() {
                if let Some(extra) = newly_emitted_blocks.remove(&(bi, ii)) {
                    rebuilt.extend(extra);
                }
                rebuilt.push(inst);
            }
            *body = rebuilt;
        }
    }

    if !remap.is_empty() {
        for (_, body) in &mut f.blocks {
            for inst in body {
                rewrite_map(inst, &remap);
            }
        }
    }
    st
}
