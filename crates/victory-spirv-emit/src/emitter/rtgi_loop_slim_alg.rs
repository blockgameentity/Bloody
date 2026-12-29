//! Exact algebraic and canonical simplifications for [`super::rtgi_loop_slim`]:
//! - Uniform `OpPhi` collapsing (ignoring self-references)
//! - `OpBitcast(T, OpBitcast(U, x))` -> `x` (when `type_of(x) == T`)
//! - `OpCompositeExtract(OpCompositeConstruct(..., x_k, ...), k)` -> `x_k`
//! - `OpExtInst FAbs(OpFNegate(x) | OpExtInst FAbs(x))` -> `OpExtInst FAbs(x)`
//! - `OpFNegate(OpFNegate(x))` -> `x`
//! - `OpExtInst Fma(OpFNegate(a), OpFNegate(b), c)` -> `OpExtInst Fma(a, b, c)`
//! - `OpExtInst Fma(a, +1.0, c)` / `Fma(+1.0, a, c)` -> `OpFAdd(a, c)` (non-`NoContraction`)
//! - `OpLogicalNot(OpLogicalNot(x))` -> `x`, `And(x, x)` / `Or(x, x)` -> `x`
//! - `OpSelect` identities: `(c, x, x)`, `(true/false, t, f)`, `(Not(c), t, f)`,
//!   and nested same-condition `Select(c, Select(c, a, _), d)` / `Select(c, a, Select(c, _, d))`
//! - Integer constant identities and chain merges:
//!   `And(And(x, c1), c2)`, `Or(Or(x, c1), c2)`, `IAdd(IAdd(x, c1), c2)`,
//!   `And(x, 0/all_ones)`, `Or(x, 0/all_ones)`, `Xor(x, 0)`, `IAdd/ISub/Shl/Shr(x, 0)`
//! - High-half `UnpackHalf2x16(LShr(x, 16) | BFE_U(x, 16, 16))` -> `UnpackHalf2x16(x)`
//!   with single-index `.0` extracts redirected to `.1`.

use std::collections::{HashMap, HashSet};

use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    OP_EXT_INST, OP_FUNCTION, find_functions, rewrite_values, to_words,
};
use super::ir::{
    GLSL_FABS, GLSL_FMA, GLSL_UNPACK_HALF2X16, ModMeta, OP_BFE_U, OP_BITCAST, OP_BITWISE_AND,
    OP_BITWISE_OR, OP_BITWISE_XOR, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_COPY_OBJECT,
    OP_FADD, OP_FNEGATE, OP_IADD, OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_PHI,
    OP_SELECT, OP_SHL, OP_SHR_A, OP_SHR_L, rebuild_module, serialize_fn, split_fn,
};

const F32_POS_ONE_BITS: u32 = 1.0f32.to_bits();

fn resolve(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..32 {
        match alias.get(&id) {
            Some(&next) if next != id => id = next,
            _ => return id,
        }
    }
    id
}

#[derive(Clone)]
#[allow(dead_code)]
enum DefInfo {
    Bitcast { ty: u32, src: u32 },
    FNeg(u32),
    FAbs(u32),
    Not(u32),
    Select { cond: u32, t: u32, f: u32 },
    CompConstruct { elems: Vec<u32> },
    AndConst { ty: u32, x: u32, c: u64 },
    OrConst { ty: u32, x: u32, c: u64 },
    IAddConst { ty: u32, x: u32, c: u64 },
    Shift16 { src: u32 },
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = ModMeta::scan(&w, &insts);
    if !insts.iter().any(|i| i.op == OP_FUNCTION) {
        return None;
    }
    let funcs = find_functions(&insts);
    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut fn_out: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
    let mut total_folds = 0usize;

    for &(fstart, fend) in &funcs {
        let Some(mut fd) = split_fn(&w, &insts[fstart..=fend]) else {
            continue;
        };
        let mut alias: HashMap<u32, u32> = HashMap::new();
        let mut defs: HashMap<u32, DefInfo> = HashMap::new();
        let mut fn_folds = 0usize;

        // Pre-count uses of each UnpackHalf2x16 result for safe high-half folding.
        let mut unpack_uses: HashMap<u32, Vec<(usize, usize, u32)>> = HashMap::new();
        let mut unpack_other_use: HashSet<u32> = HashSet::new();
        let mut unpack_src: HashMap<u32, (usize, usize, u32)> = HashMap::new();
        for (bi, b) in fd.blocks.iter().enumerate() {
            for (ii, iw) in b.insts.iter().enumerate() {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if op == OP_EXT_INST
                    && o.len() == 5
                    && meta.glsl_id != 0
                    && o[2] == meta.glsl_id
                    && o[3] == GLSL_UNPACK_HALF2X16
                    && !meta.other_dec.contains(&o[1])
                {
                    unpack_src.insert(o[1], (bi, ii, o[4]));
                }
            }
        }
        if !unpack_src.is_empty() {
            for (bi, b) in fd.blocks.iter().enumerate() {
                for (ii, iw) in b.insts.iter().enumerate() {
                    let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                    if op == OP_COMPOSITE_EXTRACT && o.len() == 4 && o[3] == 0 && unpack_src.contains_key(&o[2]) {
                        unpack_uses.entry(o[2]).or_default().push((bi, ii, o[1]));
                        continue;
                    }
                    let skip_def = match defined_id_index(op as u16) {
                        Some(Some(pos)) => pos,
                        _ => usize::MAX,
                    };
                    for (pos, &id) in o.iter().enumerate() {
                        if pos != skip_def && unpack_src.contains_key(&id) {
                            // Literal index in CompositeExtract is at pos 3; skip non-value tails only for exact ops.
                            if !(op == OP_COMPOSITE_EXTRACT && pos >= 3) {
                                unpack_other_use.insert(id);
                            }
                        }
                    }
                }
            }
        }

        // First fold high-half UnpackHalf2x16(LShr/BFE_U(x, 16)) -> UnpackHalf2x16(x).1.
        let mut high_half_done: HashSet<u32> = HashSet::new();
        for b in &fd.blocks {
            for iw in &b.insts {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                    match op {
                        OP_SHR_L if o.len() == 4 => {
                            if let Some(&(_, 16)) = meta.const_int.get(&o[3]) {
                                defs.insert(o[1], DefInfo::Shift16 { src: o[2] });
                            }
                        }
                        OP_BFE_U if o.len() == 5 => {
                            if let (Some(&(_, 16)), Some(&(_, 16))) =
                                (meta.const_int.get(&o[3]), meta.const_int.get(&o[4]))
                            {
                                defs.insert(o[1], DefInfo::Shift16 { src: o[2] });
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        // Only apply high-half fold if `src` is a scalar 32-bit int and strictly dominates the unpack site
        // (guaranteed here when `Shift16` itself is defined before/at the unpack site and uses `src`).
        for (&uid, &(ubi, uii, shifted)) in &unpack_src {
            if unpack_other_use.contains(&uid) {
                continue;
            }
            let Some(uses) = unpack_uses.get(&uid) else { continue };
            if uses.is_empty() {
                continue;
            }
            if let Some(DefInfo::Shift16 { src }) = defs.get(&shifted).cloned()
                && meta.type_of.get(&src).is_some_and(|t| meta.int_width.get(t) == Some(&32))
            {
                fd.blocks[ubi].insts[uii][5] = src;
                for &(ebi, eii, _) in uses {
                    fd.blocks[ebi].insts[eii][4] = 1;
                }
                high_half_done.insert(uid);
                fn_folds += 1;
            }
        }

        // Main dominator-safe single forward scan per block (all operands defined before use in SSA).
        defs.clear();
        let mut remove: HashSet<(usize, usize)> = HashSet::new();
        for (bi, b) in fd.blocks.iter_mut().enumerate() {
            for (ii, iw) in b.insts.iter_mut().enumerate() {
                let op = iw[0] & 0xffff;
                // Rewrite operands through already-recorded aliases first.
                if !alias.is_empty() {
                    rewrite_values(op, &mut iw[1..], |id| resolve(&alias, id));
                }
                let o = &mut iw[1..];
                if o.len() < 2 || !matches!(defined_id_index(op as u16), Some(Some(1))) {
                    continue;
                }
                let (ty, res) = (o[0], o[1]);
                if meta.other_dec.contains(&res) {
                    continue;
                }
                let is_nc = meta.nc_ids.contains(&res);
                let mut folded_to: Option<u32> = None;

                match op {
                    OP_COPY_OBJECT if o.len() == 3 => {
                        folded_to = Some(o[2]);
                    }
                    OP_PHI if o.len() >= 4 && (o.len() - 2).is_multiple_of(2) => {
                        let mut uniq: Option<u32> = None;
                        let mut all_same = true;
                        for pair in o[2..].as_chunks::<2>().0 {
                            let v = pair[0];
                            if v == res {
                                continue;
                            }
                            match uniq {
                                None => uniq = Some(v),
                                Some(u) if u == v => {}
                                Some(_) => {
                                    all_same = false;
                                    break;
                                }
                            }
                        }
                        if all_same && let Some(u) = uniq {
                            folded_to = Some(u);
                        }
                    }
                    OP_BITCAST if o.len() == 3 => {
                        let src = o[2];
                        if let Some(DefInfo::Bitcast { src: inner, .. }) = defs.get(&src)
                            && meta.type_of.get(inner) == Some(&ty)
                        {
                            folded_to = Some(*inner);
                        } else {
                            defs.insert(res, DefInfo::Bitcast { ty, src });
                        }
                    }
                    OP_COMPOSITE_EXTRACT if o.len() == 4 => {
                        let (src, idx) = (o[2], o[3] as usize);
                        if let Some(DefInfo::CompConstruct { elems }) = defs.get(&src)
                            && idx < elems.len()
                        {
                            folded_to = Some(elems[idx]);
                        }
                    }
                    OP_COMPOSITE_CONSTRUCT if o.len() >= 3 => {
                        defs.insert(res, DefInfo::CompConstruct { elems: o[2..].to_vec() });
                    }
                    OP_FNEGATE if o.len() == 3 => {
                        let src = o[2];
                        if let Some(DefInfo::FNeg(inner)) = defs.get(&src) {
                            folded_to = Some(*inner);
                        } else {
                            defs.insert(res, DefInfo::FNeg(src));
                        }
                    }
                    OP_LOGICAL_NOT if o.len() == 3 => {
                        let src = o[2];
                        if let Some(DefInfo::Not(inner)) = defs.get(&src) {
                            folded_to = Some(*inner);
                        } else {
                            defs.insert(res, DefInfo::Not(src));
                        }
                    }
                    OP_LOGICAL_AND | OP_LOGICAL_OR if o.len() == 4 => {
                        if o[2] == o[3] {
                            folded_to = Some(o[2]);
                        }
                    }
                    OP_SELECT if o.len() == 5 => {
                        let (c, t, f) = (o[2], o[3], o[4]);
                        if t == f {
                            folded_to = Some(t);
                        } else if let Some(&bv) = meta.const_bool.get(&c) {
                            folded_to = Some(if bv { t } else { f });
                        } else if let Some(DefInfo::Not(inner_c)) = defs.get(&c).cloned() {
                            o[2] = inner_c;
                            o[3] = f;
                            o[4] = t;
                            defs.insert(res, DefInfo::Select { cond: inner_c, t: f, f: t });
                            fn_folds += 1;
                        } else if let Some(DefInfo::Select { cond: tc, t: tt, .. }) =
                            defs.get(&t).cloned()
                            && tc == c
                        {
                            o[3] = tt;
                            defs.insert(res, DefInfo::Select { cond: c, t: tt, f });
                            fn_folds += 1;
                        } else if let Some(DefInfo::Select { cond: fc, f: ff, .. }) =
                            defs.get(&f).cloned()
                            && fc == c
                        {
                            o[4] = ff;
                            defs.insert(res, DefInfo::Select { cond: c, t, f: ff });
                            fn_folds += 1;
                        } else {
                            defs.insert(res, DefInfo::Select { cond: c, t, f });
                        }
                    }
                    OP_BITWISE_AND if o.len() == 4 => {
                        if let Some(mask) = meta.int_width.get(&ty).map(|&b| if b == 32 { u32::MAX as u64 } else { u64::MAX }) {
                            let (mut x, mut c) = (o[2], o[3]);
                            if meta.const_int.contains_key(&x) && !meta.const_int.contains_key(&c) {
                                std::mem::swap(&mut x, &mut c);
                            }
                            if x == c {
                                folded_to = Some(x);
                            } else if let Some(&(cty, cv)) = meta.const_int.get(&c)
                                && cty == ty
                            {
                                if cv == 0 {
                                    folded_to = Some(c);
                                } else if cv == mask {
                                    folded_to = Some(x);
                                } else if let Some(DefInfo::AndConst { ty: ity, x: ix, c: ic }) =
                                    defs.get(&x).cloned()
                                    && ity == ty
                                {
                                    let combined = ic & cv;
                                    if combined == ic {
                                        folded_to = Some(x);
                                    } else if let Some(cid) =
                                        meta.get_or_mint_int(ty, combined, &mut bound, &mut new_consts)
                                    {
                                        o[2] = ix;
                                        o[3] = cid;
                                        defs.insert(res, DefInfo::AndConst { ty, x: ix, c: combined });
                                        fn_folds += 1;
                                    }
                                } else {
                                    defs.insert(res, DefInfo::AndConst { ty, x, c: cv });
                                }
                            }
                        }
                    }
                    OP_BITWISE_OR if o.len() == 4 => {
                        if let Some(mask) = meta.int_width.get(&ty).map(|&b| if b == 32 { u32::MAX as u64 } else { u64::MAX }) {
                            let (mut x, mut c) = (o[2], o[3]);
                            if meta.const_int.contains_key(&x) && !meta.const_int.contains_key(&c) {
                                std::mem::swap(&mut x, &mut c);
                            }
                            if x == c {
                                folded_to = Some(x);
                            } else if let Some(&(cty, cv)) = meta.const_int.get(&c)
                                && cty == ty
                            {
                                if cv == 0 {
                                    folded_to = Some(x);
                                } else if cv == mask {
                                    folded_to = Some(c);
                                } else if let Some(DefInfo::OrConst { ty: ity, x: ix, c: ic }) =
                                    defs.get(&x).cloned()
                                    && ity == ty
                                {
                                    let combined = ic | cv;
                                    if combined == ic {
                                        folded_to = Some(x);
                                    } else if let Some(cid) =
                                        meta.get_or_mint_int(ty, combined, &mut bound, &mut new_consts)
                                    {
                                        o[2] = ix;
                                        o[3] = cid;
                                        defs.insert(res, DefInfo::OrConst { ty, x: ix, c: combined });
                                        fn_folds += 1;
                                    }
                                } else {
                                    defs.insert(res, DefInfo::OrConst { ty, x, c: cv });
                                }
                            }
                        }
                    }
                    OP_BITWISE_XOR if o.len() == 4 => {
                        let (mut x, mut c) = (o[2], o[3]);
                        if meta.const_int.contains_key(&x) && !meta.const_int.contains_key(&c) {
                            std::mem::swap(&mut x, &mut c);
                        }
                        if let Some(&(cty, 0)) = meta.const_int.get(&c)
                            && cty == ty
                        {
                            folded_to = Some(x);
                        } else if x == c
                            && let Some(&zid) = meta.int_const_by_val.get(&(ty, 0))
                        {
                            folded_to = Some(zid);
                        }
                    }
                    OP_IADD if o.len() == 4 => {
                        if let Some(&bits) = meta.int_width.get(&ty) {
                            let (mut x, mut c) = (o[2], o[3]);
                            if meta.const_int.contains_key(&x) && !meta.const_int.contains_key(&c) {
                                std::mem::swap(&mut x, &mut c);
                            }
                            if let Some(&(cty, cv)) = meta.const_int.get(&c)
                                && cty == ty
                            {
                                if cv == 0 {
                                    folded_to = Some(x);
                                } else if let Some(DefInfo::IAddConst { ty: ity, x: ix, c: ic }) =
                                    defs.get(&x).cloned()
                                    && ity == ty
                                {
                                    let sum = if bits == 32 {
                                        (ic as u32).wrapping_add(cv as u32) as u64
                                    } else {
                                        ic.wrapping_add(cv)
                                    };
                                    if sum == 0 {
                                        folded_to = Some(ix);
                                    } else if let Some(cid) =
                                        meta.get_or_mint_int(ty, sum, &mut bound, &mut new_consts)
                                    {
                                        o[2] = ix;
                                        o[3] = cid;
                                        defs.insert(res, DefInfo::IAddConst { ty, x: ix, c: sum });
                                        fn_folds += 1;
                                    }
                                } else {
                                    defs.insert(res, DefInfo::IAddConst { ty, x, c: cv });
                                }
                            }
                        }
                    }
                    OP_ISUB if o.len() == 4 => {
                        if let Some(&(cty, 0)) = meta.const_int.get(&o[3])
                            && cty == ty
                        {
                            folded_to = Some(o[2]);
                        } else if o[2] == o[3]
                            && let Some(&zid) = meta.int_const_by_val.get(&(ty, 0))
                        {
                            folded_to = Some(zid);
                        }
                    }
                    OP_SHL | OP_SHR_L | OP_SHR_A if o.len() == 4 => {
                        if let Some(&(_, 0)) = meta.const_int.get(&o[3]) {
                            folded_to = Some(o[2]);
                        }
                    }
                    OP_EXT_INST if meta.glsl_id != 0 && o.len() >= 5 && o[2] == meta.glsl_id => {
                        match o[3] {
                            GLSL_FABS if o.len() == 5 => {
                                let src = o[4];
                                match defs.get(&src) {
                                    Some(DefInfo::FNeg(inner)) => {
                                        o[4] = *inner;
                                        defs.insert(res, DefInfo::FAbs(*inner));
                                        fn_folds += 1;
                                    }
                                    Some(DefInfo::FAbs(_)) => {
                                        folded_to = Some(src);
                                    }
                                    _ => {
                                        defs.insert(res, DefInfo::FAbs(src));
                                    }
                                }
                            }
                            GLSL_FMA if o.len() == 7 && !is_nc => {
                                let (a, b, c) = (o[4], o[5], o[6]);
                                if let (Some(DefInfo::FNeg(ia)), Some(DefInfo::FNeg(ib))) =
                                    (defs.get(&a).cloned(), defs.get(&b).cloned())
                                {
                                    o[4] = ia;
                                    o[5] = ib;
                                    fn_folds += 1;
                                } else if meta.const_f32.get(&b) == Some(&F32_POS_ONE_BITS) {
                                    *iw = vec![(5 << 16) | OP_FADD, ty, res, a, c];
                                    fn_folds += 1;
                                } else if meta.const_f32.get(&a) == Some(&F32_POS_ONE_BITS) {
                                    *iw = vec![(5 << 16) | OP_FADD, ty, res, b, c];
                                    fn_folds += 1;
                                }
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }

                if let Some(target) = folded_to {
                    alias.insert(res, resolve(&alias, target));
                    remove.insert((bi, ii));
                    fn_folds += 1;
                }
            }
        }

        if fn_folds > 0 {
            // Second pass propagates aliases backward into loop phis and earlier uses.
            if !alias.is_empty() {
                for (bi, b) in fd.blocks.iter_mut().enumerate() {
                    let mut ii = 0usize;
                    b.insts.retain(|_| {
                        let keep = !remove.contains(&(bi, ii));
                        ii += 1;
                        keep
                    });
                    for iw in &mut b.insts {
                        let op = iw[0] & 0xffff;
                        rewrite_values(op, &mut iw[1..], |id| resolve(&alias, id));
                    }
                }
            }
            total_folds += fn_folds;
            fn_out.insert((fstart, fend), serialize_fn(fd));
        }
    }

    if total_folds == 0 {
        return None;
    }
    let out = rebuild_module(&w, &insts, meta.last_const_or_type, bound, &new_consts, &fn_out);
    (out != bytes).then_some((out, total_folds))
}
