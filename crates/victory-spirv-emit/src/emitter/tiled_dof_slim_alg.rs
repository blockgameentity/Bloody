//! Exact, type-safe, `NoContraction`-safe algebraic/peephole folds and
//! strictly IEEE-754 `no_subnorm`-proven `FLT_MIN` lowering for
//! [`super::tiled_dof_slim`].

use victory_spirv::det::{HashMap, HashSet};

use super::ir::{
    GLSL_CEIL, GLSL_FABS, GLSL_FLOOR, GLSL_FMA, GLSL_NMAX, GLSL_NMIN, GLSL_ROUND_EVEN, GLSL_SMAX,
    GLSL_SMIN, GLSL_SQRT, GLSL_TRUNC, GLSL_UMAX, GLSL_UMIN, GLSL_UNPACK_HALF2X16, ModIr,
    OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_CONVERT_S_TO_F, OP_CONVERT_U_TO_F, OP_EXT_INST, OP_FNEGATE,
    OP_FORD_EQ, OP_FORD_GE, OP_FORD_LT, OP_FORD_NE, OP_IADD, OP_IEQUAL, OP_IMUL, OP_INOT_EQUAL,
    OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_PHI, OP_SCONVERT,
    OP_SELECT, OP_SHL, OP_SHR_A, OP_SHR_L, OP_UCONVERT, apply_replacements, build_cfg, def_id,
    enc, inst_op, resolve_alias,
};

const FLT_MIN_BITS: u32 = 0x0080_0000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct AlgStats {
    pub(super) folded: usize,
    pub(super) fltmin_lowered: usize,
}

impl AlgStats {
    pub(super) fn any(self) -> bool {
        self.folded + self.fltmin_lowered > 0
    }
}

/// Strictly IEEE-754 non-subnormal float32 values (cannot produce non-zero
/// subnormals even without `DenormFlushToZero`). Propagates through `Bitcast`
/// roundtrips, unescaped `Function` vars whose stores are all non-subnormal,
/// `Select`, and `Phi` (targets `8465baaa`!).
fn compute_no_subnorm(
    m: &ModIr,
    defs: &HashMap<u32, Vec<u32>>,
    f: &super::ir::FuncIr,
) -> HashSet<u32> {
    let mut ns: HashSet<u32> = HashSet::default();
    for (&id, &bits) in &m.const_f32 {
        let exp = (bits >> 23) & 0xff;
        let mant = bits & 0x7f_ffff;
        if !(exp == 0 && mant != 0) {
            ns.insert(id);
        }
    }
    // Collect unescaped Function vars and their stored value IDs.
    let mut fn_vars: HashSet<u32> = HashSet::default();
    let mut fn_has_init: HashSet<u32> = HashSet::default();
    for b in &f.blocks {
        for iw in &b.insts {
            if inst_op(iw) == super::ir::OP_VARIABLE
                && iw.len() >= 4
                && iw[3] == super::ir::SC_FUNCTION
            {
                fn_vars.insert(iw[2]);
                if iw.len() >= 5 {
                    fn_has_init.insert(iw[2]);
                }
            }
        }
    }
    let mut fn_stores: HashMap<u32, Vec<u32>> = HashMap::default();
    let mut fn_escaped: HashSet<u32> = HashSet::default();
    for b in &f.blocks {
        for iw in &b.insts {
            let op = inst_op(iw);
            if op == super::ir::OP_STORE && iw.len() >= 3 && fn_vars.contains(&iw[1]) {
                fn_stores.entry(iw[1]).or_default().push(iw[2]);
            } else if op == super::ir::OP_LOAD && iw.len() >= 4 && fn_vars.contains(&iw[3]) {
                continue;
            } else if op != super::ir::OP_VARIABLE {
                for &w in &iw[1..] {
                    if fn_vars.contains(&w) {
                        fn_escaped.insert(w);
                    }
                }
            }
        }
    }
    let mut changed = true;
    let mut iters = 0usize;
    let _ = (f,);
    while changed && iters < 10 {
        changed = false;
        iters += 1;
        for (&id, iw) in defs {
            if ns.contains(&id) {
                continue;
            }
            let op = inst_op(iw);
            let ok = match op {
                super::ir::OP_LOAD if iw.len() >= 4 => {
                    let var = iw[3];
                    fn_vars.contains(&var)
                        && !fn_escaped.contains(&var)
                        && !fn_has_init.contains(&var)
                        && fn_stores
                            .get(&var)
                            .is_some_and(|vs| !vs.is_empty() && vs.iter().all(|v| ns.contains(v)))
                }
                OP_CONVERT_S_TO_F | OP_CONVERT_U_TO_F => true,
                OP_FNEGATE if iw.len() == 4 => ns.contains(&iw[3]),
                OP_BITCAST if iw.len() == 4 => {
                    if ns.contains(&iw[3]) {
                        true
                    } else if let Some(src) = defs.get(&iw[3])
                        && inst_op(src) == OP_BITCAST
                        && src.len() == 4
                    {
                        ns.contains(&src[3])
                    } else {
                        false
                    }
                }
                OP_COMPOSITE_EXTRACT if iw.len() == 5 => {
                    defs.get(&iw[3]).is_some_and(|src| {
                        inst_op(src) == OP_EXT_INST
                            && src.len() == 6
                            && src[3] == m.glsl_id
                            && src[4] == GLSL_UNPACK_HALF2X16
                    })
                }
                OP_EXT_INST if iw.len() >= 6 && iw[3] == m.glsl_id => match iw[4] {
                    GLSL_FLOOR | GLSL_CEIL | GLSL_TRUNC | GLSL_ROUND_EVEN | GLSL_SQRT
                    | super::ir::GLSL_INV_SQRT => true,
                    GLSL_FABS if iw.len() == 6 => ns.contains(&iw[5]),
                    GLSL_NMIN | GLSL_NMAX if iw.len() == 7 => {
                        ns.contains(&iw[5]) && ns.contains(&iw[6])
                    }
                    _ => false,
                },
                OP_SELECT if iw.len() == 6 => ns.contains(&iw[4]) && ns.contains(&iw[5]),
                OP_PHI if iw.len() >= 5 => {
                    let mut all_ok = true;
                    let mut k = 3;
                    while k < iw.len() {
                        if iw[k] != id && !ns.contains(&iw[k]) {
                            all_ok = false;
                            break;
                        }
                        k += 2;
                    }
                    all_ok
                }
                _ => false,
            };
            if ok {
                ns.insert(id);
                changed = true;
            }
        }
    }
    ns
}

fn const_i32_mask(m: &ModIr, ty: u32, val: u64) -> Option<u32> {
    (m.int_width.get(&ty) == Some(&32)).then_some(val as u32)
}

pub(super) fn run(m: &mut ModIr) -> AlgStats {
    let mut stats = AlgStats::default();
    let mut repl: HashMap<u32, u32> = HashMap::default();
    let mut rewrite_queue: Vec<(usize, usize, usize, Vec<u32>)> = Vec::new();
    let mut new_iadd_rewrites: Vec<(usize, usize, usize, u32, u32, u32, u64)> = Vec::new();
    let mut new_zero_defs: Vec<(u32, u32)> = Vec::new();
    let glsl_id = m.glsl_id;

    let zero_f32 = m.ensure_f32_const(0);
    let true_id = m.ensure_bool_const(true);
    let false_id = m.ensure_bool_const(false);

    for fi in 0..m.funcs.len() {
        if m.funcs[fi].blocks.is_empty() {
            continue;
        }
        let cfg = build_cfg(&m.funcs[fi].blocks);
        let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
        for b in &m.funcs[fi].blocks {
            for iw in &b.insts {
                if let Some(d) = def_id(iw) {
                    defs.insert(d, iw.clone());
                }
            }
        }
        let no_sub = compute_no_subnorm(m, &defs, &m.funcs[fi]);
        let mut bool_not_of: HashMap<u32, u32> = HashMap::default();
        let mut fneg_of: HashMap<u32, u32> = HashMap::default();
        let mut fabs_of: HashMap<u32, u32> = HashMap::default();

        for &bi in &cfg.rpo {
            let ninst = m.funcs[fi].blocks[bi].insts.len();
            for ii in 0..ninst {
                let iw = m.funcs[fi].blocks[bi].insts[ii].clone();
                let op = inst_op(&iw);
                let Some(dst) = def_id(&iw) else { continue };

                // 0. Trivial OpPhi folding (all non-self incoming values equal).
                if op == OP_PHI && iw.len() >= 5 {
                    let mut uniq: Option<u32> = None;
                    let mut ok = true;
                    let mut k = 3;
                    while k < iw.len() {
                        let v = resolve_alias(&repl, iw[k]);
                        if v != dst {
                            match uniq {
                                None => uniq = Some(v),
                                Some(u) if u == v => {}
                                _ => { ok = false; break; }
                            }
                        }
                        k += 2;
                    }
                    if ok && let Some(u) = uniq {
                        repl.insert(dst, u);
                        stats.folded += 1;
                    }
                    continue;
                }

                // 1. Bitcast & UConvert/SConvert identities.
                if matches!(op, OP_BITCAST | OP_UCONVERT | OP_SCONVERT) && iw.len() == 4 {
                    let src = resolve_alias(&repl, iw[3]);
                    if m.type_of.get(&src) == Some(&iw[1]) {
                        repl.insert(dst, src);
                        stats.folded += 1;
                        continue;
                    }
                    if op == OP_BITCAST
                        && let Some(siw) = defs.get(&src)
                        && inst_op(siw) == OP_BITCAST
                        && siw.len() == 4
                    {
                        let inner = resolve_alias(&repl, siw[3]);
                        if m.type_of.get(&inner) == Some(&iw[1]) {
                            repl.insert(dst, inner);
                            stats.folded += 1;
                            continue;
                        }
                    }
                }

                // 2. CompositeExtract(CompositeConstruct(...), idx).
                if op == OP_COMPOSITE_EXTRACT && iw.len() == 5 {
                    let agg = resolve_alias(&repl, iw[3]);
                    let idx = iw[4] as usize;
                    if let Some(aiw) = defs.get(&agg)
                        && inst_op(aiw) == OP_COMPOSITE_CONSTRUCT
                        && 3 + idx < aiw.len()
                    {
                        repl.insert(dst, resolve_alias(&repl, aiw[3 + idx]));
                        stats.folded += 1;
                        continue;
                    }
                }

                // 3. Logical & Select identities.
                if op == OP_LOGICAL_NOT && iw.len() == 4 {
                    let a = resolve_alias(&repl, iw[3]);
                    if let Some(&b) = m.const_bool.get(&a)
                        && let Some(cid) = if b { false_id } else { true_id }
                    {
                        repl.insert(dst, cid);
                        stats.folded += 1;
                        continue;
                    }
                    if let Some(&inner) = bool_not_of.get(&a) {
                        repl.insert(dst, inner);
                        stats.folded += 1;
                        continue;
                    }
                    if let Some(aiw) = defs.get(&a)
                        && aiw.len() == 5
                    {
                        let inv_op = match inst_op(aiw) {
                            OP_IEQUAL => Some(OP_INOT_EQUAL),
                            OP_INOT_EQUAL => Some(OP_IEQUAL),
                            x if x == victory_spirv::ops::Op::ULessThan as u32 => Some(victory_spirv::ops::Op::UGreaterThanEqual as u32),
                            x if x == victory_spirv::ops::Op::ULessThanEqual as u32 => Some(victory_spirv::ops::Op::UGreaterThan as u32),
                            x if x == victory_spirv::ops::Op::UGreaterThan as u32 => Some(victory_spirv::ops::Op::ULessThanEqual as u32),
                            x if x == victory_spirv::ops::Op::UGreaterThanEqual as u32 => Some(victory_spirv::ops::Op::ULessThan as u32),
                            x if x == victory_spirv::ops::Op::SLessThan as u32 => Some(victory_spirv::ops::Op::SGreaterThanEqual as u32),
                            x if x == victory_spirv::ops::Op::SLessThanEqual as u32 => Some(victory_spirv::ops::Op::SGreaterThan as u32),
                            x if x == victory_spirv::ops::Op::SGreaterThan as u32 => Some(victory_spirv::ops::Op::SLessThanEqual as u32),
                            x if x == victory_spirv::ops::Op::SGreaterThanEqual as u32 => Some(victory_spirv::ops::Op::SLessThan as u32),
                            _ => None,
                        };
                        if let Some(nop) = inv_op {
                            rewrite_queue.push((fi, bi, ii, enc(nop, &[iw[1], dst, aiw[3], aiw[4]])));
                            stats.folded += 1;
                            continue;
                        }
                    }
                    bool_not_of.insert(dst, a);
                    continue;
                }
                if op == OP_LOGICAL_AND && iw.len() == 5 {
                    let (a, b) = (resolve_alias(&repl, iw[3]), resolve_alias(&repl, iw[4]));
                    if a == b || m.const_bool.get(&b) == Some(&true) {
                        repl.insert(dst, a);
                        stats.folded += 1;
                        continue;
                    }
                    if m.const_bool.get(&a) == Some(&true) {
                        repl.insert(dst, b);
                        stats.folded += 1;
                        continue;
                    }
                    if (m.const_bool.get(&a) == Some(&false)
                        || m.const_bool.get(&b) == Some(&false)
                        || bool_not_of.get(&a) == Some(&b)
                        || bool_not_of.get(&b) == Some(&a))
                        && let Some(fid) = false_id
                    {
                        repl.insert(dst, fid);
                        stats.folded += 1;
                        continue;
                    }
                }
                if op == OP_LOGICAL_OR && iw.len() == 5 {
                    let (a, b) = (resolve_alias(&repl, iw[3]), resolve_alias(&repl, iw[4]));
                    if a == b || m.const_bool.get(&b) == Some(&false) {
                        repl.insert(dst, a);
                        stats.folded += 1;
                        continue;
                    }
                    if m.const_bool.get(&a) == Some(&false) {
                        repl.insert(dst, b);
                        stats.folded += 1;
                        continue;
                    }
                    if (m.const_bool.get(&a) == Some(&true)
                        || m.const_bool.get(&b) == Some(&true)
                        || bool_not_of.get(&a) == Some(&b)
                        || bool_not_of.get(&b) == Some(&a))
                        && let Some(tid) = true_id
                    {
                        repl.insert(dst, tid);
                        stats.folded += 1;
                        continue;
                    }
                }
                if op == OP_SELECT && iw.len() == 6 {
                    let (ty, c, t, f) = (
                        iw[1],
                        resolve_alias(&repl, iw[3]),
                        resolve_alias(&repl, iw[4]),
                        resolve_alias(&repl, iw[5]),
                    );
                    if t == f {
                        repl.insert(dst, t);
                        stats.folded += 1;
                        continue;
                    }
                    if let Some(&bc) = m.const_bool.get(&c) {
                        repl.insert(dst, if bc { t } else { f });
                        stats.folded += 1;
                        continue;
                    }
                    if m.const_bool.get(&t) == Some(&true) && m.const_bool.get(&f) == Some(&false) {
                        repl.insert(dst, c);
                        stats.folded += 1;
                        continue;
                    }
                    if m.const_bool.get(&t) == Some(&false) && m.const_bool.get(&f) == Some(&true) {
                        rewrite_queue.push((fi, bi, ii, enc(OP_LOGICAL_NOT, &[ty, dst, c])));
                        stats.folded += 1;
                        continue;
                    }
                    if m.const_bool.get(&t) == Some(&true) {
                        rewrite_queue.push((fi, bi, ii, enc(OP_LOGICAL_OR, &[ty, dst, c, f])));
                        stats.folded += 1;
                        continue;
                    }
                    if m.const_bool.get(&f) == Some(&false) {
                        rewrite_queue.push((fi, bi, ii, enc(OP_LOGICAL_AND, &[ty, dst, c, t])));
                        stats.folded += 1;
                        continue;
                    }
                    if let Some(&inner) = bool_not_of.get(&c) {
                        rewrite_queue.push((fi, bi, ii, enc(OP_SELECT, &[ty, dst, inner, f, t])));
                        stats.folded += 1;
                        continue;
                    }
                }

                // 4. Integer identities & const-const folding (32-bit exact).
                if iw.len() == 5
                    && matches!(
                        op,
                        OP_IADD
                            | OP_ISUB
                            | OP_IMUL
                            | OP_BITWISE_AND
                            | OP_BITWISE_OR
                            | OP_BITWISE_XOR
                            | OP_SHL
                            | OP_SHR_L
                            | OP_SHR_A
                            | OP_IEQUAL
                            | OP_INOT_EQUAL
                    )
                {
                    let (ty, a, b) = (iw[1], resolve_alias(&repl, iw[3]), resolve_alias(&repl, iw[4]));
                    let ca = m.const_int.get(&a).map(|&(_, v)| v);
                    let cb = m.const_int.get(&b).map(|&(_, v)| v);
                    if matches!(op, OP_IADD) {
                        if ca == Some(0) { repl.insert(dst, b); stats.folded += 1; continue; }
                        if cb == Some(0) { repl.insert(dst, a); stats.folded += 1; continue; }
                        // (x + c1) + c2 -> x + (c1 + c2)
                        if let Some(c2) = cb.and_then(|v| const_i32_mask(m, ty, v))
                            && let Some(aiw) = defs.get(&a)
                            && inst_op(aiw) == OP_IADD
                            && aiw.len() == 5
                            && aiw[1] == ty
                            && let Some(&(_, c1)) = m.const_int.get(&aiw[4])
                        {
                            let sum = (c1 as u32).wrapping_add(c2) as u64;
                            new_iadd_rewrites.push((fi, bi, ii, ty, dst, resolve_alias(&repl, aiw[3]), sum));
                            continue;
                        }
                    } else if op == OP_ISUB {
                        if cb == Some(0) { repl.insert(dst, a); stats.folded += 1; continue; }
                        if a == b {
                            new_zero_defs.push((ty, dst));
                            stats.folded += 1;
                            continue;
                        }
                    } else if op == OP_IMUL {
                        if ca == Some(1) { repl.insert(dst, b); stats.folded += 1; continue; }
                        if cb == Some(1) { repl.insert(dst, a); stats.folded += 1; continue; }
                        if ca == Some(0) { repl.insert(dst, a); stats.folded += 1; continue; }
                        if cb == Some(0) { repl.insert(dst, b); stats.folded += 1; continue; }
                    } else if op == OP_BITWISE_AND {
                        let all1 = m.int_width.get(&ty).map(|&w| if w == 64 { u64::MAX } else { u32::MAX as u64 });
                        if a == b { repl.insert(dst, a); stats.folded += 1; continue; }
                        if ca == Some(0) { repl.insert(dst, a); stats.folded += 1; continue; }
                        if cb == Some(0) { repl.insert(dst, b); stats.folded += 1; continue; }
                        if all1.is_some() && ca == all1 { repl.insert(dst, b); stats.folded += 1; continue; }
                        if all1.is_some() && cb == all1 { repl.insert(dst, a); stats.folded += 1; continue; }
                    } else if op == OP_BITWISE_OR {
                        let all1 = m.int_width.get(&ty).map(|&w| if w == 64 { u64::MAX } else { u32::MAX as u64 });
                        if a == b { repl.insert(dst, a); stats.folded += 1; continue; }
                        if ca == Some(0) { repl.insert(dst, b); stats.folded += 1; continue; }
                        if cb == Some(0) { repl.insert(dst, a); stats.folded += 1; continue; }
                        if all1.is_some() && ca == all1 { repl.insert(dst, a); stats.folded += 1; continue; }
                        if all1.is_some() && cb == all1 { repl.insert(dst, b); stats.folded += 1; continue; }
                    } else if op == OP_BITWISE_XOR {
                        if ca == Some(0) { repl.insert(dst, b); stats.folded += 1; continue; }
                        if cb == Some(0) { repl.insert(dst, a); stats.folded += 1; continue; }
                    } else if matches!(op, OP_SHL | OP_SHR_L | OP_SHR_A) && cb == Some(0) {
                        repl.insert(dst, a);
                        stats.folded += 1;
                        continue;
                    } else if op == OP_IEQUAL && a == b
                        && let Some(tid) = true_id
                    {
                        repl.insert(dst, tid);
                        stats.folded += 1;
                        continue;
                    } else if op == OP_INOT_EQUAL && a == b
                        && let Some(fid) = false_id
                    {
                        repl.insert(dst, fid);
                        stats.folded += 1;
                        continue;
                    }
                }

                // 5. Exact FP identities (NoContraction-safe!).
                if op == OP_FNEGATE && iw.len() == 4 {
                    let a = resolve_alias(&repl, iw[3]);
                    if let Some(&inner) = fneg_of.get(&a) {
                        repl.insert(dst, inner);
                        stats.folded += 1;
                        continue;
                    }
                    fneg_of.insert(dst, a);
                    continue;
                }
                if op == OP_EXT_INST && iw.len() >= 6 && iw[3] == glsl_id {
                    match iw[4] {
                        GLSL_FABS if iw.len() == 6 => {
                            let a = resolve_alias(&repl, iw[5]);
                            if fabs_of.contains_key(&a) {
                                repl.insert(dst, a);
                                stats.folded += 1;
                                continue;
                            }
                            if let Some(&inner) = fneg_of.get(&a) {
                                rewrite_queue.push((fi, bi, ii, enc(OP_EXT_INST, &[iw[1], dst, glsl_id, GLSL_FABS, inner])));
                                fabs_of.insert(dst, inner);
                                stats.folded += 1;
                                continue;
                            }
                            fabs_of.insert(dst, a);
                        }
                        // Exact bit-for-bit: Fma(-a, -b, c) == Fma(a, b, c).
                        GLSL_FMA if iw.len() == 8 => {
                            let (a, b, c) = (
                                resolve_alias(&repl, iw[5]),
                                resolve_alias(&repl, iw[6]),
                                resolve_alias(&repl, iw[7]),
                            );
                            if let (Some(&ia), Some(&ib)) = (fneg_of.get(&a), fneg_of.get(&b)) {
                                rewrite_queue.push((fi, bi, ii, enc(OP_EXT_INST, &[iw[1], dst, glsl_id, GLSL_FMA, ia, ib, c])));
                                stats.folded += 1;
                            }
                        }
                        GLSL_UMIN | GLSL_SMAX | GLSL_SMIN | GLSL_UMAX if iw.len() == 7 => {
                            let (a, b) = (resolve_alias(&repl, iw[5]), resolve_alias(&repl, iw[6]));
                            if a == b {
                                repl.insert(dst, a);
                                stats.folded += 1;
                            }
                        }
                        _ => {}
                    }
                }

                // 6. Strictly IEEE-754 exact:
                //    - FOrdLt(FAbs(x), FLT_MIN) -> FOrdEq(x, +0.0) (and Ge -> Ne) when `no_subnorm`.
                //    - FOrdEq/Ne(FAbs(x) | -x, +0.0) -> FOrdEq/Ne(x, +0.0).
                if matches!(op, OP_FORD_LT | OP_FORD_GE) && iw.len() == 5
                    && let Some(zf) = zero_f32
                {
                    let (a, b) = (resolve_alias(&repl, iw[3]), resolve_alias(&repl, iw[4]));
                    if m.const_f32.get(&b) == Some(&FLT_MIN_BITS)
                        && let Some(&x) = fabs_of.get(&a)
                        && no_sub.contains(&x)
                    {
                        let nop = if op == OP_FORD_LT { OP_FORD_EQ } else { OP_FORD_NE };
                        rewrite_queue.push((fi, bi, ii, enc(nop, &[iw[1], dst, x, zf])));
                        stats.fltmin_lowered += 1;
                    }
                } else if matches!(op, OP_FORD_EQ | OP_FORD_NE) && iw.len() == 5
                    && let Some(zf) = zero_f32
                {
                    let (a, b) = (resolve_alias(&repl, iw[3]), resolve_alias(&repl, iw[4]));
                    let other = if m.const_f32.get(&b) == Some(&0) {
                        Some(a)
                    } else if m.const_f32.get(&a) == Some(&0) {
                        Some(b)
                    } else {
                        None
                    };
                    if let Some(x) = other
                        && let Some(inner) = fabs_of.get(&x).or_else(|| fneg_of.get(&x)).copied()
                    {
                        rewrite_queue.push((fi, bi, ii, enc(op, &[iw[1], dst, inner, zf])));
                        stats.folded += 1;
                    }
                } else if op == super::ir::OP_BITFIELD_U_EXTRACT && iw.len() == 6
                    && m.int_width.get(&iw[1]) == Some(&32)
                    && m.const_int.get(&iw[4]).is_some_and(|&(_, off)| off == 0)
                    && m.const_int.get(&iw[5]).is_some_and(|&(_, cnt)| cnt == 32)
                {
                    repl.insert(dst, resolve_alias(&repl, iw[3]));
                    stats.folded += 1;
                }
            }
        }
    }

    // Apply queued instruction rewrites & synthesize needed i32 constants.
    for (fi, bi, ii, new_iw) in rewrite_queue {
        m.funcs[fi].blocks[bi].insts[ii] = new_iw;
    }
    for (fi, bi, ii, ty, dst, base, sum) in new_iadd_rewrites {
        if let Some(cid) = m.ensure_int_const(ty, sum) {
            m.funcs[fi].blocks[bi].insts[ii] = enc(OP_IADD, &[ty, dst, base, cid]);
            stats.folded += 1;
        }
    }
    for (ty, dst) in new_zero_defs {
        if let Some(cid) = m.ensure_int_const(ty, 0) {
            repl.insert(dst, cid);
        } else {
            stats.folded = stats.folded.saturating_sub(1);
        }
    }
    apply_replacements(m, &repl);
    stats
}
