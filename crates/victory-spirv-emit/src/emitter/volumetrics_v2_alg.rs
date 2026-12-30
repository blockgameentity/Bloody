//! Strictly bit-exact algebraic, De Morgan, bit-pattern, and `Function`-variable
//! optimizations for [`super::volumetrics_v2`]:
//! 1. 64-bit sign-extend shift-truncate collapse (`11 -> 2` instructions):
//!    `shr_l(u32(shl(u64(lo) | (u64(hi) << 32), k)), k)` -> `lo & ((1 << (32 - k)) - 1)`.
//! 2. Dominated `FOrd*`/`FUnord*` complement reuse (`FUnordGe -> !FOrdLt`, etc.)
//!    and De Morgan `(!a && !b) -> !(a || b)`, `(!a || !b) -> !(a && b)`, `!!x -> x`.
//! 3. Exact `Select(!c, a, b) -> Select(c, b, a)`, `Select(c, x, x) -> x`,
//!    `BitwiseAnd`/`BitwiseOr` nested mask folding, `Bitcast` roundtrip removal,
//!    and strictly ordered `NMin`/`NMax` nesting & idempotence (never emits `NClamp`,
//!    which is unsimulated in `sim/ops.rs`).
//! 4. Single-store dominating `Function`-variable forwarding and dead store/var removal.

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{OP_FUNCTION, find_functions, rewrite_values, to_words};
use super::ir::{
    Block, Cfg, ModMeta, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_EXT_INST, OP_LOAD,
    OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_SELECT, OP_SHL, OP_SHR_L, OP_STORE,
    OP_UCONVERT, OP_VARIABLE, GLSL_NMAX, GLSL_NMIN, MEM_OP_VOLATILE, build_cfg,
    collect_local_vars, rebuild_module, serialize_fn, split_fn,
};

const OP_FORD_LT: u32 = Op::FOrdLessThan as u32;
const OP_FORD_LE: u32 = Op::FOrdLessThanEqual as u32;
const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
const OP_FORD_GE: u32 = Op::FOrdGreaterThanEqual as u32;
const OP_FUNORD_LT: u32 = Op::FUnordLessThan as u32;
const OP_FUNORD_LE: u32 = Op::FUnordLessThanEqual as u32;
const OP_FUNORD_GT: u32 = Op::FUnordGreaterThan as u32;
const OP_FUNORD_GE: u32 = Op::FUnordGreaterThanEqual as u32;

#[derive(Clone, Copy, Default)]
pub(super) struct AlgStats {
    pub(super) sext64_collapsed: usize,
    pub(super) alg_folds: usize,
    pub(super) demorgan_folds: usize,
    pub(super) fn_var_fwd: usize,
}

impl AlgStats {
    pub(super) fn any(self) -> bool {
        self.sext64_collapsed + self.alg_folds + self.demorgan_folds + self.fn_var_fwd > 0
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

fn enc(op: u32, args: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(args.len() + 1);
    v.push((((args.len() + 1) as u32) << 16) | op);
    v.extend_from_slice(args);
    v
}

/// Returns the `(complementary_ordered_op, swap_operands)` pair for an unordered FP compare.
fn unord_complement(op: u32) -> Option<(u32, bool)> {
    match op {
        OP_FUNORD_GE => Some((OP_FORD_LT, false)),
        OP_FUNORD_LE => Some((OP_FORD_GT, false)),
        OP_FUNORD_GT => Some((OP_FORD_LE, false)),
        OP_FUNORD_LT => Some((OP_FORD_GE, false)),
        _ => None,
    }
}

fn flipped_ord(op: u32) -> u32 {
    match op {
        OP_FORD_LT => OP_FORD_GT,
        OP_FORD_GT => OP_FORD_LT,
        OP_FORD_LE => OP_FORD_GE,
        OP_FORD_GE => OP_FORD_LE,
        _ => op,
    }
}

fn is_ordered_non_zero_f32(bits_a: u32, bits_b: u32) -> Option<(f32, f32)> {
    let fa = f32::from_bits(bits_a);
    let fb = f32::from_bits(bits_b);
    if fa.is_nan() || fb.is_nan() {
        return None;
    }
    // Avoid folding ambiguous -0.0 vs +0.0 comparisons.
    if fa == 0.0 && fb == 0.0 {
        return None;
    }
    Some((fa, fb))
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, AlgStats)> {
    let (w, insts) = to_words(bytes)?;
    let mut meta = ModMeta::scan(&w, &insts);
    if !insts.iter().any(|i| i.op == OP_FUNCTION) {
        return None;
    }
    let funcs = find_functions(&insts);
    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut fn_out: HashMap<(usize, usize), Vec<u32>> = HashMap::default();
    let mut total = AlgStats::default();

    for &(fstart, fend) in &funcs {
        let Some(mut fd) = split_fn(&w, &insts[fstart..=fend]) else {
            continue;
        };
        let cfg = build_cfg(&fd.blocks);
        let (fn_vars, _priv_vars) = collect_local_vars(&fd.blocks, &meta);
        let mut st = AlgStats::default();

        // Sub-pass A: Single-store dominating Function-var forwarding & DSE.
        st.fn_var_fwd += forward_single_store_fn_vars(&mut fd.blocks, &cfg, &fn_vars, &meta);

        // Build def table for pattern matching.
        let mut def_map: HashMap<u32, Vec<u32>> = HashMap::default();
        for b in &fd.blocks {
            for iw in &b.insts {
                let (op, o) = (iw[0] & 0xffff, &iw[1..]);
                if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                    def_map.insert(o[1], iw.clone());
                }
            }
        }

        let mut alias: HashMap<u32, u32> = HashMap::default();
        let mut remove: HashSet<(usize, usize)> = HashSet::default();

        // Sub-pass B: Local exact algebraic & 64-bit sign-extend shift-truncate collapse.
        for (bi, b) in fd.blocks.iter_mut().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            for (ii, iw) in b.insts.iter_mut().enumerate() {
                let op = iw[0] & 0xffff;
                if iw.len() < 3 || !matches!(defined_id_index(op as u16), Some(Some(1))) {
                    continue;
                }
                let (ty, res) = (iw[1], iw[2]);
                if meta.other_dec.contains(&res) {
                    continue;
                }

                // 1. sext64 shift-truncate collapse:
                //    shr_l(u32(shl(or(u64(lo), shl(u64(hi), 32)), k)), k) -> lo & ((1 << (32 - k)) - 1)
                if op == OP_SHR_L
                    && iw.len() == 5
                    && meta.int_width.get(&ty) == Some(&32)
                    && let Some(&(_, k)) = meta.const_int.get(&iw[4])
                    && (1..32).contains(&k)
                    && let Some(lo_id) = match_u32_shl_u64(iw[3], k, &def_map, &meta)
                {
                    let mask = (1u64 << (32 - k)) - 1;
                    if let Some(mask_id) =
                        meta.get_or_mint_int_const(ty, mask, &mut bound, &mut new_consts)
                    {
                        *iw = enc(OP_BITWISE_AND, &[ty, res, lo_id, mask_id]);
                        def_map.insert(res, iw.clone());
                        st.sext64_collapsed += 1;
                        continue;
                    }
                }

                // 2. Select(c, x, x) -> x; Select(!c, a, b) -> Select(c, b, a).
                if op == OP_SELECT && iw.len() == 6 {
                    let (cond, t_val, f_val) = (resolve(&alias, iw[3]), resolve(&alias, iw[4]), resolve(&alias, iw[5]));
                    if t_val == f_val {
                        alias.insert(res, t_val);
                        remove.insert((bi, ii));
                        st.alg_folds += 1;
                        continue;
                    }
                    if let Some(cd) = def_map.get(&cond)
                        && (cd[0] & 0xffff) == OP_LOGICAL_NOT
                        && cd.len() == 4
                    {
                        iw[3] = cd[3];
                        iw[4] = f_val;
                        iw[5] = t_val;
                        def_map.insert(res, iw.clone());
                        st.demorgan_folds += 1;
                        continue;
                    }
                }

                // 3. LogicalNot(LogicalNot(x)) -> x.
                if op == OP_LOGICAL_NOT
                    && iw.len() == 4
                    && let Some(inner) = def_map.get(&resolve(&alias, iw[3]))
                    && (inner[0] & 0xffff) == OP_LOGICAL_NOT
                    && inner.len() == 4
                {
                    alias.insert(res, resolve(&alias, inner[3]));
                    remove.insert((bi, ii));
                    st.demorgan_folds += 1;
                    continue;
                }

                // 4. Bitcast(T, Bitcast(U, x)) where type_of(x) == T -> x.
                if op == OP_BITCAST
                    && iw.len() == 4
                    && let Some(inner) = def_map.get(&resolve(&alias, iw[3]))
                    && (inner[0] & 0xffff) == OP_BITCAST
                    && inner.len() == 4
                    && meta.type_of.get(&inner[3]) == Some(&ty)
                {
                    alias.insert(res, resolve(&alias, inner[3]));
                    remove.insert((bi, ii));
                    st.alg_folds += 1;
                    continue;
                }

                // 5. Nested BitwiseAnd / BitwiseOr constant mask folding.
                if (op == OP_BITWISE_AND || op == OP_BITWISE_OR)
                    && iw.len() == 5
                    && let Some((x, c2_val)) = match_bin_const(iw[3], iw[4], &meta)
                    && let Some(inner) = def_map.get(&resolve(&alias, x))
                    && (inner[0] & 0xffff) == op
                    && inner.len() == 5
                    && inner[1] == ty
                    && let Some((base, c1_val)) = match_bin_const(inner[3], inner[4], &meta)
                {
                    let combined = if op == OP_BITWISE_AND {
                        c1_val & c2_val
                    } else {
                        c1_val | c2_val
                    };
                    if let Some(cid) =
                        meta.get_or_mint_int_const(ty, combined, &mut bound, &mut new_consts)
                    {
                        iw[3] = resolve(&alias, base);
                        iw[4] = cid;
                        def_map.insert(res, iw.clone());
                        st.alg_folds += 1;
                        continue;
                    }
                }

                // 6. Strictly ordered NMin/NMax idempotence & nesting collapse.
                if op == OP_EXT_INST
                    && iw.len() == 7
                    && iw[3] == meta.glsl_id
                    && (iw[4] == GLSL_NMIN || iw[4] == GLSL_NMAX)
                    && ty == meta.f32_ty
                {
                    let ext = iw[4];
                    let (a, b_arg) = (resolve(&alias, iw[5]), resolve(&alias, iw[6]));
                    if a == b_arg {
                        alias.insert(res, a);
                        remove.insert((bi, ii));
                        st.alg_folds += 1;
                        continue;
                    }
                    if let Some((inner_x, c2_id, c2_bits)) = match_f32_const_pair(a, b_arg, &meta)
                        && let Some(inner) = def_map.get(&inner_x)
                        && (inner[0] & 0xffff) == OP_EXT_INST
                        && inner.len() == 7
                        && inner[3] == meta.glsl_id
                        && inner[4] == ext
                        && inner[1] == ty
                        && let Some((base, c1_id, c1_bits)) =
                            match_f32_const_pair(inner[5], inner[6], &meta)
                        && let Some((f1, f2)) = is_ordered_non_zero_f32(c1_bits, c2_bits)
                    {
                        let pick = if ext == GLSL_NMAX {
                            if f1 >= f2 { c1_id } else { c2_id }
                        } else if f1 <= f2 {
                            c1_id
                        } else {
                            c2_id
                        };
                        iw[5] = resolve(&alias, base);
                        iw[6] = pick;
                        def_map.insert(res, iw.clone());
                        st.alg_folds += 1;
                    }
                }
            }
        }

        // Sub-pass C: Dominator-tree De Morgan reuse.
        st.demorgan_folds += demorgan_dom(&mut fd.blocks, &cfg, &meta, &mut alias, &mut remove);

        if st.any() {
            for (bi, b) in fd.blocks.iter_mut().enumerate() {
                let mut ii = 0usize;
                b.insts.retain(|_| {
                    let keep = !remove.contains(&(bi, ii));
                    ii += 1;
                    keep
                });
                if !alias.is_empty() {
                    for iw in &mut b.insts {
                        let op = iw[0] & 0xffff;
                        rewrite_values(op, &mut iw[1..], |id| resolve(&alias, id));
                    }
                }
            }
            total.sext64_collapsed += st.sext64_collapsed;
            total.alg_folds += st.alg_folds;
            total.demorgan_folds += st.demorgan_folds;
            total.fn_var_fwd += st.fn_var_fwd;
            fn_out.insert((fstart, fend), serialize_fn(fd));
        }
    }

    if !total.any() {
        return None;
    }
    let out = rebuild_module(&w, &insts, meta.last_const_or_type, bound, &new_consts, &fn_out);
    (out != bytes).then_some((out, total))
}

fn match_bin_const(a: u32, b: u32, meta: &ModMeta) -> Option<(u32, u64)> {
    if let Some(&(_, v)) = meta.const_int.get(&b) {
        return Some((a, v));
    }
    if let Some(&(_, v)) = meta.const_int.get(&a) {
        return Some((b, v));
    }
    None
}

fn match_f32_const_pair(a: u32, b: u32, meta: &ModMeta) -> Option<(u32, u32, u32)> {
    if let Some(&bits) = meta.const_f32.get(&b) {
        return Some((a, b, bits));
    }
    if let Some(&bits) = meta.const_f32.get(&a) {
        return Some((b, a, bits));
    }
    None
}

/// Matches `u32(shl(or(u64(lo), shl(u64(hi), 32)), k))` (with `lo` / `hi` in either order)
/// and returns `lo` when `lo` has the same 32-bit integer type as the consumer.
fn match_u32_shl_u64(id: u32, k: u64, def_map: &HashMap<u32, Vec<u32>>, meta: &ModMeta) -> Option<u32> {
    let uconv = def_map.get(&id)?;
    if (uconv[0] & 0xffff) != OP_UCONVERT || uconv.len() != 4 {
        return None;
    }
    let shl = def_map.get(&uconv[3])?;
    if (shl[0] & 0xffff) != OP_SHL || shl.len() != 5 {
        return None;
    }
    if meta.const_int.get(&shl[4]).map(|&(_, v)| v) != Some(k) {
        return None;
    }
    let or_inst = def_map.get(&shl[3])?;
    if (or_inst[0] & 0xffff) != OP_BITWISE_OR || or_inst.len() != 5 {
        return None;
    }
    let (lhs, rhs) = (or_inst[3], or_inst[4]);
    for (lo_cand, hi_cand) in [(lhs, rhs), (rhs, lhs)] {
        let Some(lo_u) = def_map.get(&lo_cand) else { continue };
        let Some(hi_shl) = def_map.get(&hi_cand) else { continue };
        if (lo_u[0] & 0xffff) == OP_UCONVERT
            && lo_u.len() == 4
            && meta.type_of.get(&lo_u[3]) == Some(&uconv[1])
            && (hi_shl[0] & 0xffff) == OP_SHL
            && hi_shl.len() == 5
            && meta.const_int.get(&hi_shl[4]).map(|&(_, v)| v) == Some(32)
        {
            return Some(lo_u[3]);
        }
    }
    None
}

/// Dominator-tree De Morgan reuse:
/// - `FUnordGe(a, b)` -> `!FOrdLt(a, b)` when `FOrdLt(a, b)` (or flipped `FOrdGt(b, a)`) dominates.
/// - `!a && !b` -> `!(a || b)` when `a || b` dominates; `!a || !b` -> `!(a && b)` when `a && b` dominates.
fn demorgan_dom(
    blocks: &mut [Block],
    cfg: &Cfg,
    meta: &ModMeta,
    alias: &mut HashMap<u32, u32>,
    remove: &mut HashSet<(usize, usize)>,
) -> usize {
    let mut ord_tbl: HashMap<(u32, u32, u32), u32> = HashMap::default();
    let mut logic_tbl: HashMap<(u32, u32, u32), u32> = HashMap::default();
    let mut not_src: HashMap<u32, u32> = HashMap::default();
    let mut count = 0usize;

    type Undo = (Vec<(u32, u32, u32)>, Vec<(u32, u32, u32)>);
    let mut stack: Vec<(usize, Option<Undo>)> = vec![(0, None)];
    while let Some((bi, undo)) = stack.pop() {
        if let Some((ord_u, log_u)) = undo {
            for k in ord_u {
                ord_tbl.remove(&k);
            }
            for k in log_u {
                logic_tbl.remove(&k);
            }
            continue;
        }
        if !cfg.reachable[bi] {
            continue;
        }
        let mut ord_u = Vec::new();
        let mut log_u = Vec::new();
        for (ii, iw) in blocks[bi].insts.iter_mut().enumerate() {
            if remove.contains(&(bi, ii)) {
                continue;
            }
            let op = iw[0] & 0xffff;
            if iw.len() < 4 || meta.other_dec.contains(&iw[2]) {
                continue;
            }
            let (ty, res) = (iw[1], iw[2]);
            if op == OP_LOGICAL_NOT && iw.len() == 4 {
                not_src.insert(res, resolve(alias, iw[3]));
                continue;
            }
            if matches!(op, OP_FORD_LT | OP_FORD_LE | OP_FORD_GT | OP_FORD_GE) && iw.len() == 5 {
                let (a, b) = (resolve(alias, iw[3]), resolve(alias, iw[4]));
                for key in [(op, a, b), (flipped_ord(op), b, a)] {
                    if let std::collections::hash_map::Entry::Vacant(e) = ord_tbl.entry(key) {
                        e.insert(res);
                        ord_u.push(key);
                    }
                }
                continue;
            }
            if let Some((ord_op, _)) = unord_complement(op)
                && iw.len() == 5
                && ty == meta.bool_ty
            {
                let (a, b) = (resolve(alias, iw[3]), resolve(alias, iw[4]));
                if let Some(&ord_id) = ord_tbl.get(&(ord_op, a, b)) {
                    *iw = enc(OP_LOGICAL_NOT, &[ty, res, ord_id]);
                    not_src.insert(res, ord_id);
                    count += 1;
                    continue;
                }
            }
            if (op == OP_LOGICAL_AND || op == OP_LOGICAL_OR) && iw.len() == 5 && ty == meta.bool_ty {
                let (a, b) = (resolve(alias, iw[3]), resolve(alias, iw[4]));
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                let key = (op, lo, hi);
                if let std::collections::hash_map::Entry::Vacant(e) = logic_tbl.entry(key) {
                    e.insert(res);
                    log_u.push(key);
                }
                if let (Some(&na), Some(&nb)) = (not_src.get(&a), not_src.get(&b)) {
                    let dual = if op == OP_LOGICAL_AND { OP_LOGICAL_OR } else { OP_LOGICAL_AND };
                    let (dlo, dhi) = if na <= nb { (na, nb) } else { (nb, na) };
                    if let Some(&dual_id) = logic_tbl.get(&(dual, dlo, dhi)) {
                        *iw = enc(OP_LOGICAL_NOT, &[ty, res, dual_id]);
                        not_src.insert(res, dual_id);
                        count += 1;
                    }
                }
            }
        }
        stack.push((bi, Some((ord_u, log_u))));
        for &c in cfg.children[bi].iter().rev() {
            if cfg.reachable[c] {
                stack.push((c, None));
            }
        }
    }
    count
}

/// Forwards every non-escaped `Function` variable that has exactly one non-volatile
/// `OpStore` whose value dominates the store, replacing all dominated loads and removing
/// the store/variable when all loads are eliminated.
fn forward_single_store_fn_vars(
    blocks: &mut [Block],
    cfg: &Cfg,
    fn_vars: &HashSet<u32>,
    meta: &ModMeta,
) -> usize {
    if fn_vars.is_empty() {
        return 0;
    }
    let mut escaped: HashSet<u32> = HashSet::default();
    let mut stores: HashMap<u32, Vec<(usize, usize, u32, u32)>> = HashMap::default();
    type LoadSite = (usize, usize, u32, u32, u32);
    let mut loads: HashMap<u32, Vec<LoadSite>> = HashMap::default();
    let mut def_block: HashMap<u32, usize> = HashMap::default();

    for (bi, b) in blocks.iter().enumerate() {
        for (ii, iw) in b.insts.iter().enumerate() {
            let (op, o) = (iw[0] & 0xffff, &iw[1..]);
            if o.len() >= 2 && matches!(defined_id_index(op as u16), Some(Some(1))) {
                def_block.insert(o[1], bi);
            }
            if op == OP_VARIABLE && o.len() >= 3 && fn_vars.contains(&o[1]) {
                // Skip variables with an initializer operand.
                if o.len() >= 4 {
                    escaped.insert(o[1]);
                }
                continue;
            }
            if op == OP_STORE && o.len() >= 2 && fn_vars.contains(&o[0]) {
                let mem_ops = if o.len() >= 3 { o[2] } else { 0 };
                stores.entry(o[0]).or_default().push((bi, ii, o[1], mem_ops));
                if fn_vars.contains(&o[1]) {
                    escaped.insert(o[1]);
                }
                continue;
            }
            if op == OP_LOAD && o.len() >= 3 && fn_vars.contains(&o[2]) {
                let mem_ops = if o.len() >= 4 { o[3] } else { 0 };
                loads.entry(o[2]).or_default().push((bi, ii, o[0], o[1], mem_ops));
                continue;
            }
            for &id in o {
                if fn_vars.contains(&id) {
                    escaped.insert(id);
                }
            }
        }
    }

    let mut alias: HashMap<u32, u32> = HashMap::default();
    let mut remove: HashSet<(usize, usize)> = HashSet::default();
    let mut count = 0usize;

    for &var in fn_vars {
        if escaped.contains(&var) {
            continue;
        }
        let Some(sts) = stores.get(&var) else { continue };
        if sts.len() != 1 {
            continue;
        }
        let (st_bi, st_ii, val, st_mem) = sts[0];
        if !cfg.reachable[st_bi] || (st_mem & MEM_OP_VOLATILE) != 0 {
            continue;
        }
        if meta.opaque_tys.contains(&meta.type_of.get(&val).copied().unwrap_or(0)) {
            continue;
        }
        let val_ok = match def_block.get(&val) {
            Some(&db) => db != st_bi && cfg.iv.contains(db, st_bi) || (db == st_bi),
            None => true,
        };
        if !val_ok {
            continue;
        }
        let Some(lds) = loads.get(&var) else {
            remove.insert((st_bi, st_ii));
            count += 1;
            continue;
        };
        let mut all_replaced = true;
        for &(ld_bi, ld_ii, ld_ty, ld_res, ld_mem) in lds {
            if !cfg.reachable[ld_bi] {
                continue;
            }
            if (ld_mem & MEM_OP_VOLATILE) != 0
                || meta.other_dec.contains(&ld_res)
                || meta.type_of.get(&val).is_some_and(|&vt| vt != ld_ty)
            {
                all_replaced = false;
                continue;
            }
            let dom = (ld_bi == st_bi && ld_ii > st_ii)
                || (ld_bi != st_bi && cfg.iv.contains(st_bi, ld_bi));
            if dom {
                alias.insert(ld_res, val);
                remove.insert((ld_bi, ld_ii));
                count += 1;
            } else {
                all_replaced = false;
            }
        }
        if all_replaced {
            remove.insert((st_bi, st_ii));
        }
    }

    if count > 0 {
        for (bi, b) in blocks.iter_mut().enumerate() {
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
    count
}
