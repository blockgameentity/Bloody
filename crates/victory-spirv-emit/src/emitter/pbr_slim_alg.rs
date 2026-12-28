//! Exact, zero-pressure-cost algebraic and bit/float simplifications for
//! [`super::pbr_slim`] (`VICTORY_PBR_SLIM=1`).
//!
//! Every rule is bit-exact on all inputs (including IEEE-754 `NaN`, `±Inf`, `-0.0`,
//! and `u32` wraparound) and skips decorated result IDs.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    GLSL_FABS, OP_BITCAST, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID, OP_DECORATE_STRING,
    OP_EXT_INST, OP_FNEGATE, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_SELECT, def_id, encode,
    find_functions, ops_of, rewrite_values, scan_meta, to_bytes, to_words,
};

const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_FLOAT: u32 = Op::TypeFloat as u32;
const OP_TYPE_VECTOR: u32 = Op::TypeVector as u32;
const OP_CONSTANT_TRUE: u32 = Op::ConstantTrue as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_COMPOSITE_CONSTRUCT: u32 = Op::CompositeConstruct as u32;
const OP_COMPOSITE_EXTRACT: u32 = Op::CompositeExtract as u32;
const OP_LOGICAL_NOT: u32 = Op::LogicalNot as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_IMUL: u32 = Op::IMul as u32;
const OP_UMUL_EXT: u32 = Op::UMulExtended as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_BFE_U: u32 = Op::BitFieldUExtract as u32;
const OP_LABEL: u32 = Op::Label as u32;
const OP_FORD_EQ: u32 = Op::FOrdEqual as u32;
const OP_FORD_LT: u32 = Op::FOrdLessThan as u32;
const OP_FORD_LTE: u32 = Op::FOrdLessThanEqual as u32;
const OP_FORD_GT: u32 = Op::FOrdGreaterThan as u32;
const OP_FORD_GTE: u32 = Op::FOrdGreaterThanEqual as u32;
const GLSL_FMA: u32 = 50;
const GLSL_UNPACK_HALF2X16: u32 = 62;
const GROUPS: std::ops::RangeInclusive<u32> = 73..=75;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AlgStats {
    pub(crate) zero_vec: usize,
    pub(crate) bitcast: usize,
    pub(crate) unpack_half: usize,
    pub(crate) align_add: usize,
    pub(crate) imul_umul: usize,
    pub(crate) float_id: usize,
    pub(crate) bool_sel: usize,
}

impl AlgStats {
    pub(crate) fn any(self) -> bool {
        self.zero_vec + self.bitcast + self.unpack_half + self.align_add
            + self.imul_umul + self.float_id + self.bool_sel > 0
    }
}

#[derive(Clone)]
struct DefInfo {
    op: u32,
    ty: u32,
    ops: Vec<u32>,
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

/// Returns `Some(new_bytes)` and stats if any exact algebraic rule fired.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, AlgStats)> {
    let (mut w, insts) = to_words(bytes)?;
    if insts.iter().any(|i| GROUPS.contains(&i.op)) {
        return None;
    }
    let meta = scan_meta(&w, &insts);
    if meta.bool_ty == 0 || meta.first_fn_inst >= insts.len() {
        return None;
    }
    let (mut f32_ty, mut u32_ty, mut i32_ty, mut true_id) = (0u32, 0u32, 0u32, 0u32);
    let mut vec_elem: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut const_zero: HashSet<u32> = HashSet::new();
    let mut const_null: HashMap<u32, u32> = HashMap::new();
    let mut const_f32: HashMap<u32, u32> = HashMap::new();
    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    let mut type_of: HashMap<u32, u32> = HashMap::new();
    let mut decorated: HashSet<u32> = HashSet::new();

    for &i in &insts[..meta.first_fn_inst] {
        let o = ops_of(&w, i);
        match i.op {
            OP_TYPE_FLOAT if o.len() == 2 && o[1] == 32 => f32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 0 => u32_ty = o[0],
            OP_TYPE_INT if o.len() == 3 && o[1] == 32 && o[2] == 1 => i32_ty = o[0],
            OP_TYPE_VECTOR if o.len() == 3 => {
                vec_elem.insert(o[0], (o[1], o[2]));
            }
            OP_CONSTANT_TRUE if o.len() == 2 && o[0] == meta.bool_ty => true_id = o[1],
            OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                decorated.insert(o[0]);
            }
            OP_CONSTANT_NULL if o.len() == 2 => {
                const_null.insert(o[0], o[1]);
                const_zero.insert(o[1]);
                type_of.insert(o[1], o[0]);
            }
            OP_CONSTANT if o.len() == 3 => {
                type_of.insert(o[1], o[0]);
                if o[2] == 0 {
                    const_zero.insert(o[1]);
                }
            }
            _ => {}
        }
    }
    for &i in &insts[..meta.first_fn_inst] {
        let o = ops_of(&w, i);
        match i.op {
            OP_CONSTANT if o.len() == 3 && o[0] == f32_ty => {
                const_f32.insert(o[1], o[2]);
            }
            OP_CONSTANT_NULL if o.len() == 2 && o[0] == f32_ty => {
                const_f32.insert(o[1], 0);
            }
            OP_CONSTANT if o.len() == 3 && (o[0] == u32_ty || o[0] == i32_ty) => {
                const_u32.insert(o[1], o[2]);
            }
            OP_CONSTANT_NULL if o.len() == 2 && (o[0] == u32_ty || o[0] == i32_ty) => {
                const_u32.insert(o[1], 0);
            }
            _ => {}
        }
    }
    for &i in &insts[meta.first_fn_inst..] {
        if matches!(defined_id_index(i.op as u16), Some(Some(1))) {
            let o = ops_of(&w, i);
            if o.len() >= 2 {
                type_of.insert(o[1], o[0]);
            }
        }
    }

    let is_int32 = |ty: u32| (u32_ty != 0 && ty == u32_ty) || (i32_ty != 0 && ty == i32_ty);
    let mut bound = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut drop_inst: HashSet<usize> = HashSet::new();
    let mut replaced: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut insert_after: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut stats = AlgStats::default();
    let mut false_id = meta.false_id;
    let ensure_bool = |v: bool, true_id: &mut u32, false_id: &mut u32, bound: &mut u32, new_consts: &mut Vec<Vec<u32>>| -> u32 {
        if v {
            if *true_id == 0 {
                *true_id = *bound;
                *bound += 1;
                new_consts.push(encode(OP_CONSTANT_TRUE, &[meta.bool_ty, *true_id]));
            }
            *true_id
        } else {
            if *false_id == 0 {
                *false_id = *bound;
                *bound += 1;
                new_consts.push(encode(Op::ConstantFalse as u32, &[meta.bool_ty, *false_id]));
            }
            *false_id
        }
    };

    for (fstart, fend) in find_functions(&insts) {
        let mut defs: HashMap<u32, DefInfo> = HashMap::new();
        let mut users: HashMap<u32, Vec<usize>> = HashMap::new();
        for (k, &i) in insts.iter().enumerate().take(fend).skip(fstart + 1) {
            let o = ops_of(&w, i);
            if matches!(defined_id_index(i.op as u16), Some(Some(1))) && o.len() >= 2 {
                defs.insert(o[1], DefInfo { op: i.op, ty: o[0], ops: o[2..].to_vec() });
            }
            let mut tmp = o.to_vec();
            let _ = rewrite_values(i.op, &mut tmp, |id| {
                users.entry(id).or_default().push(k);
                id
            });
        }

        // Split function into basic block ranges for local exact rewrites.
        let mut blk_starts = Vec::new();
        for (k, &i) in insts.iter().enumerate().take(fend).skip(fstart + 1) {
            if i.op == OP_LABEL {
                blk_starts.push(k);
            }
        }
        blk_starts.push(fend);

        for win in blk_starts.windows(2) {
            let (bs, be) = (win[0] + 1, win[1]);
            // Track UnpackHalf2x16(src) and UMulExtended((a,b)) inside this block.
            let mut block_unpack: HashMap<u32, u32> = HashMap::new();
            let mut block_umul: HashMap<(u32, u32), (usize, u32)> = HashMap::new();
            let mut block_and_align: HashMap<(u32, u32), u32> = HashMap::new();
            for idx in bs..be {
                let (i, o) = (insts[idx], ops_of(&w, insts[idx]));
                if i.op == OP_UMUL_EXT && o.len() == 4 {
                    let (a, b) = (resolve(&alias, o[2]), resolve(&alias, o[3]));
                    let key = if a <= b { (a, b) } else { (b, a) };
                    block_umul.entry(key).or_insert((idx, o[1]));
                }
            }

            for idx in bs..be {
                if drop_inst.contains(&idx) || replaced.contains_key(&idx) {
                    continue;
                }
                let (i, o) = (insts[idx], ops_of(&w, insts[idx]));
                let Some(res) = def_id(&w, i) else { continue };
                if decorated.contains(&res) {
                    continue;
                }
                let rty = o[0];

                // 1. All-zero OpCompositeConstruct -> OpConstantNull.
                if i.op == OP_COMPOSITE_CONSTRUCT
                    && let Some(&(ety, len)) = vec_elem.get(&rty)
                    && o.len() == 2 + len as usize
                    && (ety == f32_ty || is_int32(ety))
                    && o[2..].iter().all(|&c| const_zero.contains(&resolve(&alias, c)))
                {
                    let nid = *const_null.entry(rty).or_insert_with(|| {
                        let id = bound;
                        bound += 1;
                        new_consts.push(encode(OP_CONSTANT_NULL, &[rty, id]));
                        id
                    });
                    alias.insert(res, nid);
                    drop_inst.insert(idx);
                    stats.zero_vec += 1;
                    continue;
                }

                // 2. OpBitcast identity / roundtrip.
                if i.op == OP_BITCAST && o.len() == 3 {
                    let src = resolve(&alias, o[2]);
                    if type_of.get(&src).copied() == Some(rty) {
                        alias.insert(res, src);
                        drop_inst.insert(idx);
                        stats.bitcast += 1;
                        continue;
                    }
                    if let Some(d) = defs.get(&src)
                        && d.op == OP_BITCAST
                        && d.ops.len() == 1
                    {
                        let orig = resolve(&alias, d.ops[0]);
                        if type_of.get(&orig).copied() == Some(rty) {
                            alias.insert(res, orig);
                            drop_inst.insert(idx);
                            stats.bitcast += 1;
                            continue;
                        }
                    }
                }

                // 3. OpIMul(a, b) with same-block OpUMulExtended(a, b) -> Extract(umul, 0).
                if i.op == OP_IMUL && o.len() == 4 && is_int32(rty) {
                    let (a, b) = (resolve(&alias, o[2]), resolve(&alias, o[3]));
                    let key = if a <= b { (a, b) } else { (b, a) };
                    if let Some(&(uidx, umul_id)) = block_umul.get(&key) {
                        let users_before = uidx > idx
                            && users.get(&res).is_some_and(|us| us.iter().any(|&u| u <= uidx));
                        if !users_before && u32_ty != 0 {
                            let emit_extract = |words: &mut Vec<u32>, bound: &mut u32| {
                                if rty == u32_ty {
                                    words.extend(encode(OP_COMPOSITE_EXTRACT, &[u32_ty, res, umul_id, 0]));
                                } else {
                                    let lo = *bound;
                                    *bound += 1;
                                    words.extend(encode(OP_COMPOSITE_EXTRACT, &[u32_ty, lo, umul_id, 0]));
                                    words.extend(encode(OP_BITCAST, &[rty, res, lo]));
                                }
                            };
                            let mut words = Vec::new();
                            emit_extract(&mut words, &mut bound);
                            if uidx < idx {
                                replaced.insert(idx, words);
                            } else {
                                drop_inst.insert(idx);
                                insert_after.entry(uidx).or_default().extend(words);
                            }
                            stats.imul_umul += 1;
                            continue;
                        }
                    }
                }

                // 4. UnpackHalf2x16(BFE(x,16,16) | LShr(x,16)).x -> UnpackHalf2x16(x).y
                //    when UnpackHalf2x16(x) already exists in this block.
                if i.op == OP_EXT_INST && o.len() == 5 && o[2] == meta.glsl_id && o[3] == GLSL_UNPACK_HALF2X16 {
                    let src = resolve(&alias, o[4]);
                    let hi_of = defs.get(&src).and_then(|d| {
                        if d.op == OP_BFE_U && d.ops.len() == 3
                            && const_u32.get(&d.ops[1]) == Some(&16)
                            && const_u32.get(&d.ops[2]) == Some(&16)
                        {
                            Some(resolve(&alias, d.ops[0]))
                        } else if d.op == OP_SHR_L && d.ops.len() == 2
                            && const_u32.get(&d.ops[1]) == Some(&16)
                        {
                            Some(resolve(&alias, d.ops[0]))
                        } else {
                            None
                        }
                    });
                    if let Some(base) = hi_of
                        && let Some(&prev_v2) = block_unpack.get(&base)
                        && let Some(us) = users.get(&res)
                        && us.iter().all(|&u| {
                            let ui = insts[u];
                            let uo = ops_of(&w, ui);
                            ui.op == OP_COMPOSITE_EXTRACT && uo.len() == 4 && uo[2] == res && uo[3] == 0
                        })
                    {
                        for &u in us {
                            let uo = ops_of(&w, insts[u]);
                            replaced.insert(u, encode(OP_COMPOSITE_EXTRACT, &[uo[0], uo[1], prev_v2, 1]));
                        }
                        drop_inst.insert(idx);
                        stats.unpack_half += 1;
                        continue;
                    }
                    block_unpack.entry(src).or_insert(res);
                }

                // 5. (x + c) & align_mask -> (x & align_mask) + c (exact mod 2^32)
                //    when (x & align_mask) already exists in this block.
                if i.op == OP_BITWISE_AND && o.len() == 4 && is_int32(rty) {
                    let (a, b) = (resolve(&alias, o[2]), resolve(&alias, o[3]));
                    let pair = match (const_u32.get(&a), const_u32.get(&b)) {
                        (None, Some(&m)) => Some((a, b, m)),
                        (Some(&m), None) => Some((b, a, m)),
                        _ => None,
                    };
                    if let Some((arg, mask_id, mask)) = pair {
                        let low = !mask;
                        if low != 0 && low != u32::MAX && low.wrapping_add(1).is_power_of_two() {
                            block_and_align.entry((arg, mask)).or_insert(res);
                            if let Some(ad) = defs.get(&arg)
                                && ad.op == OP_IADD
                                && ad.ops.len() == 2
                                && ad.ty == rty
                            {
                                let (x, y) = (resolve(&alias, ad.ops[0]), resolve(&alias, ad.ops[1]));
                                let add_pair = match (const_u32.get(&x), const_u32.get(&y)) {
                                    (None, Some(&c)) => Some((x, y, c)),
                                    (Some(&c), None) => Some((y, x, c)),
                                    _ => None,
                                };
                                if let Some((base, cid, c)) = add_pair
                                    && (c & low) == 0
                                    && let Some(&aligned) = block_and_align.get(&(base, mask))
                                {
                                    let _ = mask_id;
                                    replaced.insert(idx, encode(OP_IADD, &[rty, res, aligned, cid]));
                                    stats.align_add += 1;
                                    continue;
                                }
                            }
                        }
                    }
                }

                // 6. Float algebraic identities: FAbs(FAbs|FNeg), FNeg(FNeg), Fma(-a,-b,c).
                if i.op == OP_EXT_INST && o.len() == 5 && o[2] == meta.glsl_id && o[3] == GLSL_FABS {
                    let s = resolve(&alias, o[4]);
                    if let Some(sd) = defs.get(&s) {
                        if sd.op == OP_EXT_INST && sd.ops.len() == 3 && sd.ops[0] == meta.glsl_id && sd.ops[1] == GLSL_FABS {
                            alias.insert(res, s);
                            drop_inst.insert(idx);
                            stats.float_id += 1;
                            continue;
                        }
                        if sd.op == OP_FNEGATE && sd.ops.len() == 1 {
                            replaced.insert(idx, encode(OP_EXT_INST, &[rty, res, meta.glsl_id, GLSL_FABS, resolve(&alias, sd.ops[0])]));
                            stats.float_id += 1;
                            continue;
                        }
                    }
                }
                if i.op == OP_FNEGATE && o.len() == 3 {
                    let s = resolve(&alias, o[2]);
                    if let Some(sd) = defs.get(&s)
                        && sd.op == OP_FNEGATE
                        && sd.ops.len() == 1
                        && type_of.get(&resolve(&alias, sd.ops[0])).copied() == Some(rty)
                    {
                        alias.insert(res, resolve(&alias, sd.ops[0]));
                        drop_inst.insert(idx);
                        stats.float_id += 1;
                        continue;
                    }
                }
                if i.op == OP_EXT_INST && o.len() == 7 && o[2] == meta.glsl_id && o[3] == GLSL_FMA {
                    let (a, b, c) = (resolve(&alias, o[4]), resolve(&alias, o[5]), resolve(&alias, o[6]));
                    if let (Some(da), Some(db)) = (defs.get(&a), defs.get(&b))
                        && da.op == OP_FNEGATE && da.ops.len() == 1
                        && db.op == OP_FNEGATE && db.ops.len() == 1
                    {
                        replaced.insert(idx, encode(OP_EXT_INST, &[rty, res, meta.glsl_id, GLSL_FMA, resolve(&alias, da.ops[0]), resolve(&alias, db.ops[0]), c]));
                        stats.float_id += 1;
                        continue;
                    }
                }

                // 7. Constant float comparisons and bool/select identities.
                if matches!(i.op, OP_FORD_EQ | OP_FORD_LT | OP_FORD_LTE | OP_FORD_GT | OP_FORD_GTE) && o.len() == 4 && rty == meta.bool_ty {
                    if let (Some(&ab), Some(&bb)) = (const_f32.get(&resolve(&alias, o[2])), const_f32.get(&resolve(&alias, o[3]))) {
                        let (a, b) = (f32::from_bits(ab), f32::from_bits(bb));
                        let v = match i.op {
                            OP_FORD_EQ => a == b,
                            OP_FORD_LT => a < b,
                            OP_FORD_LTE => a <= b,
                            OP_FORD_GT => a > b,
                            _ => a >= b,
                        };
                        alias.insert(res, ensure_bool(v, &mut true_id, &mut false_id, &mut bound, &mut new_consts));
                        drop_inst.insert(idx);
                        stats.bool_sel += 1;
                        continue;
                    }
                }
                if i.op == OP_LOGICAL_NOT && o.len() == 3 {
                    let s = resolve(&alias, o[2]);
                    if s == true_id && true_id != 0 {
                        alias.insert(res, ensure_bool(false, &mut true_id, &mut false_id, &mut bound, &mut new_consts));
                        drop_inst.insert(idx);
                        stats.bool_sel += 1;
                        continue;
                    }
                    if s == false_id && false_id != 0 {
                        alias.insert(res, ensure_bool(true, &mut true_id, &mut false_id, &mut bound, &mut new_consts));
                        drop_inst.insert(idx);
                        stats.bool_sel += 1;
                        continue;
                    }
                    if let Some(sd) = defs.get(&s) && sd.op == OP_LOGICAL_NOT && sd.ops.len() == 1 {
                        alias.insert(res, resolve(&alias, sd.ops[0]));
                        drop_inst.insert(idx);
                        stats.bool_sel += 1;
                        continue;
                    }
                }
                if i.op == OP_LOGICAL_OR && o.len() == 4 {
                    let (a, b) = (resolve(&alias, o[2]), resolve(&alias, o[3]));
                    let to = if a == true_id || b == true_id {
                        (true_id != 0).then_some(true_id)
                    } else if a == false_id && false_id != 0 {
                        Some(b)
                    } else if b == false_id && false_id != 0 {
                        Some(a)
                    } else if a == b {
                        Some(a)
                    } else {
                        None
                    };
                    if let Some(t) = to {
                        alias.insert(res, t);
                        drop_inst.insert(idx);
                        stats.bool_sel += 1;
                        continue;
                    }
                }
                if i.op == OP_LOGICAL_AND && o.len() == 4 {
                    let (a, b) = (resolve(&alias, o[2]), resolve(&alias, o[3]));
                    let to = if a == false_id || b == false_id {
                        (false_id != 0).then_some(false_id)
                    } else if a == true_id && true_id != 0 {
                        Some(b)
                    } else if b == true_id && true_id != 0 {
                        Some(a)
                    } else if a == b {
                        Some(a)
                    } else {
                        None
                    };
                    if let Some(t) = to {
                        alias.insert(res, t);
                        drop_inst.insert(idx);
                        stats.bool_sel += 1;
                        continue;
                    }
                }
                if i.op == OP_SELECT && o.len() == 5 {
                    let (c, t, f) = (resolve(&alias, o[2]), resolve(&alias, o[3]), resolve(&alias, o[4]));
                    let to = if t == f {
                        Some(t)
                    } else if c == true_id && true_id != 0 {
                        Some(t)
                    } else if c == false_id && false_id != 0 {
                        Some(f)
                    } else {
                        None
                    };
                    if let Some(target) = to {
                        alias.insert(res, target);
                        drop_inst.insert(idx);
                        stats.bool_sel += 1;
                        continue;
                    }
                }
            }
        }
    }

    if !stats.any() {
        return None;
    }
    if !alias.is_empty() {
        for &i in &insts[meta.first_fn_inst..] {
            rewrite_values(i.op, &mut w[i.at + 1..i.at + i.len], |id| resolve(&alias, id));
        }
    }
    let mut out = Vec::with_capacity(w.len() + new_consts.len() * 4);
    out.extend_from_slice(&w[..5]);
    out[3] = bound;
    for (idx, &i) in insts.iter().enumerate() {
        if idx == meta.first_fn_inst {
            for c in &new_consts {
                out.extend_from_slice(c);
            }
        }
        if let Some(words) = replaced.get(&idx) {
            out.extend_from_slice(words);
        } else if !drop_inst.contains(&idx) {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
        if let Some(extra) = insert_after.get(&idx) {
            out.extend_from_slice(extra);
        }
    }
    Some((to_bytes(&out), stats))
}
