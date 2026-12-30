//! Strictly sound, `NoContraction`-safe algebraic, IEEE-754 `no_subnorm`
//! `FLT_MIN` lowering, non-negativity, and pressure-gated dominator-tree GVN
//! for `VICTORY_PROBES_SLIM=1`.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;

use super::super::guard_spv::{OP_EXT_INST, encode, find_functions, to_words};
use super::fold::try_fold_identity;
use super::peep::PeepState;
use super::ir::{
    FnCfg, GLSL_CEIL, GLSL_FABS, GLSL_FLOOR, GLSL_FMAX, GLSL_FMIN, GLSL_INVERSE_SQRT, GLSL_NMAX,
    GLSL_NMIN, GLSL_ROUND_EVEN, GLSL_SMAX, GLSL_SQRT, GLSL_TRUNC, GLSL_UMIN,
    GLSL_UNPACK_HALF_2X16, ModInfo, rebuild_module,
};
use super::ops::{
    apply_subst_to_fn, is_non_neg_float_producer, is_non_neg_int_producer, is_pure_gvn_op,
    subst_uses,
};

const FLT_MIN_BITS: u32 = 0x0080_0000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AlgStats {
    pub(super) flt_min_lower: usize,
    pub(super) fabs_elim: usize,
    pub(super) smax_nonneg: usize,
    pub(super) non_zero_umin: usize,
    pub(super) identities: usize,
    pub(super) gvn: usize,
    pub(super) umod_mul_sub: usize,
}

impl AlgStats {
    pub(super) fn any(self) -> bool {
        self.flt_min_lower > 0
            || self.fabs_elim > 0
            || self.smax_nonneg > 0
            || self.non_zero_umin > 0
            || self.identities > 0
            || self.gvn > 0
            || self.umod_mul_sub > 0
    }

    pub(super) fn add(&mut self, o: Self) {
        self.flt_min_lower += o.flt_min_lower;
        self.fabs_elim += o.fabs_elim;
        self.smax_nonneg += o.smax_nonneg;
        self.non_zero_umin += o.non_zero_umin;
        self.identities += o.identities;
        self.gvn += o.gvn;
        self.umod_mul_sub += o.umod_mul_sub;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GvnMode {
    Off,
    Local,
    Dom,
}

pub(super) fn run(bytes: &[u8], gvn_mode: GvnMode) -> Option<(Vec<u8>, AlgStats)> {
    let (w, insts) = to_words(bytes)?;
    let mut info = ModInfo::scan(&w, &insts);
    let mut bound = w[3];
    let fn_spans = find_functions(&insts);
    let mut replacements: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
    let mut extra_consts: Vec<Vec<u32>> = Vec::new();
    let mut total = AlgStats::default();

    for &(fs, fe) in &fn_spans {
        let Some(mut cfg) = FnCfg::parse(&w, &insts, fs, fe) else { continue };
        let st = optimize_fn(&mut cfg, &mut info, &mut bound, &mut extra_consts, gvn_mode);
        if st.any() {
            total.add(st);
            let mut body = Vec::new();
            cfg.rebuild(&mut body);
            replacements.insert(fs, body);
        }
    }
    if !total.any() {
        return None;
    }
    let out = rebuild_module(
        &w,
        &insts,
        bound,
        info.const_end_idx,
        &extra_consts,
        &replacements,
        &fn_spans,
    );
    Some((out, total))
}

fn bit_no_subnorm(bits: u32) -> bool {
    ((bits >> 23) & 0xFF) != 0 || (bits & 0x7F_FFFF) == 0
}

fn compute_strict_no_subnorm(cfg: &FnCfg, info: &ModInfo) -> HashSet<u32> {
    let mut ns: HashSet<u32> = HashSet::new();
    for (&id, &bits) in &info.const_f32 {
        if bit_no_subnorm(bits) {
            ns.insert(id);
        }
    }
    let mut unpack_half = HashSet::new();
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            if (inst[0] & 0xFFFF) == OP_EXT_INST
                && inst.len() >= 6
                && inst[3] == info.glsl_ext
                && inst[4] == GLSL_UNPACK_HALF_2X16
            {
                unpack_half.insert(inst[2]);
            }
        }
    }
    let mut changed = true;
    let mut rounds = 0;
    while changed && rounds < 12 {
        changed = false;
        rounds += 1;
        for blk in &cfg.blocks {
            for inst in &blk.insts {
                let op = inst[0] & 0xFFFF;
                if inst.len() < 3 || ns.contains(&inst[2]) {
                    continue;
                }
                let is_ns = match op {
                    _ if op == Op::ConvertUToF as u32 || op == Op::ConvertSToF as u32 => true,
                    OP_EXT_INST if inst.len() >= 6 && inst[3] == info.glsl_ext => match inst[4] {
                        GLSL_FLOOR | GLSL_CEIL | GLSL_TRUNC | GLSL_ROUND_EVEN | GLSL_SQRT
                        | GLSL_INVERSE_SQRT => true,
                        GLSL_FABS => ns.contains(&inst[5]),
                        GLSL_NMIN | GLSL_NMAX | GLSL_FMIN | GLSL_FMAX => {
                            inst.len() >= 7 && ns.contains(&inst[5]) && ns.contains(&inst[6])
                        }
                        _ => false,
                    },
                    _ if op == Op::FNegate as u32 && inst.len() == 4 => ns.contains(&inst[3]),
                    _ if op == Op::Select as u32 && inst.len() == 6 => {
                        ns.contains(&inst[4]) && ns.contains(&inst[5])
                    }
                    _ if op == Op::CompositeExtract as u32 && inst.len() == 5 => {
                        unpack_half.contains(&inst[3]) || ns.contains(&inst[3])
                    }
                    _ if op == Op::Phi as u32 && inst.len() >= 5 => {
                        (3..inst.len()).step_by(2).all(|k| ns.contains(&inst[k]))
                    }
                    _ if op == Op::Bitcast as u32 && inst.len() == 4 => {
                        info.const_u32.get(&inst[3]).is_some_and(|&c| bit_no_subnorm(c))
                    }
                    _ => false,
                };
                if is_ns && ns.insert(inst[2]) {
                    changed = true;
                }
            }
        }
    }
    ns
}

fn compute_non_zero_ints(cfg: &FnCfg, info: &ModInfo) -> HashSet<u32> {
    let mut eq_zero: HashMap<u32, u32> = HashMap::new();
    let mut nz: HashSet<u32> =
        info.const_u32.iter().filter(|&(_, &v)| v != 0).map(|(&id, _)| id).collect();
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            let op = inst[0] & 0xFFFF;
            if op == Op::IEqual as u32 && inst.len() == 5 {
                if info.const_u32.get(&inst[4]) == Some(&0) {
                    eq_zero.insert(inst[2], inst[3]);
                } else if info.const_u32.get(&inst[3]) == Some(&0) {
                    eq_zero.insert(inst[2], inst[4]);
                }
            } else if op == Op::Select as u32 && inst.len() == 6 {
                let (res, cond, tv, fv) = (inst[2], inst[3], inst[4], inst[5]);
                if (eq_zero.get(&cond).copied() == Some(fv) && nz.contains(&tv))
                    || (nz.contains(&tv) && nz.contains(&fv))
                {
                    nz.insert(res);
                }
            } else if op == OP_EXT_INST
                && inst.len() >= 7
                && inst[3] == info.glsl_ext
                && inst[4] == GLSL_UMIN
                && nz.contains(&inst[5])
                && nz.contains(&inst[6])
            {
                nz.insert(inst[2]);
            }
        }
    }
    nz
}

fn optimize_fn(
    cfg: &mut FnCfg,
    info: &mut ModInfo,
    bound: &mut u32,
    extra_consts: &mut Vec<Vec<u32>>,
    gvn_mode: GvnMode,
) -> AlgStats {
    let mut st = AlgStats::default();
    let mut non_neg_i: HashSet<u32> =
        info.const_u32.iter().filter(|&(_, &v)| (v as i32) >= 0).map(|(&id, _)| id).collect();
    let mut non_neg_f: HashSet<u32> = info
        .const_f32
        .iter()
        .filter(|&(_, &b)| (b & 0x8000_0000) == 0 && (b & 0x7F80_0000) != 0x7F80_0000)
        .map(|(&id, _)| id)
        .collect();
    let ns_ids = compute_strict_no_subnorm(cfg, info);
    let nz_ints = compute_non_zero_ints(cfg, info);

    for &b in &cfg.rpo {
        for inst in &cfg.blocks[b].insts {
            if inst.len() < 3 {
                continue;
            }
            let op = inst[0] & 0xFFFF;
            if is_non_neg_int_producer(op, inst, info, &non_neg_i) {
                non_neg_i.insert(inst[2]);
            }
            if is_non_neg_float_producer(op, inst, info, &non_neg_f) {
                non_neg_f.insert(inst[2]);
            }
        }
    }

    let mut ctx = WalkCtx {
        info,
        bound,
        extra_consts,
        gvn_mode,
        non_neg_i: &non_neg_i,
        non_neg_f: &non_neg_f,
        ns_ids: &ns_ids,
        nz_ints: &nz_ints,
        fabs_of: HashMap::new(),
        bitcast_of: HashMap::new(),
        val_ty: HashMap::new(),
        not_of: HashMap::new(),
        nmax_of: HashMap::new(),
        nmin_of: HashMap::new(),
        ctor_of: HashMap::new(),
        udiv_of: HashMap::new(),
        peep: PeepState::new(),
        dom_exprs: HashMap::new(),
        subst: HashMap::new(),
        f32_zero: None,
        st: &mut st,
    };
    dom_walk_alg(0, cfg, &mut ctx);
    let subst = std::mem::take(&mut ctx.subst);
    if !subst.is_empty() {
        apply_subst_to_fn(cfg, &subst);
    }
    st
}

struct WalkCtx<'a> {
    info: &'a mut ModInfo,
    bound: &'a mut u32,
    extra_consts: &'a mut Vec<Vec<u32>>,
    gvn_mode: GvnMode,
    non_neg_i: &'a HashSet<u32>,
    non_neg_f: &'a HashSet<u32>,
    ns_ids: &'a HashSet<u32>,
    nz_ints: &'a HashSet<u32>,
    fabs_of: HashMap<u32, u32>,
    bitcast_of: HashMap<u32, (u32, u32)>,
    val_ty: HashMap<u32, u32>,
    not_of: HashMap<u32, u32>,
    nmax_of: HashMap<u32, (u32, u32)>,
    nmin_of: HashMap<u32, (u32, u32)>,
    ctor_of: HashMap<u32, Vec<u32>>,
    udiv_of: HashMap<(u32, u32, u32), u32>,
    peep: PeepState,
    dom_exprs: HashMap<Vec<u32>, u32>,
    subst: HashMap<u32, u32>,
    f32_zero: Option<u32>,
    st: &'a mut AlgStats,
}

fn dom_walk_alg(b: usize, cfg: &mut FnCfg, ctx: &mut WalkCtx<'_>) {
    let mut added_gvn = Vec::new();
    let mut added_udiv = Vec::new();
    let mut kept = Vec::with_capacity(cfg.blocks[b].insts.len());

    for mut inst in std::mem::take(&mut cfg.blocks[b].insts) {
        if !ctx.subst.is_empty() {
            subst_uses(&mut inst, &ctx.subst);
        }
        let op = inst[0] & 0xFFFF;

        if (op == Op::FOrdLessThan as u32 || op == Op::FOrdGreaterThanEqual as u32)
            && inst.len() == 5
        {
            let (ty, res, a, c) = (inst[1], inst[2], inst[3], inst[4]);
            let is_lt = op == Op::FOrdLessThan as u32;
            let matched = if ctx.info.const_f32.get(&c) == Some(&FLT_MIN_BITS) {
                Some((a, is_lt))
            } else if ctx.info.const_f32.get(&a) == Some(&FLT_MIN_BITS) && !is_lt {
                Some((c, true))
            } else {
                None
            };
            if let Some((abs_arg, want_eq)) = matched
                && let Some(&x) = ctx.fabs_of.get(&abs_arg)
                && (ctx.info.ftz32 || ctx.ns_ids.contains(&x))
            {
                let z = match ctx.f32_zero {
                    Some(z) => z,
                    None => {
                        let Some(z) = ctx.info.get_or_add_f32_const(0, ctx.bound, ctx.extra_consts)
                        else {
                            kept.push(inst);
                            continue;
                        };
                        ctx.f32_zero = Some(z);
                        z
                    }
                };
                let new_op = if want_eq { Op::FOrdEqual as u32 } else { Op::FOrdNotEqual as u32 };
                inst = encode(new_op, &[ty, res, x, z]);
                ctx.st.flt_min_lower += 1;
            }
        }

        if op == OP_EXT_INST
            && inst.len() == 6
            && inst[3] == ctx.info.glsl_ext
            && inst[4] == GLSL_FABS
        {
            let (res, x) = (inst[2], inst[5]);
            if ctx.non_neg_f.contains(&x) || ctx.fabs_of.contains_key(&x) {
                ctx.subst.insert(res, x);
                ctx.st.fabs_elim += 1;
                continue;
            }
            ctx.fabs_of.insert(res, x);
        }

        if op == OP_EXT_INST
            && inst.len() == 7
            && inst[3] == ctx.info.glsl_ext
            && inst[4] == GLSL_SMAX
        {
            let (res, a, c) = (inst[2], inst[5], inst[6]);
            if ctx.info.const_u32.get(&c) == Some(&0) && ctx.non_neg_i.contains(&a) {
                ctx.subst.insert(res, a);
                ctx.st.smax_nonneg += 1;
                continue;
            }
            if ctx.info.const_u32.get(&a) == Some(&0) && ctx.non_neg_i.contains(&c) {
                ctx.subst.insert(res, c);
                ctx.st.smax_nonneg += 1;
                continue;
            }
        }

        if op == Op::ULessThan as u32
            && inst.len() == 5
            && ctx.info.const_u32.get(&inst[3]) == Some(&0)
            && ctx.nz_ints.contains(&inst[4])
            && let Some(c_true) = ctx.info.get_or_add_bool_const(true, ctx.bound, ctx.extra_consts)
        {
            ctx.subst.insert(inst[2], c_true);
            ctx.st.non_zero_umin += 1;
            continue;
        }

        if op == Op::UMod as u32
            && inst.len() == 5
            && ctx.info.is_scalar_int32_ty(inst[1])
            && let Some(&q) = ctx.udiv_of.get(&(inst[1], inst[3], inst[4]))
        {
            let (ty, res, a, b_val) = (inst[1], inst[2], inst[3], inst[4]);
            let mul_id = *ctx.bound;
            *ctx.bound += 1;
            kept.push(encode(Op::IMul as u32, &[ty, mul_id, q, b_val]));
            kept.push(encode(Op::ISub as u32, &[ty, res, a, mul_id]));
            ctx.st.umod_mul_sub += 1;
            continue;
        }
        if op == Op::UDiv as u32 && inst.len() == 5 && ctx.info.is_scalar_int32_ty(inst[1]) {
            let key = (inst[1], inst[3], inst[4]);
            if ctx.udiv_of.insert(key, inst[2]).is_none() {
                added_udiv.push(key);
            }
        }

        // Bit-exact non-constant `Bitcast(T, Bitcast(_, x)) -> x` round-trip fold.
        if op == Op::Bitcast as u32
            && inst.len() == 4
            && let Some(&(_, orig)) = ctx.bitcast_of.get(&inst[3])
            && ctx
                .val_ty
                .get(&orig)
                .or_else(|| ctx.info.ty_of_const.get(&orig))
                .copied()
                == Some(inst[1])
        {
            ctx.subst.insert(inst[2], orig);
            ctx.st.identities += 1;
            continue;
        }

        if let Some(dropped) = ctx.peep.try_rewrite(
            &mut inst,
            &mut kept,
            ctx.info,
            &ctx.not_of,
            &mut ctx.subst,
            ctx.bound,
            ctx.extra_consts,
        ) {
            ctx.st.identities += 1;
            if dropped {
                continue;
            }
        }

        if let Some(rep) = try_fold_identity(
            &inst,
            ctx.info,
            &ctx.bitcast_of,
            &ctx.not_of,
            &ctx.nmax_of,
            &ctx.nmin_of,
            &ctx.ctor_of,
            ctx.bound,
            ctx.extra_consts,
        ) {
            ctx.subst.insert(inst[2], rep);
            ctx.st.identities += 1;
            continue;
        }

        if inst.len() >= 3 {
            ctx.val_ty.insert(inst[2], inst[1]);
        }
        if inst.len() >= 4 {
            ctx.peep.record(inst[0] & 0xFFFF, &inst, ctx.info);
            match op {
                x if x == Op::Bitcast as u32 && inst.len() == 4 => {
                    ctx.bitcast_of.insert(inst[2], (inst[1], inst[3]));
                }
                x if x == Op::LogicalNot as u32 && inst.len() == 4 => {
                    ctx.not_of.insert(inst[2], inst[3]);
                }
                OP_EXT_INST if inst.len() == 7 && inst[3] == ctx.info.glsl_ext => {
                    if inst[4] == GLSL_NMAX {
                        ctx.nmax_of.insert(inst[2], (inst[5], inst[6]));
                    } else if inst[4] == GLSL_NMIN {
                        ctx.nmin_of.insert(inst[2], (inst[5], inst[6]));
                    }
                }
                x if x == Op::CompositeConstruct as u32 => {
                    ctx.ctor_of.insert(inst[2], inst[3..].to_vec());
                }
                _ => {}
            }
        }

        let cur_op = inst[0] & 0xFFFF;
        if ctx.gvn_mode != GvnMode::Off
            && inst.len() >= 4
            && is_pure_gvn_op(cur_op, ctx.info.glsl_ext, &inst)
        {
            let mut key = Vec::with_capacity(inst.len());
            key.push(cur_op);
            key.push(inst[1]);
            key.extend_from_slice(&inst[3..]);
            if key.len() == 4
                && (cur_op == Op::IAdd as u32
                    || cur_op == Op::IMul as u32
                    || cur_op == Op::BitwiseAnd as u32
                    || cur_op == Op::BitwiseOr as u32
                    || cur_op == Op::BitwiseXor as u32
                    || cur_op == Op::IEqual as u32
                    || cur_op == Op::INotEqual as u32
                    || cur_op == Op::LogicalAnd as u32
                    || cur_op == Op::LogicalOr as u32)
                && key[2] > key[3]
            {
                key.swap(2, 3);
            }
            if let Some(&prev) = ctx.dom_exprs.get(&key) {
                ctx.subst.insert(inst[2], prev);
                ctx.st.gvn += 1;
                continue;
            }
            ctx.dom_exprs.insert(key.clone(), inst[2]);
            added_gvn.push(key);
        }

        kept.push(inst);
    }

    cfg.blocks[b].insts = kept;
    if ctx.gvn_mode == GvnMode::Local {
        for k in added_gvn.drain(..) {
            ctx.dom_exprs.remove(&k);
        }
    }
    let children = cfg.dom_children[b].clone();
    for ch in children {
        dom_walk_alg(ch, cfg, ctx);
    }
    for k in added_udiv {
        ctx.udiv_of.remove(&k);
    }
    if ctx.gvn_mode == GvnMode::Dom {
        for k in added_gvn {
            ctx.dom_exprs.remove(&k);
        }
    }
}
