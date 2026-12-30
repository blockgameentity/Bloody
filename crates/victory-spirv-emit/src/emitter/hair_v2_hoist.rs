//! Sibling-branch pure common-code hoisting for [`super::hair_v2`].
//!
//! For each `OpBranchConditional %c %t %e` where `%t != %e`, both arms have
//! unique predecessor `%h`, and neither arm is a loop header, hoists strictly
//! pure, non-subgroup, non-memory, non-trapping instructions with identical
//! canonical keys from BOTH arms into `%h` (just before the branch).
//!
//! On SIMD GPUs, when a wave diverges across `%t` and `%e`, both arms execute
//! serially; hoisting shared pure work cuts both static ops and dynamic wave cost.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::ops::Op;

use super::ir::{
    Cfg, FuncIr, GLSL_CEIL, GLSL_FABS, GLSL_FLOOR, GLSL_FMA, GLSL_FRACT, GLSL_NMAX, GLSL_NMIN,
    GLSL_ROUND_EVEN, GLSL_SMAX, GLSL_SMIN, GLSL_TRUNC, GLSL_UMAX, GLSL_UMIN,
    GLSL_UNPACK_HALF2X16, ModuleIr, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR,
    OP_BRANCH_COND, OP_CONVERT_STOF, OP_CONVERT_UTOF, OP_EXT_INST, OP_FADD, OP_FMUL, OP_FNEGATE,
    OP_FORD_EQ, OP_FORD_GE, OP_FORD_GT, OP_FORD_LE, OP_FORD_LT, OP_FORD_NE, OP_FSUB, OP_IADD,
    OP_IEQUAL, OP_IMUL, OP_INOT_EQUAL, OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR,
    OP_LOOP_MERGE, OP_SELECT, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, before_term, def_id,
    inst_op, prune_dead_pure, remap_func, visit_operands,
};

pub(super) fn run(m: &mut ModuleIr, limit: usize) -> usize {
    if limit == 0 {
        return 0;
    }
    let glsl_ext = m.glsl_ext;
    let mut total = 0usize;
    let mut nc_transfers: Vec<(u32, u32)> = Vec::new();
    for f in &mut m.funcs {
        total += run_func(f, glsl_ext, limit.saturating_sub(total), &mut nc_transfers);
        if total >= limit {
            break;
        }
    }
    for (from, to) in nc_transfers {
        m.transfer_nc(from, to);
    }
    total
}

fn is_hoist_pure(inst: &[u32], glsl_ext: u32) -> bool {
    let op = inst_op(inst);
    if inst.len() < 3 {
        return false;
    }
    match op {
        OP_BITCAST
        | OP_CONVERT_UTOF
        | OP_CONVERT_STOF
        | OP_FNEGATE
        | OP_FADD
        | OP_FSUB
        | OP_FMUL
        | OP_IADD
        | OP_ISUB
        | OP_IMUL
        | OP_SHIFT_LEFT_LOGICAL
        | OP_SHIFT_RIGHT_LOGICAL
        | OP_BITWISE_AND
        | OP_BITWISE_OR
        | OP_BITWISE_XOR
        | OP_SELECT
        | OP_LOGICAL_AND
        | OP_LOGICAL_OR
        | OP_LOGICAL_NOT
        | OP_IEQUAL
        | OP_INOT_EQUAL
        | OP_FORD_EQ
        | OP_FORD_NE
        | OP_FORD_LT
        | OP_FORD_GT
        | OP_FORD_LE
        | OP_FORD_GE => true,
        OP_EXT_INST if inst.len() >= 5 && inst[3] == glsl_ext => matches!(
            inst[4],
            GLSL_FABS
                | GLSL_FLOOR
                | GLSL_CEIL
                | GLSL_TRUNC
                | GLSL_ROUND_EVEN
                | GLSL_FRACT
                | GLSL_UMIN
                | GLSL_SMIN
                | GLSL_UMAX
                | GLSL_SMAX
                | GLSL_FMA
                | GLSL_NMIN
                | GLSL_NMAX
                | GLSL_UNPACK_HALF2X16
                | 58 // PackHalf2x16
        ),
        x if x == Op::CompositeExtract as u32
            || x == Op::CompositeConstruct as u32
            || x == Op::UConvert as u32
            || x == Op::SConvert as u32
            || x == Op::ShiftRightArithmetic as u32
            || x == Op::Not as u32
            || x == Op::BitFieldUExtract as u32
            || (Op::UGreaterThan as u32..=Op::SLessThanEqual as u32).contains(&x) =>
        {
            true
        }
        _ => false,
    }
}

fn canon_key(inst: &[u32], glsl_ext: u32, eq_map: &HashMap<u32, u32>) -> Vec<u32> {
    let op = inst_op(inst);
    let r = |id: u32| eq_map.get(&id).copied().unwrap_or(id);
    let mut k = Vec::with_capacity(inst.len());
    k.push(op);
    k.push(inst[1]);
    if op == OP_EXT_INST && inst.len() >= 5 && inst[3] == glsl_ext {
        k.push(inst[3]);
        k.push(inst[4]);
        for &w in &inst[5..] {
            k.push(r(w));
        }
        let is_comm = (inst[4] == GLSL_FMA && k.len() == 7)
            || (matches!(
                inst[4],
                GLSL_UMIN | GLSL_SMIN | GLSL_UMAX | GLSL_SMAX | GLSL_NMIN | GLSL_NMAX
            ) && k.len() == 6);
        if is_comm && k[4] > k[5] {
            k.swap(4, 5);
        }
        return k;
    }
    if op == Op::CompositeExtract as u32 && inst.len() >= 4 {
        k.push(r(inst[3]));
        k.extend_from_slice(&inst[4..]);
        return k;
    }
    for &w in &inst[3..] {
        k.push(r(w));
    }
    if matches!(
        op,
        OP_IADD
            | OP_IMUL
            | OP_BITWISE_AND
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_LOGICAL_AND
            | OP_LOGICAL_OR
            | OP_IEQUAL
            | OP_INOT_EQUAL
            | OP_FADD
            | OP_FMUL
            | OP_FORD_EQ
            | OP_FORD_NE
    ) && k.len() == 4
        && k[2] > k[3]
    {
        k.swap(2, 3);
    }
    k
}

fn run_func(
    f: &mut FuncIr,
    glsl_ext: u32,
    limit: usize,
    nc_transfers: &mut Vec<(u32, u32)>,
) -> usize {
    if f.blocks.len() < 3 {
        return 0;
    }
    let cfg = Cfg::build(f);
    let l2i: HashMap<u32, usize> =
        f.blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let mut total = 0usize;

    for &h in &cfg.rpo {
        if total >= limit {
            break;
        }
        let Some(term) = f.blocks[h].insts.last() else {
            continue;
        };
        if inst_op(term) != OP_BRANCH_COND || term.len() < 4 || term[2] == term[3] {
            continue;
        }
        let (Some(&t_bi), Some(&e_bi)) = (l2i.get(&term[2]), l2i.get(&term[3])) else {
            continue;
        };
        if cfg.preds[t_bi].len() != 1
            || cfg.preds[e_bi].len() != 1
            || cfg.preds[t_bi][0] != h
            || cfg.preds[e_bi][0] != h
        {
            continue;
        }
        if f.blocks[t_bi].insts.iter().any(|i| inst_op(i) == OP_LOOP_MERGE)
            || f.blocks[e_bi].insts.iter().any(|i| inst_op(i) == OP_LOOP_MERGE)
        {
            continue;
        }

        let mut t_defs: HashSet<u32> = HashSet::default();
        let mut e_defs: HashSet<u32> = HashSet::default();
        for inst in &f.blocks[t_bi].insts {
            if let Some(d) = def_id(inst) {
                t_defs.insert(d);
            }
        }
        for inst in &f.blocks[e_bi].insts {
            if let Some(d) = def_id(inst) {
                e_defs.insert(d);
            }
        }

        let mut eq_map: HashMap<u32, u32> = HashMap::default();
        let mut hoisted: Vec<Vec<u32>> = Vec::new();
        let mut drop_t: HashSet<usize> = HashSet::default();
        let mut drop_e: HashSet<usize> = HashSet::default();
        let mut remap: HashMap<u32, u32> = HashMap::default();

        for _ in 0..8 {
            let mut t_map: HashMap<Vec<u32>, (usize, u32)> = HashMap::default();
            for (ti, inst) in f.blocks[t_bi].insts.iter().enumerate() {
                if drop_t.contains(&ti) || !is_hoist_pure(inst, glsl_ext) {
                    continue;
                }
                let mut ok = true;
                visit_operands(inst, inst_op(inst), |u| {
                    if t_defs.contains(&u) {
                        ok = false;
                    }
                });
                if ok {
                    let k = canon_key(inst, glsl_ext, &eq_map);
                    t_map.entry(k).or_insert((ti, inst[2]));
                }
            }
            let mut round = 0usize;
            for (ei, inst) in f.blocks[e_bi].insts.iter().enumerate() {
                if total + hoisted.len() >= limit {
                    break;
                }
                if drop_e.contains(&ei) || !is_hoist_pure(inst, glsl_ext) {
                    continue;
                }
                let mut ok = true;
                visit_operands(inst, inst_op(inst), |u| {
                    if e_defs.contains(&u) {
                        ok = false;
                    }
                });
                if !ok {
                    continue;
                }
                let k = canon_key(inst, glsl_ext, &eq_map);
                if let Some(&(ti, t_id)) = t_map.get(&k)
                    && !drop_t.contains(&ti)
                {
                    let e_id = inst[2];
                    let mut hinst = f.blocks[t_bi].insts[ti].clone();
                    // Rewrite ID operands through `eq_map` (skip literal indices on CompositeExtract).
                    let op_h = inst_op(&hinst);
                    let (start, end) = if op_h == OP_EXT_INST {
                        (5, hinst.len())
                    } else if op_h == Op::CompositeExtract as u32 {
                        (3, hinst.len().min(4))
                    } else {
                        (3, hinst.len())
                    };
                    for w in &mut hinst[start..end] {
                        if let Some(&mapped) = eq_map.get(w) {
                            *w = mapped;
                        }
                    }
                    hoisted.push(hinst);
                    drop_t.insert(ti);
                    drop_e.insert(ei);
                    t_defs.remove(&t_id);
                    e_defs.remove(&e_id);
                    eq_map.insert(e_id, t_id);
                    remap.insert(e_id, t_id);
                    nc_transfers.push((e_id, t_id));
                    round += 1;
                }
            }
            if round == 0 || total + hoisted.len() >= limit {
                break;
            }
        }
        if hoisted.is_empty() {
            continue;
        }
        total += hoisted.len();
        let mut ti = 0usize;
        f.blocks[t_bi].insts.retain(|_| {
            let keep = !drop_t.contains(&ti);
            ti += 1;
            keep
        });
        let mut ei = 0usize;
        f.blocks[e_bi].insts.retain(|_| {
            let keep = !drop_e.contains(&ei);
            ei += 1;
            keep
        });
        let pos = before_term(&f.blocks[h]);
        f.blocks[h].insts.splice(pos..pos, hoisted);
        remap_func(f, &remap);
    }
    if total > 0 {
        prune_dead_pure(f);
    }
    total
}
