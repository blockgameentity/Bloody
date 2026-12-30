//! Loop strength reduction for affine index math (`base + (iv + off) * stride`)
//! in [`super::math`].

use victory_spirv::det::HashMap;

use super::ir::{
    Cfg, FuncIr, OP_IADD, OP_IMUL, OP_LOOP_MERGE, OP_PHI, after_phis, before_term, def_id, enc,
    inst_op, remap_func,
};

fn get_or_add_const(
    ty: u32,
    val: u32,
    cu: &mut HashMap<u32, u32>,
    tc: &mut HashMap<u32, u32>,
    nc: &mut Vec<(u32, u32, u32)>,
    nid: &mut u32,
) -> u32 {
    if let Some((&id, _)) = cu.iter().find(|&(id, &v)| v == val && tc.get(id) == Some(&ty)) {
        return id;
    }
    let id = *nid;
    *nid += 1;
    cu.insert(id, val);
    tc.insert(id, ty);
    nc.push((ty, id, val));
    id
}

pub(super) fn loop_strength_reduce(
    f: &mut FuncIr,
    const_u32: &mut HashMap<u32, u32>,
    type_of_const: &mut HashMap<u32, u32>,
    new_consts: &mut Vec<(u32, u32, u32)>,
    next_id: &mut u32,
) -> usize {
    let mut total = 0usize;
    for _ in 0..4 {
        let reduced = loop_strength_reduce_one(f, const_u32, type_of_const, new_consts, next_id);
        if reduced == 0 {
            break;
        }
        total += reduced;
    }
    total
}

fn loop_strength_reduce_one(
    f: &mut FuncIr,
    const_u32: &mut HashMap<u32, u32>,
    type_of_const: &mut HashMap<u32, u32>,
    new_consts: &mut Vec<(u32, u32, u32)>,
    next_id: &mut u32,
) -> usize {
    let cfg = Cfg::build(f);
    let mut reduced = 0usize;

    for h in 0..f.blocks.len() {
        let has_merge = f.blocks[h].insts.iter().any(|i| inst_op(i) == OP_LOOP_MERGE);
        if !has_merge || cfg.preds[h].len() != 2 {
            continue;
        }
        let (p0, p1) = (cfg.preds[h][0], cfg.preds[h][1]);
        let (pre, latch) = if cfg.dominates(h, p1) && !cfg.dominates(h, p0) {
            (p0, p1)
        } else if cfg.dominates(h, p0) && !cfg.dominates(h, p1) {
            (p1, p0)
        } else {
            continue;
        };
        let pre_lbl = f.blocks[pre].label;
        let latch_lbl = f.blocks[latch].label;
        let mut ivs: HashMap<u32, (u32, u32, u32)> = HashMap::default();
        for inst in &f.blocks[h].insts {
            if inst_op(inst) != OP_PHI {
                break;
            }
            if inst.len() == 7 {
                let (ty, pid) = (inst[1], inst[2]);
                let (mut init, mut next) = (0, 0);
                for pair in [(inst[3], inst[4]), (inst[5], inst[6])] {
                    if pair.1 == pre_lbl {
                        init = pair.0;
                    } else if pair.1 == latch_lbl {
                        next = pair.0;
                    }
                }
                if init != 0 && next != 0 {
                    ivs.insert(pid, (ty, init, next));
                }
            }
        }
        if ivs.is_empty() {
            continue;
        }
        let mut def_blk: HashMap<u32, usize> = HashMap::default();
        let mut defs: HashMap<u32, Vec<u32>> = HashMap::default();
        for (bi, b) in f.blocks.iter().enumerate() {
            for inst in &b.insts {
                if let Some(d) = def_id(inst) {
                    def_blk.insert(d, bi);
                    defs.insert(d, inst.clone());
                }
            }
        }
        let mut found: Option<(u32, u32, u32, u32, u32, u32, u32)> = None;
        'search: for &bi in &cfg.rpo {
            if !cfg.dominates(h, bi) || cfg.loop_depth[bi] != cfg.loop_depth[h] {
                continue;
            }
            for inst in &f.blocks[bi].insts {
                if inst_op(inst) != OP_IADD || inst.len() != 5 {
                    continue;
                }
                let (ty, addr_id, a, e) = (inst[1], inst[2], inst[3], inst[4]);
                if ivs.contains_key(&addr_id) {
                    continue;
                }
                for (base, mul_id) in [(a, e), (e, a)] {
                    if !(const_u32.contains_key(&base)
                        || def_blk.get(&base).is_some_and(|&db| db != h && cfg.dominates(db, pre)))
                    {
                        continue;
                    }
                    let Some(minst) = defs.get(&mul_id) else {
                        continue;
                    };
                    if inst_op(minst) != OP_IMUL || minst.len() != 5 {
                        continue;
                    }
                    for (idx_id, stride_id) in [(minst[3], minst[4]), (minst[4], minst[3])] {
                        let Some(&stride) = const_u32.get(&stride_id) else {
                            continue;
                        };
                        if stride == 0 {
                            continue;
                        }
                        if let Some(iinst) = defs.get(&idx_id)
                            && inst_op(iinst) == OP_IADD
                            && iinst.len() == 5
                        {
                            for (iv_cand, off_cand) in [(iinst[3], iinst[4]), (iinst[4], iinst[3])] {
                                if let Some(&(iv_ty, init_iv, next_iv)) = ivs.get(&iv_cand)
                                    && iv_ty == ty
                                    && (const_u32.contains_key(&off_cand)
                                        || def_blk
                                            .get(&off_cand)
                                            .is_some_and(|&db| db != h && cfg.dominates(db, pre)))
                                    && let Some(ninst) = defs.get(&next_iv)
                                    && inst_op(ninst) == OP_IADD
                                    && ninst.len() == 5
                                    && ninst[3] == iv_cand
                                    && let Some(&step) = const_u32.get(&ninst[4])
                                    && step.wrapping_mul(stride) != 0
                                {
                                    found =
                                        Some((addr_id, ty, base, init_iv, off_cand, step, stride));
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some((addr_id, ty, base, init_iv, off_id, step, stride)) = found {
            let delta = step.wrapping_mul(stride);
            let stride_id = get_or_add_const(ty, stride, const_u32, type_of_const, new_consts, next_id);
            let delta_id = get_or_add_const(ty, delta, const_u32, type_of_const, new_consts, next_id);
            let (t1, t2, init_addr, phi_addr, next_addr) =
                (*next_id, *next_id + 1, *next_id + 2, *next_id + 3, *next_id + 4);
            *next_id += 5;
            let ppos = before_term(&f.blocks[pre]);
            f.blocks[pre].insts.insert(ppos, enc(OP_IADD, &[ty, t1, init_iv, off_id]));
            f.blocks[pre].insts.insert(ppos + 1, enc(OP_IMUL, &[ty, t2, t1, stride_id]));
            f.blocks[pre].insts.insert(ppos + 2, enc(OP_IADD, &[ty, init_addr, base, t2]));
            let hpos = after_phis(&f.blocks[h]);
            f.blocks[h].insts.insert(
                hpos,
                enc(OP_PHI, &[ty, phi_addr, init_addr, pre_lbl, next_addr, latch_lbl]),
            );
            let lpos = before_term(&f.blocks[latch]);
            f.blocks[latch].insts.insert(lpos, enc(OP_IADD, &[ty, next_addr, phi_addr, delta_id]));
            let mut remap = HashMap::default();
            remap.insert(addr_id, phi_addr);
            remap_func(f, &remap);
            reduced += 1;
            break;
        }
    }
    reduced
}
