//! Loop strength reduction for affine index math (`base + (iv + off) * stride`)
//! in [`super::math`].

use victory_spirv::det::HashMap;

use super::ir::{
    Cfg, FuncIr, OP_IADD, OP_IMUL, OP_LOOP_MERGE, OP_PHI, after_phis, before_term, def_id, enc,
    inst_op, remap_func,
};

pub(super) fn loop_strength_reduce(
    f: &mut FuncIr,
    const_u32: &HashMap<u32, u32>,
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
        let is_inv = |id: u32| -> bool {
            const_u32.contains_key(&id)
                || def_blk.get(&id).is_some_and(|&db| db != h && cfg.dominates(db, pre))
        };
        let mut found: Option<(u32, u32, u32, u32, u32, u32, u32)> = None;
        for &bi in &cfg.rpo {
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
                    if !is_inv(base) {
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
                                    && is_inv(off_cand)
                                    && let Some(ninst) = defs.get(&next_iv)
                                    && inst_op(ninst) == OP_IADD
                                    && ninst.len() == 5
                                    && ninst[3] == iv_cand
                                    && let Some(&step) = const_u32.get(&ninst[4])
                                {
                                    found =
                                        Some((addr_id, ty, base, init_iv, off_cand, step, stride));
                                    break;
                                }
                            }
                        }
                        if found.is_some() {
                            break;
                        }
                    }
                    if found.is_some() {
                        break;
                    }
                }
                if let Some((addr_id, ty, base, init_iv, off_id, step, stride)) = found {
                    let delta = step.wrapping_mul(stride);
                    let stride_id = const_u32.iter().find(|&(_, &v)| v == stride).map_or(0, |(&id, _)| id);
                    let delta_id = const_u32.iter().find(|&(_, &v)| v == delta).map_or(0, |(&id, _)| id);
                    if delta == 0 || stride_id == 0 || delta_id == 0 {
                        found = None;
                        continue;
                    }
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
            if reduced > 0 {
                break;
            }
        }
        if reduced > 0 {
            break;
        }
    }
    reduced
}
