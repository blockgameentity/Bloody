//! Dominator-tree pure value numbering (GVN/CSE) for [`super::hair_sim_slim`].
//!
//! Eliminates duplicate `FAbs`, `FOrdLessThan`, `UConvert`, `FAdd`/`FSub`,
//! `SMax`/`UMin`, `Bitcast`, `CompositeExtract`, and pure arithmetic across
//! dominated blocks (or same-block-only fallback when pressure requires it).

use std::collections::HashMap;

use super::ir::{
    Cfg, FuncIr, GLSL_NMAX, GLSL_NMIN, GLSL_SMAX, GLSL_SMIN, GLSL_UMAX, GLSL_UMIN, ModuleIr,
    OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_EXT_INST, OP_FADD, OP_FMUL, OP_IADD,
    OP_IEQUAL, OP_IMUL, OP_INOT_EQUAL, OP_LOGICAL_AND, OP_LOGICAL_OR, def_id, inst_op, is_pure_op,
    remap_func,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GvnStats {
    pub(crate) cse: usize,
}

impl GvnStats {
    pub(crate) fn any(self) -> bool {
        self.cse > 0
    }

    pub(crate) fn add(&mut self, o: Self) {
        self.cse += o.cse;
    }
}

pub(super) fn run(m: &mut ModuleIr, cross_block: bool) -> GvnStats {
    let mut stats = GvnStats::default();
    let glsl_id = m.glsl_id;
    let decorated = &m.decorated_non_nc;
    let nc_ids = &m.nc_ids;
    for f in &mut m.funcs {
        stats.add(run_func(f, glsl_id, decorated, nc_ids, cross_block));
    }
    stats
}

fn key_of(inst: &[u32], glsl_id: u32, is_nc: bool) -> Vec<u32> {
    let op = inst_op(inst);
    let ty = inst[1];
    let mut k = Vec::with_capacity(inst.len() + 1);
    k.push(op);
    k.push(ty);
    k.push(u32::from(is_nc));
    match op {
        OP_IADD | OP_IMUL | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR | OP_LOGICAL_AND
        | OP_LOGICAL_OR | OP_IEQUAL | OP_INOT_EQUAL | OP_FADD | OP_FMUL
            if inst.len() == 5 =>
        {
            let (a, b) = (inst[3], inst[4]);
            if a <= b {
                k.push(a);
                k.push(b);
            } else {
                k.push(b);
                k.push(a);
            }
        }
        OP_EXT_INST
            if inst.len() == 7
                && inst[3] == glsl_id
                && matches!(
                    inst[4],
                    GLSL_NMIN | GLSL_NMAX | GLSL_SMIN | GLSL_SMAX | GLSL_UMIN | GLSL_UMAX
                ) =>
        {
            k.push(inst[3]);
            k.push(inst[4]);
            let (a, b) = (inst[5], inst[6]);
            if a <= b {
                k.push(a);
                k.push(b);
            } else {
                k.push(b);
                k.push(a);
            }
        }
        _ => {
            k.extend_from_slice(&inst[3..]);
        }
    }
    k
}

fn run_func(
    f: &mut FuncIr,
    glsl_id: u32,
    decorated_non_nc: &std::collections::HashSet<u32>,
    nc_ids: &std::collections::HashSet<u32>,
    cross_block: bool,
) -> GvnStats {
    let mut st = GvnStats::default();
    if f.blocks.is_empty() {
        return st;
    }
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut drop_at: Vec<(usize, usize)> = Vec::new();

    if cross_block {
        let cfg = Cfg::build(&f.blocks);
        let mut table: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut trail: Vec<Vec<Vec<u32>>> = Vec::new();
        walk_dom(
            0,
            f,
            &cfg,
            glsl_id,
            decorated_non_nc,
            nc_ids,
            &mut table,
            &mut trail,
            &mut remap,
            &mut drop_at,
            &mut st,
        );
    } else {
        for (bi, b) in f.blocks.iter().enumerate() {
            let mut table: HashMap<Vec<u32>, u32> = HashMap::new();
            for (ii, inst) in b.insts.iter().enumerate() {
                if !is_pure_op(inst, glsl_id) || inst.len() < 3 {
                    continue;
                }
                let Some(res) = def_id(inst) else { continue };
                if decorated_non_nc.contains(&res) {
                    continue;
                }
                let k = key_of(inst, glsl_id, nc_ids.contains(&res));
                if let Some(&prev) = table.get(&k) {
                    remap.insert(res, prev);
                    drop_at.push((bi, ii));
                    st.cse += 1;
                } else {
                    table.insert(k, res);
                }
            }
        }
    }

    if !remap.is_empty() {
        let mut by_blk: HashMap<usize, Vec<usize>> = HashMap::new();
        for (bi, ii) in drop_at {
            by_blk.entry(bi).or_default().push(ii);
        }
        for (bi, mut idxs) in by_blk {
            idxs.sort_unstable_by(|a, b| b.cmp(a));
            for ii in idxs {
                f.blocks[bi].insts.remove(ii);
            }
        }
        remap_func(f, &remap);
    }
    st
}

#[allow(clippy::too_many_arguments)]
fn walk_dom(
    bi: usize,
    f: &FuncIr,
    cfg: &Cfg,
    glsl_id: u32,
    decorated_non_nc: &std::collections::HashSet<u32>,
    nc_ids: &std::collections::HashSet<u32>,
    table: &mut HashMap<Vec<u32>, u32>,
    trail: &mut Vec<Vec<Vec<u32>>>,
    remap: &mut HashMap<u32, u32>,
    drop_at: &mut Vec<(usize, usize)>,
    st: &mut GvnStats,
) {
    let mut added = Vec::new();
    for (ii, inst) in f.blocks[bi].insts.iter().enumerate() {
        if !is_pure_op(inst, glsl_id) || inst.len() < 3 {
            continue;
        }
        let Some(res) = def_id(inst) else { continue };
        if decorated_non_nc.contains(&res) {
            continue;
        }
        let k = key_of(inst, glsl_id, nc_ids.contains(&res));
        if let Some(&prev) = table.get(&k) {
            remap.insert(res, prev);
            drop_at.push((bi, ii));
            st.cse += 1;
        } else {
            table.insert(k.clone(), res);
            added.push(k);
        }
    }
    trail.push(added);
    for &child in &cfg.dom_children[bi] {
        walk_dom(
            child,
            f,
            cfg,
            glsl_id,
            decorated_non_nc,
            nc_ids,
            table,
            trail,
            remap,
            drop_at,
            st,
        );
    }
    if let Some(popped) = trail.pop() {
        for k in popped {
            table.remove(&k);
        }
    }
}
