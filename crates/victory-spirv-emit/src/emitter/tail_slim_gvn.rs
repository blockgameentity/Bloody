//! O(N) scoped dominator-tree GVN and both-arms immutable hoisting for
//! [`super::tail_slim`] (`Stage::Compute | Stage::Pixel | Stage::Mesh`).
//!
//! Uses a single undo stack during DFS over the dominator tree (zero per-block
//! map cloning). Every key includes `(op, result_ty, canonical_args)` so
//! `%int`/`%uint` values are NEVER conflated. `NoContraction` is preserved by
//! promoting it onto the winning surviving ID whenever a removed duplicate
//! carried `NoContraction`.

use victory_spirv::det::{HashMap, HashSet};

use super::ir::{
    FnBlock, ModIr, NO_DOM, OP_ACCESS_CHAIN, OP_BITCAST, OP_BITFIELD_S_EXTRACT,
    OP_BITFIELD_U_EXTRACT, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_BRANCH,
    OP_BRANCH_CONDITIONAL, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT, OP_CONVERT_UTOPTR,
    OP_EXT_INST, OP_FADD, OP_FMUL, OP_FNEGATE, OP_FORD_EQ, OP_FORD_GE, OP_FORD_GT, OP_FORD_LE,
    OP_FORD_LT, OP_FORD_NE, OP_FSUB, OP_IADD, OP_IEQUAL, OP_IMAGE, OP_IMAGE_QUERY_LEVELS,
    OP_IMAGE_QUERY_SIZE, OP_IMAGE_QUERY_SIZE_LOD, OP_IMUL, OP_IN_BOUNDS_ACCESS_CHAIN,
    OP_INOT_EQUAL, OP_ISUB, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_NOT,
    OP_SAMPLED_IMAGE, OP_SCONVERT, OP_SELECT, OP_SELECTION_MERGE, OP_SGREATER_EQUAL,
    OP_SGREATER_THAN, OP_SHL, OP_SHR_A, OP_SHR_L, OP_SLESS_EQUAL, OP_SLESS_THAN, OP_UCONVERT,
    OP_UGREATER_EQUAL, OP_UGREATER_THAN, OP_ULESS_EQUAL, OP_ULESS_THAN, apply_replacements,
    build_cfg, def_id_of, inst_op, is_pure_glsl_ext, resolve_id,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct GvnStats {
    pub(super) exprs_deduped: usize,
    pub(super) both_hoisted: usize,
}

impl GvnStats {
    pub(super) fn any(self) -> bool {
        self.exprs_deduped + self.both_hoisted > 0
    }
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct ExprKey {
    op: u32,
    ty: u32,
    args: Vec<u32>,
}

fn is_commutative(op: u32) -> bool {
    matches!(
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
    )
}

fn expr_key(ins: &[u32], glsl: u32, repl: &HashMap<u32, u32>, imm_ptrs: &HashSet<u32>) -> Option<ExprKey> {
    let op = inst_op(ins);
    if ins.len() < 4 {
        return None;
    }
    let ty = ins[1];
    let ok = match op {
        OP_LOAD if ins.len() >= 4 => {
            if ins.get(4).is_some_and(|&fl| (fl & 1) != 0) {
                return None;
            }
            imm_ptrs.contains(&resolve_id(repl, ins[3]))
        }
        OP_ACCESS_CHAIN
        | OP_IN_BOUNDS_ACCESS_CHAIN
        | OP_CONVERT_UTOPTR
        | OP_UCONVERT
        | OP_SCONVERT
        | OP_BITCAST
        | OP_COMPOSITE_EXTRACT
        | OP_COMPOSITE_CONSTRUCT
        | OP_IMAGE
        | OP_SAMPLED_IMAGE
        | OP_IMAGE_QUERY_LEVELS
        | OP_IMAGE_QUERY_SIZE
        | OP_IMAGE_QUERY_SIZE_LOD
        | OP_SELECT
        | OP_IADD
        | OP_ISUB
        | OP_IMUL
        | OP_BITWISE_AND
        | OP_BITWISE_OR
        | OP_BITWISE_XOR
        | OP_SHL
        | OP_SHR_L
        | OP_SHR_A
        | OP_NOT
        | OP_BITFIELD_S_EXTRACT
        | OP_BITFIELD_U_EXTRACT
        | OP_LOGICAL_AND
        | OP_LOGICAL_OR
        | OP_LOGICAL_NOT
        | OP_IEQUAL
        | OP_INOT_EQUAL
        | OP_UGREATER_THAN
        | OP_SGREATER_THAN
        | OP_UGREATER_EQUAL
        | OP_SGREATER_EQUAL
        | OP_ULESS_THAN
        | OP_SLESS_THAN
        | OP_ULESS_EQUAL
        | OP_SLESS_EQUAL
        | OP_FNEGATE
        | OP_FADD
        | OP_FSUB
        | OP_FMUL
        | OP_FORD_EQ
        | OP_FORD_NE
        | OP_FORD_LT
        | OP_FORD_LE
        | OP_FORD_GT
        | OP_FORD_GE => true,
        OP_EXT_INST if ins.len() >= 5 && ins[3] == glsl && is_pure_glsl_ext(ins[4]) => true,
        _ => false,
    };
    if !ok {
        return None;
    }
    let mut args = Vec::with_capacity(ins.len() - 3);
    if op == OP_EXT_INST {
        args.push(ins[3]);
        args.push(ins[4]);
        for &w in &ins[5..] {
            args.push(resolve_id(repl, w));
        }
    } else if op == OP_COMPOSITE_EXTRACT || op == OP_LOAD {
        args.push(resolve_id(repl, ins[3]));
        args.extend_from_slice(&ins[4..]);
    } else {
        for &w in &ins[3..] {
            args.push(resolve_id(repl, w));
        }
        if is_commutative(op) && args.len() == 2 && args[0] > args[1] {
            args.swap(0, 1);
        }
    }
    Some(ExprKey { op, ty, args })
}

fn hoist_both_arms_block(
    blocks: &mut [FnBlock],
    cfg: &super::ir::Cfg,
    glsl: u32,
    imm_ptrs: &HashSet<u32>,
    repl: &mut HashMap<u32, u32>,
    nc_promotes: &mut Vec<(u32, u32)>,
) -> usize {
    let mut hoisted = 0usize;
    let n = blocks.len();
    for h in 0..n {
        if blocks[h].insts.len() < 2 {
            continue;
        }
        let sm = &blocks[h].insts[blocks[h].insts.len() - 2];
        let bc = &blocks[h].insts[blocks[h].insts.len() - 1];
        if inst_op(sm) != OP_SELECTION_MERGE || inst_op(bc) != OP_BRANCH_CONDITIONAL || bc.len() < 4
        {
            continue;
        }
        let t_lbl = bc[2];
        let f_lbl = bc[3];
        if t_lbl == f_lbl || t_lbl == sm[1] || f_lbl == sm[1] {
            continue;
        }
        let (Some(&ti), Some(&fi)) = (cfg.lbl_idx.get(&t_lbl), cfg.lbl_idx.get(&f_lbl)) else {
            continue;
        };
        if cfg.preds[ti].len() != 1 || cfg.preds[fi].len() != 1 {
            continue;
        }
        // Only hoist pure/immutable expressions whose operands are already defined
        // before both arms (not inside `ti` or `fi`).
        let mut t_defs: HashSet<u32> = HashSet::default();
        for ins in &blocks[ti].insts {
            if let Some(d) = def_id_of(ins) {
                t_defs.insert(d);
            }
        }
        let mut f_defs: HashSet<u32> = HashSet::default();
        for ins in &blocks[fi].insts {
            if let Some(d) = def_id_of(ins) {
                f_defs.insert(d);
            }
        }
        let mut t_map: HashMap<ExprKey, (usize, u32)> = HashMap::default();
        for (ii, ins) in blocks[ti].insts.iter().enumerate() {
            let op = inst_op(ins);
            if !matches!(
                op,
                OP_LOAD
                    | OP_ACCESS_CHAIN
                    | OP_IN_BOUNDS_ACCESS_CHAIN
                    | OP_CONVERT_UTOPTR
                    | OP_IMAGE
                    | OP_SAMPLED_IMAGE
                    | OP_IMAGE_QUERY_LEVELS
                    | OP_IMAGE_QUERY_SIZE
                    | OP_IMAGE_QUERY_SIZE_LOD
                    | OP_COMPOSITE_EXTRACT
                    | OP_BITCAST
                    | OP_UCONVERT
                    | OP_SCONVERT
                    | OP_IADD
            ) {
                continue;
            }
            if let Some(k) = expr_key(ins, glsl, repl, imm_ptrs)
                && k.args.iter().all(|a| !t_defs.contains(a))
                && !matches!(op, OP_BRANCH | OP_BRANCH_CONDITIONAL)
            {
                t_map.entry(k).or_insert((ii, ins[2]));
            }
        }
        if t_map.is_empty() {
            continue;
        }
        let mut move_from_t: Vec<(usize, u32, u32)> = Vec::new();
        let mut drop_f: HashSet<usize> = HashSet::default();
        for (fi_idx, ins) in blocks[fi].insts.iter().enumerate() {
            if let Some(k) = expr_key(ins, glsl, repl, imm_ptrs)
                && k.args.iter().all(|a| !f_defs.contains(a))
                && let Some(&(ti_idx, t_res)) = t_map.get(&k)
                && !move_from_t.iter().any(|&(x, _, _)| x == ti_idx)
            {
                move_from_t.push((ti_idx, t_res, ins[2]));
                drop_f.insert(fi_idx);
            }
        }
        if move_from_t.is_empty() {
            continue;
        }
        move_from_t.sort_unstable_by_key(|&(ti_idx, _, _)| ti_idx);
        let move_set: HashSet<usize> = move_from_t.iter().map(|&(x, _, _)| x).collect();
        let mut hoisted_insts = Vec::with_capacity(move_from_t.len());
        for &(ti_idx, t_res, f_res) in &move_from_t {
            hoisted_insts.push(blocks[ti].insts[ti_idx].clone());
            repl.insert(f_res, t_res);
            nc_promotes.push((f_res, t_res));
            hoisted += 1;
        }
        let mut idx = 0usize;
        blocks[ti].insts.retain(|_| {
            let k = !move_set.contains(&idx);
            idx += 1;
            k
        });
        let mut fidx = 0usize;
        blocks[fi].insts.retain(|_| {
            let k = !drop_f.contains(&fidx);
            fidx += 1;
            k
        });
        let insert_at = blocks[h].insts.len() - 2;
        blocks[h].insts.splice(insert_at..insert_at, hoisted_insts);
    }
    hoisted
}

pub(super) fn run(m: &mut ModIr, local_only: bool) -> GvnStats {
    let glsl = m.glsl_ext;
    let mut stats = GvnStats::default();
    let mut repl: HashMap<u32, u32> = HashMap::default();
    let mut nc_promotes: Vec<(u32, u32)> = Vec::new();

    let mut ac_base_all: HashMap<u32, (u32, Vec<u32>)> = HashMap::default();
    for f in &m.funcs {
        for b in &f.blocks {
            for ins in &b.insts {
                let op = inst_op(ins);
                if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) && ins.len() >= 4 {
                    ac_base_all.insert(ins[2], (ins[3], ins[4..].to_vec()));
                }
            }
        }
    }
    let mut imm_ptrs: HashSet<u32> = HashSet::default();
    for f in &m.funcs {
        for b in &f.blocks {
            for ins in &b.insts {
                if inst_op(ins) == OP_LOAD
                    && ins.len() >= 4
                    && !ins.get(4).is_some_and(|&fl| (fl & 1) != 0)
                    && m.is_immutable_ptr(ins[3], &ac_base_all)
                {
                    imm_ptrs.insert(ins[3]);
                }
            }
        }
    }

    for f in &mut m.funcs {
        if f.blocks.is_empty() {
            continue;
        }
        let cfg = build_cfg(&f.blocks);
        if !local_only {
            stats.both_hoisted +=
                hoist_both_arms_block(&mut f.blocks, &cfg, glsl, &imm_ptrs, &mut repl, &mut nc_promotes);
        }

        if local_only {
            for b in &mut f.blocks {
                let mut table: HashMap<ExprKey, u32> = HashMap::default();
                b.insts.retain(|ins| {
                    if let Some(k) = expr_key(ins, glsl, &repl, &imm_ptrs) {
                        let res = ins[2];
                        if let Some(&prev) = table.get(&k) {
                            repl.insert(res, prev);
                            nc_promotes.push((res, prev));
                            stats.exprs_deduped += 1;
                            return false;
                        }
                        table.insert(k, res);
                    }
                    true
                });
            }
            continue;
        }

        // O(N) scoped dominator-tree DFS with a single undo stack.
        let mut table: HashMap<ExprKey, u32> = HashMap::default();
        let mut drop_insts: HashSet<(usize, usize)> = HashSet::default();
        if cfg.rpo_pos[0] != NO_DOM {
            let mut stk: Vec<(usize, bool, Vec<ExprKey>)> = vec![(0, false, Vec::new())];
            while let Some((u, done, mut undo)) = stk.pop() {
                if done {
                    while let Some(k) = undo.pop() {
                        table.remove(&k);
                    }
                    continue;
                }
                for (ii, ins) in f.blocks[u].insts.iter().enumerate() {
                    if let Some(k) = expr_key(ins, glsl, &repl, &imm_ptrs) {
                        let res = ins[2];
                        if let Some(&prev) = table.get(&k) {
                            repl.insert(res, prev);
                            nc_promotes.push((res, prev));
                            drop_insts.insert((u, ii));
                            stats.exprs_deduped += 1;
                        } else {
                            table.insert(k.clone(), res);
                            undo.push(k);
                        }
                    }
                }
                stk.push((u, true, undo));
                for &v in &cfg.dom_kids[u] {
                    stk.push((v, false, Vec::new()));
                }
            }
        }
        if !drop_insts.is_empty() {
            for (bi, b) in f.blocks.iter_mut().enumerate() {
                let mut idx = 0usize;
                b.insts.retain(|_| {
                    let k = !drop_insts.contains(&(bi, idx));
                    idx += 1;
                    k
                });
            }
        }
    }

    for (from, to) in nc_promotes {
        m.promote_no_contraction(from, to);
    }
    apply_replacements(&mut m.funcs, &repl);
    stats
}
