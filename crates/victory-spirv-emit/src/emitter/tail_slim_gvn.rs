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

fn expr_key(
    ins: &[u32],
    glsl: u32,
    repl: &HashMap<u32, u32>,
    imm_ptrs: &HashSet<u32>,
    allow_sampled_image: bool,
) -> Option<ExprKey> {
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
        OP_SAMPLED_IMAGE => allow_sampled_image,
        OP_ACCESS_CHAIN
        | OP_IN_BOUNDS_ACCESS_CHAIN
        | OP_CONVERT_UTOPTR
        | OP_UCONVERT
        | OP_SCONVERT
        | OP_BITCAST
        | OP_COMPOSITE_EXTRACT
        | OP_COMPOSITE_CONSTRUCT
        | OP_IMAGE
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
            // SPIR-V requires `OpSampledImage` to stay in the same basic block as every consumer.
            if let Some(k) = expr_key(ins, glsl, repl, imm_ptrs, false)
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
            if let Some(k) = expr_key(ins, glsl, repl, imm_ptrs, false)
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
                    if let Some(k) = expr_key(ins, glsl, &repl, &imm_ptrs, true) {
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
                    // Never CSE `OpSampledImage` across basic blocks (SPIR-V requires same-block use).
                    if let Some(k) = expr_key(ins, glsl, &repl, &imm_ptrs, false) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::ir::{FnIr, OP_RETURN};

    fn mk_sampled_image(ty: u32, res: u32, img: u32, smp: u32) -> Vec<u32> {
        vec![(5 << 16) | OP_SAMPLED_IMAGE, ty, res, img, smp]
    }

    fn mk_branch(target: u32) -> Vec<u32> {
        vec![(2 << 16) | OP_BRANCH, target]
    }

    fn mk_ir_with_blocks(blocks: Vec<FnBlock>) -> ModIr {
        ModIr {
            header: [0x0723_0203, 0x0001_0500, 0, 100, 0],
            preamble: Vec::new(),
            funcs: vec![FnIr { header: Vec::new(), blocks }],
            glsl_ext: 1,
            int_width: HashMap::default(),
            vec_info: HashMap::default(),
            ptr_sc: HashMap::default(),
            struct_nonwritable: HashSet::default(),
            member_nonwritable: HashSet::default(),
            var_sc: HashMap::default(),
            var_nonwritable: HashSet::default(),
            type_of: HashMap::default(),
            const_u64: HashMap::default(),
            const_bool: HashMap::default(),
            bool_ty: None,
            no_contraction: HashSet::default(),
            orig_fn_defs: HashSet::default(),
        }
    }

    #[test]
    fn sampled_image_is_never_deduped_across_blocks_or_hoisted_from_arms() {
        // Cross-block dominator GVN must keep each OpSampledImage in its own block.
        let mut cross = mk_ir_with_blocks(vec![
            FnBlock {
                label: 10,
                insts: vec![
                    mk_sampled_image(43, 50, 20, 21),
                    vec![(4 << 16) | 88, 44, 51, 50], // OpImageSampleExplicitLod-like use
                    mk_branch(11),
                ],
            },
            FnBlock {
                label: 11,
                insts: vec![
                    mk_sampled_image(43, 52, 20, 21),
                    vec![(4 << 16) | 88, 44, 53, 52],
                    vec![(1 << 16) | OP_RETURN],
                ],
            },
        ]);
        let st = run(&mut cross, false);
        assert_eq!(st.exprs_deduped, 0);
        assert_eq!(cross.funcs[0].blocks[1].insts[0][2], 52);
        assert_eq!(cross.funcs[0].blocks[1].insts[1][3], 52);

        // Both-arms hoist must NOT move OpSampledImage out of selection arms into header.
        let mut diamond = mk_ir_with_blocks(vec![
            FnBlock {
                label: 10,
                insts: vec![
                    vec![(3 << 16) | OP_SELECTION_MERGE, 13, 0],
                    vec![(4 << 16) | OP_BRANCH_CONDITIONAL, 9, 11, 12],
                ],
            },
            FnBlock {
                label: 11,
                insts: vec![mk_sampled_image(43, 60, 20, 21), mk_branch(13)],
            },
            FnBlock {
                label: 12,
                insts: vec![mk_sampled_image(43, 61, 20, 21), mk_branch(13)],
            },
            FnBlock {
                label: 13,
                insts: vec![vec![(1 << 16) | OP_RETURN]],
            },
        ]);
        let st = run(&mut diamond, false);
        assert_eq!(st.both_hoisted, 0);
        assert_eq!(diamond.funcs[0].blocks[0].insts.len(), 2);

        // Same-block (`local_only`) GVN may still deduplicate identical OpSampledImage.
        let mut local = mk_ir_with_blocks(vec![FnBlock {
            label: 10,
            insts: vec![
                mk_sampled_image(43, 70, 20, 21),
                mk_sampled_image(43, 71, 20, 21),
                vec![(4 << 16) | 88, 44, 72, 71],
                vec![(1 << 16) | OP_RETURN],
            ],
        }]);
        let st = run(&mut local, true);
        assert_eq!(st.exprs_deduped, 1);
        assert_eq!(local.funcs[0].blocks[0].insts[1][3], 70);
    }
}
