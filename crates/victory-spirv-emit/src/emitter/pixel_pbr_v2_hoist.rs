//! Both-arms immutable descriptor and pure-expression hoisting for
//! [`super::cse`].
//!
//! Splits hoisting out of `pixel_pbr_v2_cse.rs` so both modules stay compact,
//! fixes chained hoisting when the false arm defines an earlier hoisted ID,
//! and expands hoistable ops to pure extractions, casts, masks, shifts,
//! comparisons, `Select`, pure GLSL extinsts, and read-only helper calls (when
//! `no_global_writes`).

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::ir::{
    FnBlock, GLSL_FABS, GLSL_NMAX, GLSL_NMIN, GLSL_SMAX, GLSL_SMIN, GLSL_UMAX, GLSL_UMIN,
    GLSL_UNPACK_HALF2X16, ModMeta, OP_ACCESS_CHAIN, OP_BITCAST, OP_BITFIELD_S_EXTRACT,
    OP_BITFIELD_U_EXTRACT, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_BRANCH,
    OP_BRANCH_CONDITIONAL, OP_CALL, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT,
    OP_CONVERT_U_TO_PTR, OP_EXT_INST, OP_FNEGATE, OP_FORD_EQ, OP_FORD_GE, OP_FORD_GT, OP_FORD_LE,
    OP_FORD_LT, OP_FORD_NE, OP_IADD, OP_IEQUAL, OP_IMAGE, OP_IN_BOUNDS_ACCESS_CHAIN,
    OP_INOT_EQUAL, OP_IS_NAN, OP_ISUB, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR,
    OP_NOT, OP_SELECT, OP_SELECTION_MERGE, OP_SGREATER_EQUAL, OP_SGREATER_THAN,
    OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_ARITHMETIC, OP_SHIFT_RIGHT_LOGICAL, OP_SLESS_EQUAL,
    OP_SLESS_THAN, OP_S_CONVERT, OP_UGREATER_EQUAL, OP_UGREATER_THAN, OP_ULESS_EQUAL,
    OP_ULESS_THAN, OP_UMUL_EXTENDED, OP_U_CONVERT, build_cfg, def_id_of, rewrite_inst,
};
use super::Key;

pub(super) fn hoist_key(
    ins: &[u32],
    meta: &ModMeta,
    var_sc: &HashMap<u32, u32>,
    nw_ptrs: &HashSet<u32>,
    no_global_writes: bool,
    read_only_fns: &HashSet<u32>,
    allow_pure: bool,
) -> Option<Key> {
    let op = ins[0] & 0xffff;
    match op {
        OP_LOAD if ins.len() >= 4 => {
            let flags = ins[4..].to_vec();
            if flags.first().is_some_and(|&f| (f & 1) != 0) {
                return None;
            }
            let sc = var_sc.get(&ins[3]).copied();
            if sc == Some(StorageClass::UniformConstant as u32) || nw_ptrs.contains(&ins[3]) {
                Some(Key::UcLoad { ty: ins[1], ptr: ins[3], flags })
            } else if no_global_writes
                && sc == Some(StorageClass::PhysicalStorageBuffer as u32)
            {
                Some(Key::PsbLoad { ty: ins[1], ptr: ins[3], flags })
            } else {
                None
            }
        }
        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if ins.len() >= 4 => {
            Some(Key::Addr { op, ty: ins[1], args: ins[3..].to_vec() })
        }
        OP_CONVERT_U_TO_PTR if ins.len() == 4 => {
            Some(Key::Addr { op, ty: ins[1], args: vec![ins[3]] })
        }
        // Never move `OpSampledImage` out of its consumer's basic block.
        OP_IMAGE if ins.len() >= 4 => {
            Some(Key::Img { op, ty: ins[1], args: ins[3..].to_vec() })
        }
        OP_IADD if ins.len() == 5 => {
            let (a, b) = if ins[3] <= ins[4] { (ins[3], ins[4]) } else { (ins[4], ins[3]) };
            Some(Key::Addr { op, ty: ins[1], args: vec![a, b] })
        }
        _ if !allow_pure => None,
        OP_ISUB | OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC
            if ins.len() == 5 =>
        {
            Some(Key::Pure { op, ty: ins[1], args: vec![ins[3], ins[4]] })
        }
        OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR | OP_LOGICAL_AND | OP_LOGICAL_OR
        | OP_IEQUAL | OP_INOT_EQUAL | OP_FORD_EQ | OP_FORD_NE
            if ins.len() == 5 =>
        {
            let (a, b) = if ins[3] <= ins[4] { (ins[3], ins[4]) } else { (ins[4], ins[3]) };
            Some(Key::Pure { op, ty: ins[1], args: vec![a, b] })
        }
        OP_UGREATER_EQUAL | OP_ULESS_EQUAL | OP_ULESS_THAN | OP_UGREATER_THAN
        | OP_SGREATER_EQUAL | OP_SLESS_EQUAL | OP_SLESS_THAN | OP_SGREATER_THAN
        | OP_FORD_LT | OP_FORD_LE | OP_FORD_GT | OP_FORD_GE
            if ins.len() == 5 =>
        {
            Some(Key::Pure { op, ty: ins[1], args: vec![ins[3], ins[4]] })
        }
        OP_COMPOSITE_EXTRACT if ins.len() >= 5 => {
            Some(Key::Extract { ty: ins[1], comp: ins[3], idxs: ins[4..].to_vec() })
        }
        OP_COMPOSITE_CONSTRUCT | OP_BITFIELD_U_EXTRACT | OP_BITFIELD_S_EXTRACT
        | OP_UMUL_EXTENDED
            if ins.len() >= 4 =>
        {
            Some(Key::Pure { op, ty: ins[1], args: ins[3..].to_vec() })
        }
        OP_BITCAST | OP_U_CONVERT | OP_S_CONVERT | OP_LOGICAL_NOT | OP_NOT | OP_FNEGATE
        | OP_IS_NAN
            if ins.len() == 4 =>
        {
            Some(Key::Pure { op, ty: ins[1], args: vec![ins[3]] })
        }
        OP_SELECT if ins.len() == 6 => {
            Some(Key::Pure { op, ty: ins[1], args: vec![ins[3], ins[4], ins[5]] })
        }
        OP_EXT_INST
            if meta.glsl_id != 0
                && ins.len() >= 6
                && ins[3] == meta.glsl_id
                && matches!(
                    ins[4],
                    GLSL_UNPACK_HALF2X16
                        | GLSL_FABS
                        | GLSL_NMIN
                        | GLSL_NMAX
                        | GLSL_UMIN
                        | GLSL_UMAX
                        | GLSL_SMIN
                        | GLSL_SMAX
                ) =>
        {
            Some(Key::Pure { op, ty: ins[1], args: ins[3..].to_vec() })
        }
        OP_CALL
            if no_global_writes
                && ins.len() >= 4
                && read_only_fns.contains(&ins[3]) =>
        {
            Some(Key::Pure { op, ty: ins[1], args: ins[3..].to_vec() })
        }
        _ => None,
    }
}

pub(super) fn hoist_both_arms(
    blocks: &mut [FnBlock],
    meta: &ModMeta,
    var_sc: &HashMap<u32, u32>,
    nw_ptrs: &HashSet<u32>,
    no_global_writes: bool,
    read_only_fns: &HashSet<u32>,
    allow_pure: bool,
) -> (usize, HashMap<u32, u32>) {
    let cfg = build_cfg(blocks);
    let mut hoisted = 0usize;
    let mut repl: HashMap<u32, u32> = HashMap::default();
    let key_of = |ins: &[u32]| {
        hoist_key(ins, meta, var_sc, nw_ptrs, no_global_writes, read_only_fns, allow_pure)
    };

    // Process headers in post-order so nested diamonds hoist upward cleanly.
    let order: Vec<usize> = cfg.rpo.iter().copied().rev().collect();
    for h in order {
        if blocks[h].insts.len() < 2 {
            continue;
        }
        let len = blocks[h].insts.len();
        let (merge_ins, term) = (&blocks[h].insts[len - 2], &blocks[h].insts[len - 1]);
        if (merge_ins[0] & 0xffff) != OP_SELECTION_MERGE
            || (term[0] & 0xffff) != OP_BRANCH_CONDITIONAL
            || term.len() < 4
        {
            continue;
        }
        let (Some(&t_bi), Some(&f_bi)) = (cfg.idx.get(&term[2]), cfg.idx.get(&term[3])) else {
            continue;
        };
        if t_bi == f_bi || cfg.preds[t_bi].len() != 1 || cfg.preds[f_bi].len() != 1 {
            continue;
        }
        let t_ok = blocks[t_bi]
            .insts
            .last()
            .is_some_and(|i| matches!(i[0] & 0xffff, OP_BRANCH | OP_BRANCH_CONDITIONAL));
        let f_ok = blocks[f_bi]
            .insts
            .last()
            .is_some_and(|i| matches!(i[0] & 0xffff, OP_BRANCH | OP_BRANCH_CONDITIONAL));
        if !t_ok || !f_ok {
            continue;
        }

        let mut h_keys: HashMap<Key, u32> = HashMap::default();
        for ins in &blocks[h].insts {
            if let Some(k) = key_of(ins)
                && let Some(id) = def_id_of(ins)
            {
                h_keys.insert(k, id);
            }
        }

        // Index candidate ops in `f_bi`. Because we rewrite `f_cur` with `repl` during
        // matching below, chained ops (e.g. `OpLoad` -> `OpImage` -> `OpSampledImage`)
        // whose operand was just hoisted from `t_bi`+`f_bi` match cleanly!
        let mut f_map: HashMap<Key, usize> = HashMap::default();
        let mut f_defs: HashSet<u32> = HashSet::default();
        let mut f_by_id: HashMap<u32, usize> = HashMap::default();
        for (fi, ins) in blocks[f_bi].insts.iter().enumerate() {
            if let Some(id) = def_id_of(ins) {
                f_defs.insert(id);
                f_by_id.insert(id, fi);
            }
            let dep_in_f = !allow_pure
                && ins[1..].iter().any(|x| f_defs.contains(x) && def_id_of(ins) != Some(*x));
            if !dep_in_f && let Some(k) = key_of(ins) {
                f_map.entry(k).or_insert(fi);
            }
        }

        let mut local_t_defs: HashSet<u32> = HashSet::default();
        let mut to_insert: Vec<Vec<u32>> = Vec::new();
        let mut t_drop: HashSet<usize> = HashSet::default();
        let mut f_drop: HashSet<usize> = HashSet::default();
        let mut moved_t_ids: HashSet<u32> = HashSet::default();
        let mut moved_f_ids: HashSet<u32> = HashSet::default();

        for (ti, ins) in blocks[t_bi].insts.iter().enumerate() {
            let Some(tid) = def_id_of(ins) else {
                continue;
            };
            let mut cur = ins.clone();
            if !repl.is_empty() {
                rewrite_inst(&mut cur, &repl);
            }
            if let Some(k) = key_of(&cur) {
                let t_ready = !cur[1..].iter().enumerate().any(|(idx, &opnd)| {
                    idx > 1 && local_t_defs.contains(&opnd) && !moved_t_ids.contains(&opnd)
                });
                if t_ready && let Some(&prev) = h_keys.get(&k) {
                    repl.insert(tid, prev);
                    t_drop.insert(ti);
                    moved_t_ids.insert(tid);
                    if let Some(&fi) = f_map.get(&k)
                        && !f_drop.contains(&fi)
                        && let Some(fid) = def_id_of(&blocks[f_bi].insts[fi])
                    {
                        let mut f_cur = blocks[f_bi].insts[fi].clone();
                        if !repl.is_empty() {
                            rewrite_inst(&mut f_cur, &repl);
                        }
                        let f_ready = !f_cur[1..].iter().enumerate().any(|(idx, &opnd)| {
                            idx > 1 && f_defs.contains(&opnd) && !moved_f_ids.contains(&opnd)
                        });
                        if f_ready && key_of(&f_cur).as_ref() == Some(&k) {
                            repl.insert(fid, prev);
                            f_drop.insert(fi);
                            moved_f_ids.insert(fid);
                        }
                    }
                    hoisted += 1;
                    continue;
                }
                if t_ready {
                    // Direct match in `f_map`, or fallback scan when `repl` rewrote operands.
                    let matched_fi = f_map.get(&k).copied().filter(|&fi| !f_drop.contains(&fi)).or_else(|| {
                        if repl.is_empty() {
                            return None;
                        }
                        blocks[f_bi].insts.iter().enumerate().find_map(|(fi, fins)| {
                            if f_drop.contains(&fi) || (fins[0] & 0xffff) != (cur[0] & 0xffff) {
                                return None;
                            }
                            let mut f_cur = fins.clone();
                            rewrite_inst(&mut f_cur, &repl);
                            (key_of(&f_cur).as_ref() == Some(&k)).then_some(fi)
                        })
                    });
                    if let Some(fi) = matched_fi
                        && let Some(fid) = def_id_of(&blocks[f_bi].insts[fi])
                    {
                        let mut f_cur = blocks[f_bi].insts[fi].clone();
                        if !repl.is_empty() {
                            rewrite_inst(&mut f_cur, &repl);
                        }
                        let f_ready = !f_cur[1..].iter().enumerate().any(|(idx, &opnd)| {
                            idx > 1 && f_defs.contains(&opnd) && !moved_f_ids.contains(&opnd)
                        });
                        if f_ready && key_of(&f_cur).as_ref() == Some(&k) {
                            to_insert.push(cur);
                            h_keys.insert(k, tid);
                            moved_t_ids.insert(tid);
                            moved_f_ids.insert(fid);
                            repl.insert(fid, tid);
                            t_drop.insert(ti);
                            f_drop.insert(fi);
                            hoisted += 1;
                            continue;
                        }
                    }
                }
            }
            local_t_defs.insert(tid);
        }
        let _ = f_by_id;

        if !t_drop.is_empty() {
            let mut i = 0;
            blocks[t_bi].insts.retain(|_| {
                let keep = !t_drop.contains(&i);
                i += 1;
                keep
            });
        }
        if !f_drop.is_empty() {
            let mut i = 0;
            blocks[f_bi].insts.retain(|_| {
                let keep = !f_drop.contains(&i);
                i += 1;
                keep
            });
        }
        if !to_insert.is_empty() {
            let mut at = blocks[h].insts.len() - 2;
            if at > 0 && (blocks[h].insts[at - 1][0] & 0xffff) == OP_SELECTION_MERGE {
                at -= 1;
            }
            blocks[h].insts.splice(at..at, to_insert);
        }
    }
    (hoisted, repl)
}
