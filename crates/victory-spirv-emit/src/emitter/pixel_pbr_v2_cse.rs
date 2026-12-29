//! Both-arms immutable descriptor hoisting + dominator-tree CSE for
//! [`super::pixel_pbr_v2`].
//!
//! Specifically targets the 236+ duplicate `UniformConstant` loads (`61876387`:
//! 136, `a08d5ded`: 32, `4768db2b`: 28, `570d9e40`: 16, `2b015763`: 12), 241+
//! duplicate `PhysicalStorageBuffer` loads, 196+ duplicate 64-bit address
//! `OpIAdd`s, and 107+ duplicate `OpCompositeExtract`s in the top 10 `opt14`
//! pixel shaders.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::guard_spv::{find_functions, to_words};
use super::ir::{
    FnBlock, GLSL_FABS, OP_ACCESS_CHAIN, OP_BITCAST, OP_BITWISE_AND, OP_BRANCH,
    OP_BRANCH_CONDITIONAL, OP_CALL, OP_COMPOSITE_EXTRACT, OP_CONTROL_BARRIER,
    OP_CONVERT_U_TO_PTR, OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED, OP_EXT_INST, OP_FNEGATE,
    OP_FORD_EQ, OP_FORD_GE, OP_FORD_GT, OP_FORD_LE, OP_FORD_LT, OP_IADD, OP_IEQUAL, OP_IMAGE,
    OP_IMAGE_FETCH, OP_IMAGE_GATHER, OP_IMAGE_QUERY_LEVELS, OP_IMAGE_QUERY_SIZE_LOD,
    OP_IMAGE_SAMPLE_EXPLICIT_LOD, OP_IMAGE_SAMPLE_IMPLICIT_LOD, OP_IMAGE_WRITE,
    OP_IN_BOUNDS_ACCESS_CHAIN, OP_INOT_EQUAL, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_NOT,
    OP_LOGICAL_OR, OP_MEMORY_BARRIER, OP_SAMPLED_IMAGE, OP_SELECTION_MERGE, OP_STORE,
    OP_UGREATER_EQUAL, OP_UGREATER_THAN, OP_ULESS_EQUAL, OP_ULESS_THAN, OP_VARIABLE, analyze_fns,
    build_cfg, def_id_of, is_atomic_op, rebuild_module, rewrite_inst, scan_mod_meta, serialize_fn,
    split_fn,
};

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CseStats {
    pub(super) both_hoisted: usize,
    pub(super) uc_loads: usize,
    pub(super) psb_loads: usize,
    pub(super) addrs: usize,
    pub(super) imgs: usize,
    pub(super) extracts: usize,
    pub(super) pure: usize,
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Key {
    UcLoad { ty: u32, ptr: u32, flags: Vec<u32> },
    PsbLoad { ty: u32, ptr: u32, flags: Vec<u32> },
    Addr { op: u32, ty: u32, args: Vec<u32> },
    Img { op: u32, ty: u32, args: Vec<u32> },
    Extract { ty: u32, comp: u32, idxs: Vec<u32> },
    Pure { op: u32, ty: u32, args: Vec<u32> },
}

fn is_clobber(ins: &[u32], local_vars: &HashSet<u32>) -> bool {
    let op = ins[0] & 0xffff;
    match op {
        OP_STORE if ins.len() >= 3 => !local_vars.contains(&ins[1]),
        OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_IMAGE_WRITE | OP_CONTROL_BARRIER
        | OP_MEMORY_BARRIER => true,
        x => is_atomic_op(x),
    }
}

fn hoist_both_arms(
    blocks: &mut [FnBlock],
    var_sc: &HashMap<u32, u32>,
    nw_ptrs: &HashSet<u32>,
    no_global_writes: bool,
) -> (usize, HashMap<u32, u32>) {
    let cfg = build_cfg(blocks);
    let mut hoisted = 0usize;
    let mut repl: HashMap<u32, u32> = HashMap::default();
    let hoist_key = |ins: &[u32], vsc: &HashMap<u32, u32>, nw: &HashSet<u32>| -> Option<Key> {
        let op = ins[0] & 0xffff;
        match op {
            OP_LOAD if ins.len() >= 4 => {
                let flags = ins[4..].to_vec();
                if flags.first().is_some_and(|&f| (f & 1) != 0) {
                    return None;
                }
                let sc = vsc.get(&ins[3]).copied();
                if sc == Some(StorageClass::UniformConstant as u32) || nw.contains(&ins[3]) {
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
            OP_IMAGE | OP_SAMPLED_IMAGE if ins.len() >= 4 => {
                Some(Key::Img { op, ty: ins[1], args: ins[3..].to_vec() })
            }
            OP_IADD if ins.len() == 5 => {
                let (a, b) = if ins[3] <= ins[4] { (ins[3], ins[4]) } else { (ins[4], ins[3]) };
                Some(Key::Addr { op, ty: ins[1], args: vec![a, b] })
            }
            _ => None,
        }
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
        // Only hoist if BOTH arms are exclusively entered from `h` (even if they
        // contain nested selections — every instruction before the arm's terminator
        // still executes unconditionally when that arm is taken!).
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
        // Map keys defined in header already so we avoid duplicate inserts.
        let mut h_keys: HashMap<Key, u32> = HashMap::default();
        for ins in &blocks[h].insts {
            if let Some(k) = hoist_key(ins, var_sc, nw_ptrs)
                && let Some(id) = def_id_of(ins)
            {
                h_keys.insert(k, id);
            }
        }
        // Collect candidate definitions in `f_bi` keyed by normalized op.
        let mut f_map: HashMap<Key, usize> = HashMap::default();
        let mut f_defs: HashSet<u32> = HashSet::default();
        for (fi, ins) in blocks[f_bi].insts.iter().enumerate() {
            if let Some(id) = def_id_of(ins) {
                f_defs.insert(id);
            }
            if let Some(k) = hoist_key(ins, var_sc, nw_ptrs)
                && !ins[1..].iter().any(|x| f_defs.contains(x) && def_id_of(ins) != Some(*x))
            {
                f_map.entry(k).or_insert(fi);
            }
        }
        // Match with `t_bi`, iteratively hoisting when all operands are available in `h`.
        let mut local_t_defs: HashSet<u32> = HashSet::default();
        let mut to_insert: Vec<Vec<u32>> = Vec::new();
        let mut t_drop: HashSet<usize> = HashSet::default();
        let mut f_drop: HashSet<usize> = HashSet::default();
        let mut moved_ids: HashSet<u32> = HashSet::default();
        for (ti, ins) in blocks[t_bi].insts.iter().enumerate() {
            let Some(tid) = def_id_of(ins) else {
                continue;
            };
            let mut cur = ins.clone();
            if !repl.is_empty() {
                rewrite_inst(&mut cur, &repl);
            }
            if let Some(k) = hoist_key(&cur, var_sc, nw_ptrs) {
                let operands_ready = !cur[1..].iter().enumerate().any(|(idx, &opnd)| {
                    idx > 1 && local_t_defs.contains(&opnd) && !moved_ids.contains(&opnd)
                });
                if operands_ready && let Some(&prev) = h_keys.get(&k) {
                    repl.insert(tid, prev);
                    t_drop.insert(ti);
                    if let Some(&fi) = f_map.get(&k)
                        && let Some(fid) = def_id_of(&blocks[f_bi].insts[fi])
                    {
                        repl.insert(fid, prev);
                        f_drop.insert(fi);
                    }
                    hoisted += 1;
                    continue;
                }
                if operands_ready && let Some(&fi) = f_map.get(&k)
                    && let Some(fid) = def_id_of(&blocks[f_bi].insts[fi])
                    && !f_drop.contains(&fi)
                {
                    // Check `f_bi`'s inst operands are also ready (mapped identically).
                    let mut f_cur = blocks[f_bi].insts[fi].clone();
                    if !repl.is_empty() {
                        rewrite_inst(&mut f_cur, &repl);
                    }
                    if hoist_key(&f_cur, var_sc, nw_ptrs).as_ref() == Some(&k) {
                        to_insert.push(cur);
                        h_keys.insert(k, tid);
                        moved_ids.insert(tid);
                        repl.insert(fid, tid);
                        t_drop.insert(ti);
                        f_drop.insert(fi);
                        hoisted += 1;
                        continue;
                    }
                }
            }
            local_t_defs.insert(tid);
        }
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
            let mut at = blocks[h].insts.len() - 2; // Before OpSelectionMerge + OpBranchConditional.
            if at > 0 && (blocks[h].insts[at - 1][0] & 0xffff) == OP_SELECTION_MERGE {
                at -= 1;
            }
            blocks[h].insts.splice(at..at, to_insert);
        }
    }
    (hoisted, repl)
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, CseStats)> {
    run_inner(bytes, true)
}

pub(super) fn run_dom_only(bytes: &[u8]) -> Option<(Vec<u8>, CseStats)> {
    run_inner(bytes, false)
}

fn run_inner(bytes: &[u8], do_hoist: bool) -> Option<(Vec<u8>, CseStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let facts = analyze_fns(&w, &insts, &meta);
    let fns = find_functions(&insts);
    let mut stats = CseStats::default();
    let mut fn_words: Vec<Vec<u32>> = Vec::with_capacity(fns.len());
    let mut any_changed = false;

    let mut global_local_vars: HashSet<u32> = HashSet::default();
    let mut global_sc = meta.var_storage.clone();
    let mut global_nw: HashSet<u32> = HashSet::default();
    for (&vid, &sc) in &meta.var_storage {
        if sc == StorageClass::UniformConstant as u32
            || (sc == StorageClass::StorageBuffer as u32 && meta.is_non_writable_var(vid))
        {
            global_nw.insert(vid);
        }
        if matches!(
            sc,
            x if x == StorageClass::Function as u32
                || x == StorageClass::Private as u32
                || x == StorageClass::Output as u32
        ) {
            global_local_vars.insert(vid);
        }
    }
    for &inst in &insts[meta.first_fn..] {
        if inst.op == OP_VARIABLE && inst.len >= 4 {
            let sc = w[inst.at + 3];
            if sc == StorageClass::Function as u32 {
                global_local_vars.insert(w[inst.at + 2]);
            }
            global_sc.insert(w[inst.at + 2], sc);
        }
    }

    for &(fstart, fend) in &fns {
        let (mut header, mut blocks) = split_fn(&w, &insts, fstart, fend);
        if blocks.is_empty() {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let mut var_sc = global_sc.clone();
        let mut nw_ptrs = global_nw.clone();
        let mut local_vars = global_local_vars.clone();
        for b in &blocks {
            for ins in &b.insts {
                let op = ins[0] & 0xffff;
                if op == OP_VARIABLE && ins.len() >= 4 {
                    var_sc.insert(ins[2], ins[3]);
                    if ins[3] == StorageClass::Function as u32 {
                        local_vars.insert(ins[2]);
                    }
                } else if op == OP_CONVERT_U_TO_PTR && ins.len() == 4 {
                    var_sc.insert(ins[2], StorageClass::PhysicalStorageBuffer as u32);
                } else if matches!(op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN) && ins.len() >= 4
                {
                    if let Some(&sc) = var_sc.get(&ins[3]) {
                        var_sc.insert(ins[2], sc);
                    }
                    if nw_ptrs.contains(&ins[3]) {
                        nw_ptrs.insert(ins[2]);
                    }
                }
            }
        }

        // Step 1: hoist identical immutable ops from both arms of 2-way selections.
        let (hoisted, hoist_repl) = if do_hoist {
            hoist_both_arms(&mut blocks, &var_sc, &nw_ptrs, facts.no_global_writes)
        } else {
            (0, HashMap::default())
        };
        let mut fn_changed = hoisted > 0;
        stats.both_hoisted += hoisted;
        if !hoist_repl.is_empty() {
            for h in &mut header {
                rewrite_inst(h, &hoist_repl);
            }
            for b in &mut blocks {
                for ins in &mut b.insts {
                    rewrite_inst(ins, &hoist_repl);
                }
            }
        }

        // Step 2: dominator-tree CSE.
        let cfg = build_cfg(&blocks);
        let mut dom_imm: HashMap<Key, u32> = HashMap::default();
        let mut dom_vol: HashMap<Key, u32> = HashMap::default();
        let mut repl: HashMap<u32, u32> = HashMap::default();

        struct Frame {
            bi: usize,
            child_idx: usize,
            added_imm: Vec<Key>,
            added_vol: Vec<Key>,
            entered: bool,
        }
        let mut stack = vec![Frame {
            bi: 0,
            child_idx: 0,
            added_imm: Vec::new(),
            added_vol: Vec::new(),
            entered: false,
        }];
        while let Some(top) = stack.last_mut() {
            if !top.entered {
                top.entered = true;
                let bi = top.bi;
                let mut local_vol: HashMap<Key, u32> = HashMap::default();
                let mut local_imp: HashMap<Key, u32> = HashMap::default();
                let mut kept = Vec::with_capacity(blocks[bi].insts.len());
                for mut ins in blocks[bi].insts.drain(..) {
                    if !repl.is_empty() {
                        rewrite_inst(&mut ins, &repl);
                    }
                    let op = ins[0] & 0xffff;
                    let clobbers = is_clobber(&ins, &local_vars)
                        || (op == OP_CALL && ins.len() >= 4 && !facts.read_only.contains(&ins[3]));
                    if clobbers && !facts.no_global_writes {
                        local_vol.clear();
                        local_imp.clear();
                    }
                    if let Some((key, kind)) = classify(&ins, &meta, &var_sc, &nw_ptrs)
                        && let Some(res) = def_id_of(&ins)
                    {
                        match kind {
                            Kind::Imm => {
                                if let Some(&prev) = dom_imm.get(&key) {
                                    repl.insert(res, prev);
                                    bump(&mut stats, &key);
                                    fn_changed = true;
                                    continue;
                                }
                                dom_imm.insert(key.clone(), res);
                                top.added_imm.push(key);
                            }
                            Kind::Vol => {
                                if facts.no_global_writes {
                                    if let Some(&prev) = dom_vol.get(&key) {
                                        repl.insert(res, prev);
                                        bump(&mut stats, &key);
                                        fn_changed = true;
                                        continue;
                                    }
                                    dom_vol.insert(key.clone(), res);
                                    top.added_vol.push(key);
                                } else if let Some(&prev) = local_vol.get(&key) {
                                    repl.insert(res, prev);
                                    bump(&mut stats, &key);
                                    fn_changed = true;
                                    continue;
                                } else {
                                    local_vol.insert(key, res);
                                }
                            }
                            Kind::SameBlock => {
                                if let Some(&prev) = local_imp.get(&key) {
                                    repl.insert(res, prev);
                                    bump(&mut stats, &key);
                                    fn_changed = true;
                                    continue;
                                }
                                local_imp.insert(key, res);
                            }
                        }
                    }
                    kept.push(ins);
                }
                blocks[bi].insts = kept;
            }
            if top.child_idx < cfg.children[top.bi].len() {
                let child = cfg.children[top.bi][top.child_idx];
                top.child_idx += 1;
                stack.push(Frame {
                    bi: child,
                    child_idx: 0,
                    added_imm: Vec::new(),
                    added_vol: Vec::new(),
                    entered: false,
                });
            } else {
                let f = stack.pop().unwrap();
                for k in f.added_imm {
                    dom_imm.remove(&k);
                }
                for k in f.added_vol {
                    dom_vol.remove(&k);
                }
            }
        }

        if fn_changed {
            if !repl.is_empty() {
                for h in &mut header {
                    rewrite_inst(h, &repl);
                }
                for b in &mut blocks {
                    for ins in &mut b.insts {
                        rewrite_inst(ins, &repl);
                    }
                }
            }
            any_changed = true;
        }
        fn_words.push(serialize_fn(&header, &blocks));
    }

    if !any_changed {
        return None;
    }
    Some((rebuild_module(&w, &insts, meta.first_fn, &fns, &fn_words, meta.next_bound), stats))
}

#[derive(Clone, Copy)]
enum Kind {
    Imm,
    Vol,
    SameBlock,
}

fn bump(st: &mut CseStats, k: &Key) {
    match k {
        Key::UcLoad { .. } => st.uc_loads += 1,
        Key::PsbLoad { .. } => st.psb_loads += 1,
        Key::Addr { .. } => st.addrs += 1,
        Key::Img { .. } => st.imgs += 1,
        Key::Extract { .. } => st.extracts += 1,
        Key::Pure { .. } => st.pure += 1,
    }
}

fn classify(
    ins: &[u32],
    meta: &super::ir::ModMeta,
    var_sc: &HashMap<u32, u32>,
    nw_ptrs: &HashSet<u32>,
) -> Option<(Key, Kind)> {
    let op = ins[0] & 0xffff;
    match op {
        OP_LOAD if ins.len() >= 4 => {
            let flags = ins[4..].to_vec();
            if flags.first().is_some_and(|&f| (f & 1) != 0) {
                return None;
            }
            let sc = var_sc.get(&ins[3]).copied();
            if sc == Some(StorageClass::UniformConstant as u32) || nw_ptrs.contains(&ins[3]) {
                return Some((Key::UcLoad { ty: ins[1], ptr: ins[3], flags }, Kind::Imm));
            }
            if sc == Some(StorageClass::PhysicalStorageBuffer as u32) {
                return Some((Key::PsbLoad { ty: ins[1], ptr: ins[3], flags }, Kind::Vol));
            }
            None
        }
        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if ins.len() >= 4 => {
            Some((Key::Addr { op, ty: ins[1], args: ins[3..].to_vec() }, Kind::Imm))
        }
        OP_CONVERT_U_TO_PTR if ins.len() == 4 => {
            Some((Key::Addr { op, ty: ins[1], args: vec![ins[3]] }, Kind::Imm))
        }
        OP_IADD if ins.len() == 5 => {
            let (a, b) = if ins[3] <= ins[4] { (ins[3], ins[4]) } else { (ins[4], ins[3]) };
            Some((Key::Addr { op, ty: ins[1], args: vec![a, b] }, Kind::Imm))
        }
        OP_COMPOSITE_EXTRACT if ins.len() >= 5 => {
            Some((Key::Extract { ty: ins[1], comp: ins[3], idxs: ins[4..].to_vec() }, Kind::Imm))
        }
        OP_BITCAST if ins.len() == 4 => {
            Some((Key::Pure { op, ty: ins[1], args: vec![ins[3]] }, Kind::Imm))
        }
        OP_BITWISE_AND if ins.len() == 5 => {
            let (a, b) = if ins[3] <= ins[4] { (ins[3], ins[4]) } else { (ins[4], ins[3]) };
            Some((Key::Pure { op, ty: ins[1], args: vec![a, b] }, Kind::Imm))
        }
        OP_LOGICAL_AND | OP_LOGICAL_OR | OP_IEQUAL | OP_INOT_EQUAL | OP_FORD_EQ
            if ins.len() == 5 =>
        {
            let (a, b) = if ins[3] <= ins[4] { (ins[3], ins[4]) } else { (ins[4], ins[3]) };
            Some((Key::Pure { op, ty: ins[1], args: vec![a, b] }, Kind::Imm))
        }
        OP_UGREATER_EQUAL | OP_ULESS_EQUAL | OP_ULESS_THAN | OP_UGREATER_THAN
        | OP_FORD_LT | OP_FORD_LE | OP_FORD_GT | OP_FORD_GE
            if ins.len() == 5 =>
        {
            Some((Key::Pure { op, ty: ins[1], args: vec![ins[3], ins[4]] }, Kind::Imm))
        }
        OP_LOGICAL_NOT | OP_FNEGATE if ins.len() == 4 => {
            Some((Key::Pure { op, ty: ins[1], args: vec![ins[3]] }, Kind::Imm))
        }
        OP_EXT_INST if ins.len() == 6 && ins[3] == meta.glsl_id && ins[4] == GLSL_FABS => {
            Some((Key::Pure { op, ty: ins[1], args: vec![ins[3], ins[4], ins[5]] }, Kind::Imm))
        }
        OP_IMAGE | OP_SAMPLED_IMAGE | OP_IMAGE_QUERY_SIZE_LOD | OP_IMAGE_QUERY_LEVELS
            if ins.len() >= 4 =>
        {
            Some((Key::Img { op, ty: ins[1], args: ins[3..].to_vec() }, Kind::Imm))
        }
        OP_IMAGE_FETCH | OP_IMAGE_SAMPLE_EXPLICIT_LOD | OP_IMAGE_GATHER if ins.len() >= 5 => {
            Some((Key::Img { op, ty: ins[1], args: ins[3..].to_vec() }, Kind::Vol))
        }
        OP_IMAGE_SAMPLE_IMPLICIT_LOD if ins.len() >= 5 => {
            Some((Key::Img { op, ty: ins[1], args: ins[3..].to_vec() }, Kind::SameBlock))
        }
        _ => None,
    }
}
