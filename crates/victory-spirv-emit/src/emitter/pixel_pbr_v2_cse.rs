//! Both-arms immutable descriptor hoisting + dominator-tree CSE for
//! [`super::pixel_pbr_v2`].
//!
//! Deduplicates `UniformConstant` loads, `PhysicalStorageBuffer` loads
//! (clobber-safe), 64-bit address `OpIAdd`s, `OpConvertUToPtr`,
//! `OpAccessChain`, `OpCompositeExtract`, pure ALU/FP/GLSL extinsts (including
//! `UnpackHalf2x16`, `Fma`, `NMin`/`NMax`, `UMin`/`UMAX`/`SMin`/`SMax`, `Sqrt`,
//! `InverseSqrt`), `OpSelect`, `OpIsNan`, and read-only helper `OpFunctionCall`s.

#[path = "pixel_pbr_v2_hoist.rs"]
mod hoist;

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;

use super::super::guard_spv::{find_functions, to_words};
use super::ir::{
    GLSL_CEIL, GLSL_COS, GLSL_EXP2, GLSL_FABS, GLSL_FLOOR, GLSL_FMA, GLSL_FRACT,
    GLSL_INVERSE_SQRT, GLSL_LOG2, GLSL_NMAX, GLSL_NMIN, GLSL_ROUND_EVEN, GLSL_SIN, GLSL_SMAX,
    GLSL_SMIN, GLSL_SQRT, GLSL_TRUNC, GLSL_UMAX, GLSL_UMIN, GLSL_UNPACK_HALF2X16, ModMeta,
    OP_ACCESS_CHAIN, OP_BITCAST, OP_BITFIELD_S_EXTRACT, OP_BITFIELD_U_EXTRACT, OP_BITWISE_AND,
    OP_BITWISE_OR, OP_BITWISE_XOR, OP_CALL, OP_COMPOSITE_CONSTRUCT, OP_COMPOSITE_EXTRACT,
    OP_CONTROL_BARRIER, OP_CONVERT_STOF, OP_CONVERT_U_TO_PTR, OP_CONVERT_UTOF, OP_COPY_MEMORY,
    OP_COPY_MEMORY_SIZED, OP_EXT_INST, OP_FADD, OP_FDIV, OP_FMUL, OP_FNEGATE, OP_FORD_EQ,
    OP_FORD_GE, OP_FORD_GT, OP_FORD_LE, OP_FORD_LT, OP_FORD_NE, OP_FSUB, OP_IADD, OP_IEQUAL,
    OP_IMAGE, OP_IMAGE_FETCH, OP_IMAGE_GATHER, OP_IMAGE_QUERY_LEVELS, OP_IMAGE_QUERY_SIZE_LOD,
    OP_IMAGE_SAMPLE_EXPLICIT_LOD, OP_IMAGE_SAMPLE_IMPLICIT_LOD, OP_IMAGE_WRITE, OP_IMUL,
    OP_IN_BOUNDS_ACCESS_CHAIN, OP_INOT_EQUAL, OP_IS_NAN, OP_ISUB, OP_LOAD, OP_LOGICAL_AND,
    OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_MEMORY_BARRIER, OP_NOT, OP_SAMPLED_IMAGE, OP_SELECT,
    OP_SGREATER_EQUAL, OP_SGREATER_THAN, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_ARITHMETIC,
    OP_SHIFT_RIGHT_LOGICAL, OP_SLESS_EQUAL, OP_SLESS_THAN, OP_STORE, OP_S_CONVERT,
    OP_UGREATER_EQUAL, OP_UGREATER_THAN, OP_ULESS_EQUAL, OP_ULESS_THAN, OP_UMUL_EXTENDED,
    OP_U_CONVERT, OP_VARIABLE, analyze_fns, build_cfg, def_id_of, is_atomic_op, rebuild_module,
    rewrite_inst, scan_mod_meta, serialize_fn, split_fn,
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
pub(super) enum Key {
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

#[derive(Clone, Copy)]
enum CseMode {
    /// Hoist descriptors + pure ops, full dominator-tree CSE.
    Full,
    /// Hoist descriptors only, full dominator-tree CSE.
    DescHoistAllDom,
    /// Hoist descriptors only, descriptor/addr/img/extract/ro-call CSE (no extra ALU live ranges).
    DescOnly,
    /// No hoisting, cross-block CSE for immutable loads + ro-calls only; same-block for pure/addr.
    ImmAndSameBlock,
    /// No hoisting, full dominator-tree CSE.
    DomAll,
    /// No hoisting, same-block CSE only (zero cross-block register-pressure growth).
    SameBlockOnly,
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, CseStats)> {
    run_inner(bytes, CseMode::Full)
}

pub(super) fn run_desc_hoist_all_dom(bytes: &[u8]) -> Option<(Vec<u8>, CseStats)> {
    run_inner(bytes, CseMode::DescHoistAllDom)
}

pub(super) fn run_desc_only(bytes: &[u8]) -> Option<(Vec<u8>, CseStats)> {
    run_inner(bytes, CseMode::DescOnly)
}

pub(super) fn run_imm_and_same_block(bytes: &[u8]) -> Option<(Vec<u8>, CseStats)> {
    run_inner(bytes, CseMode::ImmAndSameBlock)
}

pub(super) fn run_dom_only(bytes: &[u8]) -> Option<(Vec<u8>, CseStats)> {
    run_inner(bytes, CseMode::DomAll)
}

pub(super) fn run_same_block_only(bytes: &[u8]) -> Option<(Vec<u8>, CseStats)> {
    run_inner(bytes, CseMode::SameBlockOnly)
}

fn run_inner(bytes: &[u8], mode: CseMode) -> Option<(Vec<u8>, CseStats)> {
    let do_hoist = matches!(mode, CseMode::Full | CseMode::DescHoistAllDom | CseMode::DescOnly);
    let hoist_pure = matches!(mode, CseMode::Full);
    let cse_pure = matches!(
        mode,
        CseMode::Full
            | CseMode::DescHoistAllDom
            | CseMode::DomAll
            | CseMode::ImmAndSameBlock
            | CseMode::SameBlockOnly
    );
    let same_block_only = matches!(mode, CseMode::SameBlockOnly);
    let imm_and_same_block = matches!(mode, CseMode::ImmAndSameBlock);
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

        // Step 1: hoist identical immutable/pure ops from both arms of 2-way selections.
        let (hoisted, hoist_repl) = if do_hoist {
            hoist::hoist_both_arms(
                &mut blocks,
                &meta,
                &var_sc,
                &nw_ptrs,
                facts.no_global_writes,
                &facts.read_only,
                hoist_pure,
            )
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
                    if let Some((key, raw_kind)) =
                        classify(&ins, &meta, &var_sc, &nw_ptrs, &facts.read_only, facts.no_global_writes, cse_pure)
                        && let Some(res) = def_id_of(&ins)
                    {
                        let kind = if same_block_only
                            || (imm_and_same_block
                                && !matches!(key, Key::UcLoad { .. } | Key::PsbLoad { .. })
                                && (ins[0] & 0xffff) != OP_CALL)
                        {
                            Kind::SameBlock
                        } else {
                            raw_kind
                        };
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
    meta: &ModMeta,
    var_sc: &HashMap<u32, u32>,
    nw_ptrs: &HashSet<u32>,
    read_only_fns: &HashSet<u32>,
    no_global_writes: bool,
    allow_pure: bool,
) -> Option<(Key, Kind)> {
    let op = ins[0] & 0xffff;
    match op {
        OP_LOAD if ins.len() >= 4 => {
            let flags = ins[4..].to_vec();
            if flags.first().is_some_and(|&f| (f & 1) != 0) {
                return None;
            }
            let sc = var_sc.get(&ins[3]).copied();
            if sc == Some(StorageClass::UniformConstant as u32)
                || nw_ptrs.contains(&ins[3])
                || (no_global_writes && sc == Some(StorageClass::StorageBuffer as u32))
            {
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
        OP_IMAGE | OP_IMAGE_QUERY_SIZE_LOD | OP_IMAGE_QUERY_LEVELS if ins.len() >= 4 => {
            Some((Key::Img { op, ty: ins[1], args: ins[3..].to_vec() }, Kind::Imm))
        }
        // Never move `OpSampledImage` out of its consumer's basic block.
        OP_SAMPLED_IMAGE if ins.len() >= 4 => {
            Some((Key::Img { op, ty: ins[1], args: ins[3..].to_vec() }, Kind::SameBlock))
        }
        OP_IMAGE_FETCH | OP_IMAGE_SAMPLE_EXPLICIT_LOD | OP_IMAGE_GATHER if ins.len() >= 5 => {
            Some((Key::Img { op, ty: ins[1], args: ins[3..].to_vec() }, Kind::Vol))
        }
        OP_IMAGE_SAMPLE_IMPLICIT_LOD if ins.len() >= 5 => {
            Some((Key::Img { op, ty: ins[1], args: ins[3..].to_vec() }, Kind::SameBlock))
        }
        _ if !allow_pure => None,
        OP_IMUL if ins.len() == 5 => {
            let (a, b) = if ins[3] <= ins[4] { (ins[3], ins[4]) } else { (ins[4], ins[3]) };
            Some((Key::Addr { op, ty: ins[1], args: vec![a, b] }, Kind::Imm))
        }
        OP_CALL if ins.len() >= 4 && read_only_fns.contains(&ins[3]) => {
            Some((Key::Pure { op, ty: ins[1], args: ins[3..].to_vec() }, Kind::Vol))
        }
        OP_COMPOSITE_CONSTRUCT | OP_BITFIELD_U_EXTRACT | OP_BITFIELD_S_EXTRACT
        | OP_UMUL_EXTENDED
            if ins.len() >= 4 =>
        {
            Some((Key::Pure { op, ty: ins[1], args: ins[3..].to_vec() }, Kind::Imm))
        }
        OP_ISUB | OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC
        | OP_FMUL | OP_FADD | OP_FSUB | OP_FDIV
            if ins.len() == 5 =>
        {
            Some((Key::Pure { op, ty: ins[1], args: vec![ins[3], ins[4]] }, Kind::Imm))
        }
        OP_BITCAST | OP_U_CONVERT | OP_S_CONVERT | OP_CONVERT_UTOF | OP_CONVERT_STOF
        | OP_LOGICAL_NOT | OP_NOT | OP_FNEGATE | OP_IS_NAN
            if ins.len() == 4 =>
        {
            Some((Key::Pure { op, ty: ins[1], args: vec![ins[3]] }, Kind::Imm))
        }
        OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR | OP_LOGICAL_AND | OP_LOGICAL_OR
        | OP_IEQUAL | OP_INOT_EQUAL | OP_FORD_EQ | OP_FORD_NE
            if ins.len() == 5 =>
        {
            let (a, b) = if ins[3] <= ins[4] { (ins[3], ins[4]) } else { (ins[4], ins[3]) };
            Some((Key::Pure { op, ty: ins[1], args: vec![a, b] }, Kind::Imm))
        }
        OP_UGREATER_EQUAL | OP_ULESS_EQUAL | OP_ULESS_THAN | OP_UGREATER_THAN
        | OP_SGREATER_EQUAL | OP_SLESS_EQUAL | OP_SLESS_THAN | OP_SGREATER_THAN
        | OP_FORD_LT | OP_FORD_LE | OP_FORD_GT | OP_FORD_GE
            if ins.len() == 5 =>
        {
            Some((Key::Pure { op, ty: ins[1], args: vec![ins[3], ins[4]] }, Kind::Imm))
        }
        OP_SELECT if ins.len() == 6 => {
            Some((Key::Pure { op, ty: ins[1], args: vec![ins[3], ins[4], ins[5]] }, Kind::Imm))
        }
        OP_EXT_INST
            if meta.glsl_id != 0
                && ins.len() >= 6
                && ins[3] == meta.glsl_id
                && matches!(
                    ins[4],
                    GLSL_UNPACK_HALF2X16
                        | GLSL_FABS
                        | GLSL_FMA
                        | GLSL_NMIN
                        | GLSL_NMAX
                        | GLSL_UMIN
                        | GLSL_UMAX
                        | GLSL_SMIN
                        | GLSL_SMAX
                        | GLSL_SQRT
                        | GLSL_INVERSE_SQRT
                        | GLSL_EXP2
                        | GLSL_LOG2
                        | GLSL_SIN
                        | GLSL_COS
                        | GLSL_FLOOR
                        | GLSL_CEIL
                        | GLSL_FRACT
                        | GLSL_ROUND_EVEN
                        | GLSL_TRUNC
                ) =>
        {
            Some((Key::Pure { op, ty: ins[1], args: ins[3..].to_vec() }, Kind::Imm))
        }
        _ => None,
    }
}
