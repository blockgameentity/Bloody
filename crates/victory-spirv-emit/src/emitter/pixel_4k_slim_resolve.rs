//! Interprocedural read-only call, descriptor-resolve, image-query/sample,
//! `OpAccessChain`, `OpConvertUToPtr`, and read-only `OpLoad` dominator-tree CSE
//! for [`super::pixel_4k_slim`].
//!
//! Soundness rules:
//! - Immutable descriptor-table / page-table lookups (`resolve_table_bounds_root`,
//!   `resolve_table_view_root`, `ptr_check_root_reach`, `ptr_check_reach`) are CSE'd
//!   across the entire dominator tree (their backing memory is read-only to the title
//!   shader; the callee bodies are also verified write-free/barrier-free).
//! - General read-only `OpFunctionCall`s (e.g. `typed_ld`), `OpLoad`s of
//!   `PhysicalStorageBuffer` or writable `StorageBuffer`, and `OpImageFetch` /
//!   `OpImageSampleExplicitLod` / `OpImageGather` are CSE'd across the dominator
//!   tree only when the module has zero global writes (or within a single basic
//!   block with no intervening potentially-aliasing write).
//! - `OpImageSampleImplicitLod` is ONLY CSE'd within the same basic block
//!   (preserving quad/derivative control-flow semantics).
//! - `OpLoad` of `UniformConstant` / `NonWritable StorageBuffer` is CSE'd across
//!   the dominator tree.

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::StorageClass;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{find_functions, ops_of, to_words};
use super::ir::{
    FnFacts, ModMeta, OP_ACCESS_CHAIN, OP_CALL, OP_CONTROL_BARRIER, OP_CONVERT_U_TO_PTR,
    OP_COPY_MEMORY, OP_COPY_MEMORY_SIZED, OP_IMAGE, OP_IMAGE_FETCH, OP_IMAGE_GATHER,
    OP_IMAGE_QUERY_LEVELS, OP_IMAGE_QUERY_SIZE_LOD, OP_IMAGE_SAMPLE_EXPLICIT_LOD,
    OP_IMAGE_SAMPLE_IMPLICIT_LOD, OP_IMAGE_WRITE, OP_IN_BOUNDS_ACCESS_CHAIN, OP_LOAD,
    OP_MEMORY_BARRIER, OP_STORE, OP_VARIABLE, analyze_functions, build_cfg, is_atomic_op,
    rebuild_module, rewrite_inst, scan_mod_meta, serialize_fn, split_fn,
};

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ResolveStats {
    pub(super) call_cse: usize,
    pub(super) load_cse: usize,
    pub(super) addr_cse: usize,
    pub(super) img_cse: usize,
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Key {
    Call { ty: u32, callee: u32, args: Vec<u32> },
    Load { ty: u32, ptr: u32, flags: Vec<u32> },
    Addr { op: u32, ty: u32, args: Vec<u32> },
    Img { op: u32, ty: u32, args: Vec<u32> },
}

fn is_clobber_inst(ins: &[u32], local_vars: &HashSet<u32>) -> bool {
    let op = ins[0] & 0xffff;
    match op {
        OP_STORE if ins.len() >= 3 => !local_vars.contains(&ins[1]),
        OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED | OP_IMAGE_WRITE | OP_CONTROL_BARRIER
        | OP_MEMORY_BARRIER => true,
        x => is_atomic_op(x),
    }
}

fn is_immutable_load_ptr(
    ptr: u32,
    meta: &ModMeta,
    var_base_sc: &HashMap<u32, u32>,
    ptr_non_writable: &HashSet<u32>,
) -> bool {
    if ptr_non_writable.contains(&ptr) {
        return true;
    }
    if let Some(&sc) = var_base_sc.get(&ptr) {
        if sc == StorageClass::UniformConstant as u32 {
            return true;
        }
        if sc == StorageClass::StorageBuffer as u32 && meta.is_non_writable_var(ptr) {
            return true;
        }
    }
    false
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, ResolveStats)> {
    let (w, insts) = to_words(bytes)?;
    let meta = scan_mod_meta(&w, &insts);
    if meta.first_fn >= insts.len() {
        return None;
    }
    let facts = analyze_functions(&w, &insts, &meta);
    let fns = find_functions(&insts);
    let mut stats = ResolveStats::default();
    let mut fn_words: Vec<Vec<u32>> = Vec::with_capacity(fns.len());
    let mut any_changed = false;

    // Precompute global variable storage classes & non-writable root pointers.
    let mut global_local_vars: HashSet<u32> = HashSet::default();
    let mut var_sc: HashMap<u32, u32> = meta.var_storage.clone();
    let mut nw_ptrs: HashSet<u32> = HashSet::default();
    for &inst in &insts[..meta.first_fn] {
        let o = ops_of(&w, inst);
        if inst.op == OP_VARIABLE && o.len() >= 3 {
            let (pty, vid, sc) = (o[0], o[1], o[2]);
            var_sc.insert(vid, sc);
            if sc == StorageClass::UniformConstant as u32
                || (sc == StorageClass::StorageBuffer as u32
                    && (meta.is_non_writable_var(vid) || meta.var_is_non_writable_type(pty)))
            {
                nw_ptrs.insert(vid);
            }
        }
    }
    for &inst in &insts[meta.first_fn..] {
        let o = ops_of(&w, inst);
        if inst.op == OP_VARIABLE && o.len() >= 3 {
            let sc = o[2];
            if sc == StorageClass::Function as u32
                || sc == StorageClass::Private as u32
                || sc == StorageClass::Output as u32
            {
                global_local_vars.insert(o[1]);
            }
        }
    }

    for &(fstart, fend) in &fns {
        let (mut header, mut blocks) = split_fn(&w, &insts, fstart, fend);
        if blocks.is_empty() {
            fn_words.push(serialize_fn(&header, &blocks));
            continue;
        }
        let mut local_vars = global_local_vars.clone();
        let mut fn_var_sc = var_sc.clone();
        let mut fn_nw_ptrs = nw_ptrs.clone();
        for b in &blocks {
            for ins in &b.insts {
                let op = ins[0] & 0xffff;
                if op == OP_VARIABLE && ins.len() >= 4 {
                    fn_var_sc.insert(ins[2], ins[3]);
                    if ins[3] == StorageClass::Function as u32 {
                        local_vars.insert(ins[2]);
                    }
                } else if op == OP_CONVERT_U_TO_PTR && ins.len() == 4 {
                    fn_var_sc.insert(ins[2], StorageClass::PhysicalStorageBuffer as u32);
                } else if matches!(op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN) && ins.len() >= 4 {
                    let base = ins[3];
                    if let Some(&sc) = fn_var_sc.get(&base) {
                        fn_var_sc.insert(ins[2], sc);
                    }
                    if fn_nw_ptrs.contains(&base) {
                        fn_nw_ptrs.insert(ins[2]);
                    }
                }
            }
        }

        let cfg = build_cfg(&blocks);
        // Track whether any block contains a non-local memory write / atomic / barrier.
        let mut dom_imm: HashMap<Key, u32> = HashMap::default();
        let mut dom_vol: HashMap<Key, u32> = HashMap::default();
        let mut repl: HashMap<u32, u32> = HashMap::default();
        let mut fn_changed = false;

        // Iterative dominator-tree DFS preserving exact scopes on push/pop.
        struct Frame {
            bi: usize,
            child_idx: usize,
            added_imm: Vec<Key>,
            added_vol: Vec<Key>,
            saved_vol: Option<HashMap<Key, u32>>,
        }
        let mut stack = vec![Frame {
            bi: 0,
            child_idx: 0,
            added_imm: Vec::new(),
            added_vol: Vec::new(),
            saved_vol: None,
        }];
        let mut visited_entry = false;
        while let Some(top) = stack.last_mut() {
            if top.child_idx == 0 && (!visited_entry || top.bi != 0) {
                visited_entry = true;
                let bi = top.bi;
                let mut local_img_implicit: HashMap<Key, u32> = HashMap::default();
                let mut local_vol: HashMap<Key, u32> = HashMap::default();
                let mut block_has_clobber = false;
                let mut kept = Vec::with_capacity(blocks[bi].insts.len());
                for mut ins in blocks[bi].insts.drain(..) {
                    if !repl.is_empty() {
                        rewrite_inst(&mut ins, &repl);
                    }
                    let op = ins[0] & 0xffff;
                    // Check if instruction clobbers general memory / calls.
                    let clobbers = is_clobber_inst(&ins, &local_vars)
                        || (op == OP_CALL && ins.len() >= 4 && !facts.read_only.contains(&ins[3]));
                    if clobbers && !facts.no_global_writes {
                        block_has_clobber = true;
                        local_vol.clear();
                        local_img_implicit.clear();
                    }

                    // Candidate CSE key.
                    let key_info = classify_inst(
                        &ins,
                        &meta,
                        &facts,
                        &fn_var_sc,
                        &fn_nw_ptrs,
                    );
                    if let Some((key, kind)) = key_info {
                        match kind {
                            Kind::Imm => {
                                if let Some(&prev) = dom_imm.get(&key) {
                                    let res = result_id(&ins);
                                    repl.insert(res, prev);
                                    bump_stat(&mut stats, &key);
                                    fn_changed = true;
                                    continue;
                                }
                                let res = result_id(&ins);
                                dom_imm.insert(key.clone(), res);
                                top.added_imm.push(key);
                            }
                            Kind::Vol => {
                                if facts.no_global_writes {
                                    if let Some(&prev) = dom_vol.get(&key) {
                                        let res = result_id(&ins);
                                        repl.insert(res, prev);
                                        bump_stat(&mut stats, &key);
                                        fn_changed = true;
                                        continue;
                                    }
                                    let res = result_id(&ins);
                                    dom_vol.insert(key.clone(), res);
                                    top.added_vol.push(key);
                                } else {
                                    // When the module has global writes, keep volatile
                                    // loads/calls strictly within the same clobber-free
                                    // block span (loop- and sibling-safe).
                                    if let Some(&prev) = local_vol.get(&key) {
                                        let res = result_id(&ins);
                                        repl.insert(res, prev);
                                        bump_stat(&mut stats, &key);
                                        fn_changed = true;
                                        continue;
                                    }
                                    let res = result_id(&ins);
                                    local_vol.insert(key, res);
                                }
                            }
                            Kind::SameBlockOnly => {
                                if let Some(&prev) = local_img_implicit.get(&key) {
                                    let res = result_id(&ins);
                                    repl.insert(res, prev);
                                    bump_stat(&mut stats, &key);
                                    fn_changed = true;
                                    continue;
                                }
                                let res = result_id(&ins);
                                local_img_implicit.insert(key, res);
                            }
                        }
                    }
                    kept.push(ins);
                }
                blocks[bi].insts = kept;
                let _ = (block_has_clobber, &mut top.saved_vol);
            }
            if top.child_idx < cfg.children[top.bi].len() {
                let child = cfg.children[top.bi][top.child_idx];
                top.child_idx += 1;
                stack.push(Frame {
                    bi: child,
                    child_idx: 0,
                    added_imm: Vec::new(),
                    added_vol: Vec::new(),
                    saved_vol: None,
                });
            } else {
                let frame = stack.pop().unwrap();
                for k in frame.added_imm {
                    dom_imm.remove(&k);
                }
                if let Some(prev) = frame.saved_vol {
                    dom_vol = prev;
                } else {
                    for k in frame.added_vol {
                        dom_vol.remove(&k);
                    }
                }
            }
        }

        if fn_changed {
            for h in &mut header {
                rewrite_inst(h, &repl);
            }
            // Rewrite any remaining uses in blocks visited earlier (e.g. loop back-edges).
            for b in &mut blocks {
                for ins in &mut b.insts {
                    rewrite_inst(ins, &repl);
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
    SameBlockOnly,
}

fn result_id(ins: &[u32]) -> u32 {
    let op = ins[0] & 0xffff;
    let idx = defined_id_index(op as u16).flatten().unwrap_or(1);
    ins[1 + idx]
}

fn bump_stat(st: &mut ResolveStats, k: &Key) {
    match k {
        Key::Call { .. } => st.call_cse += 1,
        Key::Load { .. } => st.load_cse += 1,
        Key::Addr { .. } => st.addr_cse += 1,
        Key::Img { .. } => st.img_cse += 1,
    }
}

fn classify_inst(
    ins: &[u32],
    meta: &ModMeta,
    facts: &FnFacts,
    var_sc: &HashMap<u32, u32>,
    nw_ptrs: &HashSet<u32>,
) -> Option<(Key, Kind)> {
    let op = ins[0] & 0xffff;
    match op {
        OP_CALL if ins.len() >= 4 => {
            let (ty, callee) = (ins[1], ins[3]);
            let args = ins[4..].to_vec();
            if facts.immutable_desc.contains(&callee) {
                return Some((Key::Call { ty, callee, args }, Kind::Imm));
            }
            if facts.read_only.contains(&callee) {
                return Some((Key::Call { ty, callee, args }, Kind::Vol));
            }
            None
        }
        OP_LOAD if ins.len() >= 4 => {
            let (ty, ptr) = (ins[1], ins[3]);
            let flags = ins[4..].to_vec();
            // Reject volatile loads (bit 0 = 0x1).
            if flags.first().is_some_and(|&f| (f & 0x1) != 0) {
                return None;
            }
            if is_immutable_load_ptr(ptr, meta, var_sc, nw_ptrs) {
                return Some((Key::Load { ty, ptr, flags }, Kind::Imm));
            }
            let sc = var_sc.get(&ptr).copied();
            if sc == Some(StorageClass::PhysicalStorageBuffer as u32)
                || sc == Some(StorageClass::StorageBuffer as u32)
                || (sc.is_none() && !meta.ptr_storage.contains_key(&ty))
            {
                // Avoid CSEing Function/Private/Output/Input/Workgroup loads here.
                if !matches!(
                    sc,
                    Some(x)
                        if x == StorageClass::Function as u32
                            || x == StorageClass::Private as u32
                            || x == StorageClass::Output as u32
                            || x == StorageClass::Input as u32
                            || x == StorageClass::Workgroup as u32
                ) {
                    return Some((Key::Load { ty, ptr, flags }, Kind::Vol));
                }
            }
            None
        }
        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if ins.len() >= 4 => {
            let (ty, args) = (ins[1], ins[3..].to_vec());
            Some((Key::Addr { op, ty, args }, Kind::Imm))
        }
        OP_CONVERT_U_TO_PTR if ins.len() == 4 => {
            let (ty, args) = (ins[1], vec![ins[3]]);
            Some((Key::Addr { op, ty, args }, Kind::Imm))
        }
        OP_IMAGE | OP_IMAGE_QUERY_SIZE_LOD | OP_IMAGE_QUERY_LEVELS if ins.len() >= 4 => {
            let (ty, args) = (ins[1], ins[3..].to_vec());
            Some((Key::Img { op, ty, args }, Kind::Imm))
        }
        OP_IMAGE_FETCH | OP_IMAGE_SAMPLE_EXPLICIT_LOD | OP_IMAGE_GATHER if ins.len() >= 5 => {
            let (ty, args) = (ins[1], ins[3..].to_vec());
            Some((Key::Img { op, ty, args }, Kind::Vol))
        }
        OP_IMAGE_SAMPLE_IMPLICIT_LOD if ins.len() >= 5 => {
            let (ty, args) = (ins[1], ins[3..].to_vec());
            Some((Key::Img { op, ty, args }, Kind::SameBlockOnly))
        }
        _ => None,
    }
}
