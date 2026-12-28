//! Module metadata, clobber analysis, zero-page pointer proof, and CFG helpers
//! for [`super::lca_load_hoist`].

use std::collections::{HashMap, HashSet, VecDeque};

use victory_shader::guard_flat::{ZEROS_AT, ZEROS_BYTES};
use victory_spirv::enums::{Decoration, StorageClass, memory_access};
use victory_spirv::ops::Op;

use super::cfg_dom::Intervals;
use super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID,
    OP_DECORATE_STRING, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_LOOP_MERGE,
    OP_SELECTION_MERGE, OP_SWITCH, ops_of,
};

pub(super) const OP_TYPE_INT: u32 = Op::TypeInt as u32;
pub(super) const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
pub(super) const OP_VARIABLE: u32 = Op::Variable as u32;
pub(super) const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
pub(super) const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = Op::InBoundsAccessChain as u32;
pub(super) const OP_LOAD: u32 = Op::Load as u32;
pub(super) const OP_STORE: u32 = Op::Store as u32;
pub(super) const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
pub(super) const OP_IADD: u32 = Op::IAdd as u32;
pub(super) const OP_SELECT: u32 = Op::Select as u32;
pub(super) const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
const OP_EXECUTION_MODE: u32 = Op::ExecutionMode as u32;
const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
const OP_RETURN: u32 = Op::Return as u32;
const OP_RETURN_VALUE: u32 = Op::ReturnValue as u32;
const OP_UNREACHABLE: u32 = Op::Unreachable as u32;
const OP_KILL: u32 = Op::Kill as u32;
const OP_NO_CONTRACTION: u32 = Decoration::NoContraction as u32;
const OP_DEC_VOLATILE: u32 = Decoration::Volatile as u32;
const OP_DEC_COHERENT: u32 = Decoration::Coherent as u32;
const OP_TERMINATE_INVOCATION: u32 = 4416;
const DECORATION_GROUPS: std::ops::RangeInclusive<u32> = 73..=75;
const INTERLOCK_MODES: std::ops::RangeInclusive<u32> = 5366..=5371;
const GLSL_WRITES: [u32; 2] = [35, 51];
const MAX_ZERO_OFFSET: u64 = (ZEROS_BYTES - 64) as u64;

const SC_FUNCTION: u32 = StorageClass::Function as u32;
const SC_PRIVATE: u32 = StorageClass::Private as u32;
const SC_OUTPUT: u32 = StorageClass::Output as u32;
pub(super) const SC_STORAGE_BUFFER: u32 = StorageClass::StorageBuffer as u32;
pub(super) const SC_PHYSICAL: u32 = StorageClass::PhysicalStorageBuffer as u32;

pub(super) struct Block {
    pub(super) label: u32,
    pub(super) label_words: Vec<u32>,
    pub(super) insts: Vec<Vec<u32>>,
}

pub(super) struct ModInfo {
    pub(super) glsl_id: u32,
    pub(super) dec_state: HashMap<u32, u8>,
    pub(super) ptr_class: HashMap<u32, u32>,
    pub(super) u64_types: HashSet<u32>,
    pub(super) u64_consts: HashMap<u32, u64>,
    pub(super) loads_ok: bool,
    pub(super) ro_fns: HashSet<u32>,
    pub(super) widths: super::hoist_gate::Widths,
}

pub(super) fn scan_module(
    w: &[u32],
    insts: &[Inst],
    fns: &[(usize, usize)],
    wants_fresh: bool,
) -> Option<ModInfo> {
    let mut glsl_id = 0u32;
    let mut dec_state: HashMap<u32, u8> = HashMap::new();
    let mut ptr_class: HashMap<u32, u32> = HashMap::new();
    let mut u64_types: HashSet<u32> = HashSet::new();
    let mut u64_consts: HashMap<u32, u64> = HashMap::new();
    let mut var_class: HashMap<u32, u32> = HashMap::new();
    let mut loads_ok = !wants_fresh;
    for &inst in insts {
        let o = ops_of(w, inst);
        match inst.op {
            OP_FUNCTION => break,
            op if DECORATION_GROUPS.contains(&op) => return None,
            OP_EXT_INST_IMPORT if o.len() >= 5 => {
                if o[1..5] == [*b"GLSL", *b".std", *b".450", [0; 4]].map(u32::from_le_bytes) {
                    glsl_id = o[0];
                }
            }
            OP_EXECUTION_MODE if o.get(1).is_some_and(|m| INTERLOCK_MODES.contains(m)) => {
                loads_ok = false;
            }
            OP_DECORATE if o.len() >= 2 => {
                if o[1] == OP_DEC_VOLATILE || o[1] == OP_DEC_COHERENT {
                    loads_ok = false;
                }
                let e = dec_state.entry(o[0]).or_insert(0);
                *e = if o[1] == OP_NO_CONTRACTION && *e <= 1 { 1 } else { 2 };
            }
            OP_MEMBER_DECORATE
                if o.get(2).is_some_and(|&d| d == OP_DEC_VOLATILE || d == OP_DEC_COHERENT) =>
            {
                loads_ok = false;
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                dec_state.insert(o[0], 2);
            }
            OP_TYPE_INT if o.len() == 3 && o[1] == 64 => {
                u64_types.insert(o[0]);
            }
            OP_CONSTANT if o.len() == 4 && u64_types.contains(&o[0]) => {
                u64_consts.insert(o[1], (o[2] as u64) | ((o[3] as u64) << 32));
            }
            OP_TYPE_POINTER if o.len() == 3 => {
                ptr_class.insert(o[0], o[1]);
            }
            OP_VARIABLE if o.len() >= 3 => {
                if let Some(&c) = ptr_class.get(&o[0]) {
                    var_class.insert(o[1], c);
                }
            }
            _ => {}
        }
    }
    let ro_fns = if loads_ok {
        read_only_functions(w, insts, fns, glsl_id, &ptr_class, &var_class)
    } else {
        HashSet::new()
    };
    Some(ModInfo { glsl_id, dec_state, ptr_class, u64_types, u64_consts, loads_ok, ro_fns, widths: super::hoist_gate::Widths::of(w, insts) })
}

fn read_only_functions(
    w: &[u32],
    insts: &[Inst],
    fns: &[(usize, usize)],
    glsl_id: u32,
    ptr_class: &HashMap<u32, u32>,
    var_class: &HashMap<u32, u32>,
) -> HashSet<u32> {
    let mut ro_fns: HashSet<u32> = HashSet::new();
    let mut fn_info = Vec::with_capacity(fns.len());
    for &(fs, fe) in fns {
        let fid = ops_of(w, insts[fs])[1];
        let mut cls = var_class.clone();
        for &inst in &insts[fs..fe] {
            let o = ops_of(w, inst);
            if matches!(
                inst.op,
                OP_VARIABLE
                    | OP_ACCESS_CHAIN
                    | OP_IN_BOUNDS_ACCESS_CHAIN
                    | OP_LOAD
                    | OP_CONVERT_U_TO_PTR
            ) && o.len() >= 2
                && let Some(&c) = ptr_class.get(&o[0])
            {
                cls.insert(o[1], c);
            }
        }
        ro_fns.insert(fid);
        fn_info.push((fid, fs, fe, cls));
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &(fid, fs, fe, ref cls) in &fn_info {
            if !ro_fns.contains(&fid) {
                continue;
            }
            let bad = insts[fs + 1..fe]
                .iter()
                .any(|&i| is_clobber_raw(i.op, ops_of(w, i), glsl_id, cls, &ro_fns));
            if bad {
                ro_fns.remove(&fid);
                changed = true;
            }
        }
    }
    ro_fns
}

pub(super) fn is_clobber_raw(
    op: u32,
    o: &[u32],
    glsl_id: u32,
    ptr_cls: &HashMap<u32, u32>,
    ro_fns: &HashSet<u32>,
) -> bool {
    match op {
        OP_LOAD => !matches!(o.get(3..).unwrap_or(&[]), [] | [memory_access::ALIGNED, _]),
        OP_STORE => {
            o.len() < 2
                || !matches!(o.get(2..).unwrap_or(&[]), [] | [memory_access::ALIGNED, _])
                || !o
                    .first()
                    .and_then(|p| ptr_cls.get(p))
                    .is_some_and(|&c| c == SC_FUNCTION || c == SC_PRIVATE || c == SC_OUTPUT)
        }
        OP_EXT_INST => o.len() < 4 || o[2] != glsl_id || GLSL_WRITES.contains(&o[3]),
        OP_FUNCTION_CALL => o.get(2).is_none_or(|c| !ro_fns.contains(c)),
        other => !super::read_load_cse::harmless(other),
    }
}

pub(super) fn find_zeros(
    entry: &Block,
    defs: &HashMap<u32, (u32, Vec<u32>)>,
    ptr_cls: &HashMap<u32, u32>,
    info: &ModInfo,
) -> HashSet<u32> {
    let mut zeros = HashSet::new();
    for words in &entry.insts {
        let (op, o) = (words[0] & 0xffff, &words[1..]);
        if op == OP_IADD && o.len() == 4 && info.u64_types.contains(&o[0]) {
            for (base, off) in [(o[2], o[3]), (o[3], o[2])] {
                if info.u64_consts.get(&off) == Some(&(ZEROS_AT as u64))
                    && let Some((OP_LOAD, lo)) = defs.get(&base)
                    && lo.len() >= 3
                    && ptr_cls.get(&lo[2]) == Some(&SC_STORAGE_BUFFER)
                {
                    zeros.insert(o[1]);
                }
            }
        }
    }
    zeros
}

pub(super) fn is_safe_spec_ptr(
    ptr: u32,
    defs: &HashMap<u32, (u32, Vec<u32>)>,
    zeros: &HashSet<u32>,
    u64_consts: &HashMap<u32, u64>,
) -> bool {
    if zeros.is_empty() {
        return false;
    }
    let Some((OP_CONVERT_U_TO_PTR, po)) = defs.get(&ptr) else { return false };
    let Some(&addr) = po.get(2) else { return false };
    let is_zero_sel = |id: u32| {
        matches!(defs.get(&id), Some((OP_SELECT, so)) if so.len() >= 5 && zeros.contains(&so[4]))
    };
    if is_zero_sel(addr) {
        return true;
    }
    if let Some((OP_IADD, ao)) = defs.get(&addr)
        && ao.len() >= 4
    {
        for (base, off) in [(ao[2], ao[3]), (ao[3], ao[2])] {
            if is_zero_sel(base) && u64_consts.get(&off).is_some_and(|&v| v <= MAX_ZERO_OFFSET) {
                return true;
            }
        }
    }
    false
}

pub(super) fn path_has_clobber(
    cur: usize,
    list: &[(usize, usize, u32)],
    preds: &[Vec<usize>],
    blk_clob: &[bool],
) -> bool {
    let mut q: VecDeque<usize> = VecDeque::new();
    let mut seen: HashSet<usize> = HashSet::new();
    for &(b, _, _) in list {
        if b != cur && seen.insert(b) {
            q.push_back(b);
        }
    }
    while let Some(u) = q.pop_front() {
        for &p in &preds[u] {
            if p == cur {
                continue;
            }
            if blk_clob[p] {
                return true;
            }
            if seen.insert(p) {
                q.push_back(p);
            }
        }
    }
    false
}

pub(super) fn build_preds(blocks: &[Block]) -> Vec<Vec<usize>> {
    let lbl_to_bi: HashMap<u32, usize> =
        blocks.iter().enumerate().map(|(k, b)| (b.label, k)).collect();
    let mut preds = vec![Vec::new(); blocks.len()];
    for (k, blk) in blocks.iter().enumerate() {
        let Some(term) = blk.insts.last() else { continue };
        let (op, o) = (term[0] & 0xffff, &term[1..]);
        let mut add = |to: u32| {
            if let Some(&t) = lbl_to_bi.get(&to) {
                preds[t].push(k);
            }
        };
        match op {
            OP_BRANCH if !o.is_empty() => add(o[0]),
            OP_BRANCH_CONDITIONAL if o.len() >= 3 => {
                add(o[1]);
                add(o[2]);
            }
            OP_SWITCH if o.len() >= 2 => {
                add(o[1]);
                for pair in o[2..].as_chunks::<2>().0.iter() {
                    add(pair[1]);
                }
            }
            _ => {}
        }
    }
    preds
}

pub(super) fn build_dom(blocks: &[Block]) -> (Intervals, Vec<usize>) {
    let preds = build_preds(blocks);
    let mut succs = vec![Vec::new(); blocks.len()];
    for (t, ps) in preds.iter().enumerate() {
        for &p in ps {
            succs[p].push(t);
        }
    }
    let mut reach = vec![false; blocks.len()];
    let mut q = VecDeque::new();
    reach[0] = true;
    q.push_back(0usize);
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] {
            if !reach[v] {
                reach[v] = true;
                q.push_back(v);
            }
        }
    }
    let (iv, _, idom) = Intervals::build(&reach, &preds);
    (iv, idom)
}

#[inline]
pub(super) fn lca(idom: &[usize], iv: &Intervals, mut a: usize, b: usize) -> usize {
    while a != b && !iv.contains(a, b) {
        let p = idom[a];
        if p == usize::MAX || p == a {
            return 0;
        }
        a = p;
    }
    a
}

#[inline]
pub(super) fn insert_pos(insts: &[Vec<u32>]) -> usize {
    let mut pos = insts.len();
    while pos > 0
        && matches!(
            insts[pos - 1][0] & 0xffff,
            OP_BRANCH
                | OP_BRANCH_CONDITIONAL
                | OP_SWITCH
                | OP_RETURN
                | OP_RETURN_VALUE
                | OP_UNREACHABLE
                | OP_KILL
                | OP_TERMINATE_INVOCATION
                | OP_SELECTION_MERGE
                | OP_LOOP_MERGE
        )
    {
        pos -= 1;
    }
    pos
}

#[inline]
pub(super) fn inst_def_id(words: &[u32]) -> Option<u32> {
    let idx = victory_spirv::opt::defined_id_index((words[0] & 0xffff) as u16)??;
    words.get(1 + idx).copied()
}

#[inline]
pub(super) fn resolve_alias(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    while let Some(&next) = alias.get(&id) {
        if next == id {
            break;
        }
        id = next;
    }
    id
}
