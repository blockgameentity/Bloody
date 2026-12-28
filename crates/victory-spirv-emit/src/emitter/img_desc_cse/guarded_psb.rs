//! Canonical-address CSE for guarded `PhysicalStorageBuffer` descriptor loads
//! inside dominated identical-condition `if (cond)` diamonds.
//!
//! `psb_load_hoist` keys only on raw pointer SSA IDs, so when shaders like
//! `TL_PS_NoDir_PBR_MATERIAL_STANDARD` (`000d0757f026318b`) recompute
//! `%ptr = OpConvertUToPtr(OpIAdd(%base, %off))` inside each `if (%cond)` arm,
//! identical guarded loads stay duplicated (`%9723`, `%9783`, `%9828`, `%10156`).
//!
//! This sub-pass value-numbers pure address arithmetic (`OpIAdd`, `OpBitwiseAnd`,
//! `OpShiftLeftLogical`, `OpShiftRightLogical`, `OpUConvert`) and merges
//! kill-free dominated `if (cond)` diamond loads sharing `(cond, ty, addr_key,
//! mem_access)` via a single `OpPhi` at the first diamond's merge block.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::{Decoration, Dim, StorageClass, memory_access};
use victory_spirv::ops::Op;

use super::super::guard_spv::{
    Inst, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FUNCTION,
    OP_FUNCTION_END, OP_LABEL, OP_SELECTION_MERGE, build_cfg, def_id, encode, find_functions,
    is_id_annotation, ops_of, rewrite_values, to_bytes, to_words,
};

const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_TYPE_IMAGE: u32 = Op::TypeImage as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_CONSTANT_NULL: u32 = Op::ConstantNull as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_IADD: u32 = Op::IAdd as u32;
const OP_BITWISE_AND: u32 = Op::BitwiseAnd as u32;
const OP_SHL: u32 = Op::ShiftLeftLogical as u32;
const OP_SHR_L: u32 = Op::ShiftRightLogical as u32;
const OP_UCONVERT: u32 = Op::UConvert as u32;
const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
const OP_IMAGE_WRITE: u32 = Op::ImageWrite as u32;
const OP_COPY_MEMORY: u32 = Op::CopyMemory as u32;
const OP_COPY_MEMORY_SIZED: u32 = Op::CopyMemorySized as u32;
const OP_CONTROL_BARRIER: u32 = Op::ControlBarrier as u32;
const OP_MEMORY_BARRIER: u32 = Op::MemoryBarrier as u32;
const OP_DECORATE: u32 = Op::Decorate as u32;
const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
const OP_DECORATE_STRING: u32 = 5632;
const OP_MEMBER_DECORATE: u32 = Op::MemberDecorate as u32;
const OP_EXECUTION_MODE: u32 = Op::ExecutionMode as u32;
const SC_PSB: u32 = StorageClass::PhysicalStorageBuffer as u32;
const DEC_VOLATILE: u32 = Decoration::Volatile as u32;
const DEC_COHERENT: u32 = Decoration::Coherent as u32;
const SEM_NON_WG_MASK: u32 = 0x2 | 0x40 | 0x80 | 0x800 | 0x1000 | 0x2000;

#[derive(Clone, PartialEq, Eq, Hash)]
enum AddrKey {
    Base(u32),
    Op(u32, u32, u32), // (op, arg0, arg1) canonicalized
    UConv(u32, u32),   // (ty, arg)
}

#[derive(Clone, Copy)]
struct Diamond {
    hdr: usize,
    merge: usize,
    cond: u32,
    exit_pred: usize,
}

#[inline]
fn plain(access: &[u32]) -> bool {
    matches!(access, [] | [memory_access::ALIGNED, _])
}

fn doms(idom: &[usize], reachable: &[bool], a: usize, mut b: usize) -> bool {
    if !reachable[a] || !reachable[b] {
        return false;
    }
    while b != a && b != idom[b] {
        b = idom[b];
    }
    b == a
}

pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (mut w, insts) = to_words(bytes)?;
    let mut glsl = None;
    let mut widths: HashMap<u32, u32> = HashMap::new();
    let mut ptr_cls: HashMap<u32, u32> = HashMap::new();
    let mut img_tys: HashSet<u32> = HashSet::new();
    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    let mut const_u64: HashMap<u32, u64> = HashMap::new();
    let mut null_of: HashMap<u32, u32> = HashMap::new();
    let mut decorated: HashSet<u32> = HashSet::new();
    let mut first_fn = insts.len();
    for (idx, &i) in insts.iter().enumerate() {
        let o = ops_of(&w, i);
        if i.op == OP_FUNCTION {
            first_fn = idx;
            break;
        }
        if (73..=75).contains(&i.op) {
            return None;
        }
        match i.op {
            OP_EXT_INST_IMPORT if o.len() == 5 && o[1..5] == [*b"GLSL", *b".std", *b".450", [0; 4]].map(u32::from_le_bytes) => glsl = Some(o[0]),
            OP_EXECUTION_MODE if o.get(1).is_some_and(|m| (5366..=5371).contains(m)) => return None,
            OP_DECORATE if o.len() >= 2 => {
                if o[1] == DEC_VOLATILE || o[1] == DEC_COHERENT {
                    return None;
                }
                decorated.insert(o[0]);
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => _ = decorated.insert(o[0]),
            OP_MEMBER_DECORATE if o.len() >= 3 && (o[2] == DEC_VOLATILE || o[2] == DEC_COHERENT) => return None,
            OP_TYPE_INT if o.len() == 3 => _ = widths.insert(o[0], o[1]),
            OP_TYPE_IMAGE if o.len() >= 3 && o[2] != Dim::Buffer as u32 => _ = img_tys.insert(o[0]),
            OP_TYPE_POINTER if o.len() == 3 => _ = ptr_cls.insert(o[0], o[1]),
            OP_CONSTANT if o.len() == 3 && widths.get(&o[0]) == Some(&32) => _ = const_u32.insert(o[1], o[2]),
            OP_CONSTANT if o.len() == 4 && widths.get(&o[0]) == Some(&64) => {
                const_u64.insert(o[1], u64::from(o[2]) | (u64::from(o[3]) << 32));
            }
            OP_CONSTANT_NULL if o.len() == 2 => _ = null_of.insert(o[0], o[1]),
            _ => {}
        }
    }
    let _ = const_u64;

    let mut next_id = w[3];
    let mut new_consts: Vec<Vec<u32>> = Vec::new();
    let mut drop_inst: HashSet<usize> = HashSet::new();
    let mut merge_phis: HashMap<usize, Vec<Vec<u32>>> = HashMap::new(); // inst idx of OpLabel -> phis
    let mut fn_remaps: Vec<(usize, usize, HashMap<u32, u32>)> = Vec::new();
    let mut total_saved = 0usize;

    for (fs, fe) in find_functions(&insts) {
        let Some(cfg) = build_cfg(&w, &insts, fs + 1, fe) else { continue };
        let n = cfg.blocks.len();
        let lbl_to_bi: HashMap<u32, usize> = cfg.blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
        let mut preds = vec![Vec::new(); n];
        for u in 0..n {
            if cfg.reachable[u] {
                for &v in &cfg.succs[u] {
                    preds[v].push(u);
                }
            }
        }
        let mut def_inst: HashMap<u32, Inst> = HashMap::new();
        let mut var_cls: HashMap<u32, u32> = HashMap::new();
        let mut non_buf_imgs: HashSet<u32> = HashSet::new();
        for &i in &insts[..fs] {
            let o = ops_of(&w, i);
            if i.op == Op::Variable as u32 && o.len() >= 3 && let Some(&c) = ptr_cls.get(&o[0]) {
                var_cls.insert(o[1], c);
            }
        }
        for &i in &insts[fs + 1..fe] {
            if let Some(id) = def_id(&w, i) {
                def_inst.insert(id, i);
                let o = ops_of(&w, i);
                if let Some(&t) = o.first() {
                    if let Some(&c) = ptr_cls.get(&t) {
                        var_cls.insert(id, c);
                    }
                    if img_tys.contains(&t) {
                        non_buf_imgs.insert(id);
                    }
                }
            }
        }
        let is_kill = |i: Inst| -> bool {
            let o = ops_of(&w, i);
            match i.op {
                OP_LOAD => o.len() < 3 || !plain(&o[3..]),
                OP_STORE => {
                    o.len() < 2
                        || !plain(&o[2..])
                        || !var_cls.get(&o[0]).is_some_and(|&c| {
                            c == StorageClass::Function as u32
                                || c == StorageClass::Private as u32
                                || c == StorageClass::Output as u32
                                || c == StorageClass::Workgroup as u32
                        })
                }
                OP_IMAGE_WRITE => !o.first().is_some_and(|img| non_buf_imgs.contains(img)),
                OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => {
                    let sem = if i.op == OP_CONTROL_BARRIER { o.get(2) } else { o.get(1) };
                    sem.and_then(|id| const_u32.get(id)).is_none_or(|&s| s & SEM_NON_WG_MASK != 0)
                }
                OP_EXT_INST => o.len() < 4 || Some(o[2]) != glsl || matches!(o[3], 35 | 51),
                OP_FUNCTION_CALL | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED => true,
                op if (227..=242).contains(&op) || (98..=99).contains(&op) => true,
                op => !super::super::read_load_cse::harmless(op),
            }
        };
        let kill_inst: Vec<bool> = insts[fs + 1..fe].iter().map(|&i| is_kill(i)).collect();
        let kill_blk: Vec<bool> = (0..n)
            .map(|b| {
                let (_, bs, be) = cfg.blocks[b];
                cfg.reachable[b] && kill_inst[bs - (fs + 1)..be - (fs + 1)].iter().any(|&k| k)
            })
            .collect();
        let mut back_edges = HashSet::new();
        for u in 0..n {
            if cfg.reachable[u] {
                for &v in &cfg.succs[u] {
                    if doms(&cfg.idom, &cfg.reachable, v, u) {
                        back_edges.insert((u, v));
                    }
                }
            }
        }
        let kill_free = |src: usize, sa: usize, dst: usize, db: usize| -> bool {
            let base = fs + 1;
            if src == dst {
                return sa <= db && !kill_inst[sa - base..db - base].iter().any(|&x| x);
            }
            if kill_inst[sa - base..cfg.blocks[src].2 - base].iter().any(|&x| x)
                || kill_inst[cfg.blocks[dst].1 - base..db - base].iter().any(|&x| x)
            {
                return false;
            }
            let (mut seen, mut stack) = (HashSet::from([dst]), vec![dst]);
            while let Some(x) = stack.pop() {
                for &p in &preds[x] {
                    if back_edges.contains(&(p, x)) || !cfg.reachable[p] {
                        continue;
                    }
                    if p == src {
                        seen.insert(src);
                        continue;
                    }
                    if seen.insert(p) {
                        if kill_blk[p] {
                            return false;
                        }
                        stack.push(p);
                    }
                }
            }
            seen.contains(&src)
        };
        // Find simple `if (c) { then } -> merge` diamonds.
        let mut diamond_of: HashMap<usize, Diamond> = HashMap::new();
        for h in 0..n {
            let (_, bs, be) = cfg.blocks[h];
            if !cfg.reachable[h]
                || be - bs < 3
                || insts[be - 2].op != OP_SELECTION_MERGE
                || insts[be - 1].op != OP_BRANCH_CONDITIONAL
            {
                continue;
            }
            let (m_lbl, bo) = (ops_of(&w, insts[be - 2])[0], ops_of(&w, insts[be - 1]));
            if bo[2] != m_lbl {
                continue;
            }
            let (Some(&t), Some(&m)) = (lbl_to_bi.get(&bo[1]), lbl_to_bi.get(&m_lbl)) else { continue };
            if preds[t].len() != 1 || preds[m].len() != 2 {
                continue;
            }
            let exit_pred = if preds[m][0] == h { preds[m][1] } else { preds[m][0] };
            if exit_pred != h && doms(&cfg.idom, &cfg.reachable, t, exit_pred) {
                diamond_of.insert(t, Diamond { hdr: h, merge: m, cond: bo[0], exit_pred });
            }
        }
        // Build canonical address key (bounded depth).
        let addr_key = |id: u32| -> AddrKey {
            let Some(&i) = def_inst.get(&id) else { return AddrKey::Base(id) };
            let o = ops_of(&w, i);
            match i.op {
                OP_IADD if o.len() == 4 => {
                    let (a, b) = if o[2] <= o[3] { (o[2], o[3]) } else { (o[3], o[2]) };
                    AddrKey::Op(OP_IADD, a, b)
                }
                OP_BITWISE_AND if o.len() == 4 => {
                    let (a, b) = if o[2] <= o[3] { (o[2], o[3]) } else { (o[3], o[2]) };
                    AddrKey::Op(OP_BITWISE_AND, a, b)
                }
                OP_SHL | OP_SHR_L if o.len() == 4 => AddrKey::Op(i.op, o[2], o[3]),
                OP_UCONVERT if o.len() == 3 => AddrKey::UConv(o[0], o[2]),
                _ => AddrKey::Base(id),
            }
        };

        #[allow(clippy::type_complexity)] let mut offers: HashMap<(u32, u32, AddrKey, Vec<u32>), (usize, usize, u32, Diamond)> = HashMap::new();
        let mut phi_for: HashMap<(usize, u32), u32> = HashMap::new();
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut saved = 0usize;

        // Deduplicate same-block kill-free recomputed PSB loads first (e.g. after `region_fuse`).
        let mut blk_seen: HashMap<(u32, AddrKey, Vec<u32>), (usize, u32)> = HashMap::new();
        for b in 0..n {
            if !cfg.reachable[b] {
                continue;
            }
            blk_seen.clear();
            let (_, bs, be) = cfg.blocks[b];
            for idx in bs..be {
                let i = insts[idx];
                if kill_inst[idx - (fs + 1)] {
                    blk_seen.clear();
                    continue;
                }
                let o = ops_of(&w, i);
                if i.op != OP_LOAD || o.len() < 3 || decorated.contains(&o[1]) || !plain(&o[3..]) {
                    continue;
                }
                if var_cls.get(&o[2]) != Some(&SC_PSB) {
                    continue;
                }
                let Some(&pi) = def_inst.get(&o[2]).filter(|p| p.op == OP_CONVERT_U_TO_PTR) else { continue };
                let key = (o[0], addr_key(ops_of(&w, pi)[2]), o[3..].to_vec());
                if let Some(&(_, did)) = blk_seen.get(&key) {
                    drop_inst.insert(idx);
                    remap.insert(o[1], did);
                    saved += 1;
                } else {
                    blk_seen.insert(key, (idx, o[1]));
                }
            }
        }

        for b in 0..n {
            if !cfg.reachable[b] {
                continue;
            }
            let Some(&dm) = diamond_of.get(&b) else { continue };
            let (_, bs, be) = cfg.blocks[b];
            for idx in bs..be {
                let i = insts[idx];
                if drop_inst.contains(&idx) {
                    continue;
                }
                let o = ops_of(&w, i);
                if i.op != OP_LOAD || o.len() < 3 || decorated.contains(&o[1]) || !plain(&o[3..]) {
                    continue;
                }
                if var_cls.get(&o[2]) != Some(&SC_PSB) {
                    continue;
                }
                let Some(&pi) = def_inst.get(&o[2]).filter(|p| p.op == OP_CONVERT_U_TO_PTR) else { continue };
                let akey = addr_key(ops_of(&w, pi)[2]);
                let key = (dm.cond, o[0], akey, o[3..].to_vec());
                if let Some(&(db, didx, did, ddm)) = offers.get(&key)
                    && doms(&cfg.idom, &cfg.reachable, ddm.merge, dm.hdr)
                    && !kill_inst[didx + 1 - (fs + 1)..cfg.blocks[db].2 - (fs + 1)].iter().any(|&x| x)
                    && !kill_inst[cfg.blocks[b].1 - (fs + 1)..idx - (fs + 1)].iter().any(|&x| x)
                    && kill_free(ddm.merge, cfg.blocks[ddm.merge].1, dm.hdr, cfg.blocks[dm.hdr].2)
                {
                    let pid = *phi_for.entry((ddm.merge, did)).or_insert_with(|| {
                        let pid = next_id;
                        next_id += 1;
                        let null_id = *null_of.entry(o[0]).or_insert_with(|| {
                            let nid = next_id;
                            next_id += 1;
                            new_consts.push(encode(OP_CONSTANT_NULL, &[o[0], nid]));
                            nid
                        });
                        let m_lbl_idx = cfg.blocks[ddm.merge].1;
                        merge_phis.entry(m_lbl_idx).or_default().push(encode(
                            OP_PHI,
                            &[o[0], pid, did, cfg.blocks[ddm.exit_pred].0, null_id, cfg.blocks[ddm.hdr].0],
                        ));
                        pid
                    });
                    drop_inst.insert(idx);
                    remap.insert(o[1], pid);
                    saved += 1;
                } else {
                    offers.insert(key, (b, idx, o[1], dm));
                }
            }
        }
        if saved > 0 {
            total_saved += saved;
            fn_remaps.push((fs, fe, remap));
        }
    }
    if total_saved == 0 {
        return None;
    }
    let resolve = |map: &HashMap<u32, u32>, mut id: u32| -> u32 {
        for _ in 0..32 {
            match map.get(&id) {
                Some(&n) if n != id => id = n,
                _ => break,
            }
        }
        id
    };
    let mut dropped_ids: HashSet<u32> = HashSet::new();
    for &k in &drop_inst {
        if let Some(id) = def_id(&w, insts[k]) {
            dropped_ids.insert(id);
        }
    }
    for (fs, fe, map) in &fn_remaps {
        for &i in &insts[*fs..=*fe] {
            if i.op == OP_LABEL || i.op == OP_FUNCTION_END {
                continue;
            }
            let ops = &mut w[i.at + 1..i.at + i.len];
            let _ = rewrite_values(i.op, ops, |id| resolve(map, id));
        }
    }
    let mut out = w[..5].to_vec();
    out[3] = next_id;
    for (k, &i) in insts.iter().enumerate() {
        if k == first_fn {
            for c in &new_consts {
                out.extend_from_slice(c);
            }
        }
        if drop_inst.contains(&k) {
            continue;
        }
        if is_id_annotation(i.op) && ops_of(&w, i).first().is_some_and(|id| dropped_ids.contains(id)) {
            continue;
        }
        out.extend_from_slice(&w[i.at..i.at + i.len]);
        if i.op == OP_LABEL
            && let Some(phis) = merge_phis.get(&k)
        {
            for p in phis {
                out.extend_from_slice(p);
            }
        }
    }
    Some((to_bytes(&out), total_saved))
}
