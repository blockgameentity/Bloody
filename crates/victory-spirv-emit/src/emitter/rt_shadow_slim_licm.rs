//! Pressure-gated Loop-Invariant Code Motion (LICM) for
//! [`super::rt_shadow_slim`] (`VICTORY_RT_SHADOW_SLIM=1`).
//!
//! Specifically targets the **381+ loop-invariant pure & immutable-load ops**
//! inside the 1,200-block nested light loops of `b2c93c42`
//! (`CS_GenerateShadowMasks_Checkerboard_NoHair`, #1 slowest dispatch at
//! 18.34 ms/dispatch) and `0c9f3d9e` (`CS_GenerateShadowMasks_HairOnly`).
//!
//! Safety guarantees:
//! - Only hoists into a unique external preheader ending in unconditional
//!   `OpBranch %hdr` with no `OpSelectionMerge`/`OpLoopMerge` before it.
//! - Every block in the natural loop must be dominated by `hdr`.
//! - Only hoists strictly pure non-trapping ops and non-volatile
//!   `UniformConstant` / `NonWritable` `StorageBuffer` loads.
//! - Never moves subgroup, barrier, atomic, image, `OpPhi`, `OpStore`,
//!   `OpVariable`, `OpFunctionCall`, or integer div/rem/mod ops.
//! - Preserves each instruction's original `res_id`, keeping `NoContraction`
//!   and `NonUniform` decorations intact.
//! - Pressure-aware `hoist_gate::Gate::admit` gating guarantees peak live
//!   dwords do not exceed `max_peak`.

use std::collections::VecDeque;

use victory_spirv::det::{HashMap, HashSet};
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::compute_opt::visit_value_uses;
use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_DECORATE, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_LABEL,
    OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH, find_functions, ops_of, to_bytes, to_words,
};
use super::super::hoist_gate::{Gate, Widths};

const OP_MEMBER_DECORATE: u32 = 72;
const OP_TYPE_STRUCT: u32 = Op::TypeStruct as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_ACCESS_CHAIN: u32 = Op::AccessChain as u32;
const OP_IN_BOUNDS_AC: u32 = Op::InBoundsAccessChain as u32;
const OP_CONVERT_U_TO_PTR: u32 = Op::ConvertUToPtr as u32;
const OP_EXT_INST: u32 = Op::ExtInst as u32;
const DEC_NON_WRITABLE: u32 = Decoration::NonWritable as u32;

struct FnBlock {
    label: u32,
    insts: Vec<Vec<u32>>,
}

struct NatLoop {
    hdr: usize,
    preheader: usize,
    blocks: Vec<usize>,
}

fn def_id(ins: &[u32]) -> Option<u32> {
    let op = (ins[0] & 0xffff) as u16;
    let slot = defined_id_index(op)??;
    ins.get(1 + slot).copied()
}

fn block_succs(b: &FnBlock, idx: &HashMap<u32, usize>) -> Vec<usize> {
    let Some(last) = b.insts.last() else { return Vec::new() };
    let op = last[0] & 0xffff;
    let mut out = Vec::new();
    match op {
        OP_BRANCH if last.len() == 2 => {
            if let Some(&t) = idx.get(&last[1]) {
                out.push(t);
            }
        }
        OP_BRANCH_CONDITIONAL if last.len() >= 4 => {
            if let Some(&t) = idx.get(&last[2]) {
                out.push(t);
            }
            if let Some(&f) = idx.get(&last[3])
                && !out.contains(&f)
            {
                out.push(f);
            }
        }
        OP_SWITCH if last.len() >= 3 => {
            if let Some(&d) = idx.get(&last[2]) {
                out.push(d);
            }
            for &lbl in last[4..].iter().step_by(2) {
                if let Some(&t) = idx.get(&lbl)
                    && !out.contains(&t)
                {
                    out.push(t);
                }
            }
        }
        _ => {}
    }
    out
}

struct DomInfo {
    preds: Vec<Vec<usize>>,
    rpo: Vec<usize>,
    tin: Vec<u32>,
    tout: Vec<u32>,
    rpo_pos: Vec<usize>,
}

fn compute_dom(blocks: &[FnBlock]) -> DomInfo {
    let n = blocks.len();
    let idx: HashMap<u32, usize> = blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for (i, b) in blocks.iter().enumerate() {
        let s = block_succs(b, &idx);
        for &j in &s {
            preds[j].push(i);
        }
        succs[i] = s;
    }
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    if n > 0 {
        let mut stack = vec![(0usize, 0usize)];
        visited[0] = true;
        while let Some((u, si)) = stack.last_mut() {
            if *si < succs[*u].len() {
                let v = succs[*u][*si];
                *si += 1;
                if !visited[v] {
                    visited[v] = true;
                    stack.push((v, 0));
                }
            } else {
                post.push(*u);
                stack.pop();
            }
        }
    }
    post.reverse();
    let rpo = post;
    let mut rpo_pos = vec![usize::MAX; n];
    for (p, &b) in rpo.iter().enumerate() {
        rpo_pos[b] = p;
    }
    let mut idom = vec![usize::MAX; n];
    if n > 0 {
        idom[0] = 0;
        let intersect = |mut a: usize, mut b: usize, idom: &[usize]| -> usize {
            while a != b {
                while rpo_pos[a] > rpo_pos[b] {
                    a = idom[a];
                }
                while rpo_pos[b] > rpo_pos[a] {
                    b = idom[b];
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut ni = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] != usize::MAX {
                        ni = if ni == usize::MAX { p } else { intersect(p, ni, &idom) };
                    }
                }
                if ni != usize::MAX && ni != idom[b] {
                    idom[b] = ni;
                    changed = true;
                }
            }
        }
    }
    let mut children = vec![Vec::new(); n];
    for &b in rpo.iter().skip(1) {
        if idom[b] != usize::MAX {
            children[idom[b]].push(b);
        }
    }
    let mut tin = vec![0u32; n];
    let mut tout = vec![0u32; n];
    if n > 0 {
        let mut t = 0u32;
        let mut stack = vec![(0usize, false)];
        while let Some((u, exit)) = stack.pop() {
            if exit {
                tout[u] = t;
            } else {
                t += 1;
                tin[u] = t;
                stack.push((u, true));
                for &c in children[u].iter().rev() {
                    stack.push((c, false));
                }
            }
        }
    }
    DomInfo { preds, rpo, tin, tout, rpo_pos }
}

#[inline]
fn dom(tin: &[u32], tout: &[u32], a: usize, b: usize) -> bool {
    tin[a] != 0 && tin[a] <= tin[b] && tout[b] <= tout[a]
}

fn find_loops(
    blocks: &[FnBlock],
    preds: &[Vec<usize>],
    tin: &[u32],
    tout: &[u32],
    rpo_pos: &[usize],
) -> Vec<NatLoop> {
    let idx: HashMap<u32, usize> = blocks.iter().enumerate().map(|(i, b)| (b.label, i)).collect();
    let mut loops = Vec::new();
    for (hdr, b) in blocks.iter().enumerate() {
        if tin[hdr] == 0 || b.insts.len() < 2 {
            continue;
        }
        let m = &b.insts[b.insts.len() - 2];
        if (m[0] & 0xffff) != OP_LOOP_MERGE || m.len() < 3 {
            continue;
        }
        let Some(&cont) = idx.get(&m[2]) else { continue };
        let mut set: HashSet<usize> = HashSet::default();
        set.insert(hdr);
        let mut q = VecDeque::new();
        for &p in &preds[hdr] {
            if dom(tin, tout, hdr, p) && set.insert(p) {
                q.push_back(p);
            }
        }
        if dom(tin, tout, hdr, cont) && set.insert(cont) {
            q.push_back(cont);
        }
        let mut ok = true;
        while let Some(u) = q.pop_front() {
            for &p in &preds[u] {
                if p != hdr && set.insert(p) {
                    if !dom(tin, tout, hdr, p) {
                        ok = false;
                        break;
                    }
                    q.push_back(p);
                }
            }
            if !ok {
                break;
            }
        }
        if !ok || set.len() < 2 {
            continue;
        }
        let ext: Vec<usize> =
            preds[hdr].iter().copied().filter(|p| !set.contains(p) && tin[*p] != 0).collect();
        if ext.len() != 1 {
            continue;
        }
        let ph = ext[0];
        let pi = &blocks[ph].insts;
        let Some(last) = pi.last() else { continue };
        if (last[0] & 0xffff) != OP_BRANCH || last.len() != 2 || last[1] != b.label {
            continue;
        }
        if pi.len() >= 2 && matches!(pi[pi.len() - 2][0] & 0xffff, OP_SELECTION_MERGE | OP_LOOP_MERGE)
        {
            continue;
        }
        let mut lblocks: Vec<usize> = set.into_iter().collect();
        lblocks.sort_by_key(|&bi| rpo_pos[bi]);
        loops.push(NatLoop { hdr, preheader: ph, blocks: lblocks });
    }
    loops.sort_by_key(|l| (l.blocks.len(), rpo_pos[l.hdr]));
    loops
}

fn is_pure_licm_op(ins: &[u32], glsl: u32, imm_ptrs: &HashSet<u32>) -> bool {
    let op = ins[0] & 0xffff;
    if op == OP_LOAD {
        return ins.len() >= 4
            && !ins.get(4).is_some_and(|&f| (f & 1) != 0)
            && imm_ptrs.contains(&ins[3]);
    }
    if op == OP_EXT_INST {
        return glsl != 0
            && ins.len() >= 6
            && ins[3] == glsl
            && matches!(
                ins[4],
                4 /* FAbs */ | 8 /* Floor */ | 9 /* Ceil */ | 10 /* Fract */
                | 3 /* Trunc */ | 2 /* RoundEven */ | 13 /* Sin */ | 14 /* Cos */
                | 29 /* Exp2 */ | 30 /* Log2 */ | 31 /* Sqrt */ | 32 /* InverseSqrt */
                | 37 /* FMin */ | 38 /* UMin */ | 39 /* SMin */
                | 40 /* FMax */ | 41 /* UMax */ | 42 /* SMax */
                | 50 /* Fma */ | 58 /* UnpackHalf2x16 */ | 79 /* NMin */ | 80 /* NMax */
            );
    }
    matches!(
        op,
        x if x == OP_ACCESS_CHAIN
            || x == OP_IN_BOUNDS_AC
            || x == OP_CONVERT_U_TO_PTR
            || x == Op::CompositeExtract as u32
            || x == Op::CompositeConstruct as u32
            || x == Op::IAdd as u32
            || x == Op::ISub as u32
            || x == Op::IMul as u32
            || x == Op::BitwiseAnd as u32
            || x == Op::BitwiseOr as u32
            || x == Op::BitwiseXor as u32
            || x == Op::ShiftLeftLogical as u32
            || x == Op::ShiftRightLogical as u32
            || x == Op::ShiftRightArithmetic as u32
            || x == Op::BitFieldUExtract as u32
            || x == Op::BitFieldSExtract as u32
            || x == Op::Bitcast as u32
            || x == Op::UConvert as u32
            || x == Op::SConvert as u32
            || x == Op::ConvertUToF as u32
            || x == Op::ConvertSToF as u32
            || x == Op::LogicalAnd as u32
            || x == Op::LogicalOr as u32
            || x == Op::LogicalNot as u32
            || x == Op::Not as u32
            || x == Op::FNegate as u32
            || x == Op::FAdd as u32
            || x == Op::FSub as u32
            || x == Op::FMul as u32
            || x == Op::FDiv as u32
            || x == Op::IEqual as u32
            || x == Op::INotEqual as u32
            || x == Op::ULessThan as u32
            || x == Op::ULessThanEqual as u32
            || x == Op::UGreaterThan as u32
            || x == Op::UGreaterThanEqual as u32
            || x == Op::SLessThan as u32
            || x == Op::SLessThanEqual as u32
            || x == Op::SGreaterThan as u32
            || x == Op::SGreaterThanEqual as u32
            || x == Op::FOrdEqual as u32
            || x == Op::FOrdNotEqual as u32
            || x == Op::FOrdLessThan as u32
            || x == Op::FOrdLessThanEqual as u32
            || x == Op::FOrdGreaterThan as u32
            || x == Op::FOrdGreaterThanEqual as u32
            || x == Op::Select as u32
            || x == Op::UMulExtended as u32
    )
}

/// Runs pressure-gated LICM on `bytes`. Returns `Some((new_bytes, hoisted))`.
pub(super) fn run(bytes: &[u8], cap: u32) -> Option<(Vec<u8>, usize)> {
    let (w, insts) = to_words(bytes)?;
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
    let widths = Widths::of(&w, &insts);
    let mut glsl = 0u32;
    let mut ptr_pt: HashMap<u32, u32> = HashMap::default();
    let mut var_pt: HashMap<u32, u32> = HashMap::default();
    let mut struct_mems: HashMap<u32, usize> = HashMap::default();
    let mut struct_nw: HashMap<u32, usize> = HashMap::default();
    let mut global_nw: HashSet<u32> = HashSet::default();
    for &i in &insts[..first_fn] {
        let o = ops_of(&w, i);
        match i.op {
            OP_EXT_INST_IMPORT
                if o.len() >= 5
                    && o[1] == u32::from_le_bytes(*b"GLSL")
                    && o[2] == u32::from_le_bytes(*b".std")
                    && o[3] == u32::from_le_bytes(*b".450")
                    && o[4] == 0 =>
            {
                glsl = o[0];
            }
            OP_TYPE_STRUCT if !o.is_empty() => {
                struct_mems.insert(o[0], o.len() - 1);
            }
            OP_TYPE_POINTER if o.len() == 3 => {
                ptr_pt.insert(o[0], o[2]);
            }
            OP_DECORATE if o.len() >= 2 && o[1] == DEC_NON_WRITABLE => {
                global_nw.insert(o[0]);
            }
            OP_MEMBER_DECORATE if o.len() >= 3 && o[2] == DEC_NON_WRITABLE => {
                *struct_nw.entry(o[0]).or_insert(0) += 1;
            }
            OP_VARIABLE if o.len() >= 3 => {
                var_pt.insert(o[1], o[0]);
                if o[2] == StorageClass::UniformConstant as u32 {
                    global_nw.insert(o[1]);
                }
            }
            _ => {}
        }
    }
    let nw_structs: HashSet<u32> = struct_nw
        .into_iter()
        .filter_map(|(s, c)| struct_mems.get(&s).is_some_and(|&n| n > 0 && c >= n).then_some(s))
        .collect();
    for (&vid, &pty) in &var_pt {
        if let Some(&pt) = ptr_pt.get(&pty)
            && nw_structs.contains(&pt)
        {
            global_nw.insert(vid);
        }
    }

    let fns = find_functions(&insts);
    let mut total = 0usize;
    let mut fn_words: Vec<Vec<u32>> = Vec::with_capacity(fns.len());
    for &(fs, fe) in &fns {
        let mut header = Vec::new();
        let mut blocks: Vec<FnBlock> = Vec::new();
        for &i in &insts[fs..fe] {
            let iw = w[i.at..i.at + i.len].to_vec();
            if i.op == OP_LABEL {
                blocks.push(FnBlock { label: iw[1], insts: Vec::new() });
            } else if let Some(b) = blocks.last_mut() {
                b.insts.push(iw);
            } else {
                header.push(iw);
            }
        }
        if blocks.len() >= 3 {
            let DomInfo { preds, rpo, tin, tout, rpo_pos } = compute_dom(&blocks);
            let loops = find_loops(&blocks, &preds, &tin, &tout, &rpo_pos);
            if !loops.is_empty() {
                let mut imm_ptrs = global_nw.clone();
                for _ in 0..2 {
                    for &bi in &rpo {
                        for ins in &blocks[bi].insts {
                            if matches!(ins[0] & 0xffff, OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC)
                                && ins.len() >= 4
                                && imm_ptrs.contains(&ins[3])
                            {
                                imm_ptrs.insert(ins[2]);
                            }
                        }
                    }
                }
                let views: Vec<_> =
                    blocks.iter().map(|b| (b.label, b.insts.iter().map(Vec::as_slice))).collect();
                let mut gate = Gate::new(&widths, &views, preds, Some(cap));
                let mut moved: HashSet<(usize, usize)> = HashSet::default();
                let mut moved_ids: HashSet<u32> = HashSet::default();
                let mut to_ph: Vec<Vec<Vec<u32>>> = vec![Vec::new(); blocks.len()];
                for lp in loops {
                    let mut loop_defs: HashSet<u32> = HashSet::default();
                    for &bi in &lp.blocks {
                        for (ii, ins) in blocks[bi].insts.iter().enumerate() {
                            if !moved.contains(&(bi, ii))
                                && let Some(d) = def_id(ins)
                            {
                                loop_defs.insert(d);
                            }
                        }
                    }
                    let mut progress = true;
                    while progress {
                        progress = false;
                        let mut ready = Vec::new();
                        for &bi in &lp.blocks {
                            for (ii, ins) in blocks[bi].insts.iter().enumerate() {
                                if moved.contains(&(bi, ii))
                                    || (bi == lp.hdr && (ins[0] & 0xffff) == OP_PHI)
                                {
                                    continue;
                                }
                                let Some(res) = def_id(ins) else { continue };
                                if !is_pure_licm_op(ins, glsl, &imm_ptrs) {
                                    continue;
                                }
                                let mut ok = true;
                                visit_value_uses((ins[0] & 0xffff) as u16, &ins[1..], |u| {
                                    if loop_defs.contains(&u) && !moved_ids.contains(&u) {
                                        ok = false;
                                    }
                                });
                                if !ok {
                                    continue;
                                }
                                let tier = match ins[0] & 0xffff {
                                    OP_LOAD => 0u8,
                                    OP_CONVERT_U_TO_PTR | OP_ACCESS_CHAIN | OP_IN_BOUNDS_AC => 1,
                                    _ => 2,
                                };
                                let wd = widths.word_of(ins[1]).max(1);
                                ready.push((tier, wd, bi, ii, res));
                            }
                        }
                        ready.sort();
                        for (_, _, bi, ii, res) in ready {
                            let ins = &blocks[bi].insts[ii];
                            let mut args = Vec::new();
                            visit_value_uses((ins[0] & 0xffff) as u16, &ins[1..], |u| args.push(u));
                            if !gate.admit(lp.preheader, None, &[(bi, ii, res)], &args) {
                                continue;
                            }
                            moved.insert((bi, ii));
                            moved_ids.insert(res);
                            to_ph[lp.preheader].push(ins.clone());
                            total += 1;
                            progress = true;
                        }
                    }
                }
                if !moved.is_empty() {
                    for (bi, b) in blocks.iter_mut().enumerate() {
                        let mut i = 0;
                        b.insts.retain(|_| {
                            let k = !moved.contains(&(bi, i));
                            i += 1;
                            k
                        });
                    }
                    for (ph, mut hs) in to_ph.into_iter().enumerate() {
                        if !hs.is_empty() {
                            let at = blocks[ph].insts.len() - 1;
                            blocks[ph].insts.splice(at..at, hs.drain(..));
                        }
                    }
                }
            }
        }
        let mut fw = Vec::new();
        for h in header {
            fw.extend_from_slice(&h);
        }
        for b in blocks {
            fw.push((2u32 << 16) | OP_LABEL);
            fw.push(b.label);
            for ins in b.insts {
                fw.extend_from_slice(&ins);
            }
        }
        fw.push((1u32 << 16) | Op::FunctionEnd as u32);
        fn_words.push(fw);
    }

    if total == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(w.len());
    let mut cur = fns[0].0;
    out.extend_from_slice(&w[..5]);
    for &i in &insts[..fns[0].0] {
        out.extend_from_slice(&w[i.at..i.at + i.len]);
    }
    for (fi, &(fs, fe)) in fns.iter().enumerate() {
        for &i in &insts[cur..fs] {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
        out.extend_from_slice(&fn_words[fi]);
        cur = fe + 1;
    }
    if cur < insts.len() {
        for &i in &insts[cur..] {
            out.extend_from_slice(&w[i.at..i.at + i.len]);
        }
    }
    Some((to_bytes(&out), total))
}
