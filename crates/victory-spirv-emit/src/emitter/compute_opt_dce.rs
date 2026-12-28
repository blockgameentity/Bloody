//! CFG pruning, O(N) backward pure-DCE, and module reassembly helpers for
//! [`super::compute_opt_ssa`].

use std::collections::{HashMap, HashSet, VecDeque};

use victory_spirv::enums::{StorageClass, memory_access};
use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::compute_opt::{Span, switch_targets, visit_value_uses};
use super::compute_opt_fold::ConstPool;

const OP_NAME: u32 = Op::Name as u32;
const OP_EXT_INST: u32 = Op::ExtInst as u32;
const OP_LOAD: u32 = Op::Load as u32;
const OP_DECORATE: u32 = Op::Decorate as u32;
const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
const OP_PHI: u32 = Op::Phi as u32;
const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
const OP_SELECTION_MERGE: u32 = Op::SelectionMerge as u32;
const OP_BRANCH: u32 = Op::Branch as u32;
const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
const OP_SWITCH: u32 = Op::Switch as u32;

pub(super) fn inst_slice<'a>(
    idx: usize,
    words: &'a [u32],
    repl: &'a [Option<Vec<u32>>],
    spans: &[Span],
) -> (u32, &'a [u32]) {
    if let Some(r) = &repl[idx] {
        (r[0] & 0xffff, &r[1..])
    } else {
        let sp = spans[idx];
        (sp.op, &words[sp.start + 1..sp.start + sp.words])
    }
}

pub(super) fn inst_slice_mut<'a>(
    idx: usize,
    words: &'a mut [u32],
    repl: &'a mut [Option<Vec<u32>>],
    spans: &[Span],
) -> (u16, &'a mut [u32]) {
    if let Some(r) = repl[idx].as_mut() {
        ((r[0] & 0xffff) as u16, &mut r[1..])
    } else {
        let sp = spans[idx];
        (sp.op as u16, &mut words[sp.start + 1..sp.start + sp.words])
    }
}

#[allow(clippy::too_many_arguments)] pub(super) fn build_cfg(
    blocks: &[(usize, usize)],
    label_to_blk: &HashMap<u32, usize>,
    words: &[u32],
    repl: &[Option<Vec<u32>>],
    spans: &[Span],
    dead: &[bool],
    res_type: &[u32],
    consts: &ConstPool,
) -> (Vec<Vec<usize>>, Vec<bool>) {
    let nb = blocks.len();
    let mut succ = vec![Vec::new(); nb];
    for (bi, &(bs, be)) in blocks.iter().enumerate() {
        if bs >= be || dead[be - 1] {
            continue;
        }
        let (top, ops) = inst_slice(be - 1, words, repl, spans);
        let tgts: Vec<u32> = match top {
            OP_BRANCH if !ops.is_empty() => vec![ops[0]],
            OP_BRANCH_CONDITIONAL if ops.len() >= 3 => vec![ops[1], ops[2]],
            OP_SWITCH => switch_targets(ops, |id| {
                consts.int_width(res_type.get(id as usize).copied().unwrap_or(0)).unwrap_or(32)
            }),
            _ => Vec::new(),
        };
        for lbl in tgts {
            if let Some(&t) = label_to_blk.get(&lbl) {
                succ[bi].push(t);
            }
        }
    }
    let mut reach = vec![false; nb];
    let mut q = VecDeque::from([0usize]);
    reach[0] = true;
    while let Some(u) = q.pop_front() {
        for &v in &succ[u] {
            if !reach[v] {
                reach[v] = true;
                q.push_back(v);
            }
        }
    }
    (succ, reach)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prune_folded_branches(
    blocks: &[(usize, usize)],
    label_to_blk: &HashMap<u32, usize>,
    out_words: &[u32],
    repl: &mut [Option<Vec<u32>>],
    spans: &[Span],
    dead: &mut [bool],
    res_type: &[u32],
    consts: &ConstPool,
    folded_branches: &[usize],
) -> bool {
    if folded_branches.is_empty() {
        return false;
    }
    let (nsucc, nreach) = build_cfg(blocks, label_to_blk, out_words, repl, spans, dead, res_type, consts);
    let broken = blocks.iter().enumerate().any(|(bi, &(bs, be))| {
        nreach[bi]
            && (bs..be).any(|idx| {
                if dead[idx] {
                    return false;
                }
                let (op, ops) = inst_slice(idx, out_words, repl, spans);
                if op == OP_SELECTION_MERGE {
                    return ops.first().and_then(|l| label_to_blk.get(l)).is_some_and(|&t| !nreach[t]);
                }
                if op == OP_LOOP_MERGE {
                    return ops.iter().take(2).any(|l| label_to_blk.get(l).is_some_and(|&t| !nreach[t]));
                }
                if op == OP_PHI && ops.len() >= 2 {
                    return !ops[2..]
                        .as_chunks::<2>().0.iter()
                        .any(|p| label_to_blk.get(&p[1]).is_some_and(|&pb| nreach[pb] && nsucc[pb].contains(&bi)));
                }
                false
            })
    });
    if broken {
        for &idx in folded_branches {
            dead[idx - 1] = false;
            repl[idx] = None;
        }
        return false;
    }
    for (bi, &(bs, be)) in blocks.iter().enumerate() {
        if !nreach[bi] {
            dead[bs - 1..be].fill(true);
            continue;
        }
        for idx in bs..be {
            if dead[idx] {
                continue;
            }
            let (op, ops) = inst_slice(idx, out_words, repl, spans);
            if op != OP_PHI {
                break;
            }
            let mut nphi = vec![0u32, ops[0], ops[1]];
            let orig_pairs = (ops.len() - 2) / 2;
            for p in ops[2..].as_chunks::<2>().0.iter() {
                if let Some(&pb) = label_to_blk.get(&p[1]) && nreach[pb] && nsucc[pb].contains(&bi) {
                    nphi.push(p[0]);
                    nphi.push(p[1]);
                }
            }
            let kept = (nphi.len() - 3) / 2;
            if kept > 0 && kept < orig_pairs {
                nphi[0] = ((nphi.len() as u32) << 16) | OP_PHI;
                repl[idx] = Some(nphi);
            }
        }
    }
    true
}

fn is_pure_dce(op: u32, ops: &[u32], ptr_storage: &[u32], res_type: &[u32], glsl_sets: &[u32]) -> bool {
    if op == OP_LOAD && ops.len() >= 3 {
        if ops.get(3).is_some_and(|&m| m & memory_access::VOLATILE != 0) {
            return false;
        }
        let pty = res_type.get(ops[2] as usize).copied().unwrap_or(0) as usize;
        let sc = ptr_storage.get(pty).copied().unwrap_or(u32::MAX);
        return sc == StorageClass::Function as u32 || sc == StorageClass::Input as u32;
    }
    if op == OP_EXT_INST && ops.len() >= 4 {
        return glsl_sets.contains(&ops[2]) && ops[3] != 35 && ops[3] != 51;
    }
    matches!(
        op,
        x if x == Op::AccessChain as u32 || x == Op::InBoundsAccessChain as u32
            || x == Op::UntypedAccessChainKHR as u32 || x == Op::ArrayLength as u32
            || x == OP_PHI || x == Op::GroupNonUniformShuffle as u32 || x == Op::GroupNonUniformShuffleXor as u32
    ) || (Op::VectorExtractDynamic as u32..=Op::Transpose as u32).contains(&op)
        || (Op::ConvertFToU as u32..=Op::BitCount as u32).contains(&op)
        || (Op::DPdx as u32..=Op::FwidthCoarse as u32).contains(&op)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_dce(
    safe_funcs: &[(usize, usize)],
    out_words: &[u32],
    repl: &[Option<Vec<u32>>],
    spans: &[Span],
    dead: &mut [bool],
    orig_bound: usize,
    decorated: &[bool],
    ptr_storage: &[u32],
    res_type: &[u32],
    glsl_sets: &[u32],
) -> bool {
    let mut changed = false;
    let (mut def_inst, mut use_count) = (vec![usize::MAX; orig_bound], vec![0u32; orig_bound]);
    for &(fs, fe) in safe_funcs {
        #[allow(clippy::needless_range_loop)] for idx in fs + 1..fe {
            if dead[idx] {
                continue;
            }
            let (op, ops) = inst_slice(idx, out_words, repl, spans);
            if defined_id_index(op as u16) == Some(Some(1)) && ops.len() >= 2 && (ops[1] as usize) < orig_bound {
                def_inst[ops[1] as usize] = idx;
            }
            visit_value_uses(op as u16, ops, |u| if (u as usize) < orig_bound { use_count[u as usize] += 1; });
        }
        let mut dce = VecDeque::new();
        #[allow(clippy::needless_range_loop)] for idx in fs + 1..fe {
            if dead[idx] {
                continue;
            }
            let (op, ops) = inst_slice(idx, out_words, repl, spans);
            if defined_id_index(op as u16) == Some(Some(1)) && ops.len() >= 2
                && (ops[1] as usize) < orig_bound && use_count[ops[1] as usize] == 0
                && !decorated[ops[1] as usize] && is_pure_dce(op, ops, ptr_storage, res_type, glsl_sets)
            {
                dce.push_back(idx);
            }
        }
        while let Some(idx) = dce.pop_front() {
            if dead[idx] {
                continue;
            }
            dead[idx] = true;
            changed = true;
            let (op, ops) = inst_slice(idx, out_words, repl, spans);
            visit_value_uses(op as u16, ops, |u| {
                let uid = u as usize;
                if uid < orig_bound && use_count[uid] > 0 {
                    use_count[uid] -= 1;
                    if use_count[uid] == 0 {
                        let di = def_inst[uid];
                        if di != usize::MAX && !dead[di] && !decorated[uid] {
                            let (dop, dops) = inst_slice(di, out_words, repl, spans);
                            if is_pure_dce(dop, dops, ptr_storage, res_type, glsl_sets) {
                                dce.push_back(di);
                            }
                        }
                    }
                }
            });
        }
    }
    changed
}

pub(super) fn assemble_module(
    out_words: &[u32],
    repl: &[Option<Vec<u32>>],
    spans: &[Span],
    dead: &[bool],
    orig_bound: usize,
    first_fn: usize,
    consts: ConstPool,
) -> Vec<u32> {
    let mut deleted = vec![false; orig_bound];
    for (idx, &d) in dead.iter().enumerate() {
        if d && let Some(Some(di)) = defined_id_index(spans[idx].op as u16) {
            let id = out_words[spans[idx].start + 1 + di] as usize;
            if id < orig_bound {
                deleted[id] = true;
            }
        }
    }
    let mut pending_used = HashSet::new();
    #[allow(clippy::needless_range_loop)] for idx in first_fn..spans.len() {
        if dead[idx] {
            continue;
        }
        let (op, ops) = inst_slice(idx, out_words, repl, spans);
        visit_value_uses(op as u16, ops, |u| if u >= consts.first_new_id { pending_used.insert(u); });
    }

    let mut final_words = Vec::with_capacity(out_words.len());
    final_words.extend_from_slice(&out_words[..5]);
    for idx in 0..first_fn {
        if dead[idx] {
            continue;
        }
        let sp = spans[idx];
        if matches!(sp.op, OP_NAME | OP_DECORATE | OP_DECORATE_ID)
            && sp.words >= 2
            && (out_words[sp.start + 1] as usize) < orig_bound
            && deleted[out_words[sp.start + 1] as usize]
        {
            continue;
        }
        final_words.extend_from_slice(&out_words[sp.start..sp.start + sp.words]);
    }
    let mut max_id = out_words[3].saturating_sub(1);
    for (cid, cw) in consts.pending {
        if pending_used.contains(&cid) {
            max_id = max_id.max(cid);
            final_words.extend_from_slice(&cw);
        }
    }
    for idx in first_fn..spans.len() {
        if dead[idx] {
            continue;
        }
        if let Some(r) = &repl[idx] {
            final_words.extend_from_slice(r);
        } else {
            let sp = spans[idx];
            final_words.extend_from_slice(&out_words[sp.start..sp.start + sp.words]);
        }
    }
    final_words[3] = max_id + 1;
    final_words
}
