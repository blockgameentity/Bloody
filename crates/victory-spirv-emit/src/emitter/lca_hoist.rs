//! `VICTORY_LCA_HOIST=1` (default off; keyed in both shader caches): iterative
//! dominator-tree LCA hoisting and deduplication for pure SPIR-V instructions.
//!
//! `late_gvn` runs before `movrel_range`, `known_range`, `bounds_unswitch`,
//! `cfg_simplify`, `zero_redirect`, `resolve_batch`, and `call_free`, and only
//! merges an expression when one copy already dominates the other. After those
//! passes finish, sibling branches in compute shaders still hold hundreds to
//! thousands of identical pure expressions whose operands already dominate their
//! lowest common ancestor (e.g. batched descriptor checks, `SMax(len, c) - c`
//! bounds, and `typed_ld` format-decode select trees).
//!
//! Semantics guarantees:
//! - Reuses `late_gvn`'s pure opcode whitelist (`is_cse_eligible`), exact
//!   commutative canonicalization (`is_commutative_exact`, never reordering
//!   floats), literal-tail handling, and decoration isolation (`NoContraction`
//!   never merges with non-`NoContraction`; any other decorated result ID or
//!   decoration group is skipped).
//! - Only considers reachable blocks (`idom != usize::MAX`) and moves a group
//!   to `lca` only when every non-literal operand is global/parameter or defined
//!   in a block that dominates `lca`.
//! - Inserts hoisted instructions immediately before `lca`'s merge instruction
//!   (`OpSelectionMerge`/`OpLoopMerge`) or terminator, preserving `OpPhi` and
//!   `OpVariable` placement.
//! - Pure SPIR-V 1.4: portable across RTX 4090, Pascal, and Steam Deck.

use std::collections::{HashMap, HashSet, VecDeque};

use super::cfg_dom::Intervals;
use super::guard_spv::{
    Inst, OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_CONSTANT, OP_DECORATE, OP_DECORATE_ID,
    OP_DECORATE_STRING, OP_EXT_INST_IMPORT, OP_FUNCTION, OP_ISUB, OP_LABEL, OP_LOOP_MERGE,
    OP_SELECTION_MERGE, OP_SWITCH, OP_TYPE_INT, find_functions, is_id_annotation, ops_of,
    rewrite_values, to_bytes, to_words,
};
use super::late_gvn::{is_commutative_exact, is_cse_eligible, is_literal_tail};

const OP_NO_CONTRACTION: u32 = victory_spirv::enums::Decoration::NoContraction as u32;
const OP_GROUP_DECORATE: u32 = 74;
const OP_GROUP_MEMBER_DECORATE: u32 = 75;
const OP_RETURN: u32 = victory_spirv::ops::Op::Return as u32;
const OP_RETURN_VALUE: u32 = victory_spirv::ops::Op::ReturnValue as u32;
const OP_UNREACHABLE: u32 = victory_spirv::ops::Op::Unreachable as u32;
const OP_KILL: u32 = victory_spirv::ops::Op::Kill as u32;
const OP_TERMINATE_INVOCATION: u32 = 4416;
const OP_SPEC_CONSTANT: u32 = victory_spirv::ops::Op::SpecConstant as u32;
const OP_CONSTANT_NULL: u32 = victory_spirv::ops::Op::ConstantNull as u32;
const OP_IADD: u32 = victory_spirv::ops::Op::IAdd as u32;
const OP_BITWISE_AND: u32 = victory_spirv::ops::Op::BitwiseAnd as u32;
const OP_BITWISE_OR: u32 = victory_spirv::ops::Op::BitwiseOr as u32;
const OP_BITWISE_XOR: u32 = victory_spirv::ops::Op::BitwiseXor as u32;
const OP_SHL: u32 = victory_spirv::ops::Op::ShiftLeftLogical as u32;
const OP_SHR_L: u32 = victory_spirv::ops::Op::ShiftRightLogical as u32;
const OP_SHR_A: u32 = victory_spirv::ops::Op::ShiftRightArithmetic as u32;

/// Global metadata needed by `lca_hoist` to avoid cross-loop register-pressure blowups.
struct Globals {
    glsl_id: u32,
    dec_state: HashMap<u32, u8>,
    u64_types: HashSet<u32>,
    const_ids: HashSet<u32>,
}

/// Fixed-point iteration bound (each round unlocks parent expressions whose
/// operands were hoisted in the previous round).
const MAX_ROUNDS: usize = 8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) eliminated: usize,
    pub(super) hoisted: usize,
    pub(super) rounds: usize,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ExprKey {
    op: u32,
    ty: u32,
    dec: u8,
    args: Vec<u32>,
}

struct Block {
    label: u32,
    label_words: Vec<u32>,
    insts: Vec<Vec<u32>>,
}

/// Whether `VICTORY_LCA_HOIST=1` is set (default off).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_LCA_HOIST").is_some_and(|v| v == "1")
}

/// Applies [`run`] in place when `VICTORY_LCA_HOIST=1`.
pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if !enabled() {
        return;
    }
    if let Some(out) = run(spirv) {
        *spirv = out;
    }
}

/// Runs iterative dominator-tree LCA hoisting on raw SPIR-V bytes.
/// Returns `None` if the module is unchanged or skipped.
pub(crate) fn run(bytes: &[u8]) -> Option<Vec<u8>> {
    run_with_stats(bytes).map(|(b, _)| b)
}

pub(super) fn run_with_stats(bytes: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let (w, insts) = to_words(bytes)?;
    let fns = find_functions(&insts);
    if fns.is_empty() {
        return None;
    }

    let Some(globals) = scan_globals(&w, &insts) else {
        return None;
    };

    let mut total = Stats::default();
    let mut deleted_ids: HashSet<u32> = HashSet::new();
    let mut fn_blobs: Vec<(usize, usize, Vec<u32>)> = Vec::with_capacity(fns.len());

    for &(fs, fe) in &fns {
        if let Some((words, stats)) = optimize_function(&w, &insts, fs, fe, &globals, &mut deleted_ids) {
            total.eliminated += stats.eliminated;
            total.hoisted += stats.hoisted;
            total.rounds = total.rounds.max(stats.rounds);
            fn_blobs.push((fs, fe, words));
        }
    }

    if total.eliminated == 0 {
        return None;
    }

    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    let mut blob_at = 0usize;
    let mut idx = 0usize;
    while idx < insts.len() {
        if blob_at < fn_blobs.len() && idx == fn_blobs[blob_at].0 {
            let (_, fe, ref words) = fn_blobs[blob_at];
            out.extend_from_slice(words);
            idx = fe + 1;
            blob_at += 1;
            continue;
        }
        let inst = insts[idx];
        if is_id_annotation(inst.op)
            && let Some(&tgt) = ops_of(&w, inst).first()
            && deleted_ids.contains(&tgt)
        {
            idx += 1;
            continue;
        }
        out.extend_from_slice(&w[inst.at..inst.at + inst.len]);
        idx += 1;
    }
    let mut result = to_bytes(&out);
    if super::guard_coalesce::enabled()
        && let Some(dced) = super::guard_coalesce::pure_dce(&result)
    {
        result = dced;
    }
    Some((result, total))
}

fn scan_globals(w: &[u32], insts: &[Inst]) -> Option<Globals> {
    let mut glsl_id = 0u32;
    let mut dec_state: HashMap<u32, u8> = HashMap::new();
    let mut u64_types: HashSet<u32> = HashSet::new();
    let mut const_ids: HashSet<u32> = HashSet::new();
    for &inst in insts {
        let o = ops_of(w, inst);
        match inst.op {
            OP_FUNCTION => break,
            OP_EXT_INST_IMPORT if o.len() >= 5 => {
                if o[1] == u32::from_le_bytes(*b"GLSL")
                    && o[2] == u32::from_le_bytes(*b".std")
                    && o[3] == u32::from_le_bytes(*b".450")
                    && o[4] == 0
                {
                    glsl_id = o[0];
                }
            }
            OP_TYPE_INT if o.len() >= 3 && o[1] == 64 => {
                u64_types.insert(o[0]);
            }
            OP_CONSTANT | OP_SPEC_CONSTANT | OP_CONSTANT_NULL if o.len() >= 2 => {
                const_ids.insert(o[1]);
            }
            OP_DECORATE if o.len() >= 2 => {
                let entry = dec_state.entry(o[0]).or_insert(0);
                if o[1] == OP_NO_CONTRACTION && *entry <= 1 {
                    *entry = 1;
                } else {
                    *entry = 2;
                }
            }
            OP_DECORATE_ID | OP_DECORATE_STRING if !o.is_empty() => {
                dec_state.insert(o[0], 2);
            }
            OP_GROUP_DECORATE | OP_GROUP_MEMBER_DECORATE => return None,
            _ => {}
        }
    }
    Some(Globals { glsl_id, dec_state, u64_types, const_ids })
}

fn optimize_function(
    w: &[u32],
    insts: &[Inst],
    fs: usize,
    fe: usize,
    globals: &Globals,
    deleted_ids: &mut HashSet<u32>,
) -> Option<(Vec<u32>, Stats)> {
    let mut prefix: Vec<Vec<u32>> = Vec::new();
    let mut blocks: Vec<Block> = Vec::new();
    let mut idx = fs;
    while idx < fe && insts[idx].op != OP_LABEL {
        prefix.push(w[insts[idx].at..insts[idx].at + insts[idx].len].to_vec());
        idx += 1;
    }
    while idx < fe {
        if insts[idx].op != OP_LABEL {
            return None;
        }
        let label = ops_of(w, insts[idx])[0];
        let label_words = w[insts[idx].at..insts[idx].at + insts[idx].len].to_vec();
        idx += 1;
        let mut body = Vec::new();
        while idx < fe && insts[idx].op != OP_LABEL {
            body.push(w[insts[idx].at..insts[idx].at + insts[idx].len].to_vec());
            idx += 1;
        }
        blocks.push(Block { label, label_words, insts: body });
    }
    if blocks.is_empty() {
        return None;
    }
    let fn_end_words = w[insts[fe].at..insts[fe].at + insts[fe].len].to_vec();

    let (iv, idom) = build_dominators(&blocks)?;
    let loop_stack = compute_loop_stacks(&blocks, &iv, &idom);
    let mut def_blk: HashMap<u32, usize> = HashMap::new();
    for (bi, blk) in blocks.iter().enumerate() {
        if idom[bi] == usize::MAX {
            continue;
        }
        for words in &blk.insts {
            if let Some(id) = inst_def_id(words) {
                def_blk.insert(id, bi);
            }
        }
    }

    let mut stats = Stats::default();
    let mut alias: HashMap<u32, u32> = HashMap::new();

    for _ in 0..MAX_ROUNDS {
        let mut occ: HashMap<ExprKey, Vec<(usize, usize, u32)>> = HashMap::new();
        let mut order: Vec<ExprKey> = Vec::new();

        for (bi, blk) in blocks.iter().enumerate() {
            if idom[bi] == usize::MAX {
                continue;
            }
            for (ii, words) in blk.insts.iter().enumerate() {
                let op = words[0] & 0xffff;
                let o = &words[1..];
                if o.len() < 2 || !is_cse_eligible(op, &o[2..], globals.glsl_id) {
                    continue;
                }
                let (ty, res) = (o[0], o[1]);
                let dec = globals.dec_state.get(&res).copied().unwrap_or(0);
                if dec >= 2 {
                    continue;
                }
                let mut args: Vec<u32> = o[2..]
                    .iter()
                    .enumerate()
                    .map(|(p, &a)| if is_literal_tail(op, p) { a } else { resolve_alias(&alias, a) })
                    .collect();
                if is_commutative_exact(op) && args.len() == 2 && args[0] > args[1] {
                    args.swap(0, 1);
                }
                let key = ExprKey { op, ty, dec, args };
                let entry = occ.entry(key.clone()).or_insert_with(|| {
                    order.push(key);
                    Vec::new()
                });
                entry.push((bi, ii, res));
            }
        }

        let mut remove: HashSet<(usize, usize)> = HashSet::new();
        let mut insert: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
        let mut round_alias: HashMap<u32, u32> = HashMap::new();
        let mut round_elim = 0usize;
        let mut round_hoist = 0usize;

        for key in order {
            let list = &occ[&key];
            if list.len() < 2 {
                continue;
            }
            let mut cur = list[0].0;
            for &(bi, _, _) in &list[1..] {
                cur = lca(&idom, &iv, cur, bi);
            }
            if idom[cur] == usize::MAX {
                continue;
            }
            // All non-literal operand IDs must be globals/params or defined in a block dominating `cur`.
            let operands_ok = key.args.iter().enumerate().all(|(p, &arg)| {
                if is_literal_tail(key.op, p) {
                    return true;
                }
                match def_blk.get(&arg) {
                    None => true,
                    Some(&d) => d == cur || iv.contains(d, cur),
                }
            });
            if !operands_ok {
                continue;
            }
            // Prefer an existing copy already in `cur` (keeping the earliest in block order).
            let chosen = list
                .iter()
                .enumerate()
                .filter(|(_, (bi, _, _))| *bi == cur)
                .min_by_key(|(_, (_, ii, _))| *ii)
                .map(|(k, _)| k)
                .unwrap_or(0);
            let (canon_bi, canon_ii, canon_id) = list[chosen];
            // Never hoist out of a loop or extend live ranges across loop boundaries (e.g.
            // sequential loops, `bounds_unswitch` fast/slow copies, or pre-loop copies reused
            // inside huge raymarch loops): keeping values live across loops inflates VGPRs and
            // triggers local-memory spills.
            if list.iter().any(|&(bi, _, _)| loop_stack[bi] != loop_stack[cur]) {
                continue;
            }
            // Cheap 64-bit immediate address arithmetic (`base + const`, `base & mask`, ...)
            // folds into load addressing modes on NVIDIA/RDNA2; hoisting it across sibling
            // branches even within one loop inflates 64-bit register pressure.
            if canon_bi != cur && is_cheap_u64_addr(key.op, key.ty, &key.args, globals) {
                continue;
            }
            if canon_bi != cur {
                let words = blocks[canon_bi].insts[canon_ii].clone();
                remove.insert((canon_bi, canon_ii));
                insert.entry(cur).or_default().push(words);
                def_blk.insert(canon_id, cur);
                round_hoist += 1;
            }
            for (k, &(bi, ii, res)) in list.iter().enumerate() {
                if k == chosen {
                    continue;
                }
                remove.insert((bi, ii));
                round_alias.insert(res, canon_id);
                deleted_ids.insert(res);
                round_elim += 1;
            }
        }

        if round_elim == 0 {
            break;
        }
        stats.eliminated += round_elim;
        stats.hoisted += round_hoist;
        stats.rounds += 1;
        alias.extend(round_alias);

        for (bi, blk) in blocks.iter_mut().enumerate() {
            if !remove.is_empty() {
                let mut kept = Vec::with_capacity(blk.insts.len());
                for (ii, words) in blk.insts.drain(..).enumerate() {
                    if !remove.contains(&(bi, ii)) {
                        kept.push(words);
                    }
                }
                blk.insts = kept;
            }
            if let Some(hoisted) = insert.remove(&bi) {
                let pos = insert_pos(&blk.insts);
                blk.insts.splice(pos..pos, hoisted);
            }
            for words in &mut blk.insts {
                let op = words[0] & 0xffff;
                let ops = &mut words[1..];
                rewrite_values(op, ops, |id| resolve_alias(&alias, id));
            }
        }
    }

    if stats.eliminated == 0 {
        return None;
    }

    let mut out = Vec::new();
    for words in prefix {
        out.extend_from_slice(&words);
    }
    for blk in blocks {
        out.extend_from_slice(&blk.label_words);
        for words in blk.insts {
            out.extend_from_slice(&words);
        }
    }
    out.extend_from_slice(&fn_end_words);
    Some((out, stats))
}

fn build_dominators(blocks: &[Block]) -> Option<(Intervals, Vec<usize>)> {
    let n = blocks.len();
    let lbl_to_bi: HashMap<u32, usize> = blocks.iter().enumerate().map(|(k, b)| (b.label, k)).collect();
    let mut preds = vec![Vec::new(); n];
    let mut succs = vec![Vec::new(); n];
    for (k, blk) in blocks.iter().enumerate() {
        let Some(term) = blk.insts.last() else {
            continue;
        };
        let op = term[0] & 0xffff;
        let o = &term[1..];
        let mut add = |to: u32| {
            if let Some(&t) = lbl_to_bi.get(&to) {
                succs[k].push(t);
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
                for pair in o[2..].chunks_exact(2) {
                    add(pair[1]);
                }
            }
            _ => {}
        }
    }
    let mut reachable = vec![false; n];
    let mut q = VecDeque::new();
    reachable[0] = true;
    q.push_back(0usize);
    while let Some(u) = q.pop_front() {
        for &v in &succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                q.push_back(v);
            }
        }
    }
    let (iv, _, idom) = Intervals::build(&reachable, &preds);
    Some((iv, idom))
}

fn compute_loop_stacks(blocks: &[Block], iv: &Intervals, idom: &[usize]) -> Vec<Vec<usize>> {
    let n = blocks.len();
    let lbl_to_bi: HashMap<u32, usize> =
        blocks.iter().enumerate().map(|(k, b)| (b.label, k)).collect();
    let mut stacks: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (k, blk) in blocks.iter().enumerate() {
        if idom[k] == usize::MAX {
            continue;
        }
        let Some(merge_inst) = blk.insts.iter().find(|w| (w[0] & 0xffff) == OP_LOOP_MERGE) else {
            continue;
        };
        let Some(&after_lbl) = merge_inst.get(1) else {
            continue;
        };
        let after = lbl_to_bi.get(&after_lbl).copied().filter(|&a| idom[a] != usize::MAX);
        for (b, stack) in stacks.iter_mut().enumerate() {
            if idom[b] != usize::MAX
                && iv.contains(k, b)
                && !after.is_some_and(|a| iv.contains(a, b))
            {
                stack.push(k);
            }
        }
    }
    stacks
}

#[inline]
fn is_cheap_u64_addr(op: u32, ty: u32, args: &[u32], globals: &Globals) -> bool {
    matches!(
        op,
        OP_IADD | OP_ISUB | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR | OP_SHL | OP_SHR_L | OP_SHR_A
    ) && globals.u64_types.contains(&ty)
        && args.iter().any(|a| globals.const_ids.contains(a))
}

#[inline]
fn lca(idom: &[usize], iv: &Intervals, mut a: usize, b: usize) -> usize {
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
fn insert_pos(insts: &[Vec<u32>]) -> usize {
    let mut pos = insts.len();
    while pos > 0 {
        let op = insts[pos - 1][0] & 0xffff;
        if matches!(
            op,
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
        ) {
            pos -= 1;
        } else {
            break;
        }
    }
    pos
}

#[inline]
fn inst_def_id(words: &[u32]) -> Option<u32> {
    let op = (words[0] & 0xffff) as u16;
    let idx = victory_spirv::opt::defined_id_index(op)??;
    words.get(1 + idx).copied()
}

#[inline]
fn resolve_alias(alias: &HashMap<u32, u32>, mut id: u32) -> u32 {
    while let Some(&next) = alias.get(&id) {
        if next == id {
            break;
        }
        id = next;
    }
    id
}
