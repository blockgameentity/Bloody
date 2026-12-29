//! Nearest-common-dominator (LCA) hoisting of duplicate pure `roles.table` calls.
//!
//! [`super::gvn`] only deduplicates when one call strictly dominates another.
//! Ubershader `OpSwitch` tables and if/else diamonds repeat identical descriptor
//! table resolves (`resolve_table_*`, `ptr_check_root_reach`, `format_word`) across
//! sibling arms. When every argument dominates the arms' nearest common dominator
//! `lca` (checked explicitly, with `OpSwitch` handled natively), this pass keeps
//! a single call at `lca`, rewrites all sibling uses to it, and deletes the rest.
//!
//! A call moves only when every path from `lca` to a function exit already made
//! it (no speculation): with `VICTORY_PTR_CHECK=0` a resolve helper dereferences
//! any table pointer `>= 64 KiB`, which only a branch may be keeping valid.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use victory_spirv::ops::Op;
use victory_spirv::opt::{defined_id_index, rewrite_uses};

use super::cfg_dom::Intervals;
use super::compute_opt::{parse_spans, rewrite_value_uses, switch_targets};
use super::gvn::Roles;

const OP_NAME: u32 = Op::Name as u32;
const OP_DECORATE: u32 = Op::Decorate as u32;
const OP_DECORATE_ID: u32 = Op::DecorateId as u32;
const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32;
const OP_TYPE_INT: u32 = Op::TypeInt as u32;
const OP_FUNCTION: u32 = Op::Function as u32;
const OP_FUNCTION_END: u32 = Op::FunctionEnd as u32;
const OP_FUNCTION_CALL: u32 = Op::FunctionCall as u32;
const OP_LOOP_MERGE: u32 = Op::LoopMerge as u32;
const OP_SELECTION_MERGE: u32 = Op::SelectionMerge as u32;
const OP_LABEL: u32 = Op::Label as u32;
const OP_BRANCH: u32 = Op::Branch as u32;
const OP_BRANCH_CONDITIONAL: u32 = Op::BranchConditional as u32;
const OP_SWITCH: u32 = Op::Switch as u32;

/// Sites a key needs before `VICTORY_RESOLVE_SPECULATE` hoists it ahead of its branch: a thread reaches
/// several of them (one per store of a skinning kernel), and the call is a chain of dependent loads.
const SPECULATE_MIN_SITES: usize = 3;

/// The limits of the hoist under `VICTORY_RESOLVE_SPECULATE`, from device timings (RTX 4090, 2026-12-24). A moved
/// resolve saves calls, but its result stays live from the new place to the last use.
///
/// A repeat every path makes moves up at most this many dominator levels: moves over 1-5 levels won 4-7 %, moves over
/// 8 and 11 levels cost the raymarch gathers (168 registers) 4-5 %.
const MAX_GAP: usize = 5;
/// The same for a repeat a path may not need: the meshlet culls win 12-14 % over 6-9 levels, the tile passes
/// that lost moved theirs over 11-25.
const MAX_SPECULATIVE_GAP: usize = 10;
/// A chain of conditional sites (one path meets them all) is no divergent choice between arms: ahead of its
/// condition the call only pays off when there are at least this many.
const SPECULATE_MIN_CHAIN: usize = 8;

type CallKey = (u32, u32, Vec<u32>);

pub(crate) fn run(spirv: Vec<u8>, roles: &Roles) -> Vec<u8> {
    run_with(spirv, roles, false)
}

/// [`run`], and with `speculate` also hoists repeats of `roles.speculable` calls that sit in sibling arms
/// (`VICTORY_RESOLVE_SPECULATE`): see [`SPECULATE_MIN_SITES`].
pub(crate) fn run_with(mut spirv: Vec<u8>, roles: &Roles, speculate: bool) -> Vec<u8> {
    if spirv.len() < 20 || spirv.len() % 4 != 0 || roles.table.is_empty() {
        return spirv;
    }
    for _ in 0..4 {
        let Some(next) = hoist_round(&spirv, roles, speculate) else {
            break;
        };
        if next.len() <= spirv.len() {
            spirv = next;
        } else {
            break;
        }
    }
    spirv
}

/// Whether every path from `from` to a block without successors passes through the
/// block of one of `sites`, so a call placed in `from` runs on no new path.
fn anticipated(succ: &[Vec<usize>], from: usize, sites: &[(usize, usize, u32)]) -> bool {
    let mut seen = vec![false; succ.len()];
    for &(bi, _, _) in sites {
        seen[bi] = true;
    }
    let mut stack = vec![from];
    while let Some(u) = stack.pop() {
        if succ[u].is_empty() {
            return false;
        }
        for &v in &succ[u] {
            if !seen[v] {
                seen[v] = true;
                stack.push(v);
            }
        }
    }
    true
}

/// The most blocks of `sites` one path from `from` meets, back edges left out.
fn sites_on_a_path(succ: &[Vec<usize>], from: usize, sites: &[(usize, usize, u32)]) -> usize {
    let mut own = vec![0usize; succ.len()];
    for &(bi, _, _) in sites {
        own[bi] = 1;
    }
    // Depth first: a block's count is known once all its successors are (`None` still open: a back edge).
    let (mut best, mut seen) = (vec![None; succ.len()], vec![false; succ.len()]);
    let mut stack = vec![(from, 0usize)];
    seen[from] = true;
    while let Some((u, next)) = stack.last_mut() {
        if let Some(&v) = succ[*u].get(*next) {
            *next += 1;
            if !seen[v] {
                seen[v] = true;
                stack.push((v, 0));
            }
        } else {
            best[*u] = Some(own[*u] + succ[*u].iter().filter_map(|&v| best[v]).max().unwrap_or(0));
            stack.pop();
        }
    }
    best[from].unwrap_or(0)
}

fn lca_blk(idom: &[usize], depth: &[usize], mut a: usize, mut b: usize) -> usize {
    while depth[a] > depth[b] {
        a = idom[a];
    }
    while depth[b] > depth[a] {
        b = idom[b];
    }
    while a != b {
        a = idom[a];
        b = idom[b];
    }
    a
}

fn hoist_round(spirv: &[u8], roles: &Roles, speculate: bool) -> Option<Vec<u8>> {
    let mut words: Vec<u32> = spirv
        .as_chunks::<4>().0.iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let spans = parse_spans(&words)?;
    let main_id = spans
        .iter()
        .find(|s| s.op == OP_ENTRY_POINT)
        .and_then(|s| words.get(s.start + 2).copied())?;

    let (mut fs, mut fe) = (None, None);
    for (idx, sp) in spans.iter().enumerate() {
        if sp.op == OP_FUNCTION && words.get(sp.start + 2) == Some(&main_id) {
            fs = Some(idx);
        } else if sp.op == OP_FUNCTION_END && fs.is_some() {
            fe = Some(idx);
            break;
        }
    }
    let (fs, fe) = (fs?, fe?);

    for sp in &spans[fs..=fe] {
        let op = sp.op as u16;
        defined_id_index(op)?;
        if sp.op != OP_SWITCH {
            let mut tmp = words[sp.start + 1..sp.start + sp.words].to_vec();
            if !rewrite_uses(op, &mut tmp, |id| id) {
                return None;
            }
        }
    }

    let bound = (words[3] as usize).max(1) + 1;
    let mut res_type = vec![0u32; bound];
    let mut int_width = vec![0u16; bound];
    let mut decorated = vec![false; bound];
    for sp in &spans {
        if sp.op == OP_FUNCTION {
            break;
        }
        let ops = &words[sp.start + 1..sp.start + sp.words];
        if matches!(sp.op, OP_DECORATE | OP_DECORATE_ID) && !ops.is_empty() && (ops[0] as usize) < bound {
            decorated[ops[0] as usize] = true;
        } else if sp.op == OP_TYPE_INT && ops.len() >= 3 && (ops[0] as usize) < bound {
            int_width[ops[0] as usize] = ops[1] as u16;
        } else if matches!(
            sp.op,
            x if x == Op::ConstantFalse as u32 || x == Op::ConstantTrue as u32
                || x == Op::Constant as u32 || x == Op::ConstantComposite as u32
                || x == Op::ConstantSampler as u32 || x == Op::ConstantNull as u32
                || x == Op::SpecConstantTrue as u32 || x == Op::SpecConstantFalse as u32
                || x == Op::SpecConstant as u32 || x == Op::SpecConstantComposite as u32
                || x == Op::Undef as u32 || x == Op::Variable as u32
                || x == Op::UntypedVariableKHR as u32
        ) && ops.len() >= 2 && (ops[1] as usize) < bound
        {
            res_type[ops[1] as usize] = ops[0];
        }
    }

    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut label_to_blk: HashMap<u32, usize> = HashMap::new();
    let mut cur_start = None;
    #[allow(clippy::needless_range_loop)] for idx in fs + 1..fe {
        let sp = spans[idx];
        if sp.op == OP_LABEL {
            if let Some(bs) = cur_start.take() {
                blocks.push((bs, idx));
            }
            label_to_blk.insert(words[sp.start + 1], blocks.len());
            cur_start = Some(idx + 1);
        }
    }
    if let Some(bs) = cur_start {
        blocks.push((bs, fe));
    }
    let nb = blocks.len();
    if nb == 0 {
        return None;
    }

    let mut def_blk = vec![usize::MAX; bound];
    for (bi, &(bs, be)) in blocks.iter().enumerate() {
        for sp in &spans[bs..be] {
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if let Some(Some(di)) = defined_id_index(sp.op as u16)
                && let Some(&id) = ops.get(di)
                && (id as usize) < bound
            {
                def_blk[id as usize] = bi;
                if di == 1 {
                    res_type[id as usize] = ops[0];
                }
            }
        }
    }

    let mut succ = vec![Vec::new(); nb];
    for (bi, &(bs, be)) in blocks.iter().enumerate() {
        if bs >= be {
            continue;
        }
        let term = spans[be - 1];
        let ops = &words[term.start + 1..term.start + term.words];
        let targets: Vec<u32> = match term.op {
            OP_BRANCH if !ops.is_empty() => vec![ops[0]],
            OP_BRANCH_CONDITIONAL if ops.len() >= 3 => vec![ops[1], ops[2]],
            OP_SWITCH => switch_targets(ops, |id| {
                let ty = res_type.get(id as usize).copied().unwrap_or(0);
                int_width.get(ty as usize).copied().unwrap_or(32)
            }),
            _ => Vec::new(),
        };
        for lbl in targets {
            if let Some(&t) = label_to_blk.get(&lbl) {
                succ[bi].push(t);
            }
        }
    }

    let mut reachable = vec![false; nb];
    let mut q = VecDeque::from([0usize]);
    reachable[0] = true;
    while let Some(u) = q.pop_front() {
        for &v in &succ[u] {
            if !reachable[v] {
                reachable[v] = true;
                q.push_back(v);
            }
        }
    }
    let mut preds = vec![Vec::new(); nb];
    for (u, sv) in succ.iter().enumerate() {
        if reachable[u] {
            for &v in sv {
                preds[v].push(u);
            }
        }
    }
    let (iv, idom) = Intervals::build_with_idom(&reachable, &preds);
    let mut depth = vec![usize::MAX; nb];
    depth[0] = 0;
    let mut chain = Vec::new();
    for b in (0..nb).filter(|&b| reachable[b]) {
        let mut at = b;
        while depth[at] == usize::MAX {
            chain.push(at);
            at = idom[at];
        }
        let mut d = depth[at];
        for c in chain.drain(..).rev() {
            d += 1;
            depth[c] = d;
        }
    }

    let mut groups: BTreeMap<CallKey, Vec<(usize, usize, u32)>> = BTreeMap::new();
    for (bi, &(bs, be)) in blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        #[allow(clippy::needless_range_loop)] for idx in bs..be {
            let sp = spans[idx];
            if sp.op != OP_FUNCTION_CALL {
                continue;
            }
            let ops = &words[sp.start + 1..sp.start + sp.words];
            if ops.len() < 3 || !roles.table.contains(&ops[2]) {
                continue;
            }
            let res = ops[1];
            if (res as usize) >= bound || decorated[res as usize] {
                continue;
            }
            groups.entry((ops[0], ops[2], ops[3..].to_vec())).or_default().push((bi, idx, res));
        }
    }

    let mut alias: HashMap<u32, u32> = HashMap::new();
    let mut dead = vec![false; spans.len()];
    let mut deleted_ids: HashSet<u32> = HashSet::new();
    let mut insert_at: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut moving_res: HashSet<u32> = HashSet::new();
    let mut candidates = Vec::new();

    for (key, sites) in groups {
        if sites.len() < 2 {
            continue;
        }
        let mut lca = sites[0].0;
        for &(bi, _, _) in sites.iter().skip(1) {
            lca = lca_blk(&idom, &depth, lca, bi);
        }
        if let Some(&(_, kept_idx, kept_res)) = sites.iter().find(|&&(bi, _, _)| bi == lca) {
            for &(_, idx, res) in &sites {
                if idx != kept_idx {
                    dead[idx] = true;
                    deleted_ids.insert(res);
                    alias.insert(res, kept_res);
                }
            }
            continue;
        }
        let (bs, be) = blocks[lca];
        if bs >= be || blocks[lca].0 >= blocks[sites[0].0].0 {
            continue;
        }
        let args_ok = key.2.iter().all(|&arg| {
            def_blk.get(arg as usize).copied().is_none_or(|d| d == usize::MAX || iv.contains(d, lca))
        });
        // A repeat the path may not need: only the guarded `_root` resolves, and only when there are enough
        // of them that one call ahead of the branch is cheaper than the one or two a path makes.
        let speculative = speculate && sites.len() >= SPECULATE_MIN_SITES && roles.speculable.contains(&key.1);
        if !args_ok {
            continue;
        }
        let gap = sites.iter().map(|&(bi, _, _)| depth[bi] - depth[lca]).min().unwrap_or(0);
        let wanted = if anticipated(&succ, lca, &sites) {
            !speculate || gap <= MAX_GAP
        } else {
            speculative && gap <= MAX_SPECULATIVE_GAP && {
                let path = sites_on_a_path(&succ, lca, &sites);
                sites.len() > path || path >= SPECULATE_MIN_CHAIN
            }
        };
        if !wanted {
            continue;
        }
        moving_res.insert(sites[0].2);
        candidates.push((key, bs, be, sites));
    }

    for (key, bs, be, sites) in candidates {
        if key.2.iter().any(|arg| moving_res.contains(arg)) {
            continue;
        }
        let target_idx = if be - bs >= 2 && matches!(spans[be - 2].op, OP_SELECTION_MERGE | OP_LOOP_MERGE) {
            be - 2
        } else {
            be - 1
        };
        let (_, src_idx, kept_res) = sites[0];
        dead[src_idx] = true;
        insert_at.entry(target_idx).or_default().push(src_idx);
        for &(_, idx, res) in sites.iter().skip(1) {
            dead[idx] = true;
            deleted_ids.insert(res);
            alias.insert(res, kept_res);
        }
    }

    if alias.is_empty() {
        return None;
    }

    let resolve_id = |mut id: u32| -> u32 {
        while let Some(&next) = alias.get(&id) {
            if next == id {
                break;
            }
            id = next;
        }
        id
    };

    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..5]);
    for (idx, &sp) in spans.iter().enumerate() {
        if let Some(moved) = insert_at.get(&idx) {
            for &src in moved {
                let msp = spans[src];
                let mut mwords = words[msp.start..msp.start + msp.words].to_vec();
                rewrite_value_uses(msp.op as u16, &mut mwords[1..], resolve_id);
                out.extend_from_slice(&mwords);
            }
        }
        if dead[idx] || (sp.op == OP_NAME && deleted_ids.contains(&words[sp.start + 1])) {
            continue;
        }
        if idx > fs && idx < fe {
            let iwords = &mut words[sp.start..sp.start + sp.words];
            rewrite_value_uses(sp.op as u16, &mut iwords[1..], resolve_id);
        }
        out.extend_from_slice(&words[sp.start..sp.start + sp.words]);
    }
    Some(out.into_iter().flat_map(u32::to_le_bytes).collect())
}
