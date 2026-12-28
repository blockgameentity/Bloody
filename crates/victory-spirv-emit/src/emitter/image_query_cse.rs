//! Dominator- and sibling-guard-scoped CSE for `OpImageQuery*` and their derived reciprocals
//! (`VICTORY_IMAGE_QUERY_CSE`, default on, `=0` off; translation-keyed).
//!
//! Because `image_ext::two_armed` puts every 2D/2DArray sample inside its own `if (exact)`
//! diamond, repeated point samples (`point_snap`), shadow PCF taps (`pcf`), and mip gathers
//! (`gather_level`) of the same descriptor re-emit `OpImageQueryLevels`, `OpImageQuerySizeLod`,
//! `OpConvertSToF`, and `OpFDiv(1.0, extent)` in sibling branches where the first branch does not
//! dominate the next.
//!
//! Two rules remove those repeats without adding extra branches or `Function` variables:
//! 1. **Dominated repeat**: if an equivalent query (or derived `OpCompositeExtract` /
//!    `OpConvertSToF` / `OpFDiv(1.0, extent)`) already dominates this block, replace it with
//!    `OpCopyObject` of the dominating id.
//! 2. **Sibling-guard repeat**: if a query runs inside one arm of a 2-way `OpSelectionMerge`
//!    diamond guarded by condition `cond`, record an offer at that diamond's merge block `m`.
//!    When a later block dominated by `m` runs the same query under an equivalent guard
//!    `(vn(cond), same_side)`, lazily materialize an `OpPhi` in `m` (query result on edges
//!    dominated by the query's block, `OpConstantNull` on the other arm's edges) and replace the
//!    later query with `OpCopyObject` of that `OpPhi`. Because the later block is only reachable
//!    when `cond` holds, the null edge is never read and a non-2D view is never queried on an
//!    invalid descriptor (`VUID-vkCmdDispatch-viewType-07752`).
//!
//! Chaining works in one pass because every entry separates its semantic `key_vn` (used to match
//! derived ops) from its dominating `use_id` (used as the operand of `OpCopyObject`).

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::parse::{Instruction, parse};

use super::cfg_dom::{dom_children, dominators_with_idom};

const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_FUNCTION: u32 = 7;

/// Whether `VICTORY_IMAGE_QUERY_CSE` is on (the default; `0`, `off`, `false` = off).
pub(crate) fn enabled() -> bool {
    super::switch::default_on("VICTORY_IMAGE_QUERY_CSE")
}

/// Semantic key for pure value numbering and image queries.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Key {
    /// `(op, result_ty, mapped_operand_vns)` for pure ops / GLSL ext insts.
    Pure(u32, u32, Vec<u32>),
    /// `(op, result_ty, array_var_id, index_vn, lod_vn)` for `OpImageQuery*`.
    Query(u32, u32, u32, u32, Option<u32>),
}

/// A value available either unconditionally (`dom_table`) or via a lazy `OpPhi` at `merge`.
#[derive(Clone, Copy)]
struct Offer {
    key_vn: u32,
    ty: u32,
    res_id: u32,
    q_block: usize,
    merge: usize,
    false_arm: usize,
    cond_vn: u32,
    side: bool,
    phi_id: Option<u32>,
}

pub(super) struct Block {
    pub(super) first: usize,
    pub(super) end: usize,
    pub(super) succ: Vec<usize>,
    pub(super) preds: Vec<usize>,
    pub(super) sel_merge: Option<usize>,
    pub(super) loop_merge: Option<usize>,
}

/// Guard metadata for a single-predecessor arm of a 2-way `OpSelectionMerge` diamond.
#[derive(Clone, Copy)]
pub(super) struct Guard {
    pub(super) pred: usize,
    pub(super) merge: usize,
    pub(super) false_arm: usize,
    pub(super) cond_id: u32,
    pub(super) side: bool,
}

/// Materialized `OpPhi` to insert right after a merge block's existing `OpPhi`s.
pub(super) struct PendingPhi {
    pub(super) ty: u32,
    pub(super) id: u32,
    pub(super) pairs: Vec<(u32, u32)>, // (value_id, pred_block_label_id)
}

/// Rewrites `spirv`'s entry function to CSE repeated `OpImageQuery*` and derived ops.
pub(crate) fn run(spirv: Vec<u8>) -> Vec<u8> {
    match cse(&spirv) {
        Some(out) => out,
        None => spirv,
    }
}

fn cse(spirv: &[u8]) -> Option<Vec<u8>> {
    let all = parse(spirv)?;
    if spirv.len() < 20 {
        return None;
    }
    let old_bound = u32::from_le_bytes([spirv[12], spirv[13], spirv[14], spirv[15]]);
    let mut next_id = old_bound.max(1);

    let main = all.iter().find(|i| i.op == Op::EntryPoint as u32)?.operands()[1];
    let first_fn = all.iter().position(|i| i.op == Op::Function as u32)?;
    let start = all
        .iter()
        .position(|i| i.op == Op::Function as u32 && i.operands()[1] == main)?;
    let stop = start + all[start..].iter().position(|i| i.op == Op::FunctionEnd as u32)?;
    let body = &all[start + 1..stop];

    // Header analysis: storage classes, GLSL.std.450 set, float 1.0 constants, existing nulls.
    let mut ptr_class: HashMap<u32, u32> = HashMap::new();
    let mut ty_of: HashMap<u32, u32> = HashMap::new();
    let mut glsl_sets: HashSet<u32> = HashSet::new();
    let mut f32_ones: HashSet<u32> = HashSet::new();
    let mut f32_tys: HashSet<u32> = HashSet::new();
    let mut null_of: HashMap<u32, u32> = HashMap::new();

    for i in &all[..first_fn] {
        let o = i.operands();
        match i.op {
            x if x == Op::ExtInstImport as u32 => {
                if o.len() >= 2 && victory_spirv::parse::read_string(&o[1..]).as_deref() == Some("GLSL.std.450") {
                    glsl_sets.insert(o[0]);
                }
            }
            x if x == Op::TypeFloat as u32 && o.len() >= 2 && o[1] == 32 => {
                f32_tys.insert(o[0]);
            }
            x if x == Op::TypePointer as u32 && o.len() >= 3 => {
                ptr_class.insert(o[0], o[1]);
            }
            x if x == Op::Variable as u32 && o.len() >= 3 => {
                ty_of.insert(o[1], o[0]);
            }
            x if x == Op::Constant as u32 && o.len() >= 3 => {
                if f32_tys.contains(&o[0]) && o[2] == 1.0f32.to_bits() {
                    f32_ones.insert(o[1]);
                }
            }
            x if x == Op::ConstantNull as u32 && o.len() >= 2 => {
                null_of.insert(o[0], o[1]);
            }
            _ => {}
        }
    }

    // Body definitions for Function-class variables and image handle tracing.
    let mut fn_vars: HashSet<u32> = HashSet::new();
    let mut escaped_vars: HashSet<u32> = HashSet::new();
    let mut body_def: HashMap<u32, usize> = HashMap::new();
    for i in body {
        let o = i.operands();
        if i.op == Op::Variable as u32 && o.len() >= 3 {
            ty_of.insert(o[1], o[0]);
            if ptr_class.get(&o[0]) == Some(&STORAGE_FUNCTION) {
                fn_vars.insert(o[1]);
            }
        }
    }
    for (k, i) in body.iter().enumerate() {
        let o = i.operands();
        if let Some(res) = result_id(i) {
            body_def.insert(res, k);
        }
        if matches!(
            i.op,
            x if x == Op::AccessChain as u32
                || x == Op::InBoundsAccessChain as u32
                || x == Op::CopyObject as u32
        ) && o.len() >= 2
        {
            ty_of.insert(o[1], o[0]);
        }
        // Any use of a Function variable other than direct OpLoad/OpStore marks it escaped.
        if i.op == Op::Load as u32 && o.len() >= 3 {
            continue;
        }
        if i.op == Op::Store as u32 && o.len() >= 2 {
            // Value operand could theoretically be a pointer; only ignore target operand 0.
            for &w in &o[1..] {
                if fn_vars.contains(&w) {
                    escaped_vars.insert(w);
                }
            }
            continue;
        }
        if i.op != Op::Variable as u32 {
            for &w in o {
                if fn_vars.contains(&w) {
                    escaped_vars.insert(w);
                }
            }
        }
    }
    let trackable_var = |id: u32| fn_vars.contains(&id) && !escaped_vars.contains(&id);

    // Quick exit if the entry function contains no OpImageQuery* at all.
    let has_query = body.iter().any(|i| is_image_query(i.op));
    if !has_query {
        return None;
    }

    // Build basic blocks.
    let mut blocks: Vec<Block> = Vec::new();
    let mut labels: Vec<u32> = Vec::new();
    let mut at: HashMap<u32, usize> = HashMap::new();
    for (k, i) in body.iter().enumerate() {
        if i.op == Op::Label as u32 {
            if let Some(b) = blocks.last_mut() {
                b.end = k;
            }
            let lbl = i.operands()[0];
            at.insert(lbl, blocks.len());
            labels.push(lbl);
            blocks.push(Block {
                first: k + 1,
                end: body.len(),
                succ: Vec::new(),
                preds: Vec::new(),
                sel_merge: None,
                loop_merge: None,
            });
        }
    }
    let n = blocks.len();
    if n == 0 {
        return None;
    }
    for b in &mut blocks {
        if b.end == 0 {
            continue;
        }
        let term = &body[b.end - 1];
        let o = term.operands();
        let succ_labels: Vec<u32> = match term.op {
            x if x == Op::Branch as u32 => vec![o[0]],
            x if x == Op::BranchConditional as u32 => vec![o[1], o[2]],
            x if x == Op::Switch as u32 => {
                let mut v = vec![o[1]];
                v.extend(o[2..].chunks(2).map(|c| c[1]));
                v
            }
            _ => Vec::new(),
        };
        b.succ = succ_labels.iter().filter_map(|l| at.get(l).copied()).collect();
        if b.end >= b.first + 2 {
            let prev = &body[b.end - 2];
            if prev.op == Op::SelectionMerge as u32 {
                b.sel_merge = at.get(&prev.operands()[0]).copied();
            } else if prev.op == Op::LoopMerge as u32 {
                b.loop_merge = at.get(&prev.operands()[0]).copied();
            }
        }
    }

    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(v) = stack.pop() {
        for &s in &blocks[v].succ {
            if !reachable[s] {
                reachable[s] = true;
                stack.push(s);
            }
        }
    }
    for v in 0..n {
        if !reachable[v] {
            continue;
        }
        let succs = blocks[v].succ.clone();
        for s in succs {
            blocks[s].preds.push(v);
        }
    }
    let preds_only: Vec<Vec<usize>> = blocks.iter().map(|b| b.preds.clone()).collect();
    let (dom, idom) = dominators_with_idom(&reachable, &preds_only);
    let mut children = dom_children(&idom);
    // Visit a block's selection arms before its merge block so offers exist when entering the merge.
    for v in 0..n {
        if let Some(m) = blocks[v].sel_merge
            && let Some(pos) = children[v].iter().position(|&c| c == m) {
                children[v].swap_remove(pos);
                children[v].push(m);
            }
    }
    let is_dom = |a: usize, b: usize| -> bool {
        let word = a / 64;
        word < dom[b].len() && (dom[b][word] >> (a % 64)) & 1 != 0
    };

    // Identify 2-way selection diamond guards.
    let mut guard_of: Vec<Option<Guard>> = vec![None; n];
    for v in 0..n {
        if !reachable[v] || blocks[v].preds.len() != 1 {
            continue;
        }
        let p = blocks[v].preds[0];
        let Some(merge) = blocks[p].sel_merge else {
            continue;
        };
        if blocks[p].end == 0 {
            continue;
        }
        let term = &body[blocks[p].end - 1];
        if term.op != Op::BranchConditional as u32 {
            continue;
        }
        let o = term.operands();
        let (Some(&t_lbl), Some(&f_lbl)) = (at.get(&o[1]), at.get(&o[2])) else {
            continue;
        };
        if t_lbl == f_lbl {
            continue;
        }
        if v == t_lbl {
            guard_of[v] = Some(Guard {
                pred: p,
                merge,
                false_arm: f_lbl,
                cond_id: o[0],
                side: true,
            });
        } else if v == f_lbl {
            guard_of[v] = Some(Guard {
                pred: p,
                merge,
                false_arm: t_lbl,
                cond_id: o[0],
                side: false,
            });
        }
    }

    // Track stores to trackable Function variables per block and inside structured regions.
    let mut block_stores: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    for (v, b) in blocks.iter().enumerate() {
        for i in &body[b.first..b.end] {
            if i.op == Op::Store as u32 && i.operands().len() >= 2 && trackable_var(i.operands()[0]) {
                block_stores[v].insert(i.operands()[0]);
            }
        }
    }
    let region_stores = |head: usize, merge: usize| -> HashSet<u32> {
        let mut stored = HashSet::new();
        let mut seen = HashSet::new();
        let mut st = Vec::new();
        for &s in &blocks[head].succ {
            if s != merge && seen.insert(s) {
                st.push(s);
            }
        }
        while let Some(u) = st.pop() {
            stored.extend(block_stores[u].iter().copied());
            for &s in &blocks[u].succ {
                if s != merge && s != head && seen.insert(s) {
                    st.push(s);
                }
            }
        }
        stored
    };

    // Helper: trace an OpImage operand back to (uniform_constant_array_var, index_id).
    let trace_image = |img_id: u32| -> Option<(u32, u32)> {
        let mut cur = img_id;
        for _ in 0..8 {
            let &k = body_def.get(&cur)?;
            let i = &body[k];
            let o = i.operands();
            match i.op {
                x if x == Op::CopyObject as u32 && o.len() >= 3 => cur = o[2],
                x if x == Op::Image as u32 && o.len() >= 3 => cur = o[2],
                x if x == Op::SampledImage as u32 && o.len() >= 4 => cur = o[2],
                x if x == Op::Load as u32 && o.len() == 3 => cur = o[2],
                x if x == Op::AccessChain as u32 && o.len() == 4 => {
                    let var = o[2];
                    let is_uc = ty_of
                        .get(&var)
                        .and_then(|t| ptr_class.get(t))
                        .copied()
                        == Some(STORAGE_UNIFORM_CONSTANT);
                    return is_uc.then_some((var, o[3]));
                }
                _ => return None,
            }
        }
        None
    };

    // Scoped dominator-tree walk state.
    let mut vn: HashMap<u32, u32> = HashMap::new();
    let mut use_of: HashMap<u32, u32> = HashMap::new();
    let mut sem_vn: HashMap<Key, u32> = HashMap::new(); // pure key -> canonical key_vn (never used as use_id!)
    let mut dom_table: HashMap<Key, (u32, u32)> = HashMap::new(); // key -> (key_vn, use_id)
    let mut from_query: HashSet<u32> = HashSet::new();
    let mut var_val: HashMap<u32, (u32, u32)> = HashMap::new(); // fn_var -> (key_vn, use_id)
    let mut var_val_at_exit: Vec<HashMap<u32, (u32, u32)>> = vec![HashMap::new(); n];

    // Sibling-guard offers keyed by (cond_vn, side, Key).
    let mut pending_offers: Vec<Vec<(Key, Offer)>> = vec![Vec::new(); n];
    let mut active_offers: HashMap<(u32, bool, Key), Vec<Offer>> = HashMap::new();
    // Nested sibling-guard offers (VICTORY_IMAGE_QUERY_NESTED=1) keyed by (path_key, Key).
    struct NestedOffer {
        key_vn: u32,
        ty: u32,
        res_id: u32,
        q_block: usize,
        chain: Vec<super::image_query_nested::GuardLink>,
        phi_id: Option<u32>,
    }
    let mut pending_nested: Vec<Vec<(super::image_query_nested::NestedKey<Key>, NestedOffer)>> =
        (0..n).map(|_| Vec::new()).collect();
    let mut active_nested: HashMap<super::image_query_nested::NestedKey<Key>, Vec<NestedOffer>> =
        HashMap::new();
    let mut inserted_phis: Vec<Vec<PendingPhi>> = (0..n).map(|_| Vec::new()).collect();
    let mut new_nulls: HashMap<u32, u32> = HashMap::new();
    let mut replaced: HashMap<usize, u32> = HashMap::new(); // body idx -> use_id

    let get_null = |ty: u32, next_id: &mut u32, new_nulls: &mut HashMap<u32, u32>| -> u32 {
        if let Some(&id) = null_of.get(&ty) {
            return id;
        }
        if let Some(&id) = new_nulls.get(&ty) {
            return id;
        }
        let id = *next_id;
        *next_id += 1;
        new_nulls.insert(ty, id);
        id
    };

    // Track `var_val` snapshots cleanly along the dominator tree.
    struct Undo {
        dom_keys: Vec<Key>,
        offer_keys: Vec<(u32, bool, Key)>,
        nested_keys: Vec<super::image_query_nested::NestedKey<Key>>,
        saved_vars: HashMap<u32, (u32, u32)>,
        vn_added: Vec<u32>,
    }
    enum Step {
        Enter(usize),
        Leave(Undo),
    }
    let mut work = vec![Step::Enter(0)];
    while let Some(step) = work.pop() {
        match step {
            Step::Leave(u) => {
                for k in u.dom_keys {
                    dom_table.remove(&k);
                }
                for ok in u.offer_keys {
                    if let Some(vec) = active_offers.get_mut(&ok) {
                        vec.pop();
                        if vec.is_empty() {
                            active_offers.remove(&ok);
                        }
                    }
                }
                for nk in u.nested_keys {
                    if let Some(vec) = active_nested.get_mut(&nk) {
                        vec.pop();
                        if vec.is_empty() {
                            active_nested.remove(&nk);
                        }
                    }
                }
                for id in u.vn_added {
                    vn.remove(&id);
                    use_of.remove(&id);
                }
                var_val = u.saved_vars;
            }
            Step::Enter(v) => {
                let saved_vars = var_val.clone();
                let mut dom_keys = Vec::new();
                let mut offer_keys = Vec::new();
                let mut nested_keys = Vec::new();
                let mut vn_added = Vec::new();

                // Restore/merge `var_val` at entry of `v`.
                if v == 0 {
                    var_val.clear();
                } else if blocks[v].preds.len() == 1 {
                    let p = blocks[v].preds[0];
                    if is_dom(p, v) {
                        var_val = var_val_at_exit[p].clone();
                    }
                } else if let Some(m_dom) = idom.get(v).copied()
                    && blocks[m_dom].sel_merge == Some(v)
                    && blocks[v].loop_merge.is_none()
                {
                    // Selection merge: keep variables from idom that are not stored in the region.
                    let killed = region_stores(m_dom, v);
                    var_val = var_val_at_exit[m_dom].clone();
                    var_val.retain(|k, _| !killed.contains(k));
                } else {
                    var_val.clear();
                }
                // Loop header: drop variables stored inside the loop body.
                if let Some(lm) = blocks[v].loop_merge {
                    let killed = region_stores(v, lm);
                    var_val.retain(|k, _| !killed.contains(k));
                }

                // Activate sibling-guard offers that were produced in arms merging at `v`.
                let incoming_offers = std::mem::take(&mut pending_offers[v]);
                for (key, offer) in incoming_offers {
                    let ok = (offer.cond_vn, offer.side, key);
                    active_offers.entry(ok.clone()).or_default().push(offer);
                    offer_keys.push(ok);
                }
                let incoming_nested = std::mem::take(&mut pending_nested[v]);
                for (nk, offer) in incoming_nested {
                    active_nested.entry(nk.clone()).or_default().push(offer);
                    nested_keys.push(nk);
                }

                let map_vn = |vn: &HashMap<u32, u32>, id: u32| vn.get(&id).copied().unwrap_or(id);
                let g = guard_of[v];
                let g_cond_vn = g.map(|g| map_vn(&vn, g.cond_id));
                let chain = super::image_query_nested::guard_chain(
                    v,
                    &guard_of,
                    &blocks,
                    &idom,
                    &is_dom,
                    &|id| map_vn(&vn, id),
                );
                let full_pk = (chain.len() >= 2).then(|| super::image_query_nested::path_key(&chain));

                #[allow(clippy::needless_range_loop)] for k in blocks[v].first..blocks[v].end {
                    let i = &body[k];
                    let o = i.operands();

                    if i.op == Op::Store as u32 && o.len() >= 2 && trackable_var(o[0]) {
                        let kvn = map_vn(&vn, o[1]);
                        let uid = use_of.get(&o[1]).copied().unwrap_or(o[1]);
                        var_val.insert(o[0], (kvn, uid));
                        continue;
                    }
                    if i.op == Op::Load as u32 && o.len() == 3 && trackable_var(o[2]) {
                        if let Some(&(kvn, uid)) = var_val.get(&o[2]) {
                            vn.insert(o[1], kvn);
                            use_of.insert(o[1], uid);
                            vn_added.push(o[1]);
                        }
                        continue;
                    }
                    if i.op == Op::CopyObject as u32 && o.len() == 3 {
                        let kvn = map_vn(&vn, o[2]);
                        let uid = use_of.get(&o[2]).copied().unwrap_or(o[2]);
                        vn.insert(o[1], kvn);
                        use_of.insert(o[1], uid);
                        if from_query.contains(&kvn) {
                            from_query.insert(o[1]);
                        }
                        vn_added.push(o[1]);
                        continue;
                    }

                    // Build semantic key for image queries and pure / query-derived ops.
                    let (res, ty, key, is_query, query_derived) = if is_image_query(i.op) && o.len() >= 3 {
                        let Some((var, idx)) = trace_image(o[2]) else {
                            continue;
                        };
                        let idx_vn = map_vn(&vn, idx);
                        let lod_vn = if i.op == Op::ImageQuerySizeLod as u32 && o.len() >= 4 {
                            Some(map_vn(&vn, o[3]))
                        } else {
                            None
                        };
                        (o[1], o[0], Key::Query(i.op, o[0], var, idx_vn, lod_vn), true, true)
                    } else if i.op == Op::CompositeExtract as u32 && o.len() >= 4 {
                        let src_vn = map_vn(&vn, o[2]);
                        let qd = from_query.contains(&src_vn);
                        let ops = std::iter::once(src_vn).chain(o[3..].iter().copied()).collect();
                        (o[1], o[0], Key::Pure(i.op, o[0], ops), false, qd)
                    } else if i.op == Op::ConvertSToF as u32 && o.len() == 3 {
                        let src_vn = map_vn(&vn, o[2]);
                        let qd = from_query.contains(&src_vn);
                        (o[1], o[0], Key::Pure(i.op, o[0], vec![src_vn]), false, qd)
                    } else if i.op == Op::FDiv as u32 && o.len() == 4 {
                        let num_vn = map_vn(&vn, o[2]);
                        let den_vn = map_vn(&vn, o[3]);
                        let qd = f32_ones.contains(&num_vn) && from_query.contains(&den_vn);
                        if !qd {
                            continue;
                        }
                        (o[1], o[0], Key::Pure(i.op, o[0], vec![num_vn, den_vn]), false, true)
                    } else if is_pure_key_op(i.op, o, &glsl_sets) {
                        // OpExtInst has an import ID and a literal instruction number.
                        // A coincident SSA number must never change Floor into Fract, etc.
                        let first_arg = if i.op == Op::ExtInst as u32 { 4 } else { 2 };
                        let mut ops = o[2..first_arg].to_vec();
                        ops.extend(o[first_arg..].iter().map(|&w| map_vn(&vn, w)));
                        let qd = (i.op == Op::Bitcast as u32 || i.op == Op::ISub as u32 || i.op == Op::ExtInst as u32)
                            && ops[first_arg - 2..].iter().any(|w| from_query.contains(w));
                        (o[1], o[0], Key::Pure(i.op, o[0], ops), false, qd)
                    } else {
                        continue;
                    };

                    // 1. Dominated match.
                    if let Some(&(kvn, uid)) = dom_table.get(&key) {
                        vn.insert(res, kvn);
                        use_of.insert(res, uid);
                        vn_added.push(res);
                        if query_derived {
                            from_query.insert(res);
                            from_query.insert(kvn);
                            if is_query || query_derived {
                                replaced.insert(k, uid);
                            }
                        }
                        continue;
                    }

                    // 2. Sibling-guard match (for image queries and query-derived ops).
                    if query_derived
                        && let (Some(guard), Some(cond_vn)) = (g, g_cond_vn)
                    {
                        let ok = (cond_vn, guard.side, key.clone());
                        if let Some(offer_list) = active_offers.get_mut(&ok)
                            && let Some(offer) = offer_list.last_mut()
                        {
                            let phi_id = if let Some(existing) = offer.phi_id {
                                Some(existing)
                            } else {
                                // Verify every predecessor of `offer.merge` is covered by either
                                // `offer.q_block` (query result) or `offer.false_arm` (null).
                                let mut pairs = Vec::with_capacity(blocks[offer.merge].preds.len());
                                let mut saw_true = false;
                                let mut valid = true;
                                for &p in &blocks[offer.merge].preds {
                                    if is_dom(offer.q_block, p) {
                                        pairs.push((offer.res_id, labels[p]));
                                        saw_true = true;
                                    } else if is_dom(offer.false_arm, p) {
                                        pairs.push((get_null(offer.ty, &mut next_id, &mut new_nulls), labels[p]));
                                    } else {
                                        valid = false;
                                        break;
                                    }
                                }
                                if valid && saw_true {
                                    let pid = next_id;
                                    next_id += 1;
                                    inserted_phis[offer.merge].push(PendingPhi {
                                        ty: offer.ty,
                                        id: pid,
                                        pairs,
                                    });
                                    offer.phi_id = Some(pid);
                                    Some(pid)
                                } else {
                                    None
                                }
                            };
                            if let Some(pid) = phi_id {
                                vn.insert(res, offer.key_vn);
                                use_of.insert(res, pid);
                                vn_added.push(res);
                                from_query.insert(res);
                                from_query.insert(offer.key_vn);
                                replaced.insert(k, pid);
                                continue;
                            }
                        }
                    }

                    // 2b. Nested sibling-guard match (VICTORY_IMAGE_QUERY_NESTED=1).
                    // Check suffixes from innermost to outermost to minimize phi-chain depth.
                    if query_derived
                        && let Some(ref pk) = full_pk
                    {
                        let mut matched = None;
                        for s in (0..=pk.len() - 2).rev() {
                            let nk = (pk[s..].to_vec(), key.clone());
                            if let Some(offer_list) = active_nested.get_mut(&nk)
                                && let Some(offer) = offer_list.last_mut()
                            {
                                let phi_id = if let Some(existing) = offer.phi_id {
                                    Some(existing)
                                } else {
                                    let null_id = get_null(offer.ty, &mut next_id, &mut new_nulls);
                                    super::image_query_nested::materialize_chain(
                                        &offer.chain,
                                        offer.ty,
                                        offer.res_id,
                                        offer.q_block,
                                        &blocks,
                                        &labels,
                                        &is_dom,
                                        null_id,
                                        &mut next_id,
                                    )
                                    .map(|(outer_pid, staged)| {
                                        super::image_query_nested::commit_phis(
                                            &mut inserted_phis,
                                            staged,
                                        );
                                        offer.phi_id = Some(outer_pid);
                                        outer_pid
                                    })
                                };
                                if let Some(pid) = phi_id {
                                    matched = Some((offer.key_vn, pid));
                                    break;
                                }
                            }
                        }
                        if let Some((kvn, pid)) = matched {
                            vn.insert(res, kvn);
                            use_of.insert(res, pid);
                            vn_added.push(res);
                            from_query.insert(res);
                            from_query.insert(kvn);
                            replaced.insert(k, pid);
                            continue;
                        }
                    }

                    // 3. First occurrence in dominating scope: assign semantic key_vn (reusing across
                    // sibling arms for pure non-query ops) and record in dom_table with dominating use_id.
                    let kvn = if !is_query && !query_derived {
                        *sem_vn.entry(key.clone()).or_insert(res)
                    } else {
                        res
                    };
                    if kvn != res {
                        vn.insert(res, kvn);
                        use_of.insert(res, res);
                        vn_added.push(res);
                    }
                    if query_derived {
                        from_query.insert(res);
                        from_query.insert(kvn);
                    }
                    dom_table.insert(key.clone(), (kvn, res));
                    dom_keys.push(key.clone());
                    if query_derived
                        && let (Some(guard), Some(cond_vn)) = (g, g_cond_vn)
                        && is_dom(guard.pred, guard.merge)
                        && blocks[guard.merge].preds.len() >= 2
                        && blocks[guard.merge].loop_merge.is_none()
                    {
                        pending_offers[guard.merge].push((
                            key.clone(),
                            Offer {
                                key_vn: res,
                                ty,
                                res_id: res,
                                q_block: v,
                                merge: guard.merge,
                                false_arm: guard.false_arm,
                                cond_vn,
                                side: guard.side,
                                phi_id: None,
                            },
                        ));
                    }
                    if query_derived
                        && let Some(ref pk) = full_pk
                    {
                        for s in 0..=pk.len() - 2 {
                            let outer_merge = chain[s].guard.merge;
                            pending_nested[outer_merge].push((
                                (pk[s..].to_vec(), key.clone()),
                                NestedOffer {
                                    key_vn: res,
                                    ty,
                                    res_id: res,
                                    q_block: v,
                                    chain: chain[s..].to_vec(),
                                    phi_id: None,
                                },
                            ));
                        }
                    }
                }

                var_val_at_exit[v] = var_val.clone();
                work.push(Step::Leave(Undo {
                    dom_keys,
                    offer_keys,
                    nested_keys,
                    saved_vars,
                    vn_added,
                }));
                for &c in children[v].iter().rev() {
                    work.push(Step::Enter(c));
                }
            }
        }
    }

    if replaced.is_empty() {
        return None;
    }

    // Build insertion points for `OpPhi`s (right after `OpLabel` and existing `OpPhi`s).
    let mut phi_insert_at: HashMap<usize, Vec<&PendingPhi>> = HashMap::new();
    for (m, list) in inserted_phis.iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        let mut at_k = blocks[m].first;
        while at_k < blocks[m].end && body[at_k].op == Op::Phi as u32 {
            at_k += 1;
        }
        phi_insert_at.entry(at_k).or_default().extend(list.iter());
    }

    // Emit rewritten SPIR-V.
    let mut out = Vec::with_capacity(spirv.len() + 256);
    out.extend_from_slice(&spirv[..12]);
    out.extend_from_slice(&next_id.to_le_bytes());
    out.extend_from_slice(&spirv[16..20]);

    for (idx, i) in all.iter().enumerate() {
        if idx == first_fn && !new_nulls.is_empty() {
            let mut nulls: Vec<(u32, u32)> = new_nulls.iter().map(|(&ty, &id)| (ty, id)).collect();
            nulls.sort_unstable();
            for (ty, id) in nulls {
                write_inst(&mut out, Op::ConstantNull as u32, &[ty, id]);
            }
        }
        if idx > start && idx < stop {
            let k = idx - start - 1;
            if let Some(phis) = phi_insert_at.get(&k) {
                for phi in phis {
                    let mut ops = Vec::with_capacity(2 + phi.pairs.len() * 2);
                    ops.push(phi.ty);
                    ops.push(phi.id);
                    for &(val, lbl) in &phi.pairs {
                        ops.push(val);
                        ops.push(lbl);
                    }
                    write_inst(&mut out, Op::Phi as u32, &ops);
                }
            }
            if let Some(&rep) = replaced.get(&k) {
                let o = i.operands();
                write_inst(&mut out, Op::CopyObject as u32, &[o[0], o[1], rep]);
                continue;
            }
        }
        write_inst(&mut out, i.op, i.operands());
    }
    Some(out)
}

fn write_inst(out: &mut Vec<u8>, op: u32, operands: &[u32]) {
    let wc = (operands.len() + 1) as u32;
    out.extend_from_slice(&(wc << 16 | op).to_le_bytes());
    for &w in operands {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

fn is_image_query(op: u32) -> bool {
    op == Op::ImageQueryLevels as u32
        || op == Op::ImageQuerySizeLod as u32
        || op == Op::ImageQuerySize as u32
}

fn result_id(i: &Instruction<'_>) -> Option<u32> {
    let o = i.operands();
    if o.len() < 2 {
        return None;
    }
    if matches!(
        i.op,
        x if x == Op::AccessChain as u32
            || x == Op::InBoundsAccessChain as u32
            || x == Op::CopyObject as u32
            || x == Op::Load as u32
            || x == Op::Variable as u32
            || x == Op::Image as u32
            || x == Op::SampledImage as u32
            || x == Op::CompositeExtract as u32
            || x == Op::ConvertSToF as u32
            || x == Op::ConvertFToS as u32
            || x == Op::FDiv as u32
            || x == Op::FAdd as u32
            || x == Op::FSub as u32
            || x == Op::FMul as u32
            || x == Op::ISub as u32
            || x == Op::IAdd as u32
            || x == Op::Bitcast as u32
            || x == Op::BitwiseAnd as u32
            || x == Op::BitwiseOr as u32
            || x == Op::BitwiseXor as u32
            || x == Op::IEqual as u32
            || x == Op::INotEqual as u32
            || x == Op::LogicalAnd as u32
            || x == Op::LogicalOr as u32
            || x == Op::LogicalNot as u32
            || x == Op::Select as u32
            || x == Op::ExtInst as u32
            || is_image_query(x)
    ) {
        Some(o[1])
    } else {
        None
    }
}

fn is_pure_key_op(op: u32, operands: &[u32], glsl_sets: &HashSet<u32>) -> bool {
    if operands.len() < 3 {
        return false;
    }
    match op {
        x if x == Op::BitwiseAnd as u32
            || x == Op::BitwiseOr as u32
            || x == Op::BitwiseXor as u32
            || x == Op::ShiftRightLogical as u32
            || x == Op::ShiftLeftLogical as u32
            || x == Op::IEqual as u32
            || x == Op::INotEqual as u32
            || x == Op::LogicalAnd as u32
            || x == Op::LogicalOr as u32
            || x == Op::LogicalNot as u32
            || x == Op::Select as u32
            || x == Op::Bitcast as u32
            || x == Op::ISub as u32
            || x == Op::IAdd as u32
            || x == Op::ConvertFToS as u32
            || x == Op::FAdd as u32 =>
        {
            true
        }
        x if x == Op::ExtInst as u32 => {
            // Pure GLSL.std.450 scalar/vector ops used in level clamping & coordinate math:
            // RoundEven(2), Floor(8), Fract(10), SMin(39), SMax(42), FMin(37), FMax(40),
            // NMin(79), NMax(80).
            operands.len() >= 4
                && glsl_sets.contains(&operands[2])
                && matches!(operands[3], 2 | 8 | 10 | 37 | 39 | 40 | 42 | 79 | 80)
        }
        _ => false,
    }
}
