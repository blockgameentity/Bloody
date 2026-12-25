//! Nested-guard sibling CSE helpers for [`super::image_query_cse`]
//! (`VICTORY_IMAGE_QUERY_NESTED`, keyed, default off; `=0` off, `=1` on).
//!
//! `dref_share` places each shadow-map lookup's software gather and `OpImageQuerySizeLod` two
//! selection levels deep:
//!
//! ```text
//! if (!hardware) {            // outer guard
//!     if (is_array) { ... }   // inner guard 0 (pred = sw)
//!     if (is_plain) { ... }   // inner guard 1 (pred = merge of inner guard 0, idom = sw)
//! }
//! ```
//!
//! Single-level sibling-guard matching in `image_query_cse` only sees the inner guard, whose
//! merge block does not dominate the next tap. Walking up enclosing selection guards (stepping
//! across sibling `sel_merge` blocks whose `idom` holds the outer guard) lets the offer live at
//! the outer merge block. When a later tap hits the same guard path `(vn(cond), side)...`, a
//! chain of `OpPhi`s (innermost -> outermost, with `OpConstantNull` on untaken edges) is
//! materialized atomically so no extra instructions execute on the hardware path and
//! `VUID-vkCmdDispatch-viewType-07752` remains strictly satisfied.

use super::image_query_cse::{Block, Guard, PendingPhi};

/// Maximum nesting depth tracked for nested sibling-guard offers (1 = single-level only).
const MAX_GUARD_DEPTH: usize = 4;

/// `VICTORY_IMAGE_QUERY_NESTED=1` enables nested sibling-guard CSE (`=0` / unset = off).
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_IMAGE_QUERY_NESTED").is_some_and(|v| v == "1")
}

/// One level in a nested guard chain, ordered outer -> inner.
#[derive(Clone, Copy)]
pub(super) struct GuardLink {
    pub(super) guard: Guard,
    pub(super) cond_vn: u32,
}

/// Builds the enclosing guard chain for block `v`, ordered outermost -> innermost.
/// When `enabled()` is false, returns at most the single direct guard (exact old behaviour).
pub(super) fn guard_chain(
    mut v: usize,
    guard_of: &[Option<Guard>],
    blocks: &[Block],
    idom: &[usize],
    is_dom: &impl Fn(usize, usize) -> bool,
    map_vn: &impl Fn(u32) -> u32,
) -> Vec<GuardLink> {
    let max_depth = if enabled() { MAX_GUARD_DEPTH } else { 1 };
    let mut inner_to_outer = Vec::with_capacity(max_depth);
    for _ in 0..max_depth {
        let Some(g) = step_to_guard(v, guard_of, blocks, idom, inner_to_outer.is_empty()) else {
            break;
        };
        if !is_dom(g.pred, g.merge)
            || blocks[g.merge].preds.len() < 2
            || blocks[g.merge].loop_merge.is_some()
        {
            break;
        }
        inner_to_outer.push(GuardLink { guard: g, cond_vn: map_vn(g.cond_id) });
        v = g.pred;
    }
    inner_to_outer.reverse();
    inner_to_outer
}

/// Finds the guard governing `v`. For the innermost link (`direct`), only `guard_of[v]` is used.
/// For outer links, we may step from a selection merge block to its `idom` (the selection header),
/// so `if (is_plain)` right after `if (is_array)` still finds the enclosing `if (!hardware)`.
fn step_to_guard(
    mut v: usize,
    guard_of: &[Option<Guard>],
    blocks: &[Block],
    idom: &[usize],
    direct: bool,
) -> Option<Guard> {
    if let Some(g) = guard_of[v] {
        return Some(g);
    }
    if direct {
        return None;
    }
    for _ in 0..8 {
        if blocks[v].loop_merge.is_some() {
            return None;
        }
        let d = *idom.get(v)?;
        if d == v || blocks[d].sel_merge != Some(v) {
            return None;
        }
        if let Some(g) = guard_of[d] {
            return Some(g);
        }
        v = d;
    }
    None
}

/// Canonical guard-path key `(cond_vn, side)...` (outermost -> innermost).
pub(super) fn path_key(chain: &[GuardLink]) -> Vec<(u32, bool)> {
    chain.iter().map(|l| (l.cond_vn, l.guard.side)).collect()
}

/// Builds the full list of `(merge_block, PendingPhi)` needed to carry `res_id` (defined in
/// `q_block`) up through `chain` (outermost -> innermost). Returns `None` if any merge block
/// has an unexpected predecessor not covered by the true chain or that level's false arm.
/// Returns `(outer_phi_id, vec_of_(merge_block, PendingPhi))`.
pub(super) fn materialize_chain(
    chain: &[GuardLink],
    ty: u32,
    res_id: u32,
    q_block: usize,
    blocks: &[Block],
    labels: &[u32],
    is_dom: &impl Fn(usize, usize) -> bool,
    null_id: u32,
    next_id: &mut u32,
) -> Option<(u32, Vec<(usize, PendingPhi)>)> {
    if chain.is_empty() {
        return None;
    }
    let mut staged: Vec<(usize, PendingPhi)> = Vec::with_capacity(chain.len());
    let mut cur_val = res_id;
    let mut cur_dom = q_block;
    let mut alloc = *next_id;

    for link in chain.iter().rev() {
        let g = link.guard;
        let merge_preds = &blocks[g.merge].preds;
        let mut pairs = Vec::with_capacity(merge_preds.len());
        let mut saw_true = false;
        for &p in merge_preds {
            if is_dom(cur_dom, p) {
                pairs.push((cur_val, labels[p]));
                saw_true = true;
            } else if is_dom(g.false_arm, p) || (g.false_arm == g.merge && p == g.pred) {
                pairs.push((null_id, labels[p]));
            } else {
                return None;
            }
        }
        if !saw_true {
            return None;
        }
        let pid = alloc;
        alloc += 1;
        staged.push((g.merge, PendingPhi { ty, id: pid, pairs }));
        cur_val = pid;
        cur_dom = g.merge;
    }

    *next_id = alloc;
    Some((cur_val, staged))
}

/// Inserts a staged `PendingPhi` batch into `inserted_phis`.
pub(super) fn commit_phis(inserted_phis: &mut [Vec<PendingPhi>], staged: Vec<(usize, PendingPhi)>) {
    for (m, phi) in staged {
        inserted_phis[m].push(phi);
    }
}

/// Helper to record a debug-safe offer map lookup key without exposing `Offer` internals.
pub(super) type NestedKey<K> = (Vec<(u32, bool)>, K);

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_block(preds: Vec<usize>, sel_merge: Option<usize>) -> Block {
        Block { first: 0, end: 0, succ: Vec::new(), preds, sel_merge, loop_merge: None }
    }

    #[test]
    fn guard_chain_finds_two_level_dref_share_and_sibling_merge() {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_IMAGE_QUERY_NESTED", "1") };
        // CFG:
        //   0 (entry): if !hw -> 2 (sw), else 1 (hw); merge 6
        //   2 (sw): if is_array -> 3 (arr), merge 4
        //   4 (mid): if is_plain -> 5 (plain), merge 6_inner(7)
        //   7 -> 6 (outer merge)
        let blocks = vec![
            mk_block(vec![], Some(6)),     // 0
            mk_block(vec![0], None),       // 1 hw
            mk_block(vec![0], Some(4)),    // 2 sw
            mk_block(vec![2], None),       // 3 arr
            mk_block(vec![2, 3], Some(7)), // 4 mid
            mk_block(vec![4], None),       // 5 plain
            mk_block(vec![1, 7], None),    // 6 outer merge
            mk_block(vec![4, 5], None),    // 7 inner merge 2
        ];
        let idom = vec![0, 0, 0, 2, 2, 4, 0, 4];
        let guard_of = vec![
            None,
            Some(Guard { pred: 0, merge: 6, false_arm: 2, cond_id: 100, side: true }),
            Some(Guard { pred: 0, merge: 6, false_arm: 1, cond_id: 100, side: false }),
            Some(Guard { pred: 2, merge: 4, false_arm: 4, cond_id: 101, side: true }),
            None,
            Some(Guard { pred: 4, merge: 7, false_arm: 7, cond_id: 102, side: true }),
            None,
            None,
        ];
        let is_dom = |a: usize, b: usize| {
            let mut cur = b;
            loop {
                if cur == a {
                    return true;
                }
                if cur == 0 {
                    return false;
                }
                cur = idom[cur];
            }
        };
        let chain_arr = guard_chain(3, &guard_of, &blocks, &idom, &is_dom, &|x| x);
        assert_eq!(path_key(&chain_arr), vec![(100, false), (101, true)]);

        let chain_plain = guard_chain(5, &guard_of, &blocks, &idom, &is_dom, &|x| x);
        assert_eq!(path_key(&chain_plain), vec![(100, false), (102, true)]);

        let labels: Vec<u32> = (0..8).map(|i| 10 + i).collect();
        let mut next_id = 500;
        let (phi, staged) = materialize_chain(&chain_arr, 1, 99, 3, &blocks, &labels, &is_dom, 777, &mut next_id)
            .expect("must materialize 2-level phi");
        assert_eq!(staged.len(), 2);
        assert_eq!(staged[0].0, 4, "inner phi at block 4");
        assert_eq!(staged[1].0, 6, "outer phi at block 6");
        assert_eq!(phi, staged[1].1.id);
        assert_eq!(staged[0].1.pairs, vec![(777, 12), (99, 13)]);
        assert_eq!(staged[1].1.pairs, vec![(777, 11), (staged[0].1.id, 17)]);

        // With switch off, only the 1-level direct guard is returned.
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("VICTORY_IMAGE_QUERY_NESTED", "0") };
        let off = guard_chain(3, &guard_of, &blocks, &idom, &is_dom, &|x| x);
        assert_eq!(path_key(&off), vec![(101, true)]);
    }
}
