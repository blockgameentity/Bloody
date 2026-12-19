//! Rotated loops entered at two blocks by one uniform test
//! (`VICTORY_ROTATED_LOOPS`, on by default; `=0` restores node splitting).
//!
//! A compiler-rotated loop often repeats its test twice: once peeled before
//! the loop and once at the latch, both `s_cmp ...; s_cbranch_scc1 A` falling
//! (or `s_branch`ing) to `B`, so the loop is entered at `A` and at `B`.
//! `CS_ReconstructRaymarchClassifiedFull` has exactly this shape at `0x478` /
//! `0x48c` (`s_cmp_lg_u32 s53, 17`). Node splitting copies `B`'s path out of
//! the loop, and the copy, which can also leave the loop, makes a selection
//! whose arms join at the loop header and at the loop's exit: something
//! SPIR-V cannot nest (`spirv-val`: "exits the selection ... not via a
//! structured exit"), so the program ran as a state machine.
//!
//! Here instead every such test moves into one new block that ends in the same
//! branch: each tester jumps there, and SSA gives the branch an SCC phi of the
//! testers' compares. That block is then the loop's only entry and its header;
//! nothing is copied and every instruction runs as before (the branch reads
//! the SCC its own tester set, and EXEC is untouched).

use super::{Block, Exit};

/// Whether the fusion is on: the default (since 2026-12-19); `VICTORY_ROTATED_LOOPS=0` turns it off.
/// It changes the IR of four archive programs only (the `CS_ReconstructRaymarch*` family), which
/// node splitting sent to the per-lane state machine (`archdiff` `rotate_census`).
pub(super) fn wanted() -> bool {
    !std::env::var_os("VICTORY_ROTATED_LOOPS").is_some_and(|v| v == "0")
}

/// A block that does nothing but jump (`s_branch` or no instruction at all).
fn jump_only(b: &Block) -> Option<usize> {
    match b.exit {
        Exit::Jump(t) if b.insts.iter().all(|i| i.name() == "s_branch") => Some(t),
        _ => None,
    }
}

/// `b`'s target, seen through a block that only jumps.
fn through(blocks: &[Block], b: usize) -> usize {
    jump_only(&blocks[b]).unwrap_or(b)
}

/// The two-entry loop `region` with `entries`: fuses its uniform SCC testers
/// into one new header and returns whether the graph changed. Needs at least
/// one tester outside the loop and one inside, every outside edge into an
/// entry coming from a tester (directly or through a block that only jumps),
/// and the same branch (`s_cbranch_scc0/1`, same entry when taken) in all.
pub(super) fn fuse(blocks: &mut Vec<Block>, region: &[bool], entries: &[usize]) -> bool {
    let &[e1, e2] = entries else { return false };
    let scc = |b: &Block| {
        b.insts
            .last()
            .map(|i| i.name())
            .filter(|n| matches!(*n, "s_cbranch_scc0" | "s_cbranch_scc1"))
    };
    // (block, taken, not_taken) of every tester.
    let mut testers = Vec::new();
    for (i, b) in blocks.iter().enumerate() {
        if let (Exit::Branch { taken, not_taken }, Some(_)) = (b.exit, scc(b)) {
            let (t, n) = (through(blocks, taken), through(blocks, not_taken));
            if (t, n) == (e1, e2) || (t, n) == (e2, e1) {
                testers.push((i, taken, not_taken));
            }
        }
    }
    let Some(&(first, t0, n0)) = testers.first() else { return false };
    let (et, en) = (through(blocks, t0), through(blocks, n0));
    let name = scc(&blocks[first]);
    if testers.iter().any(|&(i, t, _)| through(blocks, t) != et || scc(&blocks[i]) != name) {
        return false;
    }
    let (inside, outside) = (
        testers.iter().filter(|x| region[x.0]).count(),
        testers.iter().filter(|x| !region[x.0]).count(),
    );
    if inside == 0 || outside == 0 {
        return false;
    }
    let is_tester = |b: usize| testers.iter().any(|x| x.0 == b);
    // Every outside way into an entry is a tester's edge.
    for e in [e1, e2] {
        for &p in blocks[e].preds.iter().filter(|&&p| !region[p]) {
            let via_jump = jump_only(&blocks[p]).is_some() && blocks[p].preds.iter().all(|&q| is_tester(q));
            if !is_tester(p) && !via_jump {
                return false;
            }
        }
    }
    // Per side, the one target the new header names: a block that only jumps
    // there if a tester went through one (at most one per side, so none is left
    // unreachable), else the entry.
    let side = |targets: Vec<usize>, entry: usize| -> Option<usize> {
        let mut jumps: Vec<usize> = targets.into_iter().filter(|&t| t != entry).collect();
        jumps.sort_unstable();
        jumps.dedup();
        match jumps[..] {
            [] => Some(entry),
            [j] if blocks[j].preds.iter().all(|&q| is_tester(q)) => Some(j),
            _ => None,
        }
    };
    let (Some(taken), Some(not_taken)) = (
        side(testers.iter().map(|x| x.1).collect(), et),
        side(testers.iter().map(|x| x.2).collect(), en),
    ) else {
        return false;
    };
    let inner = testers.iter().find(|x| region[x.0]).expect("an inside tester").0;
    let branch = blocks[inner].insts.last().expect("a branch").clone();
    let header = blocks.len();
    for &(i, _, _) in &testers {
        blocks[i].insts.pop();
        blocks[i].exit = Exit::Jump(header);
    }
    blocks.push(Block {
        offset: branch.machine.offset,
        preds: Vec::new(),
        phis: Vec::new(),
        insts: vec![branch],
        exit: Exit::Branch { taken, not_taken },
    });
    true
}
