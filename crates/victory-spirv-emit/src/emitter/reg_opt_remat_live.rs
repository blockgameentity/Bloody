//! Liveness of the priced values of one function, for [`super`]: which dwords are alive where.

use std::collections::HashSet;

/// One instruction of a function body, with what it reads and writes of the priced values.
pub(super) struct Node {
    pub(super) at: usize,
    pub(super) def: Option<u32>,
    pub(super) uses: Vec<u32>,
}

pub(super) struct Body {
    pub(super) nodes: Vec<Node>,
    /// Node range of each block, its `OpLabel` excluded.
    pub(super) blocks: Vec<(usize, usize)>,
    pub(super) block_of: Vec<usize>,
    pub(super) succ: Vec<Vec<usize>>,
    /// Values a phi reads at the end of each block.
    pub(super) phi_out: Vec<Vec<u32>>,
    pub(super) cost: Vec<usize>,
}

pub(super) type Set = Vec<u64>;

pub(super) fn has(s: &Set, v: u32) -> bool {
    s[v as usize / 64] >> (v % 64) & 1 != 0
}

pub(super) fn add(s: &mut Set, v: u32) {
    s[v as usize / 64] |= 1 << (v % 64);
}

pub(super) fn del(s: &mut Set, v: u32) {
    s[v as usize / 64] &= !(1 << (v % 64));
}

impl Body {
    /// Live-out set per block, ignoring what the values in `moving` read.
    pub(super) fn live_out(&self, moving: &HashSet<u32>) -> Vec<Set> {
        let words = self.cost.len().div_ceil(64);
        let n = self.blocks.len();
        // Per block: what it reads before defining (`used`) and what it defines (`defined`).
        let mut used = vec![vec![0u64; words]; n];
        let mut defined = vec![vec![0u64; words]; n];
        for (b, &(first, end)) in self.blocks.iter().enumerate() {
            for node in self.nodes[first..end].iter().rev() {
                let moves = node.def.is_some_and(|d| moving.contains(&d));
                if let Some(d) = node.def {
                    add(&mut defined[b], d);
                    del(&mut used[b], d);
                }
                if !moves {
                    node.uses.iter().for_each(|&u| add(&mut used[b], u));
                }
            }
        }
        let mut live_out = vec![vec![0u64; words]; n];
        for (b, phi) in self.phi_out.iter().enumerate() {
            phi.iter().for_each(|&v| add(&mut live_out[b], v));
        }
        let mut pred = vec![Vec::new(); n];
        for (b, succ) in self.succ.iter().enumerate() {
            succ.iter().for_each(|&t| pred[t].push(b));
        }
        // Backwards from the last block; a block is revisited when its live-out grew.
        let mut queued = vec![true; n];
        let mut work: Vec<usize> = (0..n).collect();
        while let Some(b) = work.pop() {
            queued[b] = false;
            for &p in &pred[b] {
                let mut grew = false;
                for w in 0..words {
                    let new = used[b][w] | (live_out[b][w] & !defined[b][w]);
                    grew |= new & !live_out[p][w] != 0;
                    live_out[p][w] |= new;
                }
                if grew && !queued[p] {
                    queued[p] = true;
                    work.push(p);
                }
            }
        }
        live_out
    }

    /// The most dwords live at any instruction of each block.
    pub(super) fn peaks(&self, live_out: &[Set]) -> Vec<usize> {
        self.blocks
            .iter()
            .enumerate()
            .map(|(b, &(first, end))| {
                let mut live = live_out[b].clone();
                let mut now = 0usize;
                for (w, &bits) in live.iter().enumerate() {
                    let mut bits = bits;
                    while bits != 0 {
                        now += self.cost[w * 64 + bits.trailing_zeros() as usize];
                        bits &= bits - 1;
                    }
                }
                let mut peak = now;
                for node in self.nodes[first..end].iter().rev() {
                    if let Some(d) = node.def
                        && has(&live, d)
                    {
                        del(&mut live, d);
                        now -= self.cost[d as usize];
                    }
                    for &u in &node.uses {
                        if !has(&live, u) {
                            add(&mut live, u);
                            now += self.cost[u as usize];
                        }
                    }
                    peak = peak.max(now);
                }
                peak
            })
            .collect()
    }
}
