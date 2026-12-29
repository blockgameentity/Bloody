//! Liveness of the priced values of one function, for [`super`]: which dwords are alive where.

/// Contiguous row-major bitset table (`rows` rows of `words` `u64`s each).
pub(super) struct BitGrid {
    data: Vec<u64>,
    words: usize,
}

impl BitGrid {
    pub(super) fn new(rows: usize, words: usize) -> Self {
        Self { data: vec![0u64; rows * words], words }
    }

    #[inline]
    pub(super) fn clear_all(&mut self) {
        self.data.fill(0);
    }

    #[inline]
    pub(super) fn row(&self, r: usize) -> &[u64] {
        let start = r * self.words;
        &self.data[start..start + self.words]
    }

    #[inline]
    pub(super) fn row_mut(&mut self, r: usize) -> &mut [u64] {
        let start = r * self.words;
        &mut self.data[start..start + self.words]
    }

    #[inline]
    pub(super) fn data(&self) -> &[u64] {
        &self.data
    }

    #[inline]
    pub(super) fn data_mut(&mut self) -> &mut [u64] {
        &mut self.data
    }
}

/// Reusable scratch buffers for repeated [`Body::live_out_mapped`] calls.
pub(super) struct LiveScratch {
    used: BitGrid,
    defined: BitGrid,
    block_in: Vec<u64>,
    queued: Vec<bool>,
    work: Vec<usize>,
    queued_u8: Vec<u8>,
    work_u32: Vec<u32>,
    pub(super) live: Vec<u64>,
}

impl LiveScratch {
    pub(super) fn new(num_blocks: usize, words: usize) -> Self {
        Self {
            used: BitGrid::new(num_blocks, words),
            defined: BitGrid::new(num_blocks, words),
            block_in: vec![0u64; words],
            queued: vec![false; num_blocks],
            work: Vec::with_capacity(num_blocks),
            queued_u8: vec![0u8; num_blocks],
            work_u32: vec![0u32; num_blocks],
            live: vec![0u64; words],
        }
    }
}

/// One instruction of a function body, with what it reads and writes of the priced values.
#[derive(Clone, Copy)]
pub(super) struct Node {
    pub(super) at: usize,
    pub(super) def: Option<u32>,
    pub(super) use_start: u32,
    pub(super) use_len: u32,
}

pub(super) const NONE_U32: u32 = u32::MAX;

pub(super) struct Body {
    pub(super) nodes: Vec<Node>,
    /// Flat operand-use pool referenced by [`Node::use_start`] / [`Node::use_len`].
    pub(super) uses_pool: Vec<u32>,
    /// Node range of each block, its `OpLabel` excluded.
    pub(super) blocks: Vec<(usize, usize)>,
    pub(super) block_of: Vec<usize>,
    /// CSR predecessor lists built once from `succ`.
    pred_off: Vec<u32>,
    pred_dst: Vec<u32>,
    /// Values a phi reads at the end of each block (CSR).
    phi_off: Vec<u32>,
    phi_dst: Vec<u32>,
    /// Flat SoA copies for zero-trap AVX2 Blood liveness / choose kernels.
    pub(super) blk_start: Vec<u32>,
    pub(super) blk_end: Vec<u32>,
    pub(super) node_def: Vec<u32>,
    pub(super) node_use_off: Vec<u32>,
    pub(super) node_use_len: Vec<u32>,
    pub(super) cost: Vec<usize>,
}

impl Body {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        nodes: Vec<Node>,
        uses_pool: Vec<u32>,
        blocks: Vec<(usize, usize)>,
        block_of: Vec<usize>,
        succ: &[Vec<usize>],
        phi_out: &[Vec<u32>],
        cost: Vec<usize>,
    ) -> Self {
        let n = blocks.len();
        let mut pred_cnt = vec![0u32; n];
        for ts in succ {
            for &t in ts {
                pred_cnt[t] += 1;
            }
        }
        let mut pred_off = vec![0u32; n + 1];
        for i in 0..n {
            pred_off[i + 1] = pred_off[i] + pred_cnt[i];
        }
        let mut pred_cur = pred_off[..n].to_vec();
        let mut pred_dst = vec![0u32; pred_off[n] as usize];
        for (b, ts) in succ.iter().enumerate() {
            for &t in ts {
                let pos = pred_cur[t] as usize;
                pred_cur[t] += 1;
                pred_dst[pos] = b as u32;
            }
        }

        let mut phi_off = Vec::with_capacity(n + 1);
        let mut phi_dst = Vec::new();
        for ps in phi_out {
            phi_off.push(phi_dst.len() as u32);
            phi_dst.extend_from_slice(ps);
        }
        phi_off.push(phi_dst.len() as u32);

        let mut blk_start = Vec::with_capacity(n);
        let mut blk_end = Vec::with_capacity(n);
        for &(s, e) in &blocks {
            blk_start.push(s as u32);
            blk_end.push(e as u32);
        }
        let mut node_def = Vec::with_capacity(nodes.len());
        let mut node_use_off = Vec::with_capacity(nodes.len());
        let mut node_use_len = Vec::with_capacity(nodes.len());
        for nd in &nodes {
            node_def.push(nd.def.unwrap_or(NONE_U32));
            node_use_off.push(nd.use_start);
            node_use_len.push(nd.use_len);
        }

        Self {
            nodes, uses_pool, blocks, block_of, pred_off, pred_dst, phi_off, phi_dst,
            blk_start, blk_end, node_def, node_use_off, node_use_len, cost,
        }
    }

    #[inline]
    pub(super) fn node_uses(&self, node: &Node) -> &[u32] {
        let s = node.use_start as usize;
        &self.uses_pool[s..s + node.use_len as usize]
    }

    /// Computes live-out bitset per block over the subset of values where `map[v] != NONE_U32`,
    /// ignoring what `moving` values read. Dispatches to zero-trap AVX2 Blood when enabled.
    pub(super) fn live_out_mapped(
        &self,
        map: &[u32],
        moving: &[bool],
        live_out: &mut BitGrid,
        scratch: &mut LiveScratch,
    ) {
        let empty_mv: &[u8] = &[];
        self.live_out_mapped_u8(map, moving, empty_mv, live_out, scratch);
    }

    pub(super) fn live_out_mapped_u8(
        &self,
        map: &[u32],
        moving: &[bool],
        moving_u8: &[u8],
        live_out: &mut BitGrid,
        scratch: &mut LiveScratch,
    ) {
        let words = live_out.words;
        if words == 0 {
            return;
        }
        let n = self.blocks.len();
        if victory_blood::spirv_opt_v8::enabled()
            && victory_blood::spirv_opt_v8::remat_live_out(
                n,
                words,
                self.cost.len(),
                self.nodes.len(),
                &self.blk_start,
                &self.blk_end,
                &self.node_def,
                &self.node_use_off,
                &self.node_use_len,
                &self.uses_pool,
                &self.phi_off,
                &self.phi_dst,
                &self.pred_off,
                &self.pred_dst,
                map,
                moving_u8,
                scratch.used.data_mut(),
                scratch.defined.data_mut(),
                live_out.data_mut(),
                &mut scratch.block_in,
                &mut scratch.queued_u8,
                &mut scratch.work_u32,
            )
        {
            return;
        }
        scratch.used.clear_all();
        scratch.defined.clear_all();
        live_out.clear_all();

        for (b, &(first, end)) in self.blocks.iter().enumerate() {
            let used_b = scratch.used.row_mut(b);
            let def_b = scratch.defined.row_mut(b);
            for node in self.nodes[first..end].iter().rev() {
                let moves = node.def.is_some_and(|d| moving[d as usize]);
                if let Some(d) = node.def {
                    let md = map[d as usize];
                    if md != NONE_U32 {
                        add(def_b, md);
                        del(used_b, md);
                    }
                }
                if !moves {
                    for &u in self.node_uses(node) {
                        let mu = map[u as usize];
                        if mu != NONE_U32 {
                            add(used_b, mu);
                        }
                    }
                }
            }
            let out_b = live_out.row_mut(b);
            let ps = self.phi_off[b] as usize..self.phi_off[b + 1] as usize;
            for &v in &self.phi_dst[ps] {
                let mv = map[v as usize];
                if mv != NONE_U32 {
                    add(out_b, mv);
                }
            }
        }

        // Backwards from the last block; a block is revisited only when its live-out grew.
        scratch.queued.fill(true);
        scratch.work.clear();
        scratch.work.extend(0..n);
        let block_in = &mut scratch.block_in;
        while let Some(b) = scratch.work.pop() {
            scratch.queued[b] = false;
            let pstart = self.pred_off[b] as usize;
            let pend = self.pred_off[b + 1] as usize;
            if pstart == pend {
                continue;
            }
            let used_b = scratch.used.row(b);
            let def_b = scratch.defined.row(b);
            let out_b = live_out.row(b);
            for w in 0..words {
                block_in[w] = used_b[w] | (out_b[w] & !def_b[w]);
            }
            for &pu in &self.pred_dst[pstart..pend] {
                let p = pu as usize;
                let out_p = live_out.row_mut(p);
                let mut grew = false;
                for w in 0..words {
                    let nw = block_in[w];
                    let prev = out_p[w];
                    if nw & !prev != 0 {
                        out_p[w] = prev | nw;
                        grew = true;
                    }
                }
                if grew && !scratch.queued[p] {
                    scratch.queued[p] = true;
                    scratch.work.push(p);
                }
            }
        }
    }

    /// The most dwords live at any instruction of each block, using the compact cross-block
    /// `live_out` grid (`gmap[v] -> compact bit` for cross-block values, `NONE_U32` for strictly
    /// intra-block SSA values tracked via epoch-stamped `local_gen`).
    pub(super) fn peaks_mapped(
        &self,
        gmap: &[u32],
        gvals: &[u32],
        live_out: &BitGrid,
        live: &mut [u64],
    ) -> Vec<usize> {
        let mut peaks = Vec::with_capacity(self.blocks.len());
        let mut local_gen = vec![0u32; self.cost.len()];
        let mut epoch = 0u32;
        for (b, &(first, end)) in self.blocks.iter().enumerate() {
            epoch = epoch.wrapping_add(1);
            if epoch == 0 {
                local_gen.fill(0);
                epoch = 1;
            }
            live.copy_from_slice(live_out.row(b));
            let mut now = 0usize;
            for (w, &bits) in live.iter().enumerate() {
                let mut bits = bits;
                while bits != 0 {
                    let gv = gvals[w * 64 + bits.trailing_zeros() as usize];
                    now += self.cost[gv as usize];
                    bits &= bits - 1;
                }
            }
            let mut peak = now;
            for node in self.nodes[first..end].iter().rev() {
                if let Some(d) = node.def {
                    let md = gmap[d as usize];
                    if md != NONE_U32 {
                        if has(live, md) {
                            del(live, md);
                            now -= self.cost[d as usize];
                        }
                    } else if local_gen[d as usize] == epoch {
                        local_gen[d as usize] = 0;
                        now -= self.cost[d as usize];
                    }
                }
                for &u in self.node_uses(node) {
                    let mu = gmap[u as usize];
                    if mu != NONE_U32 {
                        if !has(live, mu) {
                            add(live, mu);
                            now += self.cost[u as usize];
                        }
                    } else if local_gen[u as usize] != epoch {
                        local_gen[u as usize] = epoch;
                        now += self.cost[u as usize];
                    }
                }
                peak = peak.max(now);
            }
            peaks.push(peak);
        }
        peaks
    }
}

/// Builds compact mapping `val -> dense bit` for cross-block values (variables, phi operands, or
/// SSA values used outside/before their def in the same block). Strictly intra-block SSA values get
/// `NONE_U32` and can never be live out of any block.
pub(super) fn cross_block_map(body: &Body, is_var: &[bool], phi_out: &[Vec<u32>]) -> (Vec<u32>, Vec<u32>) {
    let nvals = body.cost.len();
    let mut is_global = is_var.to_vec();
    let mut def_node = vec![NONE_U32; nvals];
    let mut def_blk = vec![NONE_U32; nvals];
    for (k, node) in body.nodes.iter().enumerate() {
        if let Some(d) = node.def {
            let du = d as usize;
            if def_node[du] == NONE_U32 {
                def_node[du] = k as u32;
                def_blk[du] = body.block_of[k] as u32;
            } else {
                is_global[du] = true;
            }
        }
    }
    for (k, node) in body.nodes.iter().enumerate() {
        let bk = body.block_of[k] as u32;
        for &u in body.node_uses(node) {
            let uu = u as usize;
            if def_node[uu] == NONE_U32 || def_blk[uu] != bk || (k as u32) <= def_node[uu] {
                is_global[uu] = true;
            }
        }
    }
    for ps in phi_out {
        for &v in ps {
            is_global[v as usize] = true;
        }
    }
    let mut gmap = vec![NONE_U32; nvals];
    let mut gvals = Vec::new();
    for (v, &g) in is_global.iter().enumerate() {
        if g {
            gmap[v] = gvals.len() as u32;
            gvals.push(v as u32);
        }
    }
    (gmap, gvals)
}

#[inline]
pub(super) fn has(s: &[u64], v: u32) -> bool {
    (s[v as usize / 64] >> (v % 64)) & 1 != 0
}

#[inline]
pub(super) fn add(s: &mut [u64], v: u32) {
    s[v as usize / 64] |= 1 << (v % 64);
}

#[inline]
pub(super) fn del(s: &mut [u64], v: u32) {
    s[v as usize / 64] &= !(1 << (v % 64));
}
