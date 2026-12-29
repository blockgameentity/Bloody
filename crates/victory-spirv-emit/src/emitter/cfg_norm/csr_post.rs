//! Flat-CSR post-dominator tree and natural-loop analyses for [`super::NormCfg`].

use super::csr::{CsrCfg, DomCsr, NONE, build_spans, intersect};

#[derive(Default)]
pub(super) struct PostCsr {
    pub ipdom: Vec<u32>, // `NONE` means no post-dominator
    spans: Vec<(u32, u32)>,
    sets: Vec<Vec<u64>>, // only populated when a reachable block cannot reach exit
    rev_cnt: Vec<u32>,
    rev_off: Vec<u32>,
    rev_cur: Vec<u32>,
    rev_dst: Vec<u32>,
    last_rev: Vec<u32>,
    last_rev_epoch: Vec<u32>,
    rev_epoch: u32,
    seen: Vec<u32>,
    seen_epoch: u32,
    stack: Vec<(u32, u32)>,
    order: Vec<u32>,
    rpo: Vec<u32>,
    child_cnt: Vec<u32>,
    child_off: Vec<u32>,
    child_cur: Vec<u32>,
    child_dst: Vec<u32>,
    dfs: Vec<(u32, bool)>,
}

impl PostCsr {
    pub fn build(&mut self, cfg: &CsrCfg) {
        let n = cfg.n;
        let m = n + 1;
        self.sets.clear();
        self.ipdom.clear();
        self.spans.clear();
        if self.last_rev.len() < m {
            self.last_rev.resize(m, NONE);
            self.last_rev_epoch.resize(m, 0);
        }
        self.rev_cnt.clear();
        self.rev_cnt.resize(m, 0);
        self.rev_epoch = self.rev_epoch.wrapping_add(1);
        if self.rev_epoch == 0 {
            self.last_rev_epoch[..m].fill(0);
            self.rev_epoch = 1;
        }
        let ep = self.rev_epoch;
        for u in 0..n {
            if !cfg.reach[u] {
                continue;
            }
            let u32_ = u as u32;
            let ss = cfg.succs(u);
            if ss.is_empty() {
                if self.last_rev_epoch[n] != ep || self.last_rev[n] != u32_ {
                    self.last_rev_epoch[n] = ep;
                    self.last_rev[n] = u32_;
                    self.rev_cnt[n] += 1;
                }
            } else {
                for &tu in ss {
                    let t = tu as usize;
                    if self.last_rev_epoch[t] != ep || self.last_rev[t] != u32_ {
                        self.last_rev_epoch[t] = ep;
                        self.last_rev[t] = u32_;
                        self.rev_cnt[t] += 1;
                    }
                }
            }
        }
        self.rev_off.clear();
        self.rev_off.reserve(m + 1);
        self.rev_off.push(0);
        for i in 0..m {
            self.rev_off.push(self.rev_off[i] + self.rev_cnt[i]);
        }
        self.rev_cur.clear();
        self.rev_cur.extend_from_slice(&self.rev_off[..m]);
        self.rev_dst.resize(self.rev_off[m] as usize, 0);
        self.rev_epoch = self.rev_epoch.wrapping_add(1);
        if self.rev_epoch == 0 {
            self.last_rev_epoch[..m].fill(0);
            self.rev_epoch = 1;
        }
        let ep = self.rev_epoch;
        for u in 0..n {
            if !cfg.reach[u] {
                continue;
            }
            let u32_ = u as u32;
            let ss = cfg.succs(u);
            if ss.is_empty() {
                if self.last_rev_epoch[n] != ep || self.last_rev[n] != u32_ {
                    self.last_rev_epoch[n] = ep;
                    self.last_rev[n] = u32_;
                    let pos = self.rev_cur[n] as usize;
                    self.rev_cur[n] += 1;
                    self.rev_dst[pos] = u32_;
                }
            } else {
                for &tu in ss {
                    let t = tu as usize;
                    if self.last_rev_epoch[t] != ep || self.last_rev[t] != u32_ {
                        self.last_rev_epoch[t] = ep;
                        self.last_rev[t] = u32_;
                        let pos = self.rev_cur[t] as usize;
                        self.rev_cur[t] += 1;
                        self.rev_dst[pos] = u32_;
                    }
                }
            }
        }

        if self.seen.len() < m {
            self.seen.resize(m, 0);
        }
        self.seen_epoch = self.seen_epoch.wrapping_add(1);
        if self.seen_epoch == 0 {
            self.seen[..m].fill(0);
            self.seen_epoch = 1;
        }
        let sep = self.seen_epoch;
        self.order.clear();
        self.stack.clear();
        self.seen[n] = sep;
        self.stack.push((n as u32, self.rev_off[n]));
        while let Some(top) = self.stack.last_mut() {
            let u = top.0 as usize;
            let end = self.rev_off[u + 1];
            if top.1 < end {
                let cur = top.1 as usize;
                top.1 = (cur + 1) as u32;
                let v = self.rev_dst[cur];
                if self.seen[v as usize] != sep {
                    self.seen[v as usize] = sep;
                    self.stack.push((v, self.rev_off[v as usize]));
                }
            } else {
                self.order.push(top.0);
                self.stack.pop();
            }
        }
        if (0..n).any(|i| cfg.reach[i] && self.seen[i] != sep) {
            let succs_vec: Vec<Vec<usize>> = (0..n)
                .map(|u| cfg.succs(u).iter().map(|&v| v as usize).collect())
                .collect();
            let post = crate::emitter::cfg_graph::post_dominators_fixpoint(&succs_vec, &cfg.reach);
            self.ipdom.resize(n, NONE);
            for i in 0..n {
                self.ipdom[i] = if cfg.reach[i] {
                    crate::emitter::cfg_graph::immediate_postdom(&post, i, None).map_or(NONE, |p| p as u32)
                } else {
                    NONE
                };
            }
            self.sets = post;
            return;
        }
        self.order.reverse();
        self.rpo.clear();
        self.rpo.resize(m, NONE);
        for (k, &u) in self.order.iter().enumerate() {
            self.rpo[u as usize] = k as u32;
        }
        self.ipdom.resize(m, NONE);
        self.ipdom[n] = n as u32;
        let mut changed = true;
        while changed {
            changed = false;
            for &vu in self.order.iter().skip(1) {
                let v = vu as usize;
                let mut new = NONE;
                let ss = cfg.succs(v);
                if ss.is_empty() {
                    if self.ipdom[n] != NONE {
                        new = n as u32;
                    }
                } else {
                    for &pu in ss {
                        if self.ipdom[pu as usize] == NONE {
                            continue;
                        }
                        new = if new == NONE { pu } else { intersect(&self.ipdom, &self.rpo, pu, new) };
                    }
                }
                if new != NONE && self.ipdom[v] != new {
                    self.ipdom[v] = new;
                    changed = true;
                }
            }
        }
        for p in self.ipdom.iter_mut().take(n) {
            if *p >= n as u32 {
                *p = NONE;
            }
        }
        self.child_cnt.clear();
        self.child_cnt.resize(m, 0);
        for i in 0..n {
            if cfg.reach[i] {
                let p = if self.ipdom[i] == NONE { n } else { self.ipdom[i] as usize };
                self.child_cnt[p] += 1;
            }
        }
        self.child_off.clear();
        self.child_off.reserve(m + 1);
        self.child_off.push(0);
        for i in 0..m {
            self.child_off.push(self.child_off[i] + self.child_cnt[i]);
        }
        self.child_cur.clear();
        self.child_cur.extend_from_slice(&self.child_off[..m]);
        self.child_dst.resize(self.child_off[m] as usize, 0);
        for i in 0..n {
            if cfg.reach[i] {
                let p = if self.ipdom[i] == NONE { n } else { self.ipdom[i] as usize };
                let pos = self.child_cur[p] as usize;
                self.child_cur[p] += 1;
                self.child_dst[pos] = i as u32;
            }
        }
        build_spans(m, n, &self.child_off, &self.child_dst, &mut self.spans, &mut self.dfs);
    }

    #[inline]
    pub fn contains(&self, p: usize, t: usize) -> bool {
        if !self.sets.is_empty() {
            crate::emitter::cfg_graph::bit_is_set(&self.sets[t], p)
        } else {
            let (s, e) = self.spans[p];
            let ts = self.spans[t].0;
            ts >= s && ts < e
        }
    }

    #[inline]
    pub fn parent(&self, u: usize) -> Option<usize> {
        let p = self.ipdom[u];
        (p != NONE).then_some(p as usize)
    }
}

#[derive(Default)]
pub(super) struct LoopCsr {
    pub is_header: Vec<u32>,
    pub header_epoch: u32,
    pub headers: Vec<u32>,
    pub body_off: Vec<u32>,
    pub body_dst: Vec<u32>,
    pub order: Vec<usize>,
    pub inner: Vec<u32>,
    back_cnt: Vec<u32>,
    back_off: Vec<u32>,
    back_cur: Vec<u32>,
    back_dst: Vec<u32>,
    seen: Vec<u32>,
    seen_epoch: u32,
    stack: Vec<u32>,
}

impl LoopCsr {
    pub fn build(&mut self, cfg: &CsrCfg, dom: &DomCsr, sort_bodies: bool) {
        let n = cfg.n;
        self.headers.clear();
        self.body_off.clear();
        self.body_dst.clear();
        self.order.clear();
        self.back_cnt.clear();
        self.back_cnt.resize(n, 0);
        if self.is_header.len() < n {
            self.is_header.resize(n, 0);
        }
        self.header_epoch = self.header_epoch.wrapping_add(1);
        if self.header_epoch == 0 {
            self.is_header[..n].fill(0);
            self.header_epoch = 1;
        }
        let hep = self.header_epoch;

        for u in 0..n {
            if !cfg.reach[u] {
                continue;
            }
            for &vu in cfg.succs(u) {
                let v = vu as usize;
                if cfg.reach[v] && dom.contains(v, u) {
                    if self.is_header[v] != hep {
                        self.is_header[v] = hep;
                        self.headers.push(vu);
                    }
                    self.back_cnt[v] += 1;
                }
            }
        }
        self.body_off.push(0);
        if self.headers.is_empty() {
            self.inner.clear();
            self.inner.resize(n, NONE);
            return;
        }
        self.back_off.clear();
        self.back_off.reserve(n + 1);
        self.back_off.push(0);
        for i in 0..n {
            self.back_off.push(self.back_off[i] + self.back_cnt[i]);
        }
        self.back_cur.clear();
        self.back_cur.extend_from_slice(&self.back_off[..n]);
        self.back_dst.resize(self.back_off[n] as usize, 0);
        for u in 0..n {
            if !cfg.reach[u] {
                continue;
            }
            let u32_ = u as u32;
            for &vu in cfg.succs(u) {
                let v = vu as usize;
                if cfg.reach[v] && dom.contains(v, u) {
                    let pos = self.back_cur[v] as usize;
                    self.back_cur[v] += 1;
                    self.back_dst[pos] = u32_;
                }
            }
        }

        if self.seen.len() < n {
            self.seen.resize(n, 0);
        }
        for &hu in &self.headers {
            let h = hu as usize;
            self.seen_epoch = self.seen_epoch.wrapping_add(1);
            if self.seen_epoch == 0 {
                self.seen[..n].fill(0);
                self.seen_epoch = 1;
            }
            let sep = self.seen_epoch;
            let start = self.body_dst.len();
            self.seen[h] = sep;
            self.body_dst.push(hu);
            self.stack.clear();
            for &lu in &self.back_dst[self.back_off[h] as usize..self.back_off[h + 1] as usize] {
                let l = lu as usize;
                if self.seen[l] != sep {
                    self.seen[l] = sep;
                    self.body_dst.push(lu);
                    self.stack.push(lu);
                }
            }
            while let Some(uu) = self.stack.pop() {
                for &pu in cfg.preds(uu as usize) {
                    let p = pu as usize;
                    if self.seen[p] != sep {
                        self.seen[p] = sep;
                        self.body_dst.push(pu);
                        self.stack.push(pu);
                    }
                }
            }
            if sort_bodies {
                self.body_dst[start..].sort_unstable();
            }
            self.body_off.push(self.body_dst.len() as u32);
        }

        self.order.extend(0..self.headers.len());
        self.order.sort_unstable_by_key(|&idx| {
            (self.body_off[idx + 1] - self.body_off[idx], self.headers[idx])
        });

        self.inner.clear();
        self.inner.resize(n, NONE);
        for &idx in &self.order {
            let h = self.headers[idx];
            let s = self.body_off[idx] as usize;
            let e = self.body_off[idx + 1] as usize;
            for &bu in &self.body_dst[s..e] {
                let b = bu as usize;
                if self.inner[b] == NONE {
                    self.inner[b] = h;
                }
            }
        }
    }

    #[inline]
    pub fn contains_header(&self, u: usize) -> bool {
        u < self.is_header.len() && self.is_header[u] == self.header_epoch
    }

    #[inline]
    pub fn body(&self, idx: usize) -> &[u32] {
        &self.body_dst[self.body_off[idx] as usize..self.body_off[idx + 1] as usize]
    }
}
