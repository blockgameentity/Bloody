//! CFG, dominator-tree, unreachable-block pruning, and purity helpers for
//! [`super::screenprobes_slim`].

use std::collections::VecDeque;

use victory_spirv::det::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::opt::defined_id_index;

use super::super::guard_spv::{
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_LABEL, OP_LOOP_MERGE, OP_SELECTION_MERGE, OP_SWITCH,
};
use super::ir::{
    ModInfo, OP_ASHR, OP_BAND, OP_BITCAST, OP_BOR, OP_BXOR, OP_CALL, OP_COMPOSITE_CONSTRUCT,
    OP_COMPOSITE_EXTRACT, OP_CONVERT_UTOPTR, OP_EXT_FABS, OP_EXT_FMA, OP_EXT_FMAX, OP_EXT_FMIN,
    OP_EXT_INST, OP_EXT_NMAX, OP_EXT_NMIN, OP_EXT_SMAX, OP_EXT_SMIN, OP_EXT_UMAX, OP_EXT_UMIN,
    OP_FADD, OP_FMUL, OP_FNEGATE, OP_FSUB, OP_FUNCTION_END, OP_IADD, OP_IEQUAL, OP_IMUL,
    OP_INOTEQUAL, OP_ISUB, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_LSHR, OP_NOT, OP_PHI,
    OP_RETURN_VALUE, OP_SELECT, OP_SHL, OP_STORE, OP_VARIABLE, SC_FUNCTION, inst_op,
};

pub(super) struct FnBlocks {
    pub(super) prefix: Vec<Vec<u32>>,
    pub(super) blocks: Vec<(u32, Vec<Vec<u32>>)>,
    pub(super) fn_end: Vec<u32>,
}

impl FnBlocks {
    pub(super) fn split(words: &[u32]) -> Option<Self> {
        let mut at = 0usize;
        let mut insts = Vec::new();
        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            if wc == 0 || at + wc > words.len() {
                return None;
            }
            insts.push(words[at..at + wc].to_vec());
            at += wc;
        }
        let first_lbl = insts.iter().position(|i| inst_op(i) == OP_LABEL)?;
        let last = insts.pop()?;
        if inst_op(&last) != OP_FUNCTION_END {
            return None;
        }
        let prefix = insts[..first_lbl].to_vec();
        let mut blocks: Vec<(u32, Vec<Vec<u32>>)> = Vec::new();
        for iw in insts.into_iter().skip(first_lbl) {
            if inst_op(&iw) == OP_LABEL {
                blocks.push((iw[1], Vec::new()));
            } else {
                blocks.last_mut()?.1.push(iw);
            }
        }
        Some(Self { prefix, blocks, fn_end: last })
    }

    pub(super) fn into_words(self) -> Vec<u32> {
        let mut out = Vec::new();
        for iw in self.prefix {
            out.extend_from_slice(&iw);
        }
        for (lbl, body) in self.blocks {
            out.push((2 << 16) | OP_LABEL);
            out.push(lbl);
            for iw in body {
                out.extend_from_slice(&iw);
            }
        }
        out.extend_from_slice(&self.fn_end);
        out
    }

    pub(super) fn label_map(&self) -> HashMap<u32, usize> {
        self.blocks.iter().enumerate().map(|(i, &(l, _))| (l, i)).collect()
    }

    pub(super) fn succs(&self, lmap: &HashMap<u32, usize>) -> Vec<Vec<usize>> {
        self.blocks
            .iter()
            .map(|(_, body)| {
                let Some(term) = body.last() else { return Vec::new() };
                let mut v = Vec::new();
                match inst_op(term) {
                    OP_BRANCH if term.len() >= 2 => {
                        if let Some(&t) = lmap.get(&term[1]) {
                            v.push(t);
                        }
                    }
                    OP_BRANCH_CONDITIONAL if term.len() >= 4 => {
                        if let Some(&t) = lmap.get(&term[2]) {
                            v.push(t);
                        }
                        if let Some(&f) = lmap.get(&term[3])
                            && !v.contains(&f)
                        {
                            v.push(f);
                        }
                    }
                    OP_SWITCH if term.len() >= 3 => {
                        if let Some(&d) = lmap.get(&term[2]) {
                            v.push(d);
                        }
                        let mut i = 4;
                        while i < term.len() {
                            if let Some(&t) = lmap.get(&term[i])
                                && !v.contains(&t)
                            {
                                v.push(t);
                            }
                            i += 2;
                        }
                    }
                    _ => {}
                }
                v
            })
            .collect()
    }

    pub(super) fn preds(succs: &[Vec<usize>]) -> Vec<Vec<usize>> {
        let mut p = vec![Vec::new(); succs.len()];
        for (u, ss) in succs.iter().enumerate() {
            for &v in ss {
                p[v].push(u);
            }
        }
        p
    }

    pub(super) fn rpo(&self, succs: &[Vec<usize>]) -> Vec<usize> {
        let mut seen = vec![false; self.blocks.len()];
        let mut post = Vec::with_capacity(self.blocks.len());
        let mut stk: Vec<(usize, usize)> = vec![(0, 0)];
        seen[0] = true;
        while let Some((u, si)) = stk.last_mut() {
            let u = *u;
            if *si < succs[u].len() {
                let v = succs[u][*si];
                *si += 1;
                if !seen[v] {
                    seen[v] = true;
                    stk.push((v, 0));
                }
            } else {
                post.push(u);
                stk.pop();
            }
        }
        post.reverse();
        post
    }

    /// Cooper-Harvey-Kennedy immediate dominators (`idom[0] == 0`, `usize::MAX` for unreachable).
    pub(super) fn idom(&self, succs: &[Vec<usize>]) -> (Vec<usize>, Vec<usize>) {
        let n = self.blocks.len();
        let preds = Self::preds(succs);
        let rpo = self.rpo(succs);
        let mut rpo_idx = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            rpo_idx[b] = i;
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let intersect = |idom: &[usize], mut a: usize, mut b: usize| -> usize {
            while a != b {
                while rpo_idx[a] > rpo_idx[b] {
                    a = idom[a];
                }
                while rpo_idx[b] > rpo_idx[a] {
                    b = idom[b];
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &rpo[1..] {
                let mut new_d = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] != usize::MAX {
                        new_d = if new_d == usize::MAX { p } else { intersect(&idom, new_d, p) };
                    }
                }
                if new_d != usize::MAX && idom[b] != new_d {
                    idom[b] = new_d;
                    changed = true;
                }
            }
        }
        (idom, rpo)
    }

    pub(super) fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
        if idom[a] == usize::MAX || idom[b] == usize::MAX {
            return false;
        }
        loop {
            if a == b {
                return true;
            }
            let next = idom[b];
            if next == b || next == usize::MAX {
                return false;
            }
            b = next;
        }
    }

    pub(super) fn dom_children(idom: &[usize]) -> Vec<Vec<usize>> {
        let mut ch = vec![Vec::new(); idom.len()];
        for (b, &d) in idom.iter().enumerate() {
            if b != 0 && d != usize::MAX && d != b {
                ch[d].push(b);
            }
        }
        ch
    }

    pub(super) fn prune_unreachable(&mut self) -> usize {
        let lmap = self.label_map();
        let succs = self.succs(&lmap);
        let mut reach = vec![false; self.blocks.len()];
        let mut q = VecDeque::new();
        reach[0] = true;
        q.push_back(0usize);
        while let Some(u) = q.pop_front() {
            for &v in &succs[u] {
                if !reach[v] {
                    reach[v] = true;
                    q.push_back(v);
                }
            }
            // Keep `OpSelectionMerge` / `OpLoopMerge` targets referenced by reachable blocks
            // (e.g. `OpUnreachable` merge blocks of early-return selections).
            for iw in &self.blocks[u].1 {
                let op = inst_op(iw);
                if op == OP_SELECTION_MERGE && iw.len() >= 2
                    && let Some(&m) = lmap.get(&iw[1])
                    && !reach[m]
                {
                    reach[m] = true;
                    q.push_back(m);
                } else if op == OP_LOOP_MERGE && iw.len() >= 3 {
                    for &lbl in &iw[1..3] {
                        if let Some(&m) = lmap.get(&lbl)
                            && !reach[m]
                        {
                            reach[m] = true;
                            q.push_back(m);
                        }
                    }
                }
            }
        }
        let dead_lbls: HashSet<u32> = self
            .blocks
            .iter()
            .enumerate()
            .filter(|&(i, _)| !reach[i])
            .map(|(_, &(l, _))| l)
            .collect();
        if dead_lbls.is_empty() {
            return 0;
        }
        let mut keep = Vec::with_capacity(self.blocks.len());
        for (i, blk) in self.blocks.drain(..).enumerate() {
            if reach[i] {
                keep.push(blk);
            }
        }
        for (_, body) in &mut keep {
            for iw in body.iter_mut() {
                if inst_op(iw) == OP_PHI && iw.len() >= 5 {
                    let mut out = vec![iw[0], iw[1], iw[2]];
                    let mut j = 3;
                    while j + 1 < iw.len() {
                        if !dead_lbls.contains(&iw[j + 1]) {
                            out.push(iw[j]);
                            out.push(iw[j + 1]);
                        }
                        j += 2;
                    }
                    out[0] = ((out.len() as u32) << 16) | OP_PHI;
                    *iw = out;
                }
            }
        }
        self.blocks = keep;
        dead_lbls.len()
    }
}

pub(super) fn is_pure_op_for_hoist(op: u32, iw: &[u32], info: &ModInfo) -> bool {
    match op {
        OP_IADD | OP_ISUB | OP_IMUL | OP_BAND | OP_BOR | OP_BXOR | OP_NOT
        | OP_LOGICAL_NOT | OP_LOGICAL_AND | OP_LOGICAL_OR | OP_SHL | OP_LSHR | OP_ASHR
        | OP_IEQUAL | OP_INOTEQUAL | OP_BITCAST | OP_SELECT | OP_FNEGATE
        | OP_FADD | OP_FSUB | OP_FMUL | OP_COMPOSITE_EXTRACT | OP_COMPOSITE_CONSTRUCT
        | OP_CONVERT_UTOPTR => true,
        OP_EXT_INST if info.glsl_ext.is_some() && iw.len() >= 5 && iw[3] == info.glsl_ext.unwrap() => {
            matches!(
                iw[4],
                OP_EXT_FABS | OP_EXT_FMIN | OP_EXT_FMAX | OP_EXT_NMIN | OP_EXT_NMAX
                    | OP_EXT_FMA | OP_EXT_SMIN | OP_EXT_SMAX | OP_EXT_UMIN | OP_EXT_UMAX
            )
        }
        _ => op == Op::UConvert as u32
            || op == Op::SConvert as u32
            || op == Op::ConvertUToF as u32
            || op == Op::ConvertSToF as u32
            || op == Op::BitFieldUExtract as u32
            || op == Op::BitFieldSExtract as u32
            || op == Op::ULessThan as u32
            || op == Op::ULessThanEqual as u32
            || op == Op::UGreaterThan as u32
            || op == Op::UGreaterThanEqual as u32
            || op == Op::SLessThan as u32
            || op == Op::SLessThanEqual as u32
            || op == Op::SGreaterThan as u32
            || op == Op::SGreaterThanEqual as u32
            || op == Op::FOrdEqual as u32
            || op == Op::FOrdLessThan as u32
            || op == Op::FOrdLessThanEqual as u32
            || op == Op::FOrdGreaterThan as u32
            || op == Op::FOrdGreaterThanEqual as u32,
    }
}

/// Remaps all IDs (definitions + operands + labels) when cloning instructions.
pub(super) fn clone_inst_remapped(iw: &[u32], id_map: &HashMap<u32, u32>) -> Vec<u32> {
    let mut out = iw.to_vec();
    let op = inst_op(&out);
    let rep = |s: &mut u32| {
        if let Some(&n) = id_map.get(s) {
            *s = n;
        }
    };
    if let Some(Some(idx)) = defined_id_index(op as u16)
        && idx + 1 < out.len()
    {
        rep(&mut out[idx + 1]);
    }
    match op {
        OP_BRANCH => {
            if out.len() >= 2 {
                rep(&mut out[1]);
            }
        }
        OP_BRANCH_CONDITIONAL => {
            for slot in out.iter_mut().take(4).skip(1) {
                rep(slot);
            }
        }
        OP_SELECTION_MERGE => {
            if out.len() >= 2 {
                rep(&mut out[1]);
            }
        }
        OP_LOOP_MERGE => {
            if out.len() >= 3 {
                rep(&mut out[1]);
                rep(&mut out[2]);
            }
        }
        OP_PHI => {
            for slot in out.iter_mut().skip(3) {
                rep(slot);
            }
        }
        OP_EXT_INST => {
            for slot in out.iter_mut().skip(5) {
                rep(slot);
            }
        }
        OP_CALL => {
            for slot in out.iter_mut().skip(4) {
                rep(slot);
            }
        }
        OP_STORE => {
            for slot in out.iter_mut().take(3).skip(1) {
                rep(slot);
            }
        }
        OP_RETURN_VALUE => {
            if out.len() >= 2 {
                rep(&mut out[1]);
            }
        }
        OP_SWITCH => {
            if out.len() >= 3 {
                rep(&mut out[1]);
                rep(&mut out[2]);
                let mut i = 4;
                while i < out.len() {
                    rep(&mut out[i]);
                    i += 2;
                }
            }
        }
        _ => {
            let start = match defined_id_index(op as u16) {
                Some(Some(1)) => 3,
                Some(Some(0)) => 2,
                _ => 1,
            };
            if start < out.len() {
                for (p, slot) in out[start..].iter_mut().enumerate() {
                    if super::super::late_gvn::is_literal_tail(op, p) {
                        continue;
                    }
                    rep(slot);
                }
            }
        }
    }
    out
}

/// Collects all `StorageClass::Function` variable IDs declared in a function (prefix or entry block).
pub(super) fn collect_fn_vars(fb: &FnBlocks) -> HashSet<u32> {
    let mut vars = HashSet::default();
    for iw in &fb.prefix {
        if inst_op(iw) == OP_VARIABLE && iw.len() >= 4 && iw[3] == SC_FUNCTION {
            vars.insert(iw[2]);
        }
    }
    if let Some((_, entry)) = fb.blocks.first() {
        for iw in entry {
            if inst_op(iw) == OP_VARIABLE && iw.len() >= 4 && iw[3] == SC_FUNCTION {
                vars.insert(iw[2]);
            }
        }
    }
    vars
}
