//! Dominator tree, reachability, and header metadata tables for [`super::ir`].

use std::collections::{HashMap, HashSet};

use super::super::guard_spv::{
    OP_CONSTANT, OP_FUNCTION, Inst, is_id_annotation, ops_of, to_words,
};
use super::ir::{
    OP_CONSTANT_FALSE, OP_CONSTANT_NULL, OP_CONSTANT_TRUE, OP_EXT_INST_IMPORT,
    OP_MEMBER_DECORATE, OP_TYPE_BOOL, OP_TYPE_POINTER, OP_VARIABLE, enc, inst_def, inst_op,
    term_succs,
};
use super::super::guard_spv::OP_TYPE_INT;

/// Immediate dominators via Cooper-Harvey-Kennedy iterative algorithm.
/// Unreachable nodes have `idom[b] = usize::MAX`.
pub(super) fn compute_idom(blocks: &[(u32, Vec<Vec<u32>>)]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let n = blocks.len();
    let l2i: HashMap<u32, usize> = blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for (bi, (_, body)) in blocks.iter().enumerate() {
        let Some(term) = body.last() else { continue };
        for t in term_succs(term) {
            if let Some(&ti) = l2i.get(&t)
                && !succs[bi].contains(&ti)
            {
                succs[bi].push(ti);
                preds[ti].push(bi);
            }
        }
    }
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    if n > 0 {
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        visited[0] = true;
        while let Some((u, si)) = stack.last_mut() {
            if *si < succs[*u].len() {
                let v = succs[*u][*si];
                *si += 1;
                if !visited[v] {
                    visited[v] = true;
                    stack.push((v, 0));
                }
            } else {
                post.push(*u);
                stack.pop();
            }
        }
    }
    let mut rpo = Vec::with_capacity(post.len());
    let mut rpo_idx = vec![usize::MAX; n];
    for (k, &b) in post.iter().rev().enumerate() {
        rpo.push(b);
        rpo_idx[b] = k;
    }
    let mut idom = vec![usize::MAX; n];
    if n > 0 {
        idom[0] = 0;
    }
    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| -> usize {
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
        for &b in rpo.iter().skip(1) {
            let mut new_idom = usize::MAX;
            for &p in &preds[b] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new_idom = if new_idom == usize::MAX { p } else { intersect(new_idom, p, &idom) };
            }
            if new_idom != usize::MAX && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    (idom, preds)
}

#[inline]
pub(super) fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    while b != a {
        let p = idom[b];
        if p == b || p == usize::MAX {
            return false;
        }
        b = p;
    }
    true
}

/// Nearest common dominator of reachable blocks `a` and `b`.
pub(super) fn common_dom(idom: &[usize], a: usize, b: usize) -> Option<usize> {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return None;
    }
    let mut ancs = HashSet::new();
    let mut cur = a;
    loop {
        ancs.insert(cur);
        if idom[cur] == cur || idom[cur] == usize::MAX {
            break;
        }
        cur = idom[cur];
    }
    let mut cur = b;
    loop {
        if ancs.contains(&cur) {
            return Some(cur);
        }
        if idom[cur] == cur || idom[cur] == usize::MAX {
            return None;
        }
        cur = idom[cur];
    }
}

/// Useful header tables extracted from a SPIR-V module.
pub(super) struct ModMeta {
    pub(super) header: [u32; 5],
    pub(super) preamble: Vec<Vec<u32>>,
    pub(super) glsl_id: u32,
    pub(super) u32_ty: Option<u32>,
    pub(super) bool_ty: Option<u32>,
    pub(super) const_u32: HashMap<u32, u32>,
    pub(super) u32_to_const: HashMap<u32, u32>,
    pub(super) const_bool: HashMap<u32, bool>,
    pub(super) bool_to_const: HashMap<bool, u32>,
    pub(super) ptr_sc: HashMap<u32, (u32, u32)>,
    pub(super) var_sc: HashMap<u32, u32>,
    pub(super) nonwritable_members: HashSet<(u32, u32)>,
    pub(super) orig_fn_defs: HashSet<u32>,
    pub(super) type_of: HashMap<u32, u32>,
}

impl ModMeta {
    pub(super) fn parse(bytes: &[u8]) -> Option<(Vec<u32>, Vec<Inst>, Self)> {
        let (w, insts) = to_words(bytes)?;
        let header = [w[0], w[1], w[2], w[3], w[4]];
        let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
        let mut preamble = Vec::with_capacity(first_fn);
        let mut glsl_id = 0u32;
        let mut int_width = HashMap::new();
        let mut u32_ty = None;
        let mut bool_ty = None;
        let mut const_u32 = HashMap::new();
        let mut u32_to_const = HashMap::new();
        let mut const_bool = HashMap::new();
        let mut bool_to_const = HashMap::new();
        let mut ptr_sc = HashMap::new();
        let mut var_sc = HashMap::new();
        let mut nonwritable_members = HashSet::new();

        for &i in &insts[..first_fn] {
            let o = ops_of(&w, i);
            match i.op {
                OP_EXT_INST_IMPORT if o.len() >= 2 => {
                    if o[1] == u32::from_le_bytes(*b"GLSL") {
                        glsl_id = o[0];
                    }
                }
                OP_TYPE_INT if o.len() >= 3 => {
                    int_width.insert(o[0], o[1]);
                    if o[1] == 32 && o[2] == 0 && u32_ty.is_none() {
                        u32_ty = Some(o[0]);
                    }
                }
                OP_TYPE_BOOL if !o.is_empty() && bool_ty.is_none() => bool_ty = Some(o[0]),
                OP_TYPE_POINTER if o.len() >= 3 => {
                    ptr_sc.insert(o[0], (o[1], o[2]));
                }
                OP_VARIABLE if o.len() >= 3 => {
                    var_sc.insert(o[1], o[2]);
                }
                OP_MEMBER_DECORATE if o.len() >= 3 && o[2] == 25 => {
                    nonwritable_members.insert((o[0], o[1]));
                }
                OP_CONSTANT_TRUE if o.len() >= 2 => {
                    const_bool.insert(o[1], true);
                    bool_to_const.entry(true).or_insert(o[1]);
                }
                OP_CONSTANT_FALSE if o.len() >= 2 => {
                    const_bool.insert(o[1], false);
                    bool_to_const.entry(false).or_insert(o[1]);
                }
                OP_CONSTANT if o.len() == 3 => {
                    if int_width.get(&o[0]) == Some(&32) {
                        const_u32.insert(o[1], o[2]);
                        if u32_ty == Some(o[0]) {
                            u32_to_const.entry(o[2]).or_insert(o[1]);
                        }
                    }
                }
                OP_CONSTANT_NULL if o.len() == 2 && int_width.get(&o[0]) == Some(&32) => {
                    const_u32.insert(o[1], 0);
                    if u32_ty == Some(o[0]) {
                        u32_to_const.entry(0).or_insert(o[1]);
                    }
                }
                _ => {}
            }
            preamble.push(w[i.at..i.at + i.len].to_vec());
        }

        let mut type_of = HashMap::new();
        for &i in &insts {
            let iw = &w[i.at..i.at + i.len];
            let has_ty_res = (matches!(
                victory_spirv::opt::defined_id_index(i.op as u16),
                Some(Some(1))
            ) && i.op != OP_TYPE_POINTER)
                || matches!(
                    i.op,
                    OP_CONSTANT | OP_CONSTANT_TRUE | OP_CONSTANT_FALSE | OP_CONSTANT_NULL
                );
            if has_ty_res && iw.len() >= 3 {
                type_of.insert(iw[2], iw[1]);
            }
        }
        let mut orig_fn_defs = HashSet::new();
        for &i in &insts[first_fn..] {
            if let Some(d) = inst_def(&w[i.at..i.at + i.len]) {
                orig_fn_defs.insert(d);
            }
        }

        Some((
            w,
            insts,
            Self {
                header,
                preamble,
                glsl_id,
                u32_ty,
                bool_ty,
                const_u32,
                u32_to_const,
                const_bool,
                bool_to_const,
                ptr_sc,
                var_sc,
                nonwritable_members,
                orig_fn_defs,
                type_of,
            },
        ))
    }

    pub(super) fn get_or_add_u32_const(&mut self, val: u32) -> Option<u32> {
        if let Some(&id) = self.u32_to_const.get(&val) {
            return Some(id);
        }
        let u32_ty = self.u32_ty?;
        let id = self.header[3];
        self.header[3] = id + 1;
        let inst = enc(OP_CONSTANT, &[u32_ty, id, val]);
        let pos = self
            .preamble
            .iter()
            .position(|p| inst_op(p) == OP_VARIABLE)
            .unwrap_or(self.preamble.len());
        self.preamble.insert(pos, inst);
        self.const_u32.insert(id, val);
        self.u32_to_const.insert(val, id);
        self.type_of.insert(id, u32_ty);
        Some(id)
    }

    pub(super) fn get_or_add_bool_const(&mut self, val: bool) -> Option<u32> {
        if let Some(&id) = self.bool_to_const.get(&val) {
            return Some(id);
        }
        let bool_ty = self.bool_ty?;
        let id = self.header[3];
        self.header[3] = id + 1;
        let op = if val { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
        let inst = enc(op, &[bool_ty, id]);
        let pos = self
            .preamble
            .iter()
            .position(|p| inst_op(p) == OP_VARIABLE)
            .unwrap_or(self.preamble.len());
        self.preamble.insert(pos, inst);
        self.const_bool.insert(id, val);
        self.bool_to_const.insert(val, id);
        self.type_of.insert(id, bool_ty);
        Some(id)
    }

    pub(super) fn fresh_id(&mut self) -> u32 {
        let id = self.header[3];
        self.header[3] = id + 1;
        id
    }

    pub(super) fn finish(&mut self, fn_words: Vec<Vec<u32>>) -> Vec<u8> {
        let mut live_fn_defs = HashSet::new();
        for f in &fn_words {
            let mut at = 0usize;
            while at < f.len() {
                let wc = (f[at] >> 16) as usize;
                if wc == 0 || at + wc > f.len() {
                    break;
                }
                if let Some(d) = inst_def(&f[at..at + wc]) {
                    live_fn_defs.insert(d);
                }
                at += wc;
            }
        }
        let mut out = Vec::with_capacity(self.header.len() + self.preamble.len() * 4);
        out.extend_from_slice(&self.header);
        for p in &self.preamble {
            if is_id_annotation(inst_op(p))
                && p.len() >= 2
                && self.orig_fn_defs.contains(&p[1])
                && !live_fn_defs.contains(&p[1])
            {
                continue;
            }
            out.extend_from_slice(p);
        }
        for f in fn_words {
            out.extend_from_slice(&f);
        }
        let mut bytes = Vec::with_capacity(out.len() * 4);
        for w in out {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    #[allow(dead_code)]
    pub(super) fn is_annotation(inst: &[u32]) -> bool {
        is_id_annotation(inst_op(inst))
    }
}
