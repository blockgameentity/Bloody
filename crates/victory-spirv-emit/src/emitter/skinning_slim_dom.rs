//! Dominator tree (Cooper-Harvey-Kennedy) and header metadata tables for
//! [`super::ir`] (`VICTORY_SKINNING_SLIM=1`).

use victory_spirv::det::{HashMap, HashSet};

use super::super::guard_spv::{
    Inst, OP_CONSTANT, OP_FUNCTION, OP_TYPE_INT, is_id_annotation, ops_of, to_words,
};
use super::ir::{
    OP_CONSTANT_FALSE, OP_CONSTANT_NULL, OP_CONSTANT_TRUE, OP_EXT_INST_IMPORT,
    OP_MEMBER_DECORATE, OP_TYPE_BOOL, OP_TYPE_POINTER, OP_VARIABLE, enc, inst_op, term_succs,
};



/// Immediate dominators and predecessor lists via Cooper-Harvey-Kennedy.
/// Unreachable nodes have `idom[b] = usize::MAX`.
pub(super) fn compute_idom(blocks: &[(u32, Vec<Vec<u32>>)]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let n = blocks.len();
    let l2i: HashMap<u32, usize> =
        blocks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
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
                new_idom =
                    if new_idom == usize::MAX { p } else { intersect(new_idom, p, &idom) };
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
    let mut ancs = HashSet::default();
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
    pub(super) u64_ty: Option<u32>,
    pub(super) bool_ty: Option<u32>,
    pub(super) u8_ty: Option<u32>,
    pub(super) u16_ty: Option<u32>,
    pub(super) type_of_id: HashMap<u32, u32>,
    pub(super) const_u32: HashMap<u32, u32>,
    pub(super) u32_to_const: HashMap<u32, u32>,
    pub(super) const_u64: HashMap<u32, u64>,
    pub(super) u64_to_const: HashMap<u64, u32>,
    pub(super) const_bool: HashMap<u32, bool>,
    pub(super) bool_to_const: HashMap<bool, u32>,
    pub(super) ptr_sc: HashMap<u32, (u32, u32)>,
    pub(super) var_sc: HashMap<u32, u32>,
    pub(super) nonwritable_members: HashSet<(u32, u32)>,
}

impl ModMeta {
    pub(super) fn parse(bytes: &[u8]) -> Option<(Vec<u32>, Vec<Inst>, Self)> {
        let (w, insts) = to_words(bytes)?;
        let header = [w[0], w[1], w[2], w[3], w[4]];
        let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION)?;
        let mut preamble = Vec::with_capacity(first_fn);
        let mut glsl_id = 0u32;
        let mut int_width = HashMap::default();
        let mut u32_ty = None;
        let mut u64_ty = None;
        let mut u8_ty = None;
        let mut u16_ty = None;
        let mut bool_ty = None;
        let mut const_u32 = HashMap::default();
        let mut u32_to_const = HashMap::default();
        let mut const_u64 = HashMap::default();
        let mut u64_to_const = HashMap::default();
        let mut const_bool = HashMap::default();
        let mut bool_to_const = HashMap::default();
        let mut ptr_sc = HashMap::default();
        let mut var_sc = HashMap::default();
        let mut nonwritable_members = HashSet::default();
        let mut type_of_id = HashMap::default();

        for i in &insts[..first_fn] {
            let iw = w[i.at..i.at + i.len].to_vec();
            match i.op {
                OP_EXT_INST_IMPORT
                    if iw.len() >= 3 && ops_of(&w, *i)[1] == u32::from_le_bytes(*b"GLSL") =>
                {
                    glsl_id = iw[1];
                }
                OP_TYPE_BOOL if iw.len() == 2 => {
                    bool_ty = Some(iw[1]);
                }
                OP_TYPE_INT if iw.len() == 4 => {
                    int_width.insert(iw[1], iw[2]);
                    if iw[3] == 0 {
                        match iw[2] {
                            8 => u8_ty = Some(iw[1]),
                            16 => u16_ty = Some(iw[1]),
                            32 => u32_ty = Some(iw[1]),
                            64 => u64_ty = Some(iw[1]),
                            _ => {}
                        }
                    }
                }
                OP_TYPE_POINTER if iw.len() == 4 => {
                    ptr_sc.insert(iw[1], (iw[2], iw[3]));
                }
                OP_VARIABLE if iw.len() >= 4 => {
                    var_sc.insert(iw[2], iw[1]);
                    type_of_id.insert(iw[2], iw[1]);
                }
                OP_MEMBER_DECORATE if iw.len() >= 4 && iw[3] == 25 => {
                    nonwritable_members.insert((iw[1], iw[2]));
                }
                OP_CONSTANT if iw.len() == 4 => {
                    type_of_id.insert(iw[2], iw[1]);
                    if int_width.get(&iw[1]) == Some(&32) {
                        const_u32.insert(iw[2], iw[3]);
                        if u32_ty == Some(iw[1]) {
                            u32_to_const.entry(iw[3]).or_insert(iw[2]);
                        }
                    }
                }
                OP_CONSTANT if iw.len() == 5 && int_width.get(&iw[1]) == Some(&64) => {
                    type_of_id.insert(iw[2], iw[1]);
                    let v = (iw[3] as u64) | ((iw[4] as u64) << 32);
                    const_u64.insert(iw[2], v);
                    u64_to_const.entry(v).or_insert(iw[2]);
                }
                OP_CONSTANT_NULL if iw.len() == 3 => {
                    type_of_id.insert(iw[2], iw[1]);
                    if int_width.get(&iw[1]) == Some(&32) {
                        const_u32.insert(iw[2], 0);
                        if u32_ty == Some(iw[1]) {
                            u32_to_const.entry(0).or_insert(iw[2]);
                        }
                    } else if int_width.get(&iw[1]) == Some(&64) {
                        const_u64.insert(iw[2], 0);
                        u64_to_const.entry(0).or_insert(iw[2]);
                    } else if bool_ty == Some(iw[1]) {
                        const_bool.insert(iw[2], false);
                        bool_to_const.entry(false).or_insert(iw[2]);
                    }
                }
                OP_CONSTANT_TRUE if iw.len() == 3 => {
                    type_of_id.insert(iw[2], iw[1]);
                    const_bool.insert(iw[2], true);
                    bool_to_const.entry(true).or_insert(iw[2]);
                }
                OP_CONSTANT_FALSE if iw.len() == 3 => {
                    type_of_id.insert(iw[2], iw[1]);
                    const_bool.insert(iw[2], false);
                    bool_to_const.entry(false).or_insert(iw[2]);
                }
                _ => {}
            }
            preamble.push(iw);
        }
        // Scan function bodies to populate `type_of_id` for `OpBitcast` etc.
        for i in &insts[first_fn..] {
            if let Some(d) = super::ir::inst_def(&w[i.at..i.at + i.len]) {
                type_of_id.insert(d, w[i.at + 1]);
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
                u64_ty,
                bool_ty,
                u8_ty,
                u16_ty,
                type_of_id,
                const_u32,
                u32_to_const,
                const_u64,
                u64_to_const,
                const_bool,
                bool_to_const,
                ptr_sc,
                var_sc,
                nonwritable_members,
            },
        ))
    }

    #[inline]
    pub(super) fn fresh_id(&mut self) -> u32 {
        let id = self.header[3];
        self.header[3] = id + 1;
        id
    }

    /// Inserts `inst` into the preamble after annotations / before functions.
    pub(super) fn push_type_or_const(&mut self, inst: Vec<u32>) {
        let pos = self
            .preamble
            .iter()
            .rposition(|p| !is_id_annotation(inst_op(p)))
            .map_or(self.preamble.len(), |i| i + 1);
        self.preamble.insert(pos, inst);
    }

    pub(super) fn get_or_add_u32_const(&mut self, val: u32) -> Option<u32> {
        if let Some(&id) = self.u32_to_const.get(&val) {
            return Some(id);
        }
        let ty = self.u32_ty?;
        let id = self.fresh_id();
        self.push_type_or_const(enc(OP_CONSTANT, &[ty, id, val]));
        self.const_u32.insert(id, val);
        self.u32_to_const.insert(val, id);
        self.type_of_id.insert(id, ty);
        Some(id)
    }

    pub(super) fn get_or_add_u64_const(&mut self, val: u64) -> Option<u32> {
        if let Some(&id) = self.u64_to_const.get(&val) {
            return Some(id);
        }
        let ty = self.u64_ty?;
        let id = self.fresh_id();
        let lo = val as u32;
        let hi = (val >> 32) as u32;
        self.push_type_or_const(enc(OP_CONSTANT, &[ty, id, lo, hi]));
        self.const_u64.insert(id, val);
        self.u64_to_const.insert(val, id);
        self.type_of_id.insert(id, ty);
        Some(id)
    }

    pub(super) fn get_or_add_bool_const(&mut self, val: bool) -> Option<u32> {
        if let Some(&id) = self.bool_to_const.get(&val) {
            return Some(id);
        }
        let ty = self.bool_ty?;
        let id = self.fresh_id();
        let op = if val { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE };
        self.push_type_or_const(enc(op, &[ty, id]));
        self.const_bool.insert(id, val);
        self.bool_to_const.insert(val, id);
        self.type_of_id.insert(id, ty);
        Some(id)
    }

    pub(super) fn find_ptr_type(&self, sc: u32, elem_ty: u32) -> Option<u32> {
        self.ptr_sc
            .iter()
            .find(|&(_, &(s, e))| s == sc && e == elem_ty)
            .map(|(&id, _)| id)
    }

    pub(super) fn finish(self, fn_words: Vec<Vec<u32>>) -> Vec<u8> {
        let total = 5
            + self.preamble.iter().map(Vec::len).sum::<usize>()
            + fn_words.iter().map(Vec::len).sum::<usize>();
        let mut words = Vec::with_capacity(total);
        words.extend_from_slice(&self.header);
        for p in &self.preamble {
            words.extend_from_slice(p);
        }
        for fw in &fn_words {
            words.extend_from_slice(fw);
        }
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }
}
