//! `VICTORY_BRANCH_FUSE=1` (default off; keyed in both shader caches): two selections in a row on one condition are one.
//!
//! A texture view's kind (2D or 3D) is only known from its descriptor, so every sample is a branch on it, and a shadow filter
//! takes the same branch once a tap. The tiled-lighting pixel programs hold 13 to 18 such pairs each (2026-12-28), with
//! only arithmetic between the two:
//!
//! ```text
//! H: if c { T } else { F }        H: B'  if c { T  T2 } else { F  F2 }
//! M: phis  B                 ->   M: phis  phis2  B''  R
//!    if c { T2 } else { F2 }
//! R: phis2 ...
//! ```
//!
//! `B'` is what `T2`, `F2` and `phis2` need of `B`, `B''` the rest. Nothing is speculated and nothing is copied: `M` runs exactly when
//! `H` does and `c` is one SSA value, so every instruction runs for the lanes it ran for. A value `phis` made is, inside
//! an arm, the value that came from that arm. What it saves is a branch with its reconvergence, and it brings
//! the image instructions of the taps into one block. Repeated descriptor reads of the fused arm are merged.
//!
//! It is refused where the order could be seen: an instruction moves only over accesses to other memory (a variable of the function is a
//! memory of its own, title memory one, images one), and never when it is a call, a write to an image, an atomic, a barrier, a
//! subgroup operation, a derivative or a sample with an implicit level. An arm is one block.

use victory_spirv::det::{HashMap, HashSet};

use super::compute_opt::visit_value_uses;
use super::guard_spv::{
    Inst, OP_BRANCH, OP_FUNCTION_END, OP_LABEL, def_id, find_functions, is_id_annotation, ops_of, rewrite_values, scan_meta,
    to_bytes, to_words,
};
use blocks::*;

/// Inline instruction key avoiding heap allocation in `Function::settle`.
#[derive(Clone, PartialEq, Eq, Hash)]
enum InstKey {
    Inline { len: u8, words: [u32; 8] },
    Heap(Box<[u32]>),
}

impl InstKey {
    #[inline]
    fn from_inst(op: u32, ty: u32, args: &[u32]) -> Self {
        let len = 2 + args.len();
        if len <= 8 {
            let mut words = [0u32; 8];
            words[0] = op;
            words[1] = ty;
            words[2..len].copy_from_slice(args);
            Self::Inline { len: len as u8, words }
        } else {
            let mut v = Vec::with_capacity(len);
            v.push(op);
            v.push(ty);
            v.extend_from_slice(args);
            Self::Heap(v.into_boxed_slice())
        }
    }
}

mod blocks;

/// Most instructions of `B` a fused tap may be brought over: its results stay live across what is left of them.
const MAX_BETWEEN: usize = 160;

/// Off unless asked for: not timed on a device yet.
pub(crate) fn enabled() -> bool {
    std::env::var_os("VICTORY_BRANCH_FUSE").is_none_or(|v| v != "0")
}

pub(crate) fn apply(spirv: &mut Vec<u8>) {
    if enabled()
        && let Some((out, fused)) = run(spirv)
    {
        tracing::debug!(fused, "selections on one condition fused");
        *spirv = out;
    }
}

/// The module with its fused selections and their number; `None` when there is none.
pub(super) fn run(bytes: &[u8]) -> Option<(Vec<u8>, usize)> {
    let (mut w, insts) = to_words(bytes)?;
    let meta = scan_meta(&w, &insts);
    let (mut classes, mut pointers) = (HashMap::default(), HashMap::default());
    let mut decorated = HashSet::default();
    for &i in &insts {
        let o = ops_of(&w, i);
        match i.op {
            OP_TYPE_POINTER => _ = classes.insert(o[0], o[1]),
            OP_VARIABLE => _ = pointers.insert(o[1], (o[0], None)),
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => _ = pointers.insert(o[1], (o[0], Some(o[2]))),
            CONVERT_U_TO_PTR => {
                pointers.insert(o[1], (o[0], None));
            }
            op if is_id_annotation(op) => _ = decorated.insert(o[0]),
            _ => {}
        }
    }
    let mut out = w[..5].to_vec();
    let (mut from, mut fused) = (5, 0);
    let mut lost = HashSet::default();
    for (start, end) in find_functions(&insts) {
        let mut f = Function::read(&mut w, &insts[start..end], meta.glsl_id, &classes, &pointers, &decorated);
        let n = f.fuse_all();
        if n == 0 {
            continue;
        }
        fused += n;
        let first = insts[start..end].iter().find(|i| i.op == OP_LABEL)?.at;
        out.extend_from_slice(&f.w[from..first]);
        lost.extend(f.write(&mut out)?);
        from = insts[end].at;
        debug_assert_eq!(insts[end].op, OP_FUNCTION_END);
    }
    if fused == 0 {
        return None;
    }
    out.extend_from_slice(&w[from..]);
    Some((without_names(&out, &lost)?, fused))
}

/// The module without the names and decorations of labels that went.
fn without_names(w: &[u32], lost: &HashSet<u32>) -> Option<Vec<u8>> {
    if w.len() < 5 {
        return None;
    }
    let mut out = Vec::with_capacity(w.len());
    out.extend_from_slice(&w[..5]);
    let mut at = 5usize;
    while at < w.len() {
        let head = w[at];
        let len = (head >> 16) as usize;
        if len == 0 || at + len > w.len() {
            return None;
        }
        let op = head & 0xffff;
        if !(is_id_annotation(op) && len >= 2 && lost.contains(&w[at + 1])) {
            out.extend_from_slice(&w[at..at + len]);
        }
        at += len;
    }
    Some(to_bytes(&out))
}

impl Function<'_> {
    fn fuse_all(&mut self) -> usize {
        let mut fused = 0;
        for h in 0..self.blocks.len() {
            // The merge takes over the end of the next one, so a chain fuses from its head.
            while !self.blocks[h].dead && self.fuse(h).is_some() {
                fused += 1;
            }
        }
        fused
    }

    /// Fuses the selection of `h` with the one its merge block ends in.
    fn fuse(&mut self, h: usize) -> Option<()> {
        let one = self.diamond(h)?;
        let m = one.merge;
        let two = self.diamond(m)?;
        if one.cond != two.cond || [h, m].contains(&two.merge) {
            return None;
        }
        let r = two.merge;
        let label = |f: &Self, arm: Arm, edge: usize| f.blocks[arm.unwrap_or(edge)].label;
        let phis = self.blocks[m].insts.iter().take_while(|i| i.op == OP_PHI).count();
        let body = self.blocks[m].insts[phis..self.blocks[m].insts.len() - 2].to_vec();
        // The values of the first merge's phis, by arm.
        let mut arrived = [HashMap::default(), HashMap::default()];
        for &i in &self.blocks[m].insts[..phis] {
            for (side, arrived) in arrived.iter_mut().enumerate() {
                let v = self.incoming(i, label(self, one.arms[side], h))?;
                arrived.insert(self.ops(i)[1], v);
            }
        }
        // What the second selection needs of the block before it.
        let defs: HashMap<u32, usize> = body.iter().enumerate().filter_map(|(k, &i)| Some((def_id(self.w, i)?, k))).collect();
        let mut wanted = Vec::new();
        for arm in two.arms.into_iter().flatten() {
            for &i in &self.blocks[arm].insts {
                if i.op != OP_BRANCH && !visit_value_uses(i.op as u16, self.ops(i), |id| wanted.push(id)) {
                    return None;
                }
            }
        }
        let tail_phis: Vec<Inst> = self.blocks[r].insts.iter().take_while(|i| i.op == OP_PHI).copied().collect();
        for &i in &tail_phis {
            for arm in two.arms {
                wanted.push(self.incoming(i, label(self, arm, m))?);
            }
        }
        let mut moves = vec![false; body.len()];
        while let Some(id) = wanted.pop() {
            let Some(&k) = defs.get(&self.resolve(id)) else { continue };
            if std::mem::replace(&mut moves[k], true) {
                continue;
            }
            let mut early = false;
            let known = visit_value_uses(body[k].op as u16, self.ops(body[k]), |id| {
                early |= arrived[0].contains_key(&id);
                wanted.push(id);
            });
            // An image and its sampler must stay in the block of their sample.
            if !known || early || matches!(body[k].op, OP_SAMPLED_IMAGE | 88..=97) {
                return None;
            }
        }
        let stays = moves.iter().filter(|m| !**m).count();
        if stays > MAX_BETWEEN || !self.in_any_order(&one, &two, &body, &moves) {
            return None;
        }

        // Nothing is refused from here on.
        let end = self.blocks[h].insts.len() - 2;
        let branch = self.blocks[h].insts.split_off(end);
        let taken = body.iter().zip(&moves).filter(|(_, m)| **m).map(|(&i, _)| i);
        self.blocks[h].insts.extend(taken);
        self.blocks[h].insts.extend(branch);
        let (mut edges, mut ends) = ([0; 2], [0; 2]);
        for side in 0..2 {
            let old = label(self, one.arms[side], h);
            ends[side] = label(self, two.arms[side], m);
            let arm = match (one.arms[side], two.arms[side]) {
                (Some(a), Some(b)) => {
                    let more = std::mem::take(&mut self.blocks[b].insts);
                    self.blocks[b].dead = true;
                    self.blocks[a].insts.pop();
                    self.blocks[a].insts.extend(more);
                    Some(a)
                }
                (None, Some(b)) => {
                    let (from, to) = (self.blocks[m].label, self.blocks[b].label);
                    self.retarget(h, from, to);
                    self.preds.insert(to, vec![h]);
                    Some(b)
                }
                (a, None) => a,
            };
            if let (Some(a), Some(_)) = (arm, two.arms[side]) {
                self.settle(a, &arrived[side], self.blocks[m].label);
            }
            edges[side] = arm.unwrap_or(h);
            let new = self.blocks[edges[side]].label;
            for k in 0..phis {
                self.rename_parent(self.blocks[m].insts[k], old, new);
            }
        }
        for &i in &tail_phis {
            for side in 0..2 {
                self.arrive(i, ends[side], &arrived[side]);
            }
        }
        // Both renames at once per phi: an edge's old label may be the other's new one.
        for &i in &tail_phis {
            let new = [0, 1].map(|s| self.blocks[edges[s]].label);
            let len = i.len - 1;
            for p in (3..len).step_by(2) {
                let old = self.w[i.at + 1 + p];
                self.w[i.at + 1 + p] = if old == ends[0] { new[0] } else { new[1] };
            }
        }
        let rest = std::mem::take(&mut self.blocks[r].insts);
        let (kept, m_label, r_label) = (self.blocks[m].insts[..phis].to_vec(), self.blocks[m].label, self.blocks[r].label);
        self.blocks[r].dead = true;
        let stay = body.iter().zip(&moves).filter(|(_, m)| !**m).map(|(&i, _)| i);
        self.blocks[m].insts = kept.into_iter().chain(tail_phis.iter().copied()).chain(stay).chain(rest[tail_phis.len()..].iter().copied()).collect();
        self.preds.insert(m_label, edges.to_vec());
        self.follow(r, m, r_label, m_label);
        Some(())
    }

    /// Whether the moves of [`Self::fuse`] pass no access they could be told apart by.
    fn in_any_order(&self, one: &Diamond, two: &Diamond, body: &[Inst], moves: &[bool]) -> bool {
        let of = |d: &Diamond| -> Vec<Effect> {
            let blocks = d.arms.iter().flatten().map(|&k| &self.blocks[k].insts);
            blocks.flatten().filter(|i| i.op != OP_BRANCH).map(|&i| self.effect(i)).collect()
        };
        let (first, second) = (of(one), of(two));
        let (mut stayed, mut moved) = (Vec::new(), Vec::new());
        for (&i, &m) in body.iter().zip(moves) {
            let e = self.effect(i);
            // Up over the first arms and over what stays before it.
            if m && (e == Effect::Fixed || !first.iter().chain(&stayed).all(|&s| commute(e, s))) {
                return false;
            }
            if m { &mut moved } else { &mut stayed }.push(e);
        }
        second.iter().all(|&e| e != Effect::Fixed && stayed.iter().all(|&s| commute(e, s)))
    }

    fn incoming(&self, phi: Inst, parent: u32) -> Option<u32> {
        self.ops(phi)[2..].as_chunks::<2>().0.iter().find(|p| p[1] == parent).map(|p| p[0])
    }

    fn rename_parent(&mut self, phi: Inst, from: u32, to: u32) {
        for p in (phi.at + 4..phi.at + phi.len).step_by(2) {
            if self.w[p] == from {
                self.w[p] = to;
                return;
            }
        }
    }

    /// The value of `phi` from `parent`, where it is one of the first merge's phis, is what that arm brought there.
    fn arrive(&mut self, phi: Inst, parent: u32, arrived: &HashMap<u32, u32>) {
        for p in (phi.at + 3..phi.at + phi.len).step_by(2) {
            if self.w[p + 1] == parent
                && let Some(&v) = arrived.get(&self.w[p])
            {
                self.w[p] = v;
            }
        }
    }

    fn retarget(&mut self, block: usize, from: u32, to: u32) {
        let i = *self.blocks[block].insts.last().expect("a block ends in a branch");
        let targets = i.at + 2..i.at + 4;
        for t in &mut self.w[targets] {
            if *t == from {
                *t = to;
            }
        }
    }

    /// Ends the fused arm `k` in a branch to `merge`, gives it the values its first half brought, and drops its repeated reads.
    fn settle(&mut self, k: usize, arrived: &HashMap<u32, u32>, merge: u32) {
        let insts = std::mem::take(&mut self.blocks[k].insts);
        let mut seen: HashMap<InstKey, u32> = HashMap::default();
        let mut kept = Vec::with_capacity(insts.len());
        for i in insts {
            let gone = &self.gone;
            let find = |id: u32| {
                let mut id = arrived.get(&id).copied().unwrap_or(id);
                while let Some(&n) = gone.get(&id) {
                    id = n;
                }
                id
            };
            let ops = &mut self.w[i.at + 1..i.at + i.len];
            if i.op == OP_BRANCH {
                ops[0] = merge;
            } else if !rewrite_values(i.op, ops, find) && ops.iter().any(|&id| find(id) != id) {
                self.failed = true;
            }
            // Pure, so the first of two equal ones serves; reads of memory are `read_load_cse`'s.
            if let Some(id) = def_id(self.w, i)
                && self.effect(i) == Effect::None
                && i.op != 1
                && !self.decorated.contains(&id)
            {
                let o = self.ops(i);
                let key = InstKey::from_inst(i.op, o[0], &o[2..]);
                if let Some(&first) = seen.get(&key) {
                    self.gone.insert(id, first);
                    continue;
                }
                seen.insert(key, id);
            }
            kept.push(i);
        }
        self.blocks[k].insts = kept;
    }
}
