use super::*;

impl<'a> Lanes<'a> {
    pub(crate) fn new(p: &'a Program) -> Result<Self, ShaderError> {
        let blocks = &p.blocks;
        let order = crate::ir::reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        check_reducible(p, &order, &index)?;
        let mut incoming = vec![Vec::new(); blocks.len()];
        let (mut defs, mut phis) = (Map::default(), Map::default());
        for (b, block) in blocks.iter().enumerate() {
            for (k, s) in block.exit.successors().into_iter().enumerate() {
                incoming[s].push((b, k == 0));
            }
            for (i, phi) in block.phis.iter().enumerate() {
                phis.insert(phi.value, (b, i));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    defs.insert(v, (b, i));
                }
            }
        }
        Ok(Lanes {
            p,
            order,
            index,
            incoming,
            defs,
            phis,
            same: Map::default(),
            strict: false,
            apart: false,
            unresolved: HashSet::default(),
            b: Bools::new(),
            masks: Map::default(),
            other: Map::default(),
            scc_lane: Map::default(),
            scc_wave: Map::default(),
            joins: Vec::new(),
            first: vec![Bool::FALSE; blocks.len()],
            when: vec![None; blocks.len()],
            active: HashSet::default(),
            skip_free: Vec::new(),
            wave_skip: Vec::new(),
            wave_execs: vec![None; blocks.len()],
            quad: super::quad_live::Plan::default(),
        })
    }

    pub(crate) fn reset(&mut self) {
        self.b = Bools::new();
        self.masks.clear();
        self.other.clear();
        self.scc_lane.clear();
        self.scc_wave.clear();
        self.joins.clear();
        self.first.fill(Bool::FALSE);
        self.when.fill(None);
        self.active.clear();
        self.wave_execs.fill(None);
    }

    /// Lane masks, branch conditions and forward-edge knowledge, block by
    /// block in reverse postorder; returns EXEC at each instruction reading it.
    pub(crate) fn masks_in_order(&mut self) -> Vec<Vec<Option<Bool>>> {
        let p = self.p;
        let input = |reg| p.inputs.iter().find(|i| i.0 == reg).map(|i| i.1);
        if let Some(lo) = input(Reg::S(EXEC)) {
            let hi = if p.wave64 {
                input(Reg::S(EXEC + 1)).unwrap_or(lo)
            } else {
                lo
            };
            self.masks.insert((lo, hi), Bool::TRUE);
            self.active.insert(lo);
        }
        let mut execs: Vec<Vec<Option<Bool>>> =
            p.blocks.iter().map(|b| vec![None; b.insts.len()]).collect();
        for n in 0..self.order.len() {
            let b = self.order[n];
            let mut c = if n == 0 { Bool::TRUE } else { Bool::FALSE };
            for k in 0..self.incoming[b].len() {
                let (q, taken) = self.incoming[b][k];
                if self.index[q] < n {
                    let e = self.edge(self.first[q], q, taken);
                    c = self.b.or(c, e);
                }
            }
            self.first[b] = c;
            // EXEC joined at the block's entry holds the lanes that arrive.
            for phi in &p.blocks[b].phis {
                if phi.reg == Reg::S(EXEC) {
                    self.active.insert(phi.value);
                }
            }
            // EXEC where known in this block (read or written so far).
            let mut now = None;
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inst.read(Reg::S(EXEC)).is_some() {
                    let e = self.exec(inst);
                    execs[b][i] = Some(e);
                    now = Some(e);
                }
                self.step(inst, now);
                if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                    now = self.masks.get(&k).or(self.other.get(&k)).copied();
                }
            }
            if let Exit::Branch { .. } = p.blocks[b].exit
                && let Some(last) = p.blocks[b].insts.last()
            {
                let skip = super::mask_skip(p, b);
                let enter = self.skip_free.get(b).copied().unwrap_or(false);
                let when = if let Some(&kill) = self.quad.kills.get(&b) {
                    // The branch is the quad's, not the lane's own bit: nothing is learnt of that.
                    let stay = match kill.exit {
                        super::quad_live::Exit::Ask => self.b.atom(Atom::QuadLive(kill.live), n),
                        super::quad_live::Exit::GoOn => Bool::TRUE,
                    };
                    if last.name() == "s_cbranch_scc1" { stay } else { self.b.not(stay) }
                } else if enter && skip {
                    Bool::FALSE
                } else if enter && super::far_skip(p, b) {
                    Bool::TRUE
                } else if self.wave_skip.get(b).copied().unwrap_or(false)
                    && let Some((mask, taken_by)) = self.wave_test(last)
                {
                    // Taken by every lane of the wave or by none (`execz`: when the whole wave is
                    // outside EXEC): every lane goes along and each instruction keeps its guard.
                    // (`!exec & none` says more, and made the lane conditions of the big
                    // ray-tracing resolves too large.)
                    self.wave_execs[b] = Some(mask);
                    let none = self.b.atom(Atom::WaveNone(b as u32), self.index[b]);
                    if taken_by == super::whole_wave::Taken::None { none } else { self.b.not(none) }
                } else {
                    let lane = self.branch(last);
                    if let Some(exec) = now && exec != Bool::TRUE && masked_repeat(p, b) {
                        // An inactive lane cannot set VCC. Its local zero
                        // test would take the back edge forever.
                        self.b.and(exec, lane)
                    } else {
                        lane
                    }
                };
                self.when[b] = Some(when);
            }
        }
        execs
    }

    /// `c` narrowed by the branch at the end of `q` towards one successor.
    pub(crate) fn edge(&mut self, c: Bool, q: usize, taken: bool) -> Bool {
        match self.when[q] {
            Some(w) if taken => self.b.and(c, w),
            Some(w) => {
                let nw = self.b.not(w);
                self.b.and(c, nw)
            }
            None => c,
        }
    }

    /// Joins whose constant fails on some edge, given what lanes know.
    pub(crate) fn wrong_joins(&mut self, cond: &[Bool]) -> Vec<Value> {
        let mut wrong = Vec::new();
        let mut j = 0;
        // Checking an argument can resolve another join; it is checked too.
        while j < self.joins.len() {
            let (block, id, value) = (self.joins[j].block, self.joins[j].id, self.joins[j].value);
            for (n, a) in self.joins[j].args.clone().into_iter().enumerate() {
                let (q, taken) = self.incoming[block][n];
                let e = self.edge(cond[q], q, taken);
                let mut m = self.mask(a).0;
                if !value {
                    m = self.b.not(m);
                }
                if !self.b.implies(e, m) {
                    wrong.push(id);
                    break;
                }
            }
            j += 1;
        }
        wrong
    }

    pub(crate) fn finish(
        mut self,
        execs: &[Vec<Option<Bool>>],
        cond: &[Bool],
    ) -> Result<Structured, ShaderError> {
        let blocks = &self.p.blocks;
        let b = &mut self.b;
        let guards = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| {
                block
                    .insts
                    .iter()
                    .zip(&execs[n])
                    .map(|(inst, exec)| match (exec, &inst.fields) {
                        (None, _)
                        | (_, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }) => {
                            None
                        }
                        (&Some(e), _) if b.implies(cond[n], e) => None,
                        (&Some(e), _) => Some(b.given(e, cond[n])),
                    })
                    .collect()
            })
            .collect();
        let exits = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| match block.exit {
                Exit::Jump(t) => LaneExit::Jump(t),
                Exit::End => LaneExit::End,
                Exit::Indirect => LaneExit::Indirect,
                Exit::Branch { taken, not_taken } => LaneExit::Branch {
                    when: b.given(self.when[n].unwrap_or(Bool::FALSE), cond[n]),
                    taken,
                    not_taken,
                },
            })
            .collect();
        if self.b.overflow {
            return Err(TOO_LARGE);
        }
        Ok(Structured {
            masks: self.masks.iter().map(|(&(lo, _), &m)| (lo, m)).collect(),
            highs: self
                .masks
                .keys()
                .filter(|(lo, hi)| lo != hi)
                .map(|&(lo, hi)| (hi, lo))
                .collect(),
            paired_masks: if self.p.wave64 {
                self.masks
            } else {
                Map::default()
            },
            active: self.active,
            wave_skips: self.wave_execs.iter().enumerate().filter_map(|(b, e)| Some((b, (*e)?))).collect(),
            bools: self.b,
            quad: self.quad,
            exits,
            guards,
            reach: cond.to_vec(),
        })
    }

    pub(crate) fn key(&self, value: impl Fn(Reg) -> Option<Value>, code: u8) -> Option<Key> {
        let lo = value(Reg::S(code))?;
        let hi = if self.p.wave64 {
            value(Reg::S(code + 1))?
        } else {
            lo
        };
        Some((lo, hi))
    }

    pub(crate) fn born(&self, v: Value) -> usize {
        match (self.defs.get(&v), self.phis.get(&v)) {
            (Some(&(b, _)), _) | (_, Some(&(b, _))) => self.index[b],
            _ => 0,
        }
    }

    pub(crate) fn exec(&mut self, inst: &Inst) -> Bool {
        match self.key(|r| inst.read(r), EXEC) {
            Some(k) => self.mask(k).0,
            None => Bool::TRUE,
        }
    }

    /// The mask a value pair holds, and whether it derives from EXEC or a
    /// VALU result.
    pub(crate) fn mask(&mut self, k: Key) -> (Bool, bool) {
        if let Some(&m) = self.masks.get(&k) {
            return (m, true);
        }
        if let Some(&m) = self.other.get(&k) {
            return (m, false);
        }
        let p = self.p;
        let (m, derived) = match self.join(k) {
            Some(join) => join,
            None => {
                let (lo, hi) = (self.defs.get(&k.0).copied(), self.defs.get(&k.1).copied());
                let def = |d: Option<(usize, usize)>| d.map(|(b, i)| &p.blocks[b].insts[i]);
                let m = match (lo, hi) {
                    (Some(at), Some(hi)) if at == hi => def(lo)
                        .and_then(|i| self.sop(i))
                        .and_then(|r| r.dst)
                        .map(|d| d.1),
                    _ => None,
                };
                // What an EXEC write the pass does not follow leaves there.
                let exec_write = |d: Option<(usize, usize)>, v: Value| {
                    def(d).is_some_and(|i| {
                        i.write(Reg::S(EXEC)) == Some(v) || i.write(Reg::S(EXEC + 1)) == Some(v)
                    })
                };
                let derived = exec_write(lo, k.0) || exec_write(hi, k.1);
                if self.strict && !self.one_pair(k) {
                    self.apart = true;
                }
                let m = m.or_else(|| self.split_pair(k));
                let m = m.unwrap_or_else(|| {
                    let born = self.born(k.0);
                    self.b.atom(Atom::Opaque(k.0), born)
                });
                (m, derived)
            }
        };
        let cache = if derived {
            &mut self.masks
        } else {
            &mut self.other
        };
        cache.insert(k, m);
        (m, derived)
    }

    /// Whether the dwords of `k` are one mask: made by one instruction, both the program's
    /// inputs, or two constants. Any other pair has no atom of its own (an opaque one is
    /// named by its low dword, and would stand for every mask sharing that dword).
    fn one_pair(&mut self, k: Key) -> bool {
        if k.0 == k.1 {
            return true;
        }
        let made = |v| (self.defs.get(&v).copied(), self.phis.get(&v).copied());
        match (made(k.0), made(k.1)) {
            ((Some(a), _), (Some(b), _)) if a == b => true,
            // Two inputs: the two registers of one pair.
            ((None, None), (None, None)) => {
                let reg = |v| self.p.inputs.iter().find(|i| i.1 == v).map(|i| i.0);
                matches!((reg(k.0), reg(k.1)), (Some(Reg::S(l)), Some(Reg::S(h))) if l & 1 == 0 && h == l + 1)
            }
            _ => matches!(
                (self.dword(k.0, false), self.dword(k.1, true)),
                (Some(Dword::Bits(_)), Some(Dword::Bits(_)))
            ),
        }
    }

    /// A wave64 mask whose two dwords were written apart: `s_mov_b32 exec_lo, 0xffff0000`
    /// then `s_mov_b32 exec_hi, 0xffff0000` (the second half of a wave64 scan,
    /// `DepthOfField:CS_TileClassificationNeighborhood3x3`), or one dword rewritten beside a
    /// mask that is still whole. Each dword is a constant or the matching dword of a mask the
    /// pass knows; lanes 0-31 take the low dword's, lanes 32-63 the high one's. Before this the
    /// pair was an opaque atom, which the emitter reads as "the low dword is not zero", so every
    /// lane of both halves ran under `exec_lo = 0xffff0000` and none under `exec_lo = 0`.
    /// A half of EXEC nothing is known of (`s_and_b32 exec_hi, ..`) is an opaque atom of its own.
    fn split_pair(&mut self, k: Key) -> Option<Bool> {
        if !self.p.wave64 || k.0 == k.1 {
            return None;
        }
        // One instruction's own pair, or the program's inputs: nothing to split.
        if self.pair_of(k.0, false) == Some(k) {
            return None;
        }
        let (lo, hi) = (self.dword(k.0, false), self.dword(k.1, true));
        if (lo.is_none() || hi.is_none()) && !self.exec_half(k) {
            return None;
        }
        let (lo, hi) = (lo.unwrap_or_else(|| self.own_bit(k.0)), hi.unwrap_or_else(|| self.own_bit(k.1)));
        if let (Dword::Bits(l), Dword::Bits(h)) = (lo, hi) {
            let v = u64::from(l) | u64::from(h) << 32;
            return Some(match v {
                0 => Bool::FALSE,
                u64::MAX => Bool::TRUE,
                _ => self.b.atom(Atom::Constant(v), 0),
            });
        }
        let half = |d: Dword, shift: u32, b: &mut Bools| match d {
            Dword::Mask(m) => m,
            Dword::Bits(0) => Bool::FALSE,
            Dword::Bits(u32::MAX) => Bool::TRUE,
            Dword::Bits(x) => b.atom(Atom::Constant(u64::from(x) << shift), 0),
        };
        let (l, h) = (half(lo, 0, &mut self.b), half(hi, 32, &mut self.b));
        let upper = self.b.atom(Atom::Constant(0xFFFF_FFFF_0000_0000), 0);
        Some(self.b.ite(upper, h, l))
    }

    /// What one dword of a lane mask says about the lanes of its half: a constant's bits
    /// (`s_mov_b32` of an inline constant or literal), or the mask whose same dword it is.
    fn dword(&mut self, v: Value, high: bool) -> Option<Dword> {
        let v = self.copied(v);
        let p = self.p;
        if let Some(&(b, i)) = self.defs.get(&v) {
            let inst = &p.blocks[b].insts[i];
            if inst.name() == "s_mov_b32"
                && let Fields::Sop { src, .. } = &inst.fields
            {
                return match src.first()? {
                    Operand::Literal(x) => Some(Dword::Bits(*x)),
                    Operand::Const(c @ 128..=208) => {
                        Some(Dword::Bits(if *c <= 192 { u32::from(*c) - 128 } else { (192 - i32::from(*c)) as u32 }))
                    }
                    _ => None,
                };
            }
        }
        let known = |m: &Map<Key, Bool>| m.iter().find(|(key, _)| if high { key.1 == v } else { key.0 == v }).map(|(_, &m)| m);
        if let Some(m) = known(&self.masks).or_else(|| known(&self.other)) {
            return Some(Dword::Mask(m));
        }
        let pair = self.pair_of(v, high)?;
        Some(Dword::Mask(self.mask(pair).0))
    }

    /// A dword read as the lane's own bit, whatever made it.
    fn own_bit(&mut self, v: Value) -> Dword {
        let v = self.copied(v);
        let born = self.born(v);
        Dword::Mask(self.b.atom(Atom::Opaque(v), born))
    }

    /// The value `s_mov_b32` copied into `v`, back to where it was made: `s_mov_b32 exec_lo, s10`
    /// then `s_mov_b32 exec_hi, s11` make EXEC the mask in `s[10:11]`.
    fn copied(&self, mut v: Value) -> Value {
        while let Some(&(b, i)) = self.defs.get(&v)
            && let inst = &self.p.blocks[b].insts[i]
            && inst.name() == "s_mov_b32"
            && let Fields::Sop { src, .. } = &inst.fields
            && let Some(Operand::Scalar { code, .. }) = src.first()
            && let Some(from) = inst.read(Reg::S(*code))
        {
            v = from;
        }
        v
    }

    /// The register pair `v` was made in as its low (or high) dword: by one instruction, by the
    /// joins of one block, or before the program.
    fn pair_of(&self, v: Value, high: bool) -> Option<Key> {
        let made: Vec<(Reg, Value)> = match (self.defs.get(&v), self.phis.get(&v)) {
            (Some(&(b, i)), _) => self.p.blocks[b].insts[i].writes.clone(),
            (_, Some(&(b, _))) => self.p.blocks[b].phis.iter().map(|p| (p.reg, p.value)).collect(),
            _ => self.p.inputs.clone(),
        };
        let code = made.iter().find_map(|w| match w.0 {
            Reg::S(c) if w.1 == v && (c & 1 == 1) == high => Some(c),
            _ => None,
        })?;
        let other = made.iter().find(|w| w.0 == Reg::S(code ^ 1))?.1;
        Some(if high { (other, v) } else { (v, other) })
    }

    /// Whether `k` is EXEC with its two dwords written apart.
    fn exec_half(&self, k: Key) -> bool {
        let wrote = |v: Value, code: u8| {
            self.defs.get(&v).is_some_and(|&(b, i)| self.p.blocks[b].insts[i].write(Reg::S(code)) == Some(v))
        };
        wrote(k.0, EXEC) || wrote(k.1, EXEC + 1)
    }
}

/// One dword of a wave64 lane mask ([`Lanes::dword`]).
#[derive(Clone, Copy)]
enum Dword {
    Bits(u32),
    Mask(Bool),
}

/// A per-lane retry loop ending in VCC = EXEC & !condition, branch if VCC
/// is zero. Only active lanes participate in the retry. This is safe when
/// EXEC is fixed and no scalar result of a retry escapes to the continuation.
/// Whole-wave tests go through wave_execs before reaching this path.
pub(super) fn masked_repeat(p: &Program, latch: usize) -> bool {
    let block = &p.blocks[latch];
    let Exit::Branch { taken: head, not_taken } = block.exit else { return false };
    if head > latch || not_taken <= latch {
        return false;
    }
    let [.., mask, branch] = block.insts.as_slice() else { return false };
    if branch.name() != "s_cbranch_vccz"
        || mask.name() != if p.wave64 { "s_andn2_b64" } else { "s_andn2_b32" }
        || mask.write(Reg::S(VCC)).is_none()
    {
        return false;
    }
    let Fields::Sop { src, .. } = &mask.fields else { return false };
    if !matches!(src.as_slice(), [Operand::Scalar { code: EXEC, .. }, Operand::Scalar { code: VCC, .. }]) {
        return false;
    }

    let mut temporary = HashSet::default();
    for (i, body) in p.blocks[head..=latch].iter().enumerate() {
        if i != latch - head && body.exit.successors().iter().any(|&s| s < head || s > latch) {
            return false;
        }
        for inst in &body.insts {
            let name = inst.name();
            // Only lane-local ALU, reads from the active lanes, ordinary
            // scalar ALU, branches and loads. Unclassified side effects,
            // fixed-lane reads and workgroup rendezvous keep the old plan.
            let safe = match &inst.fields {
                Fields::Sop { .. } => name.starts_with("s_mov_") || name.starts_with("s_add_")
                    || name.starts_with("s_cmp_") || name.starts_with("s_and_") || name.starts_with("s_andn2_"),
                Fields::Sopp { .. } => name.starts_with("s_cbranch_") || name == "s_branch",
                Fields::Smem { .. } => name.starts_with("s_buffer_load") || name.starts_with("s_load"),
                Fields::Valu(v) => v.dpp.is_none() && !matches!(name, "v_writelane_b32" | "v_readlane_b32")
                    && !name.starts_with("v_permlane"),
                _ => false,
            };
            if !safe {
                return false;
            }
            for &(reg, value) in &inst.writes {
                if matches!(reg, Reg::S(126 | 127)) {
                    return false;
                }
                if !matches!(reg, Reg::V(_)) {
                    temporary.insert(value);
                }
            }
        }
        temporary.extend(body.phis.iter().filter(|phi| !matches!(phi.reg, Reg::V(_))).map(|phi| phi.value));
    }
    p.blocks.iter().enumerate().all(|(i, b)| {
        (head..=latch).contains(&i)
            || !(b.insts.iter().flat_map(|x| &x.reads).any(|(_, v)| temporary.contains(v))
                || b.phis.iter().flat_map(|phi| &phi.args).any(|v| temporary.contains(v)))
    })
}
