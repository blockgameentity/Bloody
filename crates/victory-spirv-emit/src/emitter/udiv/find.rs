//! Finding AMD's `n / d` and `n % d` expansion in the IR, and proving it can
//! be replaced.
//!
//! The matcher works backwards from the sequence's last `v_cndmask_b32`
//! through the values' definitions, so the interleaving a scheduler makes of
//! two divisions does not matter. It accepts exactly the shape LLVM's
//! `expandDivRem32` emits (reciprocal estimate, one Newton step, the
//! multiply-high quotient, two corrections) and nothing near it.

use std::collections::{BTreeSet, HashMap, HashSet};

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{EXEC, Program, Reg, Value};
use victory_shader::structure::Structured;

use super::decode::{Arg, Kind, Node, decode};

pub(super) type Pos = (usize, usize);

/// The estimate's scale: `0x4f7ffffe` = 2^32 - 512 as an `f32`.
const SCALE: u32 = 0x4f7f_fffe;

#[derive(Clone, Copy, Debug)]
pub(super) struct Out {
    pub(super) pos: Pos,
    pub(super) reg: Reg,
}

/// One divide: the quotient and/or remainder of `n / d`.
#[derive(Clone, Debug)]
pub(super) struct Core {
    pub(super) n: Arg,
    pub(super) d: Arg,
    /// The `v_mul_hi_u32 q0, n, e` instruction: where the division is made.
    pub(super) at: Pos,
    pub(super) set: BTreeSet<Pos>,
    pub(super) q: Option<Out>,
    pub(super) r: Option<Out>,
    /// The estimate went through `v_readfirstlane_b32`.
    pub(super) uniform: bool,
    /// Instructions of the set that stay (their values are read elsewhere).
    pub(super) keep: BTreeSet<Pos>,
}

pub(super) struct Index<'a> {
    pub ir: &'a Program,
    nodes: Vec<Vec<Option<Node>>>,
    defs: HashMap<Value, Pos>,
}

impl<'a> Index<'a> {
    pub(super) fn new(ir: &'a Program) -> Self {
        let mut defs = HashMap::new();
        let nodes = ir
            .blocks
            .iter()
            .enumerate()
            .map(|(b, block)| {
                block
                    .insts
                    .iter()
                    .enumerate()
                    .map(|(i, inst)| {
                        for (_, v) in &inst.writes {
                            defs.insert(*v, (b, i));
                        }
                        decode(inst)
                    })
                    .collect()
            })
            .collect();
        Index { ir, nodes, defs }
    }

    fn node(&self, blk: usize, a: Arg) -> Option<(&Node, Pos)> {
        let Arg::Val(_, v) = a else { return None };
        let pos = *self.defs.get(&v)?;
        if pos.0 != blk {
            return None;
        }
        let n = self.nodes[pos.0][pos.1].as_ref()?;
        n.out.iter().any(|o| o.1 == v).then_some((n, pos))
    }

    /// The compare that made `mask` (exactly, register for register).
    fn compare(&self, blk: usize, mask: &[(Reg, Value)]) -> Option<(&Node, Pos)> {
        let (_, v) = *mask.first()?;
        let pos = *self.defs.get(&v)?;
        let n = self.nodes[pos.0][pos.1].as_ref()?;
        (pos.0 == blk && n.kind == Kind::Ge && n.out == mask).then_some((n, pos))
    }

    fn of(&self, blk: usize, a: Arg, kind: Kind) -> Option<(&Node, Pos)> {
        self.node(blk, a).filter(|(n, _)| n.kind == kind)
    }

    /// `x + 1` (either order, or `x - -1`).
    fn plus_one(&self, blk: usize, a: Arg, of: Arg) -> Option<Pos> {
        let (n, p) = self.node(blk, a)?;
        let ok = match n.kind {
            Kind::Add => (n.a == of && n.b == Arg::Imm(1)) || (n.b == of && n.a == Arg::Imm(1)),
            Kind::Sub => n.a == of && n.b == Arg::Imm(u32::MAX),
            _ => false,
        };
        ok.then_some(p)
    }

    /// `e + mulhi(e, (0 - d) * e)` with `e` the scaled reciprocal estimate.
    fn newton(&self, blk: usize, e2: Arg, d: Arg, set: &mut BTreeSet<Pos>, uniform: &mut bool) -> Option<()> {
        let (add, p) = self.of(blk, e2, Kind::Add)?;
        for (e, h) in [(add.a, add.b), (add.b, add.a)] {
            let mut s = BTreeSet::from([p]);
            let Some((hi, hp)) = self.of(blk, h, Kind::MulHi) else { continue };
            let Some(m) = (if hi.a == e { Some(hi.b) } else if hi.b == e { Some(hi.a) } else { None }) else {
                continue;
            };
            s.insert(hp);
            let Some((lo, lp)) = self.of(blk, m, Kind::MulLo) else { continue };
            let Some(nd) = (if lo.a == e { Some(lo.b) } else if lo.b == e { Some(lo.a) } else { None }) else {
                continue;
            };
            s.insert(lp);
            let Some((neg, np)) = self.node(blk, nd) else { continue };
            let negated = match neg.kind {
                Kind::Sub => match neg.a {
                    Arg::Imm(0) => neg.b == d,
                    // `c - x` with `d = x - c` (a folded constant): `-d`.
                    Arg::Imm(c) => self.any_node(d).is_some_and(|dn| {
                        let k = Arg::Imm(0u32.wrapping_sub(c));
                        dn.kind == Kind::Add && ((dn.a == neg.b && dn.b == k) || (dn.b == neg.b && dn.a == k))
                    }),
                    _ => false,
                },
                // `~x` with `d = x + 1`, how the compiler writes `-d` when it
                // also has `d - 1` at hand.
                Kind::Not => self.any_node(d).is_some_and(|dn| {
                    dn.kind == Kind::Add
                        && ((dn.a == neg.a && dn.b == Arg::Imm(1)) || (dn.b == neg.a && dn.a == Arg::Imm(1)))
                }),
                _ => false,
            };
            if !negated {
                continue;
            }
            s.insert(np);
            // The estimate: cvt_u32(scale * rcp(cvt_f32(d))), maybe made uniform.
            let (mut c, mut rfl) = (e, false);
            let mut chain = Vec::new();
            if let Some((r, rp)) = self.of(blk, c, Kind::Rfl) {
                chain.push(rp);
                c = r.a;
                rfl = true;
            }
            let Some((cu, cp)) = self.of(blk, c, Kind::CvtU) else { continue };
            chain.push(cp);
            let Some((mul, mp)) = self.of(blk, cu.a, Kind::MulF) else { continue };
            chain.push(mp);
            let r = if mul.a == Arg::Imm(SCALE) {
                mul.b
            } else if mul.b == Arg::Imm(SCALE) {
                mul.a
            } else {
                continue;
            };
            let Some((rc, rp)) = self.of(blk, r, Kind::Rcp) else { continue };
            chain.push(rp);
            let Some((cf, fp)) = self.of(blk, rc.a, Kind::CvtF) else { continue };
            chain.push(fp);
            if cf.a != d || (cf.byte && self.bound(d, 4).is_none_or(|m| m > 255)) {
                continue;
            }
            // A uniform estimate is only right for a divisor every lane shares.
            if rfl && !matches!(d, Arg::Val(Reg::S(_), _) | Arg::Imm(_)) {
                continue;
            }
            s.extend(chain);
            set.extend(s);
            *uniform = rfl;
            return Some(());
        }
        None
    }

    /// `r1 = c1 ? r0 - d : r0` and `c1 = (r0 >= d)`; with `q1`, also the
    /// quotient's half. Returns `(n, q0 instruction, r0)` once `n - q0*d` and
    /// the estimate chain check out.
    fn trunk(&self, blk: usize, r1: Arg, d: Arg, q1: Option<Arg>, core: &mut Core) -> Option<()> {
        let (r1n, r1p) = self.of(blk, r1, Kind::Sel)?;
        let (c1, c1p) = self.compare(blk, &r1n.mask)?;
        let r0 = r1n.a;
        if c1.a != r0 || c1.b != d {
            return None;
        }
        let (m, mp) = self.of(blk, r1n.b, Kind::Sub)?;
        if m.a != r0 || m.b != d {
            return None;
        }
        core.set.extend([r1p, c1p, mp]);
        let (r0n, r0p) = self.of(blk, r0, Kind::Sub)?;
        let (t, tp) = self.of(blk, r0n.b, Kind::MulLo)?;
        let q0 = if t.b == d { t.a } else if t.a == d { t.b } else { return None };
        let (q0n, q0p) = self.of(blk, q0, Kind::MulHi)?;
        core.set.extend([r0p, tp, q0p]);
        if let Some(q1) = q1 {
            let (q1n, q1p) = self.of(blk, q1, Kind::Sel)?;
            if q1n.a != q0 {
                return None;
            }
            // The same compare, made again when the scalar unit's subtract
            // overwrote SCC in between.
            let (cq, cqp) = self.compare(blk, &q1n.mask)?;
            if cq.a != r0 || cq.b != d {
                return None;
            }
            let ip = self.plus_one(blk, q1n.b, q0)?;
            core.set.extend([q1p, ip, cqp]);
        }
        let n = r0n.a;
        for (x, e2) in [(q0n.a, q0n.b), (q0n.b, q0n.a)] {
            if x != n {
                continue;
            }
            let mut s = core.set.clone();
            let mut uniform = false;
            if self.newton(blk, e2, d, &mut s, &mut uniform).is_some() {
                core.set = s;
                core.n = n;
                core.d = d;
                core.at = q0p;
                core.uniform = uniform;
                return Some(());
            }
        }
        None
    }

    /// The core a final `v_cndmask_b32` ends, if it ends one.
    fn core_of(&self, pos: Pos) -> Option<Core> {
        let blk = pos.0;
        let sel = self.nodes[pos.0][pos.1].as_ref().filter(|n| n.kind == Kind::Sel)?;
        let (c2, c2p) = self.compare(blk, &sel.mask)?;
        let (r1, d) = (c2.a, c2.b);
        let out = Out { pos, reg: sel.out[0].0 };
        let mut core = Core {
            n: d,
            d,
            at: pos,
            set: BTreeSet::from([pos, c2p]),
            q: None,
            r: None,
            uniform: false,
            keep: BTreeSet::new(),
        };
        // Remainder: `r2 = c2 ? r1 - d : r1`.
        if sel.a == r1
            && let Some((m, mp)) = self.of(blk, sel.b, Kind::Sub)
            && m.a == r1
            && m.b == d
        {
            core.set.insert(mp);
            core.r = Some(out);
            self.trunk(blk, r1, d, None, &mut core)?;
            return Some(core);
        }
        // Quotient: `q2 = c2 ? q1 + 1 : q1`.
        let ip = self.plus_one(blk, sel.b, sel.a)?;
        core.set.insert(ip);
        core.q = Some(out);
        self.trunk(blk, r1, d, Some(sel.a), &mut core)?;
        Some(core)
    }

    /// Every divide in the program, merged by where it is made.
    pub fn cores(&self) -> Vec<Core> {
        let mut by: HashMap<Pos, Core> = HashMap::new();
        for (b, block) in self.ir.blocks.iter().enumerate() {
            for i in 0..block.insts.len() {
                let Some(c) = self.core_of((b, i)) else { continue };
                match by.get_mut(&c.at) {
                    Some(m) if m.n == c.n && m.d == c.d => {
                        m.set.extend(c.set);
                        m.q = m.q.or(c.q);
                        m.r = m.r.or(c.r);
                    }
                    Some(_) => {}
                    None => {
                        by.insert(c.at, c);
                    }
                }
            }
        }
        let mut v: Vec<Core> = by.into_values().collect();
        v.sort_by_key(|c| c.at);
        v
    }
}

/// Which cores can be replaced: every value the sequence makes and does not
/// hand on must be unread outside it.
///
/// A value counts as read by an instruction that names it as a source, and
/// through a phi by whatever reads the phi's result. It does *not* count as
/// read by a later write of the same register that merely keeps the old
/// contents of the lanes it leaves alone (the IR lists that old value as a
/// read of every vector write): the compiler that made this code allocates
/// registers by liveness, so a register's dead contents are never data. Ops
/// that really consume their destination (`v_mac`, `v_writelane`, 16-bit
/// halves, `sdwa` preserve...) are excluded by [`implicit_old`].
///
/// `st` supplies the lane guards, which the outputs must share with the
/// divide; without it (a census) they are assumed equal.
pub(super) fn replaceable(ir: &Program, st: Option<&Structured>) -> Vec<Core> {
    let ix = Index::new(ir);
    let mut cores: Vec<Core> = ix.cores().into_iter().filter(|c| shape_ok(ir, c)).collect();
    let guard = |p: Pos| st.and_then(|s| s.guards.get(p.0)?.get(p.1).copied().flatten());
    // Reads of each value: the instruction, or the phi it feeds.
    let mut uses: HashMap<Value, Vec<(Pos, Reg)>> = HashMap::new();
    let mut phis: HashMap<Value, Vec<Value>> = HashMap::new();
    for (b, block) in ir.blocks.iter().enumerate() {
        for phi in &block.phis {
            for a in &phi.args {
                phis.entry(*a).or_default().push(phi.value);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for (r, v) in &inst.reads {
                uses.entry(*v).or_default().push(((b, i), *r));
            }
        }
    }
    let read_outside = |v: Value, all: &BTreeSet<Pos>| -> Option<Pos> {
        let mut seen = HashSet::new();
        let mut todo = vec![v];
        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            for &(u, r) in uses.get(&v).map(|u| u.as_slice()).unwrap_or(&[]) {
                if !all.contains(&u) && !implicit_old(ir, u, r) {
                    return Some(u);
                }
            }
            todo.extend(phis.get(&v).into_iter().flatten().copied());
        }
        None
    };
    let is_out = |c: &Core, p: Pos| [c.q, c.r].iter().flatten().any(|o| o.pos == p);
    loop {
        // What no longer runs: every core's set but the instructions it keeps.
        let gone: BTreeSet<Pos> = cores
            .iter()
            .flat_map(|c| c.set.iter().copied().filter(|p| !c.keep.contains(p)))
            .collect();
        let mut changed = false;
        for c in cores.iter_mut() {
            let mut add = Vec::new();
            for &p in c.set.iter().filter(|p| !c.keep.contains(p) && !is_out(c, **p)) {
                for &(_, v) in &ir.blocks[p.0].insts[p.1].writes {
                    if read_outside(v, &gone).is_some() {
                        add.push(p);
                    }
                }
            }
            // An instruction that stays needs what it reads.
            let mut todo = add;
            while let Some(p) = todo.pop() {
                if !c.keep.insert(p) {
                    continue;
                }
                changed = true;
                for &(_, v) in &ir.blocks[p.0].insts[p.1].reads {
                    if let Some(&q) = ix.def_of(v)
                        && c.set.contains(&q)
                        && !([c.q, c.r].iter().flatten().any(|o| o.pos == q))
                    {
                        todo.push(q);
                    }
                }
            }
        }
        // A divide that keeps most of its sequence gains nothing.
        let before = cores.len();
        cores.retain(|c| (c.set.len() - c.keep.len()) * 2 >= c.set.len());
        if cores.len() == before && !changed {
            break;
        }
    }
    cores
        .into_iter()
        .filter(|c| {
            let exec_end = exec_write_after(ir, c);
            let last = c.set.iter().map(|p| p.1).max().unwrap_or(0);
            last < exec_end && [c.q, c.r].iter().flatten().all(|o| guard(o.pos) == guard(c.at))
        })
        .collect()
}

/// The first write to EXEC at or after the core's first instruction, or the
/// block's length.
fn exec_write_after(ir: &Program, c: &Core) -> usize {
    let blk = c.at.0;
    let first = c.set.iter().map(|p| p.1).min().unwrap_or(0);
    let insts = &ir.blocks[blk].insts;
    (first..insts.len())
        .find(|&i| insts[i].writes.iter().any(|(r, _)| matches!(r, Reg::S(x) if *x == EXEC || *x == EXEC + 1)))
        .unwrap_or(insts.len())
}

/// Whether `inst` reads `reg` only as the old value of its own destination:
/// a plain VALU write that keeps a lane's content when the lane is off.
fn implicit_old(ir: &Program, at: Pos, reg: Reg) -> bool {
    let inst = &ir.blocks[at.0].insts[at.1];
    let Reg::V(k) = reg else { return false };
    let Fields::Valu(v) = &inst.fields else { return false };
    let name = inst.name();
    const TIED: [&str; 11] = ["mac", "writelane", "dot", "permlane", "swap", "movrel", "interp", "16", "sad", "msad", "qsad"];
    if TIED.iter().any(|t| name.contains(t)) || v.sdwa.is_some() || v.opsel != 0 || v.dpp.is_some() {
        return false;
    }
    if inst.write(reg).is_none() {
        return false;
    }
    !v.src.iter().any(|op| match *op {
        Operand::Vector { reg, dwords } => (reg..reg.saturating_add(dwords)).contains(&k),
        _ => false,
    })
}

/// Only plain single-dword vector outputs, written alone, and the divide made
/// before they are.
fn shape_ok(ir: &Program, c: &Core) -> bool {
    [c.q, c.r].iter().flatten().all(|o| {
        o.pos.1 > c.at.1
            && matches!(o.reg, Reg::V(_) | Reg::S(_))
            && ir.blocks[o.pos.0].insts[o.pos.1].writes.len() == 1
    })
}

impl Index<'_> {
    /// Estimates `cvt_u32(scale * rcp(cvt_f32(x)))`: where a divide starts,
    /// as `(block, instruction, divisor)`.
    pub(super) fn estimates(&self) -> Vec<(Pos, Arg)> {
        let mut out = Vec::new();
        for (b, block) in self.nodes.iter().enumerate() {
            for (i, n) in block.iter().enumerate() {
                let Some(n) = n else { continue };
                if n.kind != Kind::MulF {
                    continue;
                }
                let r = if n.a == Arg::Imm(SCALE) { n.b } else if n.b == Arg::Imm(SCALE) { n.a } else { continue };
                let Some((rc, _)) = self.of(b, r, Kind::Rcp) else { continue };
                let Some((cf, _)) = self.of(b, rc.a, Kind::CvtF) else { continue };
                out.push(((b, i), cf.a));
            }
        }
        out
    }
}

#[allow(dead_code)] fn why() -> bool {
    std::env::var_os("VICTORY_UDIV_WHY").is_some()
}

impl Index<'_> {
    /// The node that made a value, wherever it is.
    pub(super) fn def_of(&self, v: Value) -> Option<&Pos> {
        self.defs.get(&v)
    }

    fn any_node(&self, a: Arg) -> Option<&Node> {
        let Arg::Val(_, v) = a else { return None };
        let pos = *self.defs.get(&v)?;
        self.nodes[pos.0][pos.1].as_ref().filter(|n| n.out.iter().any(|o| o.1 == v))
    }

    /// An upper bound of a value, from the few ways a small number is made
    /// (`and` with a constant, a bit-field extract, a shift, a sum of those).
    /// `v_cvt_f32_ubyte0` is a `v_cvt_f32_u32` only below 256.
    fn bound(&self, a: Arg, depth: u32) -> Option<u64> {
        let v = match a {
            Arg::Imm(k) => return Some(u64::from(k)),
            Arg::Val(_, v) => v,
        };
        if depth == 0 {
            return None;
        }
        let (b, i) = *self.defs.get(&v)?;
        let inst = &self.ir.blocks[b].insts[i];
        let src: Vec<Arg> = match &inst.fields {
            Fields::Sop { src, imm: None, .. } => src.iter().map(|o| super::decode::arg(inst, *o)).collect::<Option<_>>()?,
            Fields::Valu(vv) if vv.sdwa.is_none() && vv.dpp.is_none() => {
                vv.src.iter().map(|o| super::decode::arg(inst, *o)).collect::<Option<_>>()?
            }
            _ => return None,
        };
        let sub = |k: usize| self.bound(*src.get(k)?, depth - 1);
        match inst.name() {
            "s_mov_b32" | "v_mov_b32" => sub(0),
            "s_and_b32" | "v_and_b32" => match (sub(0), sub(1)) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (x, y) => x.or(y),
            },
            "s_min_u32" | "v_min_u32" => match (sub(0), sub(1)) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (x, y) => x.or(y),
            },
            "s_add_i32" | "s_add_u32" | "v_add_nc_u32" => Some(sub(0)? + sub(1)?).filter(|s| *s <= u64::from(u32::MAX)),
            "s_bfe_u32" => match src.get(1)? {
                Arg::Imm(l) => Some((1u64 << ((l >> 16) & 0x7f).min(32)) - 1),
                _ => None,
            },
            "s_lshr_b32" => match src.get(1)? {
                Arg::Imm(s) => Some(u64::from(u32::MAX >> (s & 31))),
                _ => None,
            },
            "v_lshrrev_b32" => match src.first()? {
                Arg::Imm(s) => Some(u64::from(u32::MAX >> (s & 31))),
                _ => None,
            },
            _ => None,
        }
    }
}

impl Index<'_> {
    /// The mnemonic of the instruction that made a value ("" for a constant
    /// or a value from outside the program).
    pub(super) fn name_of(&self, a: Arg) -> &'static str {
        match a {
            Arg::Val(_, v) => self.defs.get(&v).map_or("", |p| self.ir.blocks[p.0].insts[p.1].name()),
            Arg::Imm(_) => "",
        }
    }

    /// Instructions carrying a literal operand `lit`.
    pub(super) fn literals(&self, lit: u32) -> usize {
        self.ir
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| match &i.fields {
                Fields::Valu(v) => v.src.contains(&Operand::Literal(lit)),
                _ => false,
            })
            .count()
    }
}
