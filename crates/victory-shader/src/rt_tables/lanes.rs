//! Which lanes a register can differ in, as conditions of the structurised program
//! ([`crate::structure`]): a lane runs a block where its `reach` holds, a vector
//! instruction where its guard does too, and, outside loops, leaves over the edge its
//! branch condition picks. vodka's lane-condition analysis is the model (`emit/sites.rs` `Lanes`, GPL-3.0),
//! run forwards here.
//!
//! An atom is a lane's bit of one value. It says nothing of that value's next definition,
//! so a condition that goes round a loop's back edge forgets the atoms born in the loop,
//! and one that leaves a walk (which the query replaces) forgets the atoms born in walks.
//! Forgetting takes a variable out existentially: the condition holds in at least the
//! lanes it held in before. So a later turn's mask is never assumed to be inside an
//! earlier one's; a read is let through only where the conditions themselves part it.

use std::collections::{HashMap, HashSet};

use crate::ir::{self, Program, Reg, Value};
use crate::structure::{Atom, Bool, Bools, LaneExit, Structured};

/// The value an atom is the lane's bit of.
fn value_of(atom: Atom) -> Option<Value> {
    match atom {
        Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Quad(v) | Atom::Opaque(v) => Some(v),
        Atom::Constant(_) | Atom::WaveNone(_) => None,
    }
}

pub(super) struct Conditions {
    pub st: Structured,
    /// Values defined in any walk's blocks.
    walk: HashSet<Value>,
    /// Per loop header: the values defined in its natural loop.
    loops: HashMap<usize, HashSet<Value>>,
    /// Per block: whether it is in a loop.
    looping: Vec<bool>,
    /// Per block: reverse-postorder index (`usize::MAX`: not reached).
    index: Vec<usize>,
    /// Per block: its mask joins that are atoms, each the atom and what each predecessor
    /// brings (`None`: nothing is known of it).
    joins: Vec<Vec<(Atom, Vec<Option<Bool>>)>>,
    /// Per block: what holds in every lane entering it, walks' atoms forgotten.
    reach: Vec<Bool>,
    preds: Vec<Vec<usize>>,
}

fn defined(p: &Program, b: usize) -> impl Iterator<Item = Value> {
    let block = &p.blocks[b];
    let writes = block.insts.iter().flat_map(|i| i.writes.iter().map(|w| w.1));
    block.phis.iter().map(|ph| ph.value).chain(writes)
}

impl Conditions {
    /// `walks`: the blocks of each walk.
    pub fn new(p: &Program, walks: &[&[bool]]) -> Result<Self, String> {
        let st = crate::structure::structure(p).map_err(|e| format!("lane conditions: {e}"))?;
        let order = ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; p.blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let walk = (0..p.blocks.len())
            .filter(|&b| walks.iter().any(|w| w[b]))
            .flat_map(|b| defined(p, b))
            .collect();
        let mut members: HashMap<usize, HashSet<usize>> = HashMap::new();
        for &q in &order {
            for s in p.blocks[q].exit.successors() {
                if index[s] > index[q] {
                    continue;
                }
                let set = members.entry(s).or_default();
                set.insert(s);
                let mut work = vec![q];
                while let Some(x) = work.pop() {
                    if index[x] != usize::MAX && set.insert(x) {
                        work.extend(p.blocks[x].preds.iter().copied());
                    }
                }
            }
        }
        let mut looping = vec![false; p.blocks.len()];
        for &b in members.values().flatten() {
            looping[b] = true;
        }
        let loops = members
            .into_iter()
            .map(|(h, set)| (h, set.into_iter().flat_map(|b| defined(p, b)).collect()))
            .collect();
        let atoms: HashSet<Atom> = st.bools.atoms().iter().copied().collect();
        let joins = p
            .blocks
            .iter()
            .map(|b| {
                let phis = b.phis.iter().filter(|ph| atoms.contains(&Atom::Phi(ph.value)));
                phis.map(|ph| (Atom::Phi(ph.value), ph.args.iter().map(|a| st.masks.get(a).copied()).collect()))
                    .collect()
            })
            .collect();
        let preds = p.blocks.iter().map(|b| b.preds.clone()).collect();
        let mut c = Self { st, walk, loops, looping, index, joins, preds, reach: Vec::new() };
        let reach = c.st.reach.clone();
        c.reach = reach.into_iter().map(|r| c.without_walks(r)).collect();
        Ok(c)
    }

    pub fn bools(&mut self) -> &mut Bools {
        &mut self.st.bools
    }

    pub fn and(&mut self, a: Bool, b: Bool) -> Bool {
        self.st.bools.and(a, b)
    }

    pub fn or(&mut self, a: Bool, b: Bool) -> Bool {
        self.st.bools.or(a, b)
    }

    /// `a` without `b`.
    pub fn less(&mut self, a: Bool, b: Bool) -> Bool {
        let not = self.st.bools.not(b);
        self.st.bools.and(a, not)
    }

    /// The condition under which a lane runs instruction `i` of block `b`, beyond
    /// reaching it.
    pub fn guard(&self, b: usize, i: usize) -> Bool {
        self.st.guards[b][i].unwrap_or(Bool::TRUE)
    }

    pub fn reach(&self, b: usize) -> Bool {
        self.reach[b]
    }

    pub fn without_walks(&mut self, c: Bool) -> Bool {
        let walk = std::mem::take(&mut self.walk);
        let c = forget(&mut self.st.bools, c, &walk, &mut HashMap::new());
        self.walk = walk;
        c
    }

    /// Over the edge from `q` to `s`, `c` (a lane's condition at `q`'s end) as it holds at
    /// `s`'s start.
    pub fn carry(&mut self, c: Bool, q: usize, s: usize) -> Bool {
        // A branch is the wave's: a lane its own condition would send elsewhere is carried
        // along with its registers, and a later turn may switch it on again. So inside a
        // loop no lane is taken to have left over either edge.
        let when = match self.st.exits[q] {
            LaneExit::Branch { when, taken, not_taken } if taken != not_taken && !self.looping[q] => {
                if s == taken {
                    when
                } else {
                    let b = self.bools();
                    b.not(when)
                }
            }
            _ => Bool::TRUE,
        };
        let when = self.without_walks(when);
        let mut c = self.and(c, when);
        if self.index[s] <= self.index[q] {
            if let Some(inside) = self.loops.get(&s) {
                c = forget(&mut self.st.bools, c, inside, &mut HashMap::new());
            }
        } else {
            c = self.joined(c, q, s);
        }
        // Reaching, too, is the lane's own only outside loops.
        if self.looping[s] {
            return c;
        }
        let reach = self.reach[s];
        self.and(c, reach)
    }
}

impl Conditions {
    /// A mask joined at `s` is, in a lane that comes from `q`, the one `q` brings. Said
    /// only over forward edges: round a back edge the atom is of the turn before.
    fn joined(&mut self, mut c: Bool, q: usize, s: usize) -> Bool {
        let Some(n) = self.preds[s].iter().position(|&p| p == q) else { return c };
        for k in 0..self.joins[s].len() {
            let (atom, m) = (self.joins[s][k].0, self.joins[s][k].1[n]);
            let Some(m) = m else { continue };
            let m = self.without_walks(m);
            let x = self.st.bools.atom(atom, 0);
            let differ = self.st.bools.xor(x, m);
            c = self.less(c, differ);
        }
        c
    }
}

/// `c` with the atoms of the values in `gone` taken out existentially.
fn forget(b: &mut Bools, c: Bool, gone: &HashSet<Value>, memo: &mut HashMap<Bool, Bool>) -> Bool {
    let Some((atom, lo, hi)) = b.node(c) else { return c };
    if let Some(&r) = memo.get(&c) {
        return r;
    }
    let lo = forget(b, lo, gone, memo);
    let hi = forget(b, hi, gone, memo);
    let r = if value_of(atom).is_some_and(|v| gone.contains(&v)) {
        b.or(lo, hi)
    } else {
        // (the atom is known, so where it would be born does not matter)
        let x = b.atom(atom, 0);
        b.ite(x, hi, lo)
    };
    memo.insert(c, r);
    r
}

/// Whether a register is one lane's (a VGPR). A scalar register is the whole wave's: what
/// is wrong in it is carried over every edge whole.
pub(super) fn per_lane(r: Reg) -> bool {
    matches!(r, Reg::V(_))
}
