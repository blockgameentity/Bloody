//! That a commit does not end the walk: what a closest-hit entry needs.
//!
//! [`super::stop`] proves that a commit does end the walk, and failing that proves nothing.
//! Here nothing a commit decides may reach a node test (its operands or its EXEC) or a branch
//! out of the walk. What a commit decides is every value made from the mask of its selects,
//! except the committed t: clipping the ray by it is closest hit itself, so it may pass
//! through float arithmetic, compares against other values that are not constants, and into
//! the node test's extent.
//!
//! Not seen: a walk ended by a condition of the same hit computed apart from the select's
//! mask; and a value a commit left in a lane that sits out a later write of its register,
//! where the commit did not decide that write's EXEC (the compiler reuses the commit's
//! temporaries, and without this every walk reads them as committed).

use std::collections::{HashMap, HashSet};

use super::stop::{Within, within, within_blocks};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};

/// How a value depends on the commits, worst last.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
enum Class {
    #[default]
    Clean,
    /// The committed distance.
    Distance,
    Commit,
}

/// What the commits decide from: the instructions that make the masks of the commit
/// selects, and the values the selects give the committed t.
#[derive(Default)]
pub(super) struct Commits {
    pub masks: HashSet<(usize, usize)>,
    pub distances: HashSet<Value>,
}

struct Taint<'a> {
    classes: HashMap<Value, Class>,
    commits: &'a Commits,
    wave64: bool,
    p: &'a Program,
}

impl Taint<'_> {
    fn class(&self, v: Value) -> Class {
        self.classes.get(&v).copied().unwrap_or_default()
    }

    fn set(&mut self, v: Value, c: Class) -> bool {
        let raised = c > self.class(v);
        if raised {
            self.classes.insert(v, c);
        }
        raised
    }

    /// The worst of what `inst` reads. The old value of a register it writes counts only
    /// where the commit decides which lanes keep it.
    fn read_class(&self, inst: &Inst) -> Class {
        let exec = inst.read(Reg::S(EXEC)).map_or(Class::Clean, |v| self.class(v));
        let (own, implicit) = inst.reads.split_at(inst.src_reads);
        let kept = |r: &&(Reg, Value)| exec == Class::Commit || inst.write(r.0).is_none();
        let reads = own.iter().chain(implicit.iter().filter(kept));
        reads.map(|r| self.class(r.1)).max().unwrap_or_default()
    }

    /// The classes of what `inst` writes; `sets` are the mask containments before it.
    fn transfer(&mut self, sets: &Within, place: (usize, usize)) -> bool {
        let p = self.p;
        let inst = &p.blocks[place.0].insts[place.1];
        let name = inst.name();
        let read = self.read_class(inst);
        let mut changed = false;
        let saveexec = name.contains("saveexec");
        if self.commits.masks.contains(&place) {
            for &(r, v) in &inst.writes {
                // (what a `saveexec` saves is the EXEC before)
                let saved = saveexec && !matches!(r, Reg::Scc) && !is_exec(self.wave64, r);
                let old = inst.read(Reg::S(EXEC)).map_or(Class::Clean, |v| self.class(v));
                changed |= self.set(v, if saved { old } else { Class::Commit });
            }
            return changed;
        }
        let result = if name.starts_with("image_") {
            Class::Clean
        } else if name.starts_with("v_cmp") && read == Class::Distance {
            // (clipping compares it with another value of the walk)
            let constant = matches!(&inst.fields, Fields::Valu(v)
                if v.src.iter().any(|o| matches!(o, Operand::Const(_) | Operand::Literal(_))));
            if name.ends_with("_f32") && !constant { Class::Clean } else { Class::Commit }
        } else if let Some(c) = self.restored(sets, inst) {
            c
        } else if read == Class::Distance && !keeps_distance(name) {
            Class::Commit
        } else {
            read
        };
        for &(r, v) in &inst.writes {
            let c = if self.commits.distances.contains(&v) {
                Class::Distance
            } else if saveexec && !matches!(r, Reg::Scc) && !is_exec(self.wave64, r) {
                // (the saved EXEC is the one before)
                let old = inst.read(Reg::S(EXEC));
                old.map_or(Class::Clean, |v| self.class(v))
            } else {
                result
            };
            changed |= self.set(v, c);
        }
        changed
    }

    /// `s_or` of a mask with one that holds it gives the holding one: how EXEC is restored.
    fn restored(&self, sets: &Within, inst: &Inst) -> Option<Class> {
        if inst.name() != if self.wave64 { "s_or_b64" } else { "s_or_b32" } {
            return None;
        }
        let Fields::Sop { src, .. } = &inst.fields else { return None };
        let code = |k: usize| match src.get(k) {
            Some(&Operand::Scalar { code, .. }) => Some(code),
            _ => None,
        };
        let (a, b) = (code(0)?, code(1)?);
        let holds = |x: u8, y: u8| sets.get(&x).is_some_and(|up| up.contains(&y));
        let whole = if holds(a, b) {
            b
        } else if holds(b, a) {
            a
        } else {
            return None;
        };
        inst.read(Reg::S(whole)).map(|v| self.class(v))
    }
}

fn is_exec(wave64: bool, r: Reg) -> bool {
    r == Reg::S(EXEC) || wave64 && r == Reg::S(EXEC + 1)
}

/// Whether `name` hands a distance on as a distance.
fn keeps_distance(name: &str) -> bool {
    name.ends_with("_f32")
        || ["v_mov_b32", "v_cndmask_b32", "v_readlane_b32", "v_writelane_b32", "s_mov_b32"].contains(&name)
}

/// Whether nothing the commits decide can end the walk: `Err` says what they reach.
pub(super) fn independent(p: &Program, w: &[bool], e: usize, commits: &Commits) -> Result<(), String> {
    if commits.masks.is_empty() || commits.masks.iter().any(|c| c.0 >= p.blocks.len()) {
        return Err("no commit mask to follow".into());
    }
    let mut taint = Taint {
        classes: HashMap::new(),
        commits,
        wave64: p.wave64,
        p,
    };
    let entries = within_blocks(p, w, e);
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().filter(|&&b| w[b]) {
            let block = &p.blocks[b];
            for phi in &block.phis {
                let args = block.preds.iter().zip(&phi.args).filter(|(q, _)| w[**q]);
                let c = args.map(|(_, &a)| taint.class(a)).max().unwrap_or_default();
                changed |= taint.set(phi.value, c);
            }
            let mut sets = entries[b].clone().unwrap_or_default();
            for (i, inst) in block.insts.iter().enumerate() {
                changed |= taint.transfer(&sets, (b, i));
                within(p.wave64, &mut sets, inst);
            }
        }
    }
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        let commit = |inst: &Inst| {
            inst.reads[..inst.src_reads].iter().any(|r| taint.class(r.1) == Class::Commit)
                || inst.reads[inst.src_reads..].iter().any(|r| is_exec(p.wave64, r.0) && taint.class(r.1) == Class::Commit)
        };
        if let Some(test) = block.insts.iter().find(|i| i.name().starts_with("image_bvh") && commit(i)) {
            return Err(format!("a commit reaches the node test at {:#x}", test.machine.offset));
        }
        let leaves = block.exit.successors().iter().any(|&s| !w[s]);
        if let Some(branch) = p.blocks[b].insts.last().filter(|i| i.name().starts_with("s_cbranch") && leaves)
            && commit(branch)
        {
            return Err(format!("a commit decides the branch out of the walk at {:#x}", branch.machine.offset));
        }
    }
    Ok(())
}
