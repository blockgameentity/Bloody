//! What `VICTORY_RESOLVE_BATCH=all` may move past a write, for [`super::resolve_batch`].
//!
//! A helper reads three kinds of memory:
//!
//! - **root slots** (the parameter slice) and the **guard's words**: our own allocations. No range of the guard names them, so no
//!   store of a program, each checked against it, reaches them. A call that reads nothing else moves freely.
//! - a **view record**: title memory, in the table a root parameter points to. A store can reach it like any other address.
//! - **data** (a typed load): title memory.
//!
//! The last two stay on their side of every instruction that may write memory or order it ([`Fences`]): an atomic, a barrier, an
//! image write, a store but to the invocation's own variables, a call of a function with one. Between two of those an earlier read
//! gives what the later one may give: another invocation's write that nothing orders may be seen or not in both places.
//!
//! One more proof lets a record past them. The console loads a descriptor with `s_load_*`, mostly at the program's start; our
//! emitter reads the record where it is used, often after a store. [`Native`] finds the table offsets the console never loads after a
//! write, atomic, barrier or cache invalidation of its own: to read those before every write is what the console does. An offset
//! it does load after one, or that is not known, keeps its place.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use victory_shader::gfx10::{Fields, NULL, Operand};
use victory_shader::ir::{Inst as NativeInst, Program, Value};
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::guard_spv::{FnCfg, Inst, OP_EXT_INST, OP_FUNCTION, def_id, find_functions, ops_of};

const OP_LOAD: u32 = Op::Load as u32;
const OP_STORE: u32 = Op::Store as u32;
const OP_CALL: u32 = Op::FunctionCall as u32;
const OP_IMAGE_READ: u32 = Op::ImageRead as u32;
const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_VARIABLE: u32 = Op::Variable as u32;
/// `Modf` and `Frexp` of `GLSL.std.450` write through a pointer.
const GLSL_WRITES: [u32; 2] = [35, 51];

/// Memory no helper reads: a store there passes nothing.
fn own(class: u32) -> bool {
    [StorageClass::Function, StorageClass::Private, StorageClass::Output, StorageClass::Workgroup]
        .iter()
        .any(|&c| c as u32 == class)
}

/// Where `main` may write memory or order it, by block.
pub(super) struct Fences {
    blocks: Vec<Vec<usize>>,
    preds: Vec<Vec<usize>>,
}

impl Fences {
    /// None at all: the module writes nothing.
    pub(super) fn none() -> Fences {
        Fences { blocks: Vec::new(), preds: Vec::new() }
    }

    /// Those of `main`, the function `fs..fe`; places count from `fs`.
    pub(super) fn of(w: &[u32], insts: &[Inst], (fs, fe): (usize, usize), cfg: &FnCfg, glsl: u32) -> Fences {
        let (mut classes, mut pointers): (HashMap<u32, u32>, HashMap<u32, u32>) = Default::default();
        for &i in insts {
            let o = ops_of(w, i);
            if i.op == OP_TYPE_POINTER {
                classes.insert(o[0], o[1]);
            } else if let (Some(id), Some(&c)) = (def_id(w, i), o.first().and_then(|ty| classes.get(ty))) {
                pointers.insert(id, c);
            }
        }
        let fence = |i: Inst, writers: &HashSet<u32>| {
            let o = ops_of(w, i);
            match i.op {
                OP_LOAD | OP_VARIABLE | OP_IMAGE_READ => false,
                OP_STORE => !pointers.get(&o[0]).is_some_and(|&c| own(c)),
                OP_CALL => writers.contains(&o[2]),
                OP_EXT_INST => o[2] != glsl || GLSL_WRITES.contains(&o[3]),
                op => !super::read_load_cse::harmless(op),
            }
        };
        // Functions with one, or a call of one.
        let mut writers = HashSet::new();
        let functions = find_functions(insts);
        loop {
            let before = writers.len();
            for &(s, e) in &functions {
                debug_assert_eq!(insts[s].op, OP_FUNCTION);
                if insts[s + 1..e].iter().any(|&i| fence(i, &writers)) {
                    writers.insert(ops_of(w, insts[s])[1]);
                }
            }
            if writers.len() == before {
                break;
            }
        }
        if !writers.contains(&ops_of(w, insts[fs])[1]) {
            return Fences::none();
        }
        debug_assert!(fe <= insts.len());
        let blocks = cfg.blocks.iter().map(|&(_, from, to)| {
            (from..to).filter(|&k| fence(insts[k], &writers)).map(|k| k - fs).collect()
        });
        let mut preds = vec![Vec::new(); cfg.blocks.len()];
        for (from, to) in cfg.succs.iter().enumerate().flat_map(|(b, s)| s.iter().map(move |&t| (b, t))) {
            preds[to].push(from);
        }
        Fences { blocks: blocks.collect(), preds }
    }

    /// Whether some way from the instruction at `a` (block `x`) to the one at `b` (block `y`) that does not pass `a` again has a
    /// fence. `a` runs before `b` on every way.
    pub(super) fn between(&self, (a, x): (usize, usize), (b, y): (usize, usize)) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let some = |block: usize, r: Range<usize>| self.blocks[block].iter().any(|k| r.contains(k));
        if x == y && a <= b {
            return some(x, a..b);
        }
        if some(x, a..usize::MAX) || some(y, 0..b) {
            return true;
        }
        let (mut seen, mut left) = (HashSet::new(), self.preds[y].clone());
        while let Some(p) = left.pop() {
            if p == x || !seen.insert(p) {
                continue;
            }
            // `y` met again is in a loop without `a`: all of it lies on the way.
            if !self.blocks[p].is_empty() {
                return true;
            }
            left.extend(&self.preds[p]);
        }
        false
    }
}

/// What the console's program says about the order of its table reads.
pub(super) struct Native {
    /// Byte ranges of tables it loads after a write; `None`: it may load any.
    late: Option<Vec<Range<u32>>>,
    /// It invalidates the scalar cache or loads past it, so reads of one address may differ with no write of its own between.
    pub(super) rereads: bool,
}

/// Where the address of a scalar load comes from.
#[derive(Clone, Copy, PartialEq)]
enum From {
    /// A register the program starts with.
    Root,
    /// Memory: a pointer the table holds, not the table.
    Memory,
    Computed,
}

fn scalar_load(i: &NativeInst) -> bool {
    i.name().starts_with("s_load")
}

fn invalidates(i: &NativeInst) -> bool {
    i.name().starts_with("s_dcache_inv")
}

/// Writes memory other than the workgroup's own.
fn writes(i: &NativeInst) -> bool {
    let name = i.name();
    let shared = matches!(i.fields, Fields::Ds { gds: false, .. });
    !shared && (name.contains("store") || name.contains("atomic") || matches!(i.fields, Fields::Ds { .. }))
}

impl Native {
    pub(super) fn of(program: &Program) -> Native {
        let all = || program.blocks.iter().flat_map(|b| &b.insts);
        let stores = all().any(writes);
        let fence = |i: &NativeInst| writes(i) || invalidates(i) || stores && i.name() == "s_barrier";
        let past_cache = |i: &NativeInst| matches!(&i.fields, Fields::Smem { cache, .. } if cache.glc || cache.slc || cache.dlc);
        let rereads = all().any(|i| invalidates(i) || past_cache(i));

        // Blocks some way into which passes a fence.
        let mut after = vec![false; program.blocks.len()];
        let mut left: Vec<usize> = (0..after.len()).filter(|&b| program.blocks[b].insts.iter().any(fence)).collect();
        while let Some(b) = left.pop() {
            for s in program.blocks[b].exit.successors() {
                if !std::mem::replace(&mut after[s], true) {
                    left.push(s);
                }
            }
        }
        let mut made: HashMap<Value, &NativeInst> = HashMap::new();
        for i in all() {
            made.extend(i.writes.iter().map(|w| (w.1, i)));
        }
        let inputs: HashSet<Value> = program.inputs.iter().map(|i| i.1).collect();
        let origin = |mut v: Value| loop {
            if inputs.contains(&v) {
                return From::Root;
            }
            match made.get(&v) {
                Some(i) if matches!(i.fields, Fields::Smem { .. }) => return From::Memory,
                Some(i) if i.name() == "s_mov_b32" && i.reads.len() == 1 => v = i.reads[0].1,
                _ => return From::Computed,
            }
        };
        let mut late = Some(Vec::new());
        for (b, block) in program.blocks.iter().enumerate() {
            let mut past = after[b];
            for i in &block.insts {
                past |= fence(i);
                let Fields::Smem { offset, soffset, .. } = &i.fields else { continue };
                if !scalar_load(i) || !past && !past_cache(i) {
                    continue;
                }
                // The address's low dword is read first.
                let from = i.reads.first().map_or(From::Computed, |r| origin(r.1));
                match (from, u32::try_from(*offset)) {
                    (From::Memory, _) => {}
                    (From::Root, Ok(at)) if matches!(soffset, Operand::Scalar { code: NULL, .. }) => {
                        if let Some(l) = &mut late {
                            l.push(at..at.saturating_add(4 * i.writes.len() as u32));
                        }
                    }
                    _ => late = None,
                }
            }
        }
        Native { late, rereads }
    }

    /// Whether the console reads the record at `offset` of its table before every write it makes, if at all.
    pub(super) fn early(&self, offset: u32) -> bool {
        let end = offset.saturating_add(32);
        self.late.as_ref().is_some_and(|l| l.iter().all(|r| r.end <= offset || end <= r.start))
    }
}

#[cfg(test)]
#[path = "tests_resolve_batch_order.rs"]
mod tests;
