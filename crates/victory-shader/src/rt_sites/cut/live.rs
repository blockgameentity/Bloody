//! Which registers a walk leaves are read elsewhere.
//!
//! The walk goes away, so a register it wrote and the cut does not write must
//! not be read before something else writes it. Reaching is followed over the
//! instructions from X with one rule the console's code generation gives: an
//! `s_cbranch_execz` only skips work no lane would do, so its taken edge is
//! not a way a value reaches a lane that reads it, and a lane that reads a
//! register an EXEC-masked write made is a lane that wrote it.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::gfx10::{self, Flow, Instruction};
use crate::ir::{Inst, Reg};
use crate::rt_sites::Site;

/// Successor offsets of every instruction, `s_cbranch_execz` not taken.
pub fn successors(raw: &[Instruction]) -> Result<HashMap<usize, Vec<usize>>, String> {
    let size = raw.last().map_or(0, |i| i.offset + 4 * i.words.len());
    raw.iter()
        .map(|i| {
            let next = i.offset + 4 * i.words.len();
            let flow = gfx10::control(i, size, |at| raw[..raw.partition_point(|x| x.offset < at)].last())
                .map_err(|e| e.to_string())?;
            let to = match flow {
                Flow::Next => vec![next],
                Flow::Stop => Vec::new(),
                Flow::Jump(t) => vec![t],
                Flow::Branch(_) if i.name() == Some("s_cbranch_execz") => vec![next],
                Flow::Branch(t) => vec![t, next],
            };
            Ok((i.offset, to))
        })
        .collect()
}

/// One place a register's value from before it is used: the instruction, and
/// the registers that count there (`None`: all it reads).
pub type Reader<'a> = (&'a Inst, Option<Vec<Reg>>);

/// Per walk, why it cannot be cut.
/// `kept` are the candidate bodies (their code stays), `set` what the cut
/// writes, by the offset of the walk that writes it.
pub fn check(
    next: &HashMap<usize, Vec<usize>>,
    insts: &[&Inst],
    readers: &[Reader<'_>],
    sites: &[Site],
    kept: &[(u32, u32)],
    set: &HashMap<usize, Vec<Reg>>,
) -> BTreeMap<usize, String> {
    let walks: Vec<_> = sites.iter().map(|s| s.entry as usize..s.exit as usize).collect();
    let mut reads: HashMap<usize, BTreeSet<Reg>> = HashMap::new();
    for (i, only) in readers {
        let set = reads.entry(i.machine.offset).or_default();
        set.extend(i.reads[..i.src_reads].iter().map(|r| r.0).filter(|r| {
            !matches!(r, Reg::S(126 | 127)) && only.as_ref().is_none_or(|o| o.contains(r))
        }));
    }
    let survives = |o: usize| {
        !walks.iter().any(|w| w.contains(&o)) || kept.iter().any(|&(c, j)| (c as usize..=j as usize).contains(&o))
    };
    let mut writes: HashMap<usize, Vec<Reg>> = insts
        .iter()
        .filter(|i| survives(i.machine.offset))
        .map(|i| (i.machine.offset, i.writes.iter().map(|w| w.0).collect()))
        .collect();
    for (&at, regs) in set {
        writes.entry(at).or_default().extend(regs);
    }
    let mut bad = BTreeMap::new();
    for (k, (walk, site)) in walks.iter().zip(sites).enumerate() {
        let mut left: BTreeSet<Reg> = insts
            .iter()
            .filter(|i| walk.contains(&i.machine.offset))
            .flat_map(|i| i.writes.iter().map(|w| w.0))
            .filter(|r| !matches!(r, Reg::S(126 | 127)))
            .collect();
        for &(v, _) in site.outputs {
            left.remove(&Reg::V(v));
        }
        for &reg in &left {
            let mut seen = BTreeSet::new();
            let mut todo = vec![walk.end];
            while let Some(at) = todo.pop() {
                if !seen.insert(at) {
                    continue;
                }
                if !walk.contains(&at) && reads.get(&at).is_some_and(|r| r.contains(&reg)) {
                    bad.entry(k).or_insert_with(|| format!("{reg:?} of the walk is read at {at:#x}"));
                    break;
                }
                if writes.get(&at).is_some_and(|w| w.contains(&reg)) {
                    continue;
                }
                todo.extend(next.get(&at).into_iter().flatten());
            }
        }
    }
    bad
}
