//! Data races on the variables a workgroup shares (workgroup, output and storage-buffer
//! variables), per barrier interval.
//!
//! Two overlapping accesses of one interval race when at least one modifies the memory and at
//! least one is not atomic. Both orders count: which one the scheduler happened to run first
//! says nothing about the GPU.
//!
//! What this assumes, and so what it cannot find:
//! - **Accesses of one host subgroup are ordered** ([`Races::ordered`]), as the scheduler runs
//!   its lanes in lockstep. SPIR-V does not promise that; the emitter relies on it.
//! - Two plain *writes* are not reported: lanes that all store one value are common.
//! - Every workgroup `OpControlBarrier` orders every shared variable, whatever its memory
//!   semantics; `OpMemoryBarrier` alone orders nothing.
//! - Accesses through physical addresses (title memory) are not tracked.

use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Access {
    Read,
    Write,
    AtomicLoad,
    /// An atomic store or read-modify-write.
    AtomicModify,
}

impl Access {
    const ALL: [Access; 4] = [Access::Read, Access::Write, Access::AtomicLoad, Access::AtomicModify];

    pub fn name(self) -> &'static str {
        match self {
            Access::Read => "plain read",
            Access::Write => "plain write",
            Access::AtomicLoad => "atomic load",
            Access::AtomicModify => "atomic modify",
        }
    }

    pub fn atomic(self) -> bool {
        matches!(self, Access::AtomicLoad | Access::AtomicModify)
    }

    pub fn modifies(self) -> bool {
        matches!(self, Access::Write | Access::AtomicModify)
    }

    fn conflicts(self, other: Access) -> bool {
        !(self.atomic() && other.atomic())
            && (self.modifies() || other.modifies())
            && (self, other) != (Access::Write, Access::Write)
    }
}

/// An earlier access the one just made races with.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Race {
    pub path: Vec<usize>,
    pub access: Access,
    pub invocation: usize,
}

/// Per kind of access, the first invocation that made it and the first of another subgroup:
/// enough to find one outside any given subgroup.
type Cell = [[Option<usize>; 2]; 4];

#[derive(Default)]
pub(crate) struct Races {
    subgroup: usize,
    /// More than one host subgroup runs; otherwise every access is ordered.
    on: bool,
    /// By variable, then by the indices into it. A path sorts right before the paths inside it.
    cells: HashMap<u32, BTreeMap<Vec<usize>, Cell>>,
}

impl Races {
    pub fn new(subgroup: usize, invocations: usize) -> Races {
        let subgroup = subgroup.max(1);
        Races { subgroup, on: invocations > subgroup, cells: HashMap::new() }
    }

    /// The intra-subgroup assumption: lanes of one host subgroup never race.
    fn ordered(&self, a: usize, b: usize) -> bool {
        a / self.subgroup == b / self.subgroup
    }

    /// The workgroup barrier released: a new interval.
    pub fn barrier(&mut self) {
        self.cells.clear();
    }

    /// Records an access and returns the earlier ones of this interval it races with, at most
    /// one per place and kind.
    pub fn access(&mut self, var: u32, path: &[usize], invocation: usize, access: Access) -> Vec<Race> {
        let mut races = Vec::new();
        if !self.on {
            return races;
        }
        if let Some(cells) = self.cells.get(&var) {
            let mut check = |at: &[usize], cell: &Cell| {
                for kind in Access::ALL.into_iter().filter(|k| k.conflicts(access)) {
                    if let Some(other) = cell[kind as usize].into_iter().flatten().find(|i| !self.ordered(*i, invocation)) {
                        races.push(Race { path: at.to_vec(), access: kind, invocation: other });
                    }
                }
            };
            // The place itself and what holds it, then what lies inside it.
            for n in 0..=path.len() {
                if let Some(cell) = cells.get(&path[..n]) {
                    check(&path[..n], cell);
                }
            }
            let inside = cells.range::<[usize], _>((Bound::Excluded(path), Bound::Unbounded));
            for (at, cell) in inside.take_while(|(at, _)| at.starts_with(path)) {
                check(at, cell);
            }
        }
        let subgroup = self.subgroup;
        let cells = self.cells.entry(var).or_default();
        if !cells.contains_key(path) {
            cells.insert(path.to_vec(), Cell::default());
        }
        let seen = &mut cells.get_mut(path).expect("just inserted")[access as usize];
        match seen {
            [None, _] => seen[0] = Some(invocation),
            [Some(first), None] if *first / subgroup != invocation / subgroup => seen[1] = Some(invocation),
            _ => {}
        }
        races
    }
}

/// The races of two halves of one console wave, all of them: what the console's lockstep orders and we may not. Only
/// between [`InsideWaves::collect`] and [`InsideWaves::taken`]; two waves need a barrier of the program on both sides.
#[derive(Default)]
pub(crate) struct InsideWaves {
    races: Races,
    /// `(place, earlier access, later access)` and the first pair of invocations.
    found: BTreeMap<(Vec<usize>, &'static str, &'static str), (usize, usize)>,
}

thread_local! {
    static INSIDE: std::cell::RefCell<Option<InsideWaves>> = const { std::cell::RefCell::new(None) };
}

impl InsideWaves {
    pub fn collect() {
        INSIDE.set(Some(InsideWaves::default()));
    }

    pub fn taken() -> BTreeMap<(Vec<usize>, &'static str, &'static str), (usize, usize)> {
        INSIDE.take().unwrap_or_default().found
    }
}

fn inside(f: impl FnOnce(&mut InsideWaves)) {
    INSIDE.with_borrow_mut(|i| i.as_mut().map(f));
}

pub(super) fn inside_waves_start(subgroup: usize, invocations: usize) {
    inside(|i| i.races = Races::new(subgroup, invocations));
}

pub(super) fn inside_waves_barrier() {
    inside(|i| i.races.barrier());
}

pub(super) fn inside_waves(var: u32, path: &[usize], invocation: usize, access: Access) {
    inside(|i| {
        let own: Vec<usize> = std::iter::once(invocation / 64).chain(path.iter().copied()).collect();
        for race in i.races.access(var, &own, invocation, access) {
            i.found.entry((race.path[1..].to_vec(), race.access.name(), access.name())).or_insert((race.invocation, invocation));
        }
    });
}

#[cfg(test)]
#[path = "race_tests.rs"]
mod tests;
