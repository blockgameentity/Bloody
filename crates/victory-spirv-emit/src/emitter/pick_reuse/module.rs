//! What a module says as a whole for [`super`]: whether its loads read one value for the whole run, and which of its
//! functions may be called anywhere.

use std::collections::{HashMap, HashSet};

use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::super::guard_spv::{Inst, ModMeta, OP_FUNCTION, def_id, find_functions, ops_of, scan_meta};
use super::{OP_CALL, OP_IADD, OP_LOAD, OP_STORE, OP_TO_PTR, OP_UCONVERT, PHYSICAL, STORAGE, plain};

const OP_TYPE_POINTER: u32 = Op::TypePointer as u32;
const OP_ENTRY_POINT: u32 = Op::EntryPoint as u32;
const PRIVATE: u32 = StorageClass::Private as u32;
/// `OpTerminateInvocation`, `OpDemoteToHelperInvocation`, `OpIsHelperInvocationEXT`.
const TERMINATE: u32 = 4416;
const DEMOTE: u32 = 5380;
const IS_HELPER: u32 = 5381;

/// What the whole module says.
pub(super) struct Module {
    pub(super) meta: ModMeta,
    /// The index of the entry function's first instruction and of its end.
    pub(super) main: (usize, usize),
    /// The storage class of a pointer, by id.
    pub(super) classes: HashMap<u32, u32>,
    /// Module-scope private variables that hold one value from `main`'s first call or read on.
    pub(super) settled: HashSet<u32>,
    /// Functions a call of which may be repeated, moved or dropped.
    pub(super) pure: HashSet<u32>,
    /// Loads have numbers: no instruction writes memory a load could read.
    pub(super) quiet: bool,
}

impl Module {
    pub(super) fn read(w: &[u32], insts: &[Inst], fresh: bool) -> Option<Module> {
        let meta = scan_meta(w, insts);
        let entry = insts.iter().find(|i| i.op == OP_ENTRY_POINT).map(|&i| ops_of(w, i)[1])?;
        let functions = find_functions(insts);
        let main = functions.iter().copied().find(|&(s, _)| ops_of(w, insts[s])[1] == entry)?;
        let (mut kinds, mut classes): (HashMap<u32, u32>, HashMap<u32, u32>) = Default::default();
        for &i in insts {
            let o = ops_of(w, i);
            if i.op == OP_TYPE_POINTER {
                kinds.insert(o[0], o[1]);
            } else if let Some(id) = def_id(w, i)
                && let Some(&class) = kinds.get(&o[0])
            {
                classes.insert(id, class);
            }
        }
        let body = &insts[meta.first_fn_inst..];
        let quiet = !fresh && body.iter().all(|&i| calm(w, i, &classes));
        let mut module =
            Module { settled: settled(w, insts, main, &classes), meta, main, classes, pure: HashSet::new(), quiet };
        // Callees may stand after their callers: until nothing is added.
        if quiet {
            loop {
                let more: Vec<u32> = functions
                    .iter()
                    .filter(|&&(s, e)| (s, e) != main && module.repeatable(w, &insts[s..e]))
                    .map(|&(s, _)| ops_of(w, insts[s])[1])
                    .filter(|f| !module.pure.contains(f))
                    .collect();
                if more.is_empty() {
                    break;
                }
                module.pure.extend(more);
            }
        }
        Some(module)
    }

    /// Whether a function only computes from its arguments, the root parameters and the guard's table, so that a call with
    /// any arguments neither faults nor changes anything. Its title loads go through an address made of the table's base
    /// and widened 32-bit offsets (bounded in the function itself): never through an address it was given or has loaded.
    fn repeatable(&self, w: &[u32], body: &[Inst]) -> bool {
        let defs: HashMap<u32, Inst> = body.iter().filter_map(|&i| Some((def_id(w, i)?, i))).collect();
        let own_table = |pointer: u32| {
            let mut todo = match defs.get(&pointer) {
                Some(&i) if i.op == OP_TO_PTR => vec![ops_of(w, i)[2]],
                _ => return false,
            };
            while let Some(id) = todo.pop() {
                let Some(&i) = defs.get(&id) else {
                    // A constant, and not a parameter: those are in `defs`.
                    continue;
                };
                let o = ops_of(w, i);
                match i.op {
                    OP_IADD => todo.extend(&o[2..4]),
                    OP_UCONVERT => {}
                    OP_LOAD if self.settled.contains(&o[2]) => {}
                    _ => return false,
                }
            }
            true
        };
        body.iter().all(|&i| {
            let o = ops_of(w, i);
            match i.op {
                OP_LOAD => {
                    let class = self.classes.get(&o[2]).copied();
                    plain(&o[3..])
                        && (class == Some(PHYSICAL) && own_table(o[2])
                            || class == Some(STORAGE)
                            || class == Some(StorageClass::Function as u32)
                            || self.settled.contains(&o[2]))
                }
                OP_STORE => self.classes.get(&o[0]) == Some(&(StorageClass::Function as u32)),
                OP_CALL => self.pure.contains(&o[2]),
                // Function, parameter, label, variable, chains, composites, arithmetic, control flow.
                op => {
                    matches!(op, 0 | 1 | 8 | 54..=56 | 59 | 65 | 66 | 77..=84 | 109..=117 | 120 | 124 | 126..=205 | 245..=251 | 253..=255)
                }
            }
        })
    }
}

/// Whether the instruction leaves alone all memory a numbered load may read. Barriers order the writes of others, and this
/// module, the only one that runs beside itself, makes none.
fn calm(w: &[u32], i: Inst, classes: &HashMap<u32, u32>) -> bool {
    let o = ops_of(w, i);
    let own = |id: u32| {
        [StorageClass::Function, StorageClass::Private, StorageClass::Output, StorageClass::Workgroup]
            .iter()
            .any(|&c| classes.get(&id) == Some(&(c as u32)))
    };
    match i.op {
        OP_LOAD => plain(&o[3..]),
        OP_STORE => own(o[0]),
        // An extended instruction may write through a pointer (`Modf`, `Frexp`): the variable is a local one.
        12 => true,
        op => {
            matches!(op, 0 | 1 | 8 | 54..=57 | 59 | 65 | 66 | 77..=84 | 86..=97 | 100 | 103..=107)
                || matches!(op, 109..=117 | 120 | 124 | 126..=205 | 207..=215 | 224 | 225 | 245..=257 | 333..=366)
                || [Op::SetMeshOutputsEXT as u32, TERMINATE, DEMOTE, IS_HELPER].contains(&op)
        }
    }
}

/// The private variables stored only in `main`'s first block, each before any call and before its own first load.
fn settled(w: &[u32], insts: &[Inst], main: (usize, usize), classes: &HashMap<u32, u32>) -> HashSet<u32> {
    let label = Op::Label as u32;
    let first = (main.0..main.1).find(|&k| insts[k].op == label).unwrap_or(main.1);
    let end = (first + 1..main.1).find(|&k| insts[k].op == label).unwrap_or(main.1);
    let call = (first..end).find(|&k| insts[k].op == OP_CALL).unwrap_or(end);
    let mut vars: HashSet<u32> = classes.iter().filter(|c| *c.1 == PRIVATE).map(|c| *c.0).collect();
    let mut loaded = HashSet::new();
    let mut inside = false;
    for (k, &i) in insts.iter().enumerate() {
        inside |= i.op == OP_FUNCTION;
        let o = ops_of(w, i);
        match i.op {
            _ if !inside => {}
            OP_LOAD if (main.0..end).contains(&k) => {
                loaded.insert(o[2]);
            }
            OP_LOAD => {}
            OP_STORE if (first..call).contains(&k) && !loaded.contains(&o[0]) && !vars.contains(&o[1]) => {}
            // Any other instruction that names the variable: a store elsewhere, a chain into it.
            _ => vars.retain(|v| !o.contains(v)),
        }
    }
    vars
}
