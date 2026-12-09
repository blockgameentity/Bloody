//! Lane-dependence of SSA values and variables in the entry function.

use std::collections::{HashMap, HashSet};

use victory_spirv::ops::Op;
use victory_spirv::parse::Instruction;

use super::graph::{Func, control_dependent, ipdom, is};

pub(super) const OUTPUT: u32 = 3;
const WORKGROUP: u32 = 4;
const INPUT: u32 = 1;
/// Built-ins that differ between invocations of one workgroup (local ids,
/// global ids, subgroup ids and masks, `NumSubgroups`).
const LANE_BUILTINS: [u32; 11] = [27, 28, 29, 38, 40, 41, 4416, 4417, 4418, 4419, 4420];
pub(super) const PRIM_INDICES: u32 = 5296;

/// Module-level facts the rules read.
pub(super) struct Module<'a> {
    pub consts: HashMap<u32, u32>,
    pub class: HashMap<u32, u32>,
    pub builtin: HashMap<u32, u32>,
    /// Workgroup variables that are the `mesh_sync` array (5 words).
    pub sync: HashSet<u32>,
    /// Pointer id -> the variable it addresses (variables map to themselves).
    pub base: HashMap<u32, u32>,
    /// Result id -> defining instruction, for the entry function.
    pub def: HashMap<u32, Instruction<'a>>,
}

impl<'a> Module<'a> {
    pub fn new(all: &[Instruction<'a>], f: &Func<'a>) -> Self {
        let mut m = Module {
            consts: HashMap::new(),
            class: HashMap::new(),
            builtin: HashMap::new(),
            sync: HashSet::new(),
            base: HashMap::new(),
            def: HashMap::new(),
        };
        let mut ptr_to: HashMap<u32, u32> = HashMap::new();
        let mut array_len: HashMap<u32, u32> = HashMap::new();
        let mut array_ids: HashMap<u32, u32> = HashMap::new();
        for i in all {
            let o = &i.operands;
            match i.op {
                x if x == Op::Constant as u32 => {
                    m.consts.insert(o[1], o[2]);
                }
                x if x == Op::Decorate as u32 && o[1] == 11 => {
                    m.builtin.insert(o[0], o[2]);
                }
                28 => {
                    array_ids.insert(o[0], o[2]);
                }
                32 => {
                    ptr_to.insert(o[0], o[2]);
                }
                x if x == Op::Variable as u32 => {
                    m.class.insert(o[1], o[2]);
                    m.base.insert(o[1], o[1]);
                    if o[2] == WORKGROUP
                        && let Some(arr) = ptr_to.get(&o[0])
                        && array_ids.contains_key(arr)
                    {
                        array_len.insert(o[1], array_ids[arr]);
                    }
                }
                _ => {}
            }
        }
        for (var, len) in array_len {
            if m.consts.get(&len) == Some(&5) {
                m.sync.insert(var);
            }
        }
        for i in &f.ins {
            let o = &i.operands;
            if let Some(r) = result(i) {
                m.def.insert(r, *i);
            }
            if i.op == Op::AccessChain as u32 || i.op == 66 {
                if let Some(b) = m.base.get(&o[2]).copied() {
                    m.base.insert(o[1], b);
                }
            }
            if is(i, Op::Variable) {
                m.class.insert(o[1], o[2]);
                m.base.insert(o[1], o[1]);
            }
        }
        m
    }
}

/// The result id of an instruction that has a type and a result.
pub(super) fn result(i: &Instruction) -> Option<u32> {
    const NONE: [Op; 12] = [
        Op::Store,
        Op::Branch,
        Op::BranchConditional,
        Op::Switch,
        Op::Return,
        Op::ReturnValue,
        Op::Kill,
        Op::Unreachable,
        Op::LoopMerge,
        Op::SelectionMerge,
        Op::ControlBarrier,
        Op::SetMeshOutputsEXT,
    ];
    if NONE.iter().any(|&n| is(i, n)) || is(i, Op::Label) || i.op == 63 || i.op == 225 {
        return None;
    }
    (i.operands.len() >= 2).then(|| i.operands[1])
}

/// Value operands of an instruction (ids it reads).
fn inputs<'x>(i: &'x Instruction) -> Vec<u32> {
    let o = i.operands();
    match i.op {
        x if x == Op::ExtInst as u32 => o[4..].to_vec(),
        x if x == Op::Phi as u32 => o[2..].iter().step_by(2).copied().collect(),
        _ => o[2..].to_vec(),
    }
}

pub(super) struct Taint {
    pub tainted: Vec<bool>,
    /// Blocks control dependent on a lane-dependent branch.
    pub ctrl: Vec<bool>,
    /// A count stored to `mesh_sync[0|1]` from a lane-dependent value.
    pub lane_counts: bool,
}

pub(super) fn analyse(m: &Module, f: &Func, bound: usize) -> Taint {
    let n = f.n();
    let ip = ipdom(&f.blocks);
    let mut tainted = vec![false; bound + 1];
    for (&v, &c) in &m.class {
        let lane = (c == INPUT && m.builtin.get(&v).is_some_and(|b| LANE_BUILTINS.contains(b)))
            || (c == WORKGROUP && !m.sync.contains(&v));
        tainted[v as usize] = lane;
    }
    let label_block: HashMap<u32, usize> = f.blocks.iter().enumerate().map(|(k, b)| (b.label, k)).collect();
    let mut branch = vec![false; n];
    let mut ctrl = vec![false; n];
    let mut lane_counts = false;
    loop {
        let mut moved = true;
        while moved {
            moved = false;
            for (bi, blk) in f.blocks.iter().enumerate() {
                for i in &f.ins[blk.first..blk.end] {
                    let o = i.operands();
                    let mut set = |id: u32, t: &mut Vec<bool>| {
                        if !t[id as usize] {
                            t[id as usize] = true;
                            moved = true;
                        }
                    };
                    if is(i, Op::Store) {
                        let base = m.base.get(&o[0]).copied().unwrap_or(o[0]);
                        let hot = tainted[o[1] as usize] || tainted[o[0] as usize];
                        if m.sync.contains(&base) {
                            lane_counts |= tainted[o[1] as usize];
                        } else if hot || ctrl[bi] {
                            set(base, &mut tainted);
                        }
                        continue;
                    }
                    let Some(r) = result(i) else { continue };
                    let hot = match i.op {
                        x if x == Op::Load as u32 => tainted[o[2] as usize],
                        227..=242 | 333 => true,
                        x if x == Op::Phi as u32 => {
                            inputs(i).iter().any(|&v| tainted[v as usize])
                                || o[3..].iter().step_by(2).any(|l| {
                                    label_block.get(l).is_some_and(|&p| ctrl[p] || branch[p])
                                })
                        }
                        x if x == Op::Variable as u32 => false,
                        _ => inputs(i).iter().any(|&v| tainted[v as usize]),
                    };
                    if hot {
                        set(r, &mut tainted);
                    }
                }
            }
        }
        let next: Vec<bool> = f
            .blocks
            .iter()
            .map(|blk| {
                f.ins[blk.first..blk.end].last().is_some_and(|t| {
                    (is(t, Op::BranchConditional) || is(t, Op::Switch)) && tainted[t.operands[0] as usize]
                })
            })
            .collect();
        let next_ctrl = control_dependent(&f.blocks, &ip, &next);
        if next == branch && next_ctrl == ctrl {
            return Taint { tainted, ctrl, lane_counts };
        }
        branch = next;
        ctrl = next_ctrl;
    }
}
