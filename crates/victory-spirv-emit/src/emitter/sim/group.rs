//! A whole workgroup of invocations, grouped into host subgroups.
//!
//! The one-invocation model could never see a wrong cross-lane answer: every
//! subgroup operation was the identity. Here every invocation has its own
//! registers, workgroup and output variables are one copy for all, and the
//! `OpGroupNonUniform*` operations run over the invocations that reach them
//! together, with the subgroup lane `index % subgroup`.
//!
//! Scheduling is SIMT with minimum-position reconvergence: within a
//! *scheduling unit* (`unit` invocations, the console wave: two host
//! subgroups of 32 for a wave64 program on a 32-lane host) the invocations at
//! the lowest program position (call sites outermost, then the pc; SPIR-V
//! lays a construct's blocks before its merge) step together, one
//! instruction each, in index order. So invocations that take the same path
//! stay in lockstep, a divergent branch runs before its merge, and a
//! collective runs over exactly the invocations of one host subgroup at that
//! instruction (the tangle). A unit runs until all its invocations wait at a
//! workgroup barrier or have ended; then the next unit; when no unit can
//! move, the barrier releases. An ended invocation beside a waiting one is
//! a barrier in non-uniform control flow, recorded in [`Group::notes`]; so are
//! invocations waiting at different barrier instructions (or one instruction
//! reached through different calls; loop trips are not told apart).

use std::collections::HashMap;

use super::Val;
use super::mem::Hooks;
use super::prep::{Prep, prepare};
use super::race::Races;
use super::step::{Event, Inv, Watch, step};

/// What a workgroup run leaves behind.
pub struct Group {
    /// Each invocation's private variables (registers), by id.
    pub vars: Vec<HashMap<u32, Val>>,
    /// Workgroup, output and storage-buffer variables: one copy.
    pub shared: HashMap<u32, Val>,
    /// Stores per variable, per invocation.
    pub stores: Vec<HashMap<u32, u32>>,
    /// `OpSetMeshOutputsEXT (vertices, primitives)` per invocation that ran it.
    pub mesh: Vec<Option<(u32, u32)>>,
    /// `OpEmitVertex` snapshots of invocation 0 (geometry tests).
    pub emitted: Vec<HashMap<u32, Val>>,
    /// Undefined behaviour seen: barriers some invocations never reach or that
    /// are not one instruction for all, races between subgroups (`race.rs`),
    /// a shuffle or broadcast of a lane outside the tangle.
    pub notes: Vec<String>,
    /// `(variable, BuiltIn)` of every decorated built-in variable.
    pub builtins: Vec<(u32, u32)>,
    /// Simulator steps (SPIR-V instructions executed) per invocation.
    pub steps: Vec<u64>,
    /// Invocations that ended by `OpKill`.
    pub killed: Vec<bool>,
    /// Calls executed per invocation, by callee id.
    pub callees: Vec<HashMap<u32, u64>>,
}

/// The built-ins of invocation `index` of a workgroup of `local` threads
/// (`x, y, z`) in group `group`, in subgroups of `subgroup` lanes.
pub fn builtins(index: u32, local: [u32; 3], group: [u32; 3], subgroup: u32) -> Vec<(u32, Val)> {
    let id = [index % local[0].max(1), index / local[0].max(1) % local[1].max(1), index / (local[0] * local[1]).max(1)];
    let total = local[0] * local[1] * local[2];
    let vec3 = |a: [u32; 3]| Val::Comp(a.iter().map(|x| Val::Int(*x)).collect());
    let lane = index % subgroup;
    let mask = |f: &dyn Fn(u32) -> bool| {
        Val::Comp((0..4).map(|w| Val::Int((0..32).filter(|b| f(w * 32 + b)).fold(0, |m, b| m | 1 << b))).collect())
    };
    let global = [0, 1, 2].map(|c| group[c] * local[c] + id[c]);
    vec![
        (41, Val::Int(lane)),
        (36, Val::Int(subgroup)),
        (40, Val::Int(index / subgroup)),
        (38, Val::Int(total.div_ceil(subgroup))),
        (29, Val::Int(index)),
        (27, vec3(id)),
        (26, vec3(group)),
        (28, vec3(global)),
        (4416, mask(&|l| l == lane)),
        (4417, mask(&|l| l >= lane && l < subgroup)),
        (4418, mask(&|l| l > lane && l < subgroup)),
        (4419, mask(&|l| l <= lane)),
        (4420, mask(&|l| l < lane)),
    ]
}

/// Runs `module` once per entry of `invocations` (each its built-ins), as one
/// workgroup of host subgroups of `subgroup` lanes, scheduled `unit` at a time.
pub fn run_group(
    module: &[u8],
    invocations: &[Vec<(u32, Val)>],
    subgroup: u32,
    unit: usize,
    hooks: &mut dyn Hooks,
) -> Group {
    let p = prepare(module, hooks);
    run_prepared(&p, invocations, subgroup, unit, hooks)
}

/// [`run_group`] on a module already prepared (`sim::prep::prepare`): many workgroups of one big
/// module without parsing it again for each.
pub(crate) fn run_prepared(p: &Prep, invocations: &[Vec<(u32, Val)>], subgroup: u32, unit: usize, hooks: &mut dyn Hooks) -> Group {
    let _ftz = super::ftz::FtzScope::enter(p.ftz32 || super::ftz::host_flushes());
    let mut shared: HashMap<u32, Val> =
        p.vars.iter().filter(|(id, _)| p.shared(**id)).map(|(k, v)| (*k, v.clone())).collect();
    let mut invs: Vec<Inv> = invocations.iter().map(|b| Inv::new(p, b)).collect();
    for (k, inv) in invs.iter_mut().enumerate() {
        inv.index = k;
        inv.sg = k / (subgroup.max(1) as usize);
        let poisoned: Vec<u32> = inv.undefined.iter().copied().collect();
        for var in poisoned {
            let (Some(mut seed), Some(t)) = (super::poison_seed(var, inv.sg), p.var_types.get(&var).copied()) else { continue };
            inv.vars.insert(var, super::poison_of(&p.types, t, &mut seed));
        }
    }
    super::race::inside_waves_start(subgroup as usize, invs.len());
    let mut watch = Watch { races: Races::new(subgroup as usize, invs.len()), ..Watch::default() };
    watch.undefined = shared.keys().filter(|v| !p.defined.contains(*v)).copied().collect();
    // Ready, waiting at a barrier, ended.
    #[derive(Clone, Copy, PartialEq)]
    enum S {
        Ready,
        Barrier,
        Done,
    }
    let mut state = vec![S::Ready; invs.len()];
    let mut notes = Vec::new();
    let unit = unit.max(1);
    let units = invs.len().div_ceil(unit);
    // `ARCHDIFF_UPPER_FIRST=1`: the last unit first. A lane that rewrites what a lower one still reads shows only so.
    let upper_first = std::env::var_os("ARCHDIFF_UPPER_FIRST").is_some_and(|v| v != "0");
    let mut released = 0usize;
    let mut split_barriers = std::collections::HashSet::new();
    loop {
        let ready = |u: &usize| (u * unit..((u + 1) * unit).min(invs.len())).any(|k| state[k] == S::Ready);
        let Some(u) = (if upper_first { (0..units).rev().find(ready) } else { (0..units).find(ready) })
        else {
            let waiting = state.iter().filter(|s| **s == S::Barrier).count();
            if waiting == 0 {
                break;
            }
            let ended = state.iter().filter(|s| **s == S::Done).count();
            if ended > 0 && notes.len() < 16 {
                notes.push(format!("barrier {released}: {waiting} invocations wait, {ended} ended without it"));
            }
            let mut waiters = (0..invs.len()).filter(|k| state[*k] == S::Barrier);
            let first = waiters.next().expect("a waiting invocation");
            if let Some(other) = waiters.find(|k| !invs[*k].position().eq(invs[first].position())) {
                // The pc is past the barrier.
                let (a, b) = (invs[first].pc - 1, invs[other].pc - 1);
                if split_barriers.insert((a, b)) && notes.len() < 16 {
                    notes.push(format!(
                        "barrier: invocations wait at different barrier instructions (invocation {first} at instruction {a}, {other} at {b}, release {released})"
                    ));
                }
            }
            released += 1;
            watch.races.barrier();
            super::race::inside_waves_barrier();
            state.iter_mut().filter(|s| **s == S::Barrier).for_each(|s| *s = S::Ready);
            continue;
        };
        let range = u * unit..((u + 1) * unit).min(invs.len());
        let lowest = range
            .clone()
            .filter(|k| state[*k] == S::Ready)
            .min_by(|a, b| invs[*a].position().cmp(invs[*b].position()))
            .expect("a ready invocation");
        let at: Vec<usize> = range
            .filter(|k| state[*k] == S::Ready && invs[*k].position().eq(invs[lowest].position()))
            .collect();
        if super::step::is_collective(p.insts[invs[lowest].pc].op) {
            let mut first = 0;
            while first < at.len() {
                let sg = at[first] / subgroup as usize;
                let end = at[first..].iter().position(|k| k / subgroup as usize != sg).map_or(at.len(), |n| first + n);
                collective(p, &mut invs, &at[first..end], subgroup, hooks.lane(), &mut notes);
                first = end;
            }
            continue;
        }
        for k in at {
            hooks.invocation(k);
            match step(p, &mut invs[k], &mut shared, hooks, &mut watch) {
                Event::Next | Event::Collective => {}
                Event::Barrier => state[k] = S::Barrier,
                Event::End => state[k] = S::Done,
            }
        }
    }
    Group {
        emitted: invs.first().map(|i| i.emitted.clone()).unwrap_or_default(),
        mesh: invs.iter().map(|i| i.mesh).collect(),
        stores: invs.iter().map(|i| i.stores.clone()).collect(),
        steps: invs.iter().map(|i| i.steps).collect(),
        killed: invs.iter().map(|i| i.killed).collect(),
        callees: invs.iter().map(|i| i.callees.clone()).collect(),
        vars: invs.into_iter().map(|i| i.vars).collect(),
        shared,
        notes: notes.into_iter().chain(watch.notes).collect(),
        builtins: p.builtins.clone(),
    }
}

fn words(v: &Val) -> Vec<u32> {
    match v {
        Val::Comp(w) => w.iter().map(Val::u).collect(),
        other => vec![other.u()],
    }
}

fn ballot_word(bits: u64) -> Val {
    Val::Comp(vec![Val::Int(bits as u32), Val::Int((bits >> 32) as u32), Val::Int(0), Val::Int(0)])
}

/// One subgroup operation over `tangle` (invocations of one host subgroup at
/// the same instruction, in index order).
fn collective(p: &Prep, invs: &mut [Inv], tangle: &[usize], subgroup: u32, solo_lane: u32, notes: &mut Vec<String>) {
    let inst = &p.insts[invs[tangle[0]].pc];
    let (op, o) = (inst.op, &inst.operands);
    // One invocation alone (the old model) is the lane its host says.
    let alone = (invs.len() == 1).then_some(solo_lane);
    let lane = |k: usize| alone.unwrap_or(k as u32 % subgroup);
    let arg = |invs: &[Inv], k: usize, n: usize| invs[k].get(o[n]);
    // Each invocation's value of operand `n`, by subgroup lane.
    let by_lane = |invs: &[Inv], n: usize| -> HashMap<u32, Val> {
        tangle.iter().map(|&k| (lane(k), arg(invs, k, n))).collect()
    };
    let mut note = |what: String| {
        if notes.len() < 16 {
            notes.push(what);
        }
    };
    let results: Vec<Val> = match op {
        // `OpGroupNonUniformElect`.
        333 => tangle.iter().enumerate().map(|(n, _)| Val::Bool(n == 0)).collect(),
        // All, Any, AllEqual.
        334 | 335 | 336 => {
            let vals: Vec<Val> = tangle.iter().map(|&k| arg(invs, k, 3)).collect();
            let r = match op {
                334 => vals.iter().all(Val::b),
                335 => vals.iter().any(Val::b),
                _ => vals.iter().all(|v| *v == vals[0]),
            };
            vec![Val::Bool(r); tangle.len()]
        }
        // Broadcast (the id is uniform), BroadcastFirst.
        337 | 338 => {
            let values = by_lane(invs, 3);
            let from = if op == 338 { lane(tangle[0]) } else { arg(invs, tangle[0], 4).u() };
            let v = values.get(&from).cloned().unwrap_or_else(|| {
                note(format!("broadcast of lane {from}, not active"));
                arg(invs, tangle[0], 3)
            });
            vec![v; tangle.len()]
        }
        // Ballot.
        339 => {
            let bits = tangle.iter().filter(|&&k| arg(invs, k, 3).b()).fold(0u64, |m, &k| m | 1 << lane(k));
            vec![ballot_word(bits); tangle.len()]
        }
        // InverseBallot, BallotBitExtract.
        340 | 341 => tangle
            .iter()
            .map(|&k| {
                let w = words(&arg(invs, k, 3));
                let bit = if op == 340 { lane(k) } else { arg(invs, k, 4).u() };
                Val::Bool(w.get(bit as usize / 32).is_some_and(|x| x >> (bit % 32) & 1 != 0))
            })
            .collect(),
        // BallotBitCount (Reduce, InclusiveScan, ExclusiveScan).
        342 => tangle
            .iter()
            .map(|&k| {
                let w = words(&arg(invs, k, 4));
                let bits = u64::from(w[0]) | u64::from(*w.get(1).unwrap_or(&0)) << 32;
                let bits = if subgroup >= 64 { bits } else { bits & ((1u64 << subgroup) - 1) };
                let below = |n: u32| if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
                Val::Int(match o[3] {
                    0 => bits.count_ones(),
                    1 => (bits & below(lane(k) + 1)).count_ones(),
                    _ => (bits & below(lane(k))).count_ones(),
                })
            })
            .collect(),
        // BallotFindLSB, BallotFindMSB.
        343 | 344 => tangle
            .iter()
            .map(|&k| {
                let w = words(&arg(invs, k, 3));
                let bits = u64::from(w[0]) | u64::from(*w.get(1).unwrap_or(&0)) << 32;
                Val::Int(if op == 343 { bits.trailing_zeros() } else { 63u32.wrapping_sub(bits.leading_zeros()) })
            })
            .collect(),
        // Shuffle, ShuffleXor, ShuffleUp, ShuffleDown; QuadBroadcast (365), QuadSwap (366).
        345..=348 | 365 | 366 => {
            let values = by_lane(invs, 3);
            tangle
                .iter()
                .map(|&k| {
                    let own = lane(k);
                    let x = arg(invs, k, 4).u();
                    let from = match op {
                        345 => x,
                        346 => own ^ x,
                        347 => own.wrapping_sub(x),
                        348 => own.wrapping_add(x),
                        365 => own & !3 | x,
                        _ => own ^ (x + 1),
                    };
                    values.get(&from).cloned().unwrap_or_else(|| {
                        if from != own {
                            note(format!("shuffle {op} of lane {from}, not active (lane {own})"));
                            // Undefined in SPIR-V: random bits under `with_poison`.
                            if let Some(v) = super::poisoned(&arg(invs, k, 3), (own + 64 * from) as usize) {
                                return v;
                            }
                        }
                        arg(invs, k, 3)
                    })
                })
                .collect()
        }
        // Arithmetic (IAdd..BitwiseXor): Reduce, InclusiveScan, ExclusiveScan over the active lanes.
        349..=361 => {
            let vals: Vec<Val> = tangle.iter().map(|&k| arg(invs, k, 4)).collect();
            let fold = |a: &Val, b: &Val| -> Val {
                let bits = |v: &Val| match v {
                    Val::Float(f) => f.to_bits(),
                    other => other.u(),
                };
                let (x, y) = (bits(a), bits(b));
                let (fx, fy) = (f32::from_bits(x), f32::from_bits(y));
                let float = |r: f32| Val::Float(r);
                match op {
                    349 => Val::Int(x.wrapping_add(y)),
                    350 => float(fx + fy),
                    351 => Val::Int(x.wrapping_mul(y)),
                    352 => float(fx * fy),
                    353 => Val::Int((x as i32).min(y as i32) as u32),
                    354 => Val::Int(x.min(y)),
                    355 => float(fx.min(fy)),
                    356 => Val::Int((x as i32).max(y as i32) as u32),
                    357 => Val::Int(x.max(y)),
                    358 => float(fx.max(fy)),
                    359 => Val::Int(x & y),
                    360 => Val::Int(x | y),
                    _ => Val::Int(x ^ y),
                }
            };
            let total = vals.iter().skip(1).fold(vals[0].clone(), |a, b| fold(&a, b));
            (0..tangle.len())
                .map(|n| match o[3] {
                    0 => total.clone(),
                    1 => vals[1..=n].iter().fold(vals[0].clone(), |a, b| fold(&a, b)),
                    _ => {
                        let identity = match op {
                            349 | 357 | 360 | 361 => Val::Int(0),
                            350 => Val::Float(0.0),
                            351 => Val::Int(1),
                            352 => Val::Float(1.0),
                            353 => Val::Int(i32::MAX as u32),
                            354 | 359 => Val::Int(u32::MAX),
                            355 => Val::Float(f32::INFINITY),
                            356 => Val::Int(i32::MIN as u32),
                            _ => Val::Float(f32::NEG_INFINITY),
                        };
                        vals[..n].iter().fold(identity, |a, b| fold(&a, b))
                    }
                })
                .collect()
        }
        other => panic!("subgroup operation {other} is not simulated"),
    };
    for (&k, v) in tangle.iter().zip(results) {
        invs[k].vals.insert(o[1], v);
        invs[k].pc += 1;
        invs[k].steps += 1;
    }
}
