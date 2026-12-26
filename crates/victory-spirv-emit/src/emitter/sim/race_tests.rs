//! The race and barrier-identity checks, on hand-made modules run by two host subgroups.

use super::super::group::{builtins, run_group};
use super::super::mem::NoMemory;
use super::{Access, Races};

type I = (u32, Vec<u32>);

// Ids of the module below: `W0`, `W1` point at the words of the workgroup array `ARRAY`.
const ZERO_ID: u32 = 3;
const ONE_ID: u32 = 4;
const TWO_ID: u32 = 5;
const ARRAY: u32 = 8;
const W0: u32 = 22;
const W1: u32 = 23;

fn read(p: u32) -> I {
    (61, vec![2, 90, p])
}
fn read_all() -> I {
    (61, vec![6, 91, ARRAY])
}
fn write(p: u32) -> I {
    (62, vec![p, ONE_ID])
}
fn add(p: u32) -> I {
    (234, vec![2, 92, p, TWO_ID, ZERO_ID, ONE_ID])
}
fn atomic_load(p: u32) -> I {
    (227, vec![2, 93, p, TWO_ID, ZERO_ID])
}
fn atomic_store(p: u32) -> I {
    (228, vec![p, TWO_ID, ZERO_ID, ONE_ID])
}
fn barrier() -> I {
    (224, vec![TWO_ID, TWO_ID, ZERO_ID])
}

/// In each phase invocations 0..32 run the first list and 32..64 the second; one barrier that
/// all reach lies between phases.
fn module(phases: &[(Vec<I>, Vec<I>)]) -> Vec<u8> {
    let mut code: Vec<I> = vec![
        (71, vec![10, 11, 29]),
        (19, vec![1]),
        (21, vec![2, 32, 0]),
        (20, vec![15]),
        (43, vec![2, ZERO_ID, 0]),
        (43, vec![2, ONE_ID, 1]),
        (43, vec![2, TWO_ID, 2]),
        (43, vec![2, 16, 32]),
        (28, vec![6, 2, TWO_ID]),
        (32, vec![7, 4, 6]),
        (32, vec![9, 1, 2]),
        (32, vec![11, 4, 2]),
        (33, vec![12, 1]),
        (59, vec![7, ARRAY, 4]),
        (59, vec![9, 10, 1]),
        (54, vec![1, 13, 0, 12]),
        (248, vec![14]),
        (61, vec![2, 20, 10]),
        (176, vec![15, 21, 20, 16]),
        (65, vec![11, W0, ARRAY, ZERO_ID]),
        (65, vec![11, W1, ARRAY, ONE_ID]),
    ];
    for (n, (low, high)) in phases.iter().enumerate() {
        if n > 0 {
            code.push(barrier());
        }
        let label = 100 + 3 * n as u32;
        code.extend([(247, vec![label + 2, 0]), (250, vec![21, label, label + 1]), (248, vec![label])]);
        code.extend(low.iter().cloned());
        code.extend([(249, vec![label + 2]), (248, vec![label + 1])]);
        code.extend(high.iter().cloned());
        code.extend([(249, vec![label + 2]), (248, vec![label + 2])]);
    }
    code.extend([(253, vec![]), (56, vec![])]);
    let mut words = vec![victory_spirv::MAGIC, victory_spirv::VERSION, 0, 1000, 0];
    for (op, operands) in code {
        words.push((operands.len() as u32 + 1) << 16 | op);
        words.extend(operands);
    }
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// The notes of a run of 64 invocations, reads of never-written memory left out.
fn notes(phases: &[(Vec<I>, Vec<I>)], subgroup: u32, unit: usize) -> Vec<String> {
    let invocations: Vec<_> = (0..64).map(|i| builtins(i, [64, 1, 1], [0; 3], subgroup)).collect();
    let run = run_group(&module(phases), &invocations, subgroup, unit, &mut NoMemory);
    run.notes.into_iter().filter(|n| !n.starts_with("undefined")).collect()
}

fn one(low: I, high: I) -> Vec<(Vec<I>, Vec<I>)> {
    vec![(vec![low], vec![high])]
}

/// Exactly one note, holding `what`, whether the halves run apart or in lockstep.
fn assert_race(phases: &[(Vec<I>, Vec<I>)], what: &str) {
    for unit in [32, 64] {
        let got = notes(phases, 32, unit);
        assert!(got.len() == 1 && got[0].contains(what), "unit {unit}, want {what:?}: {got:?}");
    }
}

fn assert_clean(phases: &[(Vec<I>, Vec<I>)], subgroup: u32) {
    for unit in [32, 64] {
        assert_eq!(notes(phases, subgroup, unit), Vec::<String>::new(), "unit {unit}");
    }
}

#[test]
fn an_atomic_beside_a_plain_access_races_in_either_order() {
    assert_race(&one(add(W0), read(W0)), "atomic modify, then plain read");
    assert_race(&one(read(W0), add(W0)), "plain read, then atomic modify");
    assert_race(&one(add(W0), write(W0)), "atomic modify, then plain write");
    assert_race(&one(write(W0), atomic_load(W0)), "plain write, then atomic load");
    assert_race(&one(atomic_store(W0), read(W0)), "atomic modify, then plain read");
}

#[test]
fn atomics_do_not_race_with_atomics_nor_loads_with_loads() {
    assert_clean(&one(add(W0), add(W0)), 32);
    assert_clean(&one(atomic_store(W0), atomic_load(W0)), 32);
    assert_clean(&one(atomic_load(W0), read(W0)), 32);
}

#[test]
fn a_write_races_with_a_read_in_either_order() {
    assert_race(&one(write(W0), read(W0)), "written by invocation");
    assert_race(&one(read(W0), write(W0)), "plain read, then plain write");
}

#[test]
fn overlap_is_by_place() {
    assert_clean(&one(read(W0), write(W1)), 32);
    assert_race(&one(write(W1), read_all()), "written by invocation");
    assert_race(&one(read_all(), write(W1)), "plain read, then plain write");
}

#[test]
fn a_barrier_between_orders_the_accesses() {
    assert_clean(&[(vec![read(W0)], vec![]), (vec![], vec![write(W0)])], 32);
    assert_clean(&[(vec![add(W0)], vec![add(W0)]), (vec![read(W0)], vec![read(W0)])], 32);
}

/// The assumption, not a proof: one host subgroup is taken to run in lockstep.
#[test]
fn accesses_of_one_subgroup_are_assumed_ordered() {
    assert_clean(&one(read(W0), write(W0)), 64);
    assert_clean(&one(add(W0), read(W0)), 64);
}

#[test]
fn two_plain_writes_are_not_reported() {
    assert_clean(&one(write(W0), write(W0)), 32);
}

#[test]
fn waiting_at_different_barriers_is_noted() {
    let split = one(barrier(), barrier());
    assert_race(&split, "different barrier instructions");
    // One subgroup split over two barriers is as wrong.
    assert_eq!(notes(&split, 64, 64).len(), 1);
    assert_clean(&[(vec![], vec![]), (vec![], vec![])], 32);
}

#[test]
fn a_later_access_of_the_readers_subgroup_hides_no_race() {
    let mut races = Races::new(32, 96);
    assert!(races.access(1, &[0], 0, Access::Write).is_empty());
    assert!(races.access(1, &[0], 40, Access::Write).is_empty());
    let found = |r: Vec<super::Race>| r.iter().map(|r| r.invocation).collect::<Vec<_>>();
    assert_eq!(found(races.access(1, &[0], 41, Access::Read)), [0]);
    assert_eq!(found(races.access(1, &[0], 1, Access::Read)), [40]);
    races.barrier();
    assert!(races.access(1, &[0], 41, Access::Read).is_empty());
}
