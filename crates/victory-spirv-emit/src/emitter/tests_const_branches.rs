//! `const_branches::fold` on small hand-written compute modules: the arm a constant condition does not take is
//! deleted with its values, phis lose the pairs of the removed edges, a loop that cannot repeat becomes plain code, a
//! merge block a kept header names stays as `OpUnreachable`, and every result validates.

use victory_spirv::parse::parse;

use super::const_branches::fold;
use super::tests::validate;

const VOID: u32 = 1;
const FN_TY: u32 = 2;
const BOOL: u32 = 3;
const INT: u32 = 4;
const TRUE: u32 = 5;
const FALSE: u32 = 6;
const SEVEN: u32 = 7;
const MAIN: u32 = 10;
const RUNTIME: u32 = 11; // a bool loaded from memory: not a constant

fn op(code: u32, ops: &[u32]) -> Vec<u32> {
    std::iter::once((((ops.len() + 1) as u32) << 16) | code).chain(ops.iter().copied()).collect()
}

/// A module whose `main` has the blocks `body` (words of its instructions after `OpFunction`). `names` are `(id, name)`.
fn module(body: &[Vec<u32>], names: &[(u32, u32)]) -> Vec<u8> {
    let mut w: Vec<u32> = vec![victory_spirv::MAGIC, victory_spirv::VERSION, 0, 100, 0];
    w.extend(op(17, &[1])); // OpCapability Shader
    w.extend(op(14, &[0, 1])); // OpMemoryModel Logical GLSL450
    w.extend(op(15, &[5, MAIN, 0x6e69_616d, 0])); // OpEntryPoint GLCompute %main "main"
    w.extend(op(16, &[MAIN, 17, 1, 1, 1])); // OpExecutionMode LocalSize 1 1 1
    for &(id, ch) in names {
        w.extend(op(5, &[id, ch])); // OpName
    }
    w.extend(op(19, &[VOID]));
    w.extend(op(33, &[FN_TY, VOID]));
    w.extend(op(20, &[BOOL]));
    w.extend(op(21, &[INT, 32, 0]));
    w.extend(op(41, &[BOOL, TRUE]));
    w.extend(op(42, &[BOOL, FALSE]));
    w.extend(op(43, &[INT, SEVEN, 7]));
    w.extend(op(32, &[8, 6, INT])); // %8 = OpTypePointer Private int
    w.extend(op(59, &[8, 9, 6])); // %9 = OpVariable Private
    w.extend(op(54, &[VOID, MAIN, 0, FN_TY]));
    for b in body {
        w.extend(b);
    }
    w.extend(op(56, &[]));
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn label(id: u32) -> Vec<u32> {
    op(248, &[id])
}
fn branch(to: u32) -> Vec<u32> {
    op(249, &[to])
}
fn cond(c: u32, t: u32, f: u32) -> Vec<u32> {
    op(250, &[c, t, f])
}
fn sel_merge(m: u32) -> Vec<u32> {
    op(247, &[m, 0])
}
fn loop_merge(m: u32, c: u32) -> Vec<u32> {
    op(246, &[m, c, 0])
}
fn add(id: u32) -> Vec<u32> {
    op(128, &[INT, id, SEVEN, SEVEN])
}
fn ret() -> Vec<u32> {
    op(253, &[])
}
fn phi2(id: u32, a: (u32, u32), b: (u32, u32)) -> Vec<u32> {
    op(245, &[INT, id, a.0, a.1, b.0, b.1])
}
fn ops_of(m: &[u8]) -> Vec<u32> {
    parse(m).unwrap().iter().skip_while(|i| i.op != 54).map(|i| i.op).collect()
}
fn valid(m: &[u8]) {
    if let Some(why) = validate(m) {
        panic!("invalid: {why}");
    }
}

/// `if (c) { 30 = 7 + 7 } else { 31 = 7 + 7 }; 32 = phi(30, 31)`, with names on both values.
fn diamond(c: u32) -> Vec<u8> {
    module(
        &[
            label(20), sel_merge(23), cond(c, 21, 22),
            label(21), add(30), branch(23),
            label(22), add(31), branch(23),
            label(23), phi2(32, (30, 21), (31, 22)), op(62, &[9, 32]), ret(),
        ],
        &[(30, 0x61), (31, 0x62)],
    )
}

#[test]
fn a_true_condition_keeps_its_first_arm_and_trims_the_phi() {
    let before = diamond(TRUE);
    valid(&before);
    let after = fold(&before).expect("folds");
    valid(&after);
    let code = parse(&after).unwrap();
    // No selection merge, no conditional, one add, the phi has one pair.
    assert!(code.iter().all(|i| i.op != 247 && i.op != 250));
    assert_eq!(code.iter().filter(|i| i.op == 128).count(), 1);
    let phi = code.iter().find(|i| i.op == 245).unwrap();
    assert_eq!(phi.operands(), &[INT, 32, 30, 21]);
    // The dead value's name is gone, the live one's stays.
    let names: Vec<u32> = code.iter().filter(|i| i.op == 5).map(|i| i.operands()[0]).collect();
    assert_eq!(names, [30]);
}

#[test]
fn a_false_condition_keeps_its_second_arm() {
    let after = fold(&diamond(FALSE)).expect("folds");
    valid(&after);
    let code = parse(&after).unwrap();
    let phi = code.iter().find(|i| i.op == 245).unwrap();
    assert_eq!(phi.operands(), &[INT, 32, 31, 22]);
    let names: Vec<u32> = code.iter().filter(|i| i.op == 5).map(|i| i.operands()[0]).collect();
    assert_eq!(names, [31]);
}

#[test]
fn a_run_time_condition_is_left_alone() {
    let m = module(
        &[
            label(19), op(61, &[BOOL, RUNTIME, 99]), ret(),
        ],
        &[],
    );
    // No constant branch at all: nothing to do (the module need not even validate for this).
    assert!(fold(&m).is_none());
    // Same shape as `diamond`, condition not a constant: the id 77 is a plain value.
    let w = module(
        &[
            label(20), op(61, &[INT, 70, 9]), op(170, &[BOOL, 77, 70, SEVEN]),
            sel_merge(23), cond(77, 21, 22),
            label(21), add(30), branch(23),
            label(22), add(31), branch(23),
            label(23), phi2(32, (30, 21), (31, 22)), op(62, &[9, 32]), ret(),
        ],
        &[],
    );
    assert!(fold(&w).is_none());
}

#[test]
fn a_loop_without_a_surviving_back_edge_becomes_plain_code() {
    // The header's condition is false: the loop exits at once, the body and continue block are unreachable.
    let m = module(
        &[
            label(19), branch(20),
            label(20), add(30), loop_merge(22, 24), cond(FALSE, 21, 22),
            label(21), add(31), branch(24),
            label(24), branch(20),
            label(22), ret(),
        ],
        &[],
    );
    valid(&m);
    let after = fold(&m).expect("folds");
    valid(&after);
    let ops = ops_of(&after);
    assert!(!ops.contains(&246), "no loop merge");
    assert_eq!(parse(&after).unwrap().iter().filter(|i| i.op == 128).count(), 1);
}

#[test]
fn a_loop_that_still_repeats_keeps_its_merge_and_an_unreachable_exit_stays_a_stub() {
    // `while (true)`: the exit block 22 is named by the loop merge and nothing reaches it.
    let m = module(
        &[
            label(19), branch(20),
            label(20), loop_merge(22, 24), cond(TRUE, 21, 22),
            label(21), add(30), branch(24),
            label(24), branch(20),
            label(22), ret(),
        ],
        &[],
    );
    valid(&m);
    let after = fold(&m).expect("folds");
    valid(&after);
    let code = parse(&after).unwrap();
    assert!(code.iter().any(|i| i.op == 246));
    assert!(code.iter().all(|i| i.op != 250));
    let at = code.iter().position(|i| i.op == 248 && i.operands()[0] == 22).expect("the merge block stays");
    assert_eq!(code[at + 1].op, 255, "as OpUnreachable");
}

#[test]
fn a_dead_arm_with_its_own_merge_is_deleted_whole() {
    // Outer if(runtime) { inner if(true) { return } else { x } } merge: the inner merge 25 is only reached from the dead arm.
    let m = module(
        &[
            label(19), op(61, &[INT, 70, 9]), op(170, &[BOOL, 77, 70, SEVEN]), sel_merge(23), cond(77, 20, 23),
            label(20), sel_merge(25), cond(TRUE, 21, 22),
            label(21), ret(),
            label(22), add(31), branch(25),
            label(25), branch(23),
            label(23), ret(),
        ],
        &[],
    );
    valid(&m);
    let after = fold(&m).expect("folds");
    valid(&after);
    let ops = ops_of(&after);
    assert_eq!(ops.iter().filter(|&&o| o == 128).count(), 0, "the dead arm's add is gone");
}

#[test]
fn a_module_with_no_constant_branch_is_not_rewritten() {
    assert!(fold(&module(&[label(19), ret()], &[])).is_none());
}
