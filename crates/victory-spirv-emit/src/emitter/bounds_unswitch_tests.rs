//! `VICTORY_BOUNDS_UNSWITCH`: a loop run by a small interpreter stores the words of the loop as it was and makes the same
//! guarded loads, whatever the sizes; only with every bound met does it run without a select.

use std::collections::HashMap;

use super::super::tests::validate;
use super::*;

const VOID: u32 = 1;
const FN_TYPE: u32 = 2;
const BOOL: u32 = 3;
const U32: u32 = 4;
const PTR: u32 = 5;
const MAIN: u32 = 6;
/// The inputs, and where the result goes.
const SIZE: u32 = 7;
const REACH: u32 = 8;
const TRIPS: u32 = 9;
const DATA: u32 = 10;
const OUT: u32 = 11;
/// Labels of the loop.
const ENTRY: u32 = 20;
const HEAD: u32 = 21;
const TEST: u32 = 22;
const BODY: u32 = 23;
const NEXT: u32 = 24;
const AFTER: u32 = 25;
const FIRST: u32 = 100;

/// The constant `v` (under 60) is `30 + v`; the ends of the bounds are named apart.
const fn num(v: u32) -> u32 {
    30 + v
}
const ROW_END: u32 = 90;
const PART_END: u32 = 91;
const LAST: u32 = 92;
const REACH_END: u32 = 93;

struct Made {
    w: Vec<u32>,
    next: u32,
}

impl Made {
    fn op(&mut self, op: Op, o: &[u32]) {
        self.w.extend(encode(op as u32, o));
    }

    fn value(&mut self, op: Op, ty: u32, o: &[u32]) -> u32 {
        let id = self.fresh();
        self.op(op, &[&[ty, id][..], o].concat());
        id
    }

    fn fresh(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }
}

/// `acc = 0; for (i = 0; i < trips; i++) { groups x { p = reach_ok ? load : 0; acc = acc * 3 + (part_ok ? p : 0) + (size > 171 ?
/// p : 7) } if (i == 5) break; } out = acc + i`. `inside`: the size is read again on every trip. `extra` goes into the body.
fn module(groups: usize, inside: bool, extra: &[u32]) -> Vec<u8> {
    module_with(groups, inside, extra, BODY)
}

/// The same; `extra` ends in the block `tail`.
fn module_with(groups: usize, inside: bool, extra: &[u32], tail: u32) -> Vec<u8> {
    let mut m = Made { w: vec![0x0723_0203, 0x0001_0300, 0, 0, 0], next: FIRST };
    let sum = m.fresh();
    m.op(Op::Capability, &[1]);
    m.op(Op::MemoryModel, &[0, 1]);
    m.op(Op::EntryPoint, &[5, MAIN, u32::from_le_bytes(*b"main"), 0]);
    m.op(Op::ExecutionMode, &[MAIN, 17, 8, 8, 1]);
    // `RelaxedPrecision`, for the copy to have too.
    m.op(Op::Decorate, &[sum, 0]);
    m.op(Op::TypeVoid, &[VOID]);
    m.op(Op::TypeFunction, &[FN_TYPE, VOID]);
    m.op(Op::TypeBool, &[BOOL]);
    m.op(Op::TypeInt, &[U32, 32, 0]);
    m.op(Op::TypePointer, &[PTR, 6, U32]);
    for v in [SIZE, REACH, TRIPS, DATA, OUT] {
        m.op(Op::Variable, &[PTR, v, 6]);
    }
    for v in [0, 1, 2, 3, 5, 7] {
        m.op(Op::Constant, &[U32, num(v), v]);
    }
    for (id, v) in [(ROW_END, 148), (PART_END, 164), (LAST, 171), (REACH_END, 208)] {
        m.op(Op::Constant, &[U32, id, v]);
    }
    m.op(Op::Function, &[VOID, MAIN, 0, FN_TYPE]);
    m.op(Op::Label, &[ENTRY]);
    let mut size = m.value(Op::Load, U32, &[SIZE]);
    let reach = m.value(Op::Load, U32, &[REACH]);
    let trips = m.value(Op::Load, U32, &[TRIPS]);
    let row = m.value(Op::ULessThanEqual, BOOL, &[ROW_END, size]);
    let limit = m.value(Op::Select, U32, &[row, reach, num(0)]);
    let reach_ok = m.value(Op::UGreaterThanEqual, BOOL, &[limit, REACH_END]);
    let mut part_ok = m.value(Op::ULessThanEqual, BOOL, &[PART_END, size]);
    m.op(Op::Branch, &[HEAD]);

    m.op(Op::Label, &[HEAD]);
    let (i, acc, i_next) = (m.fresh(), m.fresh(), m.fresh());
    m.op(Op::Phi, &[U32, i, num(0), ENTRY, i_next, NEXT]);
    m.op(Op::Phi, &[U32, acc, num(0), ENTRY, sum, NEXT]);
    m.op(Op::LoopMerge, &[AFTER, NEXT, 0]);
    m.op(Op::Branch, &[TEST]);
    m.op(Op::Label, &[TEST]);
    let more = m.value(Op::ULessThan, BOOL, &[i, trips]);
    m.op(Op::SelectionMerge, &[BODY, 0]);
    m.op(Op::BranchConditional, &[more, BODY, AFTER]);

    m.op(Op::Label, &[BODY]);
    m.w.extend(extra);
    if inside {
        size = m.value(Op::Load, U32, &[SIZE]);
        part_ok = m.value(Op::ULessThanEqual, BOOL, &[PART_END, size]);
    }
    let (mut block, mut so_far) = (tail, acc);
    for _ in 0..groups {
        let (load, join) = (m.fresh(), m.fresh());
        let guard = if inside { part_ok } else { reach_ok };
        m.op(Op::SelectionMerge, &[join, 0]);
        m.op(Op::BranchConditional, &[guard, load, join]);
        m.op(Op::Label, &[load]);
        let word = m.value(Op::Load, U32, &[DATA]);
        m.op(Op::Branch, &[join]);
        m.op(Op::Label, &[join]);
        let got = m.value(Op::Phi, U32, &[word, load, num(0), block]);
        let part = m.value(Op::Select, U32, &[part_ok, got, num(0)]);
        let last_ok = m.value(Op::UGreaterThan, BOOL, &[size, LAST]);
        let last = m.value(Op::Select, U32, &[last_ok, got, num(7)]);
        let scaled = m.value(Op::IMul, U32, &[so_far, num(3)]);
        let both = m.value(Op::IAdd, U32, &[part, last]);
        so_far = m.value(Op::IAdd, U32, &[scaled, both]);
        block = join;
    }
    m.op(Op::IAdd, &[U32, sum, so_far, i]);
    let stop = m.value(Op::IEqual, BOOL, &[i, num(5)]);
    let go = m.fresh();
    m.op(Op::SelectionMerge, &[go, 0]);
    m.op(Op::BranchConditional, &[stop, AFTER, go]);
    m.op(Op::Label, &[go]);
    m.op(Op::Branch, &[NEXT]);
    m.op(Op::Label, &[NEXT]);
    m.op(Op::IAdd, &[U32, i_next, i, num(1)]);
    m.op(Op::Branch, &[HEAD]);

    m.op(Op::Label, &[AFTER]);
    let result = m.value(Op::Phi, U32, &[acc, TEST, sum, block]);
    let out = m.value(Op::IAdd, U32, &[result, i]);
    m.op(Op::Store, &[OUT, out]);
    m.op(Op::Return, &[]);
    m.op(Op::FunctionEnd, &[]);
    m.w[3] = m.next;
    to_bytes(&m.w)
}

/// What a run did: the word stored, the loads of [`DATA`] and the selects made.
#[derive(Debug, PartialEq)]
struct Ran {
    out: u32,
    loads: usize,
    selects: usize,
}

fn execute(module: &[u8], [size, reach, trips]: [u32; 3]) -> Ran {
    let (w, insts) = to_words(module).expect("words");
    let memory = HashMap::from([(SIZE, size), (REACH, reach), (TRIPS, trips), (DATA, 0x0123_4567)]);
    let mut v: HashMap<u32, u32> = HashMap::new();
    let mut pairs: HashMap<u32, [u32; 2]> = HashMap::new();
    let mut labels = HashMap::new();
    for (k, &i) in insts.iter().enumerate() {
        let o = ops_of(&w, i);
        if i.op == OP_LABEL {
            labels.insert(o[0], k);
        } else if i.op == Op::Constant as u32 {
            v.insert(o[1], o[2]);
        } else if i.op == OP_CONSTANT_TRUE {
            v.insert(o[1], 1);
        }
    }
    let mut ran = Ran { out: 0, loads: 0, selects: 0 };
    let (mut block, mut from, mut at) = (ENTRY, 0, labels[&ENTRY] + 1);
    for _ in 0..100_000 {
        // The phis of a block are read together.
        let mut met = Vec::new();
        while insts[at].op == OP_PHI {
            let o = ops_of(&w, insts[at]);
            let pair = o[2..].chunks(2).find(|p| p[1] == from).expect("a phi names the block the run came from");
            met.push((o[1], v[&pair[0]]));
            at += 1;
        }
        v.extend(met);
        let o = ops_of(&w, insts[at]);
        let value = |k: usize| v[&o[k]];
        let op = insts[at].op;
        let mut go = None;
        let result = match op {
            _ if op == Op::Load as u32 => {
                ran.loads += usize::from(o[2] == DATA);
                Some(memory[&o[2]])
            }
            _ if op == Op::IAdd as u32 => Some(value(2).wrapping_add(value(3))),
            _ if op == Op::IMul as u32 => Some(value(2).wrapping_mul(value(3))),
            _ if op == Op::IEqual as u32 => Some(u32::from(value(2) == value(3))),
            OP_ULE => Some(u32::from(value(2) <= value(3))),
            OP_ULT => Some(u32::from(value(2) < value(3))),
            OP_UGT_EQ => Some(u32::from(value(2) >= value(3))),
            OP_UGT => Some(u32::from(value(2) > value(3))),
            OP_LOGICAL_AND => Some(value(2) & value(3)),
            OP_COPY_OBJECT => Some(value(2)),
            _ if op == Op::CompositeConstruct as u32 => {
                pairs.insert(o[1], [value(2), value(3)]);
                None
            }
            OP_EXTRACT => Some(pairs[&o[2]][o[3] as usize]),
            OP_SELECT => {
                ran.selects += 1;
                Some(value(if value(2) != 0 { 3 } else { 4 }))
            }
            OP_SELECTION_MERGE | OP_LOOP_MERGE => None,
            OP_BRANCH => {
                go = Some(o[0]);
                None
            }
            OP_BRANCH_CONDITIONAL => {
                go = Some(if value(0) != 0 { o[1] } else { o[2] });
                None
            }
            _ if op == Op::Store as u32 => {
                ran.out = value(1);
                None
            }
            _ if op == Op::Return as u32 => return ran,
            _ => panic!("no such operation here: {op}"),
        };
        if let Some(r) = result {
            v.insert(o[1], r);
        }
        at += 1;
        if let Some(to) = go {
            (from, block) = (block, to);
            at = labels[&block] + 1;
        }
    }
    panic!("the loop did not end");
}

fn on() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_BOUNDS_UNSWITCH", "1") };
}

/// Values of [`module`]'s entry block.
const TRIPS_READ: u32 = 103;
const PART_OK: u32 = 107;
/// Labels and values of what the tests put into the body.
const SUB: [u32; 9] = [12, 13, 14, 15, 16, 17, 18, 19, 26];

/// `for (j = 0; j < 2; j++) { out = part_ok ? j : 7 }`, and the block it ends in.
fn inner_loop() -> (Vec<u32>, u32) {
    let [head, body, next, after, j, j_next, more, word, _] = SUB;
    let mut m = Made { w: Vec::new(), next: 0 };
    m.op(Op::Branch, &[head]);
    m.op(Op::Label, &[head]);
    m.op(Op::Phi, &[U32, j, num(0), BODY, j_next, next]);
    m.op(Op::ULessThan, &[BOOL, more, j, num(2)]);
    m.op(Op::LoopMerge, &[after, next, 0]);
    m.op(Op::BranchConditional, &[more, body, after]);
    m.op(Op::Label, &[body]);
    m.op(Op::Select, &[U32, word, PART_OK, j, num(7)]);
    m.op(Op::Store, &[OUT, word]);
    m.op(Op::Branch, &[next]);
    m.op(Op::Label, &[next]);
    m.op(Op::IAdd, &[U32, j_next, j, num(1)]);
    m.op(Op::Branch, &[head]);
    m.op(Op::Label, &[after]);
    (m.w, after)
}

/// A third size (the trips) tested behind `trips == 1`, and the block it ends in; `always`: on every trip.
fn side_path(always: bool) -> (Vec<u32>, u32) {
    let [side, after, once, ok, word, ..] = SUB;
    let mut m = Made { w: Vec::new(), next: 0 };
    let test = |m: &mut Made| {
        m.op(Op::UGreaterThan, &[BOOL, ok, TRIPS_READ, LAST]);
        m.op(Op::Select, &[U32, word, ok, num(1), num(7)]);
        m.op(Op::Store, &[OUT, word]);
    };
    if always {
        test(&mut m);
    }
    m.op(Op::IEqual, &[BOOL, once, TRIPS_READ, num(1)]);
    m.op(Op::SelectionMerge, &[after, 0]);
    m.op(Op::BranchConditional, &[once, side, after]);
    m.op(Op::Label, &[side]);
    if !always {
        test(&mut m);
    }
    m.op(Op::Branch, &[after]);
    m.op(Op::Label, &[after]);
    (m.w, after)
}

/// The compares of the test before the loop.
fn asked(module: &[u8]) -> usize {
    let (_, insts) = to_words(module).expect("words");
    let label = insts.iter().skip_while(|i| i.op != OP_LABEL).skip(1).position(|i| i.op == OP_LABEL).expect("a second block");
    let first = insts.iter().position(|i| i.op == OP_LABEL).expect("a block") + 1 + label;
    insts[first + 1..].iter().take_while(|i| i.op != OP_SELECTION_MERGE).filter(|i| i.op != OP_LOGICAL_AND).count()
}

#[test]
fn outer_copies_a_loop_with_the_loops_in_it() {
    let (extra, tail) = inner_loop();
    let old = module_with(3, false, &extra, tail);
    assert_eq!(validate(&old), None);
    assert_eq!(run(&old, Mode::Inner), (old.clone(), 0), "neither loop alone qualifies");
    // SAFETY: as in `on`.
    unsafe { std::env::set_var("VICTORY_BOUNDS_UNSWITCH", "outer") };
    let mut new = old.clone();
    apply(crate::module::Stage::Compute, &mut new);
    assert_eq!(validate(&new), None);
    assert_eq!(count(&new, Op::LoopMerge), 4, "two loops twice, none a third time");
    for size in [0, 147, 148, 163, 164, 171, 172, u32::MAX] {
        for reach in [0, 207, 208, u32::MAX] {
            for trips in [0, 1, 3, 9] {
                let given = [size, reach, trips];
                let (was, is) = (execute(&old, given), execute(&new, given));
                assert_eq!((is.out, is.loads), (was.out, was.loads), "{given:?}");
                let fast = size >= 172 && reach >= 208;
                assert_eq!(is.selects, if fast { 1 } else { was.selects }, "{given:?}");
            }
        }
    }
}

#[test]
fn outer_asks_only_for_sizes_of_every_trip() {
    for (always, compares) in [(false, 2), (true, 3)] {
        let (extra, tail) = side_path(always);
        let old = module_with(3, false, &extra, tail);
        assert_eq!(validate(&old), None);
        let (new, loops) = run(&old, Mode::Outer);
        assert_eq!(loops, 1);
        assert_eq!(validate(&new), None);
        assert_eq!(asked(&new), compares, "always: {always}");
        for trips in [0, 1, 3] {
            for size in [171, 172] {
                let given = [size, 208, trips];
                let (was, is) = (execute(&old, given), execute(&new, given));
                assert_eq!((is.out, is.loads), (was.out, was.loads), "{given:?}");
            }
        }
        // The side path keeps its one select; the rest of the loop has none.
        let is = execute(&new, [172, 208, 1]);
        assert_eq!(is.selects, if always { execute(&old, [172, 208, 1]).selects } else { 2 });
    }
}

fn count(module: &[u8], op: Op) -> usize {
    to_words(module).expect("words").1.iter().filter(|i| i.op == op as u32).count()
}

#[test]
fn the_same_words_and_loads_for_every_size() {
    on();
    let old = module(3, false, &[]);
    assert_eq!(validate(&old), None);
    let mut new = old.clone();
    apply(crate::module::Stage::Compute, &mut new);
    assert_eq!(validate(&new), None);
    assert_eq!(count(&new, Op::LoopMerge), 2);
    for size in [0, 147, 148, 149, 163, 164, 165, 171, 172, 173, u32::MAX] {
        for reach in [0, 207, 208, 209, u32::MAX] {
            for trips in [0, 1, 3, 9] {
                let given = [size, reach, trips];
                let (was, is) = (execute(&old, given), execute(&new, given));
                assert_eq!((is.out, is.loads), (was.out, was.loads), "{given:?}");
                // 171 is the last size `size > 171` refuses: one row of the view short is the loop as it was.
                let fast = size >= 172 && reach >= 208;
                assert_eq!(is.selects, if fast { 1 } else { was.selects }, "{given:?}");
            }
        }
    }
}

#[test]
fn one_compare_a_size_stands_before_the_loop() {
    let old = module(3, false, &[]);
    let (new, loops) = run(&old, Mode::Inner);
    assert_eq!(loops, 1);
    assert_eq!(validate(&new), None);
    let (w, insts) = to_words(&new).expect("words");
    let entry = insts
        .windows(4)
        .find(|i| i[2].op == OP_LOGICAL_AND && i[3].op == OP_SELECTION_MERGE)
        .expect("two tests, their conjunction, the branch");
    assert_eq!([entry[0].op, entry[1].op], [OP_UGT, OP_UGT_EQ]);
    assert_eq!([ops_of(&w, entry[0])[3], ops_of(&w, entry[1])[3]], [LAST, REACH_END], "the largest end of each size");
    assert_eq!(count(&new, Op::Decorate), 2, "the copy keeps its decorations");
    // The same module again, and nothing left to do.
    assert_eq!(run(&old, Mode::Inner).0, new);
}

#[test]
fn unset_is_outer_for_compute_and_off_for_the_rest() {
    use crate::module::Stage;
    let old = module(3, false, &[]);
    let with = |value: Option<&str>, stage| {
        // SAFETY: as in `on`.
        unsafe {
            match value {
                Some(v) => std::env::set_var("VICTORY_BOUNDS_UNSWITCH", v),
                None => std::env::remove_var("VICTORY_BOUNDS_UNSWITCH"),
            }
        }
        let mut new = old.clone();
        apply(stage, &mut new);
        new
    };
    assert_ne!(with(None, Stage::Compute), old);
    assert_eq!(with(None, Stage::Compute), with(Some("outer"), Stage::Compute));
    for stage in [Stage::Pixel, Stage::Mesh, Stage::Vertex] {
        assert_eq!(with(None, stage), old);
    }
    assert_eq!(with(Some("0"), Stage::Compute), old);
}

#[test]
fn what_does_not_qualify_stays() {
    for (why, m) in [
        ("two groups are six uses", module(2, false, &[])),
        ("the size is read in the loop", module(4, true, &[])),
        ("lanes in different copies would miss each other at the barrier", module(3, false, &encode(224, &[num(2), num(2), num(0)]))),
    ] {
        assert_eq!(validate(&m), None, "{why}");
        assert_eq!(run(&m, Mode::Inner), (m.clone(), 0), "{why}");
    }
}

/// `module` with `global` before its functions, `entry` at the end of the entry block, and each instruction passed by `edit`.
fn patched(module: &[u8], global: &[u32], entry: &[u32], mut edit: impl FnMut(u32, &mut Vec<u32>) -> u32) -> Vec<u8> {
    let (w, insts) = to_words(module).expect("words");
    let mut out = w[..5].to_vec();
    let (mut functions, mut blocks) = (0, 0);
    for &i in &insts {
        if i.op == OP_FUNCTION {
            functions += 1;
            if functions == 1 {
                out.extend(global);
            }
        }
        if i.op == OP_BRANCH && blocks == 0 {
            blocks = 1;
            out.extend(entry);
        }
        let mut o = ops_of(&w, i).to_vec();
        let op = edit(i.op, &mut o);
        out.extend(encode(op, &o));
    }
    to_bytes(&out)
}

/// Values of [`module`]'s entry block, and ids for what the tests below add.
const SIZE_READ: u32 = 101;
const REACH_READ: u32 = 102;
const PAIR_TYPE: u32 = 27;
const PAIR: u32 = 28;

#[test]
fn a_field_taken_in_the_loop_of_a_record_read_before_it_counts() {
    let field = SUB[0];
    let extract = encode(OP_EXTRACT, &[U32, field, PAIR, 0]);
    let old = patched(
        &module(3, false, &extract),
        &encode(Op::TypeVector as u32, &[PAIR_TYPE, U32, 2]),
        &encode(Op::CompositeConstruct as u32, &[PAIR_TYPE, PAIR, SIZE_READ, REACH_READ]),
        |op, o| {
            if op == OP_UGT && o[3] == LAST {
                o[2] = field;
            }
            op
        },
    );
    assert_eq!(validate(&old), None);
    for mode in [Mode::Inner, Mode::Outer] {
        let (new, loops) = run(&old, mode);
        assert_eq!(loops, 1);
        assert_eq!(validate(&new), None);
        for size in [0, 148, 164, 171, 172, u32::MAX] {
            for reach in [207, 208] {
                let given = [size, reach, 3];
                let (was, is) = (execute(&old, given), execute(&new, given));
                assert_eq!((is.out, is.loads), (was.out, was.loads), "{given:?}");
                let fast = size >= 172 && reach >= 208;
                assert_eq!(is.selects, if fast { 1 } else { was.selects }, "{given:?}");
            }
        }
    }
}

#[test]
fn subgroup_operations_need_sizes_no_lane_differs_in() {
    let [read, read_type, label, elected, word, ..] = SUB;
    let base = module(3, false, &encode(333, &[BOOL, elected, num(3)]));
    // Both sizes come from `read()`, whose body is given; `fill`: blocks before the entry block.
    let with = |body: &[u32], fill: &[u32]| {
        let called = patched(&base, &encode(Op::TypeFunction as u32, &[read_type, U32]), &[], |op, o| {
            if op == Op::Load as u32 && (o[1] == SIZE_READ || o[1] == REACH_READ) {
                o[2] = read;
                return Op::FunctionCall as u32;
            }
            op
        });
        let (mut w, insts) = to_words(&called).expect("words");
        let entry = insts.iter().find(|i| i.op == OP_LABEL).expect("a block").at;
        w.splice(entry..entry, fill.iter().copied());
        w.splice(5..5, encode(Op::Capability as u32, &[61]));
        w.extend(encode(OP_FUNCTION, &[U32, read, 0, read_type]));
        w.extend(encode(OP_LABEL, &[label]));
        w.extend(body);
        w.extend(encode(OP_FUNCTION_END, &[]));
        to_bytes(&w)
    };
    let back = |id: u32| encode(Op::ReturnValue as u32, &[id]);
    let same = with(&back(num(7)), &[]);
    assert_eq!(validate(&same), None);
    let (new, loops) = run(&same, Mode::Outer);
    assert_eq!((loops, validate(&new)), (1, None));
    assert_eq!(run(&same, Mode::Inner).1, 0, "`=1` is as it was");
    assert_eq!(run(&base, Mode::Outer).1, 0, "read without a call from a lane's own variable");

    // The size is a variable's; how it was filled decides.
    let own = [encode(Op::Load as u32, &[U32, word, DATA]), back(word)].concat();
    let [.., first, side, given, asks] = SUB;
    let load = encode(Op::Load as u32, &[U32, given, TRIPS]);
    let store = |value: u32| encode(Op::Store as u32, &[DATA, value]);
    let to_entry = encode(OP_BRANCH, &[ENTRY]);
    let open = [encode(OP_LABEL, &[first]), load].concat();
    let plain = |value: u32| [open.clone(), store(value), to_entry.clone()].concat();
    let behind = |left: u32| {
        [
            open.clone(),
            encode(Op::IEqual as u32, &[BOOL, asks, left, num(7)]),
            encode(OP_SELECTION_MERGE, &[ENTRY, 0]),
            encode(OP_BRANCH_CONDITIONAL, &[asks, side, ENTRY]),
            encode(OP_LABEL, &[side]),
            store(num(7)),
            to_entry.clone(),
        ]
        .concat()
    };
    for (why, fill, loops) in [
        ("never filled", Vec::new(), 0),
        ("a constant", plain(num(7)), 1),
        ("a lane's own value", plain(given), 0),
        ("behind a branch all lanes take alike", behind(num(5)), 1),
        ("behind a branch lanes differ in", behind(given), 0),
    ] {
        let old = with(&own, &fill);
        assert_eq!(validate(&old), None, "{why}");
        let (new, copied) = run(&old, Mode::Outer);
        assert_eq!((copied, validate(&new)), (loops, None), "{why}");
    }
}

#[test]
fn min_pct_skips_sparse_loops_and_keeps_dense_ones() {
    // 4 groups = 12 sites; padding the loop body with 1600 inert OpCopyObject ops drops density below 1%.
    let mut pad = Vec::new();
    let mut next = 9000u32;
    for _ in 0..1600 {
        pad.extend(encode(OP_COPY_OBJECT, &[U32, next, num(0)]));
        next += 1;
    }
    let mut sparse = module(4, false, &pad);
    // Bump header bound past our padded IDs.
    let mut w: Vec<u32> = sparse.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    w[3] = w[3].max(next);
    sparse = to_bytes(&w);
    assert_eq!(validate(&sparse), None);
    assert_eq!(run_min_pct(&sparse, Mode::Outer, 0).1, 1, "without density floor, sparse loop still clones");
    assert_eq!(run_min_pct(&sparse, Mode::Outer, 1).1, 0, "min_pct=1 rejects <1% density loop");

    let dense = module(4, false, &[]);
    assert_eq!(validate(&dense), None);
    let (out, copied) = run_min_pct(&dense, Mode::Outer, 1);
    assert_eq!((copied, validate(&out)), (1, None), "dense loop still unswitches at min_pct=1");
}
