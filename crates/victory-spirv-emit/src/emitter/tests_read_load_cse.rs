//! `VICTORY_READ_LOAD_CSE` on hand-made modules: which loads merge and which never do, what refuses a module, and that the
//! module left computes the words of the one before, over random nests of branches and loops.

use std::collections::HashSet;

use super::super::guard_spv::encode;
use super::super::sim::{self, Val, mem::Hooks};
use super::super::tests::{count, validate};
use super::*;

#[path = "tests_read_load_cse_fresh.rs"]
mod fresh;

pub(in crate::emitter) const VOID: u32 = 1;
pub(in crate::emitter) const FN_TYPE: u32 = 2;
pub(in crate::emitter) const BOOL: u32 = 3;
pub(in crate::emitter) const U32: u32 = 4;
pub(in crate::emitter) const U64: u32 = 5;
/// Pointers to a `u32` and to a `u64` of title memory.
pub(in crate::emitter) const PTR: u32 = 6;
pub(in crate::emitter) const PTR64: u32 = 7;
pub(in crate::emitter) const PRIVATE: u32 = 8;
pub(in crate::emitter) const MAIN: u32 = 9;
pub(in crate::emitter) const V3: u32 = 10;
pub(in crate::emitter) const INPUT: u32 = 11;
pub(in crate::emitter) const LOCAL: u32 = 12;
pub(in crate::emitter) const F32: u32 = 13;
pub(in crate::emitter) const GLSL: u32 = 14;
/// `u32` constants.
pub(in crate::emitter) const ZERO: u32 = 15;
pub(in crate::emitter) const ONE: u32 = 16;
pub(in crate::emitter) const TWO: u32 = 17;
pub(in crate::emitter) const THREE: u32 = 18;
/// `AcquireRelease | WorkgroupMemory`.
pub(in crate::emitter) const SEMANTICS: u32 = 19;
/// `u64` constants: an address, four, and the page of zeros.
pub(in crate::emitter) const A: u32 = 20;
pub(in crate::emitter) const FOUR: u32 = 21;
pub(in crate::emitter) const PAGE: u32 = 22;
/// Four private results.
pub(in crate::emitter) const OUT: u32 = 23;
pub(in crate::emitter) const OUTS: u32 = 4;
pub(in crate::emitter) const ENTRY: u32 = 30;
/// `x == 0` and `x < 3` of the invocation's place.
pub(in crate::emitter) const IS_ZERO: u32 = 33;
pub(in crate::emitter) const IS_LOW: u32 = 34;
/// The first id of a test's own.
pub(in crate::emitter) const FREE: u32 = 40;
pub(in crate::emitter) const BOUND: u32 = 40_000;

pub(in crate::emitter) const AT: u64 = 0x1000;
pub(in crate::emitter) const ZEROS: u64 = 0x9000;

pub(in crate::emitter) fn op(op: Op, o: &[u32]) -> Vec<u32> {
    encode(op as u32, o)
}
pub(in crate::emitter) fn ptr(id: u32, address: u32) -> Vec<u32> {
    op(Op::ConvertUToPtr, &[PTR, id, address])
}
pub(in crate::emitter) fn load(id: u32, pointer: u32) -> Vec<u32> {
    op(Op::Load, &[U32, id, pointer, 2, 4])
}
/// A load through a pointer of its own: `id` and `id + 1`.
pub(in crate::emitter) fn read(id: u32, address: u32) -> Vec<u32> {
    [ptr(id + 1, address), load(id, id + 1)].concat()
}
pub(in crate::emitter) fn keep(out: u32, value: u32) -> Vec<u32> {
    op(Op::Store, &[OUT + out, value])
}
pub(in crate::emitter) fn label(id: u32) -> Vec<u32> {
    op(Op::Label, &[id])
}
pub(in crate::emitter) fn branch(to: u32) -> Vec<u32> {
    op(Op::Branch, &[to])
}
/// `if (cond) goto yes else goto no`, both ending at `merge`.
pub(in crate::emitter) fn split(cond: u32, yes: u32, no: u32, merge: u32) -> Vec<u32> {
    [op(Op::SelectionMerge, &[merge, 0]), op(Op::BranchConditional, &[cond, yes, no])].concat()
}

/// What a module has besides `main`'s body.
#[derive(Default)]
pub(in crate::emitter) struct Extra {
    /// Execution modes and decorations, then globals, as instructions.
    pub(in crate::emitter) notes: Vec<Vec<u32>>,
    pub(in crate::emitter) globals: Vec<Vec<u32>>,
    /// Module-scope variables to name in the entry point's interface.
    pub(in crate::emitter) interface: Vec<u32>,
    /// Functions after `main`.
    pub(in crate::emitter) functions: Vec<Vec<u32>>,
}

/// `body` runs after the entry block's first instructions and ends without its return.
pub(in crate::emitter) fn module_with(extra: &Extra, body: &[Vec<u32>]) -> Vec<u8> {
    let mut w = vec![victory_spirv::MAGIC, 0x0001_0600, 0, BOUND, 0];
    let mut add = |code: Op, o: &[u32]| w.extend(encode(code as u32, o));
    // Shader, Int64, PhysicalStorageBufferAddresses.
    for c in [1, 11, 5347] {
        add(Op::Capability, &[c]);
    }
    add(Op::ExtInstImport, &[&[GLSL][..], &[*b"GLSL", *b".std", *b".450", [0; 4]].map(u32::from_le_bytes)].concat());
    add(Op::MemoryModel, &[5348, 1]);
    let outs: Vec<u32> = (OUT..OUT + OUTS).collect();
    let name = [u32::from_le_bytes(*b"main"), 0];
    add(Op::EntryPoint, &[&[5, MAIN][..], &name, &[LOCAL], &outs, &extra.interface].concat());
    add(Op::ExecutionMode, &[MAIN, 17, 8, 1, 1]);
    w.extend(extra.notes.concat());
    let mut add = |code: Op, o: &[u32]| w.extend(encode(code as u32, o));
    add(Op::Decorate, &[LOCAL, 11, 27]);
    add(Op::TypeVoid, &[VOID]);
    add(Op::TypeFunction, &[FN_TYPE, VOID]);
    add(Op::TypeBool, &[BOOL]);
    add(Op::TypeInt, &[U32, 32, 0]);
    add(Op::TypeInt, &[U64, 64, 0]);
    add(Op::TypeFloat, &[F32, 32]);
    add(Op::TypeVector, &[V3, U32, 3]);
    add(Op::TypePointer, &[PTR, 5349, U32]);
    add(Op::TypePointer, &[PTR64, 5349, U64]);
    add(Op::TypePointer, &[PRIVATE, 6, U32]);
    add(Op::TypePointer, &[INPUT, 1, V3]);
    for (id, v) in [(ZERO, 0), (ONE, 1), (TWO, 2), (THREE, 3), (SEMANTICS, 0x108)] {
        add(Op::Constant, &[U32, id, v]);
    }
    for (id, v) in [(A, AT), (FOUR, 4), (PAGE, ZEROS)] {
        add(Op::Constant, &[U64, id, v as u32, 0]);
    }
    add(Op::Variable, &[INPUT, LOCAL, 1]);
    for &out in &outs {
        add(Op::Variable, &[PRIVATE, out, 6, ZERO]);
    }
    w.extend(extra.globals.concat());
    let mut add = |code: Op, o: &[u32]| w.extend(encode(code as u32, o));
    add(Op::Function, &[VOID, MAIN, 0, FN_TYPE]);
    add(Op::Label, &[ENTRY]);
    add(Op::Load, &[V3, 31, LOCAL]);
    add(Op::CompositeExtract, &[U32, 32, 31, 0]);
    add(Op::IEqual, &[BOOL, IS_ZERO, 32, ZERO]);
    add(Op::ULessThan, &[BOOL, IS_LOW, 32, THREE]);
    w.extend(body.concat());
    w.extend(op(Op::Return, &[]));
    w.extend(op(Op::FunctionEnd, &[]));
    w.extend(extra.functions.concat());
    to_bytes(&w)
}

pub(in crate::emitter) fn module(body: &[Vec<u32>]) -> Vec<u8> {
    module_with(&Extra::default(), body)
}

/// Read-only memory: a word that names its address, and zeros in the page of zeros. `AT + 0x100` holds the address `AT`.
#[derive(Default)]
pub(in crate::emitter) struct Memory {
    pub(in crate::emitter) loads: Vec<u64>,
}

impl Hooks for Memory {
    fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
        None
    }
    fn load(&mut self, address: u64, _: u32) -> u64 {
        self.loads.push(address);
        match address {
            0x1100 => AT,
            ZEROS.. => 0,
            _ => address.wrapping_mul(0x9E37_79B1) & 0xFFFF_FFFF,
        }
    }
    fn store(&mut self, address: u64, _: u32, _: u64) {
        panic!("a store at {address:#x}");
    }
    fn lane(&self) -> u32 {
        0
    }
}

/// The results of the invocation at `x`, and the addresses it read.
pub(in crate::emitter) fn results(m: &[u8], x: u32) -> (Vec<Option<u32>>, Vec<u64>) {
    let mut memory = Memory::default();
    let place = Val::Comp(vec![Val::Int(x), Val::Int(0), Val::Int(0)]);
    let end = sim::run_hooked(m, &[(27, place)], &mut memory);
    ((OUT..OUT + OUTS).map(|v| end.vars[&v].bits()).collect(), memory.loads)
}

/// Both modules are valid and compute the same, and the second reads only what the first does, no more often.
pub(in crate::emitter) fn agree(before: &[u8], after: &[u8]) {
    assert_eq!(validate(before), None);
    assert_eq!(validate(after), None);
    for x in [0, 1, 5] {
        let ((a, reads), (b, fewer)) = (results(before, x), results(after, x));
        assert_eq!(a, b, "x {x}");
        assert!(fewer.len() <= reads.len(), "x {x}: {} -> {} loads", reads.len(), fewer.len());
        let places = |l: &[u64]| l.iter().copied().collect::<HashSet<_>>();
        assert_eq!(places(&reads), places(&fewer), "x {x}");
    }
}

/// `m` with `gone` of its loads merged.
fn merges(m: &[u8], gone: usize) -> Vec<u8> {
    let out = run(m).expect("loads merge");
    agree(m, &out);
    assert_eq!(count(m, Op::Load) - count(&out, Op::Load), gone);
    out
}

#[test]
fn a_repeat_in_one_block_merges_through_equal_pointers() {
    let m = module(&[read(40, A), read(42, A), keep(0, 40), keep(1, 42)]);
    let out = merges(&m, 1);
    assert_eq!(results(&out, 0).1, [AT]);
}

#[test]
fn a_load_answers_both_arms_and_the_block_after_them() {
    let m = module(&[
        read(40, A), keep(0, 40), split(IS_ZERO, 50, 51, 52),
        label(50), read(42, A), keep(1, 42), branch(52),
        label(51), read(44, A), keep(2, 44), branch(52),
        label(52), read(46, A), keep(3, 46),
    ]);
    merges(&m, 3);
}

#[test]
fn arms_answer_neither_each_other_nor_the_block_after_them() {
    let m = module(&[
        split(IS_ZERO, 50, 51, 52),
        label(50), read(40, A), keep(0, 40), branch(52),
        label(51), read(42, A), keep(1, 42), branch(52),
        label(52), read(44, A), keep(2, 44),
    ]);
    assert_eq!(validate(&m), None);
    assert!(run(&m).is_none());
}

/// A load before a loop answers the one in it; two of one trip merge, and each trip still reads its own address.
#[test]
fn a_loop_reuses_the_load_before_it_and_reads_a_new_address_each_trip() {
    let m = module(&[
        read(40, A), keep(0, 40), branch(50),
        label(50),
        op(Op::Phi, &[U32, 42, ZERO, ENTRY, 43, 52]),
        op(Op::LoopMerge, &[53, 52, 0]), branch(51),
        label(51),
        read(60, A), keep(1, 60),
        op(Op::UConvert, &[U64, 62, 42]), op(Op::IMul, &[U64, 63, 62, FOUR]), op(Op::IAdd, &[U64, 64, 63, A]),
        read(65, 64), read(67, 64),
        op(Op::Load, &[U32, 69, OUT + 2]), op(Op::IMul, &[U32, 70, 69, THREE]), op(Op::IAdd, &[U32, 71, 70, 65]),
        op(Op::IAdd, &[U32, 72, 71, 67]), keep(2, 72), branch(52),
        label(52),
        op(Op::IAdd, &[U32, 43, 42, ONE]), op(Op::ULessThan, &[BOOL, 73, 43, THREE]),
        op(Op::BranchConditional, &[73, 50, 53]),
        label(53),
    ]);
    let out = merges(&m, 2);
    assert_eq!(results(&out, 0).1, [AT, AT, AT + 4, AT + 8]);
}

/// A phi keeps the value of the edge it had: the merged load is named by the one before the branch.
#[test]
fn a_phi_of_a_merged_load_takes_the_dominating_one() {
    let m = module(&[
        read(40, A), keep(0, 40), split(IS_ZERO, 50, 51, 51),
        label(50), read(42, A), branch(51),
        label(51), op(Op::Phi, &[U32, 44, 42, 50, ZERO, ENTRY]), keep(1, 44),
    ]);
    merges(&m, 1);
}

/// Pointers read through merged loads become equal in turn.
#[test]
fn a_chain_of_pointers_merges_to_its_end() {
    let far = |id: u32| {
        [
            op(Op::ConvertUToPtr, &[PTR64, id, 40]),
            op(Op::Load, &[U64, id + 1, id, 2, 8]),
            read(id + 2, id + 1),
        ]
        .concat()
    };
    let start = Extra { globals: vec![op(Op::Constant, &[U64, 40, 0x1100, 0])], ..Extra::default() };
    let m = module_with(&start, &[far(50), far(60), keep(0, 52), keep(1, 62)]);
    let out = merges(&m, 2);
    assert_eq!(results(&out, 0).1, [0x1100, AT]);
}

fn guarded(id: u32, cond: u32) -> Vec<u32> {
    [op(Op::Select, &[U64, id + 2, cond, A, PAGE]), read(id, id + 2)].concat()
}

/// The address carries the guard: one condition merges, and a refused address still reads the zeros.
#[test]
fn one_guard_merges_and_a_refused_address_reads_zero() {
    let m = module(&[guarded(40, IS_LOW), guarded(44, IS_LOW), keep(0, 40), keep(1, 44)]);
    let out = merges(&m, 1);
    assert_eq!(results(&out, 5), (vec![Some(0); 4], vec![ZEROS]));
    assert_ne!(results(&out, 1).0[0], Some(0));
    assert!(run(&module(&[guarded(40, IS_LOW), guarded(44, IS_ZERO), keep(0, 40), keep(1, 44)])).is_none());
}

#[test]
fn another_type_alignment_address_or_a_decoration_does_not_merge() {
    let float = Extra { globals: vec![op(Op::TypePointer, &[40, 5349, F32])], ..Extra::default() };
    let loose = Extra { notes: vec![op(Op::Decorate, &[44, 0])], ..Extra::default() };
    let next = [op(Op::IAdd, &[U64, 46, A, FOUR]), read(44, 46)].concat();
    let cases = [
        ("alignment", Extra::default(), [ptr(45, A), op(Op::Load, &[U32, 44, 45, 2, 8])].concat()),
        ("address", Extra::default(), next),
        ("relaxed", loose, read(44, A)),
        (
            "type",
            float,
            [
                op(Op::ConvertUToPtr, &[40, 45, A]),
                op(Op::Load, &[F32, 46, 45, 2, 4]),
                op(Op::Bitcast, &[U32, 44, 46]),
            ]
            .concat(),
        ),
    ];
    for (what, extra, second) in cases {
        let m = module_with(&extra, &[read(41, A), second, keep(0, 41), keep(1, 44)]);
        assert_eq!(validate(&m), None, "{what}");
        assert!(run(&m).is_none(), "{what}");
    }
}

/// Repeated arithmetic alone changes nothing: the switch is about loads.
#[test]
fn a_module_with_no_repeated_load_is_left_alone() {
    let sum = |id: u32| op(Op::IAdd, &[U32, id, 40, ONE]);
    assert!(run(&module(&[read(40, A), sum(44), sum(45), keep(0, 44), keep(1, 45)])).is_none());
}

/// Two mergeable loads around `middle`.
fn around(extra: &Extra, middle: Vec<u32>) -> Vec<u8> {
    module_with(extra, &[read(40, A), middle, read(42, A), keep(0, 40), keep(1, 42)])
}

/// A store, atomic, barrier or volatile access anywhere refuses the module, wherever it points.
#[test]
fn writes_barriers_and_volatile_accesses_refuse_the_module() {
    let none = Extra::default;
    let group = || Extra {
        globals: vec![op(Op::TypePointer, &[60, 4, U32]), op(Op::Variable, &[60, 61, 4])],
        interface: vec![61],
        ..none()
    };
    let add = |pointer: u32| op(Op::AtomicIAdd, &[U32, 50, pointer, ONE, ZERO, ONE]);
    let elsewhere = |then: Vec<u32>| [ptr(51, PAGE), then].concat();
    let cases = [
        ("a store to the same address", none(), op(Op::Store, &[41, ONE, 2, 4])),
        ("a store to another address", none(), elsewhere(op(Op::Store, &[51, ONE, 2, 4]))),
        ("an atomic", none(), elsewhere(add(51))),
        ("an atomic of the workgroup", group(), add(61)),
        ("an atomic load", none(), elsewhere(op(Op::AtomicLoad, &[U32, 50, 51, ONE, ZERO]))),
        ("a store to workgroup memory", group(), op(Op::Store, &[61, ONE])),
        ("a control barrier", none(), op(Op::ControlBarrier, &[TWO, TWO, SEMANTICS])),
        ("a memory barrier", none(), op(Op::MemoryBarrier, &[TWO, SEMANTICS])),
        ("a volatile load", none(), elsewhere(op(Op::Load, &[U32, 50, 51, 3, 4]))),
    ];
    merges(&around(&none(), vec![]), 1);
    for (what, extra, middle) in cases {
        let m = around(&extra, middle);
        assert_eq!(validate(&m), None, "{what}");
        assert!(run(&m).is_none(), "{what}");
    }
}

/// After both loads, or in an arm neither is in: a loop or another lane could still order them.
#[test]
fn a_write_after_the_loads_refuses_the_module() {
    let store = op(Op::Store, &[41, ONE, 2, 4]);
    let m = module(&[
        read(40, A), read(42, A), keep(0, 40), keep(1, 42), split(IS_ZERO, 50, 51, 51),
        label(50), store, branch(51), label(51),
    ]);
    assert_eq!(validate(&m), None);
    assert!(run(&m).is_none());
}

/// Instructions and declarations the pass must refuse by themselves; the modules are not complete ones.
#[test]
fn image_writes_interlocks_coherence_and_unknown_instructions_refuse_the_module() {
    let note = |code: Op, o: &[u32]| Extra { notes: vec![op(code, o)], ..Extra::default() };
    for mode in 5366..=5371 {
        assert!(run(&around(&note(Op::ExecutionMode, &[MAIN, mode]), vec![])).is_none(), "mode {mode}");
    }
    for d in [21, 23] {
        assert!(run(&around(&note(Op::Decorate, &[OUT, d]), vec![])).is_none(), "decoration {d}");
        assert!(run(&around(&note(Op::MemberDecorate, &[OUT, 0, d]), vec![])).is_none(), "member decoration {d}");
    }
    for (what, code) in [
        ("image write", op(Op::ImageWrite, &[60, 61, 62])),
        ("image read", op(Op::ImageRead, &[U32, 50, 60, 61])),
        ("interlock", op(Op::BeginInvocationInterlockEXT, &[])),
        ("copy", op(Op::CopyMemory, &[OUT, 41, 2, 4])),
        ("ray query", op(Op::RayQueryTerminateKHR, &[60])),
        ("modf", op(Op::ExtInst, &[F32, 50, GLSL, 35, 60, 61])),
        ("another instruction set", op(Op::ExtInst, &[U32, 50, 63, 1, 40])),
        ("unknown", encode(9999, &[60])),
    ] {
        assert!(run(&around(&Extra::default(), code)).is_none(), "{what}");
    }
}

/// The helpers count: one that writes refuses the module, one that reads merges its own loads and none of its caller's.
#[test]
fn every_function_of_the_module_is_looked_at() {
    let helper = |body: Vec<u32>| Extra {
        functions: vec![
            op(Op::Function, &[VOID, 70, 0, FN_TYPE]), label(71), body, op(Op::Return, &[]), op(Op::FunctionEnd, &[]),
        ],
        ..Extra::default()
    };
    let call = op(Op::FunctionCall, &[VOID, 72, 70]);
    let writes = around(&helper([ptr(73, PAGE), op(Op::Store, &[73, ONE, 2, 4])].concat()), call.clone());
    assert_eq!(validate(&writes), None);
    assert!(run(&writes).is_none());
    let reads = [read(73, A), read(75, A), keep(2, 73), keep(3, 75)].concat();
    let out = merges(&around(&helper(reads), call), 2);
    assert_eq!(results(&out, 0).1, [AT, AT]);
}

#[test]
fn the_switch_is_off_unless_it_is_1() {
    let m = module(&[read(40, A), read(42, A), keep(0, 40), keep(1, 42)]);
    let applied = |value: Option<&str>| {
        // SAFETY: nextest runs each test in a process of its own.
        unsafe {
            match value {
                Some(v) => std::env::set_var("VICTORY_READ_LOAD_CSE", v),
                None => std::env::remove_var("VICTORY_READ_LOAD_CSE"),
            }
        }
        let mut out = m.clone();
        apply(&mut out);
        out
    };
    for off in [None, Some("0"), Some("")] {
        assert_eq!(applied(off), m, "{off:?}");
    }
    assert_eq!(count(&applied(Some("1")), Op::Load) + 1, count(&m, Op::Load));
}

/// Random nests of loads, branches and counted loops.
struct Nest {
    seed: u64,
    id: u32,
    /// The block being written.
    block: u32,
    out: Vec<Vec<u32>>,
}

impl Nest {
    fn pick(&mut self, n: u64) -> u64 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        self.seed % n
    }
    fn ids<const N: usize>(&mut self) -> [u32; N] {
        self.id += N as u32;
        std::array::from_fn(|k| self.id - N as u32 + k as u32)
    }
    fn start(&mut self, block: u32) {
        self.block = block;
        self.out.push(label(block));
    }
    /// Mixes one of three words, at times behind a guard, into a result.
    fn load(&mut self) {
        let [offset, near, address, value, pointer, old, three, new] = self.ids();
        let step = [ZERO, ONE, TWO][self.pick(3) as usize];
        let cond = [IS_ZERO, IS_LOW][self.pick(2) as usize];
        let guard = self.pick(3) == 0;
        let out = self.pick(u64::from(OUTS)) as u32;
        self.out.push(op(Op::UConvert, &[U64, offset, step]));
        self.out.push(op(Op::IAdd, &[U64, near, offset, A]));
        if guard {
            self.out.push(op(Op::Select, &[U64, address, cond, near, PAGE]));
        }
        self.out.extend([ptr(pointer, if guard { address } else { near }), load(value, pointer)]);
        self.out.push(op(Op::Load, &[U32, old, OUT + out]));
        self.out.push(op(Op::IMul, &[U32, three, old, THREE]));
        self.out.push(op(Op::IAdd, &[U32, new, three, value]));
        self.out.push(keep(out, new));
    }
    fn nest(&mut self, depth: u32) {
        for _ in 0..1 + self.pick(4) {
            match self.pick(4) {
                0 if depth > 0 => {
                    let [yes, no, merge] = self.ids();
                    let cond = [IS_ZERO, IS_LOW][self.pick(2) as usize];
                    self.out.push(split(cond, yes, no, merge));
                    for arm in [yes, no] {
                        self.start(arm);
                        self.nest(depth - 1);
                        self.out.push(branch(merge));
                    }
                    self.start(merge);
                }
                1 if depth > 0 => {
                    let [head, body, next, merge, i, more, again] = self.ids();
                    self.out.push(branch(head));
                    let before = self.block;
                    self.start(head);
                    self.out.push(op(Op::Phi, &[U32, i, ZERO, before, more, next]));
                    self.out.push(op(Op::LoopMerge, &[merge, next, 0]));
                    self.out.push(branch(body));
                    self.start(body);
                    self.nest(depth - 1);
                    self.out.push(branch(next));
                    self.start(next);
                    self.out.push(op(Op::IAdd, &[U32, more, i, ONE]));
                    self.out.push(op(Op::ULessThan, &[BOOL, again, more, TWO]));
                    self.out.push(op(Op::BranchConditional, &[again, head, merge]));
                    self.start(merge);
                }
                _ => self.load(),
            }
        }
    }
}

#[test]
fn random_nests_compute_the_same_with_fewer_loads() {
    let mut changed = 0;
    for seed in 1..=60u64 {
        let mut n = Nest { seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, id: FREE, block: ENTRY, out: vec![] };
        n.nest(3);
        assert!(n.id < BOUND, "seed {seed} takes {} ids", n.id);
        let m = module(&n.out);
        assert_eq!(validate(&m), None, "seed {seed}");
        let Some(out) = run(&m) else { continue };
        agree(&m, &out);
        assert!(count(&out, Op::Load) < count(&m, Op::Load), "seed {seed}");
        assert!(run(&out).is_none(), "seed {seed}: a second run finds more");
        changed += 1;
    }
    assert!(changed >= 30, "{changed} of 60 nests changed");
}
