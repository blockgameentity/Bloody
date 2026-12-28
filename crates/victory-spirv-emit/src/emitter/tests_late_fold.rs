//! `late_fold` and `uncalled`: each rule on edge words against the simulator, `spirv-val`, the switch, and a sweep over
//! modules taken from a run's cache (`LATE_FOLD_SPV=<dir of .spv> ... late_fold_sweep --no-capture`).

use victory_spirv::builder::Builder;
use victory_spirv::enums::{Decoration, StorageClass};
use victory_spirv::ops::{AddressingModel, Capability, ExecutionMode, ExecutionModel, MemoryModel, Op};
use victory_spirv::Id;

use super::super::guard_spv::{find_functions, to_words};
use super::super::sim::{self, mem::Hooks};

struct Mem {
    storage: Vec<u64>,
    out: [u32; 4],
}

impl Hooks for Mem {
    fn storage(&mut self, _s: u32, _b: u32) -> Option<Vec<u64>> {
        Some(self.storage.clone())
    }
    fn load(&mut self, _a: u64, _b: u32) -> u64 {
        0
    }
    fn store(&mut self, a: u64, _b: u32, v: u64) {
        self.out[((a - 0x2000_0000) / 4) as usize] = v as u32;
    }
    fn lane(&self) -> u32 {
        0
    }
}

/// The types and values a rule's test builds from: `x`, `y`, `z` are unknown words, `out` takes the result.
pub(in super::super) struct T {
    pub(in super::super) u32_: Id,
    pub(in super::super) i32_: Id,
    u64_: Id,
    pub(in super::super) f32_: Id,
    pub(in super::super) bool_: Id,
    pub(in super::super) x: Id,
    pub(in super::super) y: Id,
    pub(in super::super) z: Id,
}

/// A compute module that stores what `body` makes of three words.
pub(in super::super) fn module(body: impl FnOnce(&mut Builder, &T) -> Id) -> Vec<u8> {
    let mut b = Builder::new();
    for c in [Capability::Shader, Capability::Int64, Capability::PhysicalStorageBufferAddresses] {
        b.capability(c);
    }
    b.extension("SPV_KHR_physical_storage_buffer");
    b.ext_inst_import("GLSL.std.450");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Glsl450);
    let (void, bool_) = (b.void(), b.bool());
    let (u32_, i32_, u64_, f32_) = (b.int(32, false), b.int(32, true), b.int(64, false), b.float(32));
    let words = b.runtime_array(u64_);
    let block = b.struct_of(&[words]);
    b.decorate(block, Decoration::Block, &[]);
    b.member_decorate(block, 0, Decoration::Offset, &[0]);
    b.decorate(words, Decoration::ArrayStride, &[8]);
    let to_u64 = b.pointer(StorageClass::StorageBuffer, u64_);
    let to_u32 = b.pointer(StorageClass::PhysicalStorageBuffer, u32_);
    let var = b.variable(block, StorageClass::StorageBuffer, None);
    b.decorate(var, Decoration::DescriptorSet, &[0]);
    b.decorate(var, Decoration::Binding, &[0]);
    let at: Vec<Id> = (0..4).map(|k| b.constant_u32(k)).collect();
    let main = b.function("main", void, &[], 0);
    b.entry_point(ExecutionModel::GlCompute, main.id, "main", &[var]);
    b.execution_mode(main.id, ExecutionMode::LocalSize, &[1, 1, 1]);
    let word = |b: &mut Builder, k: usize| {
        let p = b.access_chain(to_u64, var, &[at[0], at[k]]);
        b.load(u64_, p)
    };
    let out = word(&mut b, 0);
    let [x, y, z] = [1, 2, 3].map(|k| {
        let v = word(&mut b, k);
        b.uconvert(u32_, v)
    });
    let r = body(&mut b, &T { u32_, i32_, u64_, f32_, bool_, x, y, z });
    let p = b.convert_u_to_ptr(to_u32, out);
    b.store_aligned(p, r, 4);
    b.return_void();
    b.end_function(main);
    let never = b.function("never", void, &[], 0);
    b.return_void();
    b.end_function(never);
    b.finish()
}

pub(in super::super) fn count(spv: &[u8], op: Op) -> usize {
    to_words(spv).unwrap().1.iter().filter(|i| i.op == op as u32).count()
}

/// Instructions inside functions as the soak's `tax` counts them: no labels, merges or debug lines.
fn body_len(spv: &[u8]) -> usize {
    const LEFT_OUT: [Op; 4] = [Op::Label, Op::SelectionMerge, Op::LoopMerge, Op::Function];
    let insts = to_words(spv).unwrap().1;
    let counted = |r: &(usize, usize)| insts[r.0..r.1].iter().filter(|i| i.op != 56 && !LEFT_OUT.iter().any(|&o| o as u32 == i.op)).count();
    find_functions(&insts).iter().map(counted).sum()
}

pub(in super::super) const EDGES: [u32; 16] = [
    0, 1, 2, 15, 16, 63, 64, 127, 128, 0xffff, 0x1_0000, 0x3c00_7e01, 0x7fff_ffff, 0x8000_0000, 0xffff_fffe, u32::MAX,
];

/// The folded module, after it said the same as `spv` for every pair of edge words (`z` runs along).
fn same(spv: &[u8]) -> Vec<u8> {
    same_by(spv, super::run, &EDGES)
}

/// The module `run` makes of `spv`, compared for every pair of `words` ([`same`]).
pub(in super::super) fn same_by(spv: &[u8], run: fn(&[u8]) -> Option<Vec<u8>>, words: &[u32]) -> Vec<u8> {
    let new = run(spv).expect("the pass has something to do");
    for m in [spv, &new] {
        assert_eq!(crate::validate::validate(m).reason(), None);
    }
    for (k, &x) in words.iter().enumerate() {
        for (j, &y) in words.iter().enumerate() {
            let z = words[(k + 3 * j) % words.len()];
            let say = |m: &[u8]| {
                let mut mem = Mem { storage: vec![0x2000_0000, x.into(), y.into(), z.into()], out: [0xdead; 4] };
                sim::run_hooked(m, &[], &mut mem);
                mem.out
            };
            let old = say(spv);
            assert_ne!(old[0], 0xdead, "the module stored nothing");
            assert_eq!(old, say(&new), "x={x:#x} y={y:#x} z={z:#x}");
        }
    }
    new
}

#[test]
fn a_window_is_one_subtraction_and_one_compare() {
    let new = same(&module(|b, t| {
        let [low, one, end] = [64, 1, 128].map(|k| b.constant_u32(k));
        let from = b.uge(t.bool_, t.x, low);
        let next = b.iadd(t.u32_, t.x, one);
        let to = b.ule(t.bool_, next, end);
        let whole = b.uge(t.bool_, next, t.x);
        let a = b.logical_and(t.bool_, from, to);
        let all = b.logical_and(t.bool_, a, whole);
        b.select(t.u32_, all, t.y, t.z)
    }));
    assert_eq!([Op::ISub, Op::ULessThan, Op::LogicalAnd, Op::IAdd].map(|o| count(&new, o)), [1, 1, 0, 0]);
}

/// A window that would wrap (`64 + k > end`) is not a window: the rule leaves it.
#[test]
fn an_empty_window_is_left_alone() {
    let new = same(&module(|b, t| {
        let [low, one, end] = [64, 1, 10].map(|k| b.constant_u32(k));
        let from = b.uge(t.bool_, t.x, low);
        let next = b.iadd(t.u32_, t.x, one);
        let to = b.ule(t.bool_, next, end);
        let whole = b.uge(t.bool_, next, t.x);
        let a = b.logical_and(t.bool_, from, to);
        let all = b.logical_and(t.bool_, a, whole);
        b.select(t.u32_, all, t.y, t.z)
    }));
    assert_eq!(count(&new, Op::LogicalAnd), 2);
}

#[test]
fn a_compare_and_a_select_are_a_minimum_or_a_maximum() {
    for (k, swapped) in (0..4).flat_map(|k| [(k, false), (k, true)]) {
        let new = same(&module(|b, t| {
            let c = match k {
                0 => b.ult(t.bool_, t.x, t.y),
                1 => b.ugt(t.bool_, t.x, t.y),
                2 => b.slt(t.bool_, t.x, t.y),
                _ => b.sgt(t.bool_, t.x, t.y),
            };
            if swapped { b.select(t.u32_, c, t.y, t.x) } else { b.select(t.u32_, c, t.x, t.y) }
        }));
        assert_eq!((count(&new, Op::Select), count(&new, Op::ExtInst)), (0, 1), "{k} {swapped}");
    }
}

#[test]
fn one_condition_serves_every_default_of_a_record() {
    let new = same(&module(|b, t| {
        let [zero, none, four, eight] = [0, u32::MAX, 4, 8].map(|k| b.constant_u32(k));
        let ok = b.ugt(t.bool_, t.y, four);
        let set = b.inotequal(t.bool_, t.x, zero);
        let not_all = b.inotequal(t.bool_, t.x, none);
        // `ok ? (set ? x : d) : d` twice, and a count whose default is also a value it can hold.
        let [p, q] = [four, eight].map(|d| {
            let v = b.select(t.u32_, set, t.x, d);
            b.select(t.u32_, ok, v, d)
        });
        let both = b.logical_and(t.bool_, set, not_all);
        let n = b.logical_and(t.bool_, ok, both);
        let n = b.select(t.u32_, n, t.x, none);
        let s = b.bitwise_xor(t.u32_, p, q);
        b.iadd(t.u32_, s, n)
    }));
    assert_eq!([Op::LogicalAnd, Op::Select, Op::INotEqual].map(|o| count(&new, o)), [1, 3, 1]);
}

#[test]
fn the_halves_of_a_wide_word_are_its_words() {
    for high in [false, true] {
        let new = same(&module(|b, t| {
            let [by, other] = [32, 0x5_0000_0007].map(|k| b.constant_u64(k));
            let four = b.constant_u32(4);
            let (lo, hi) = (b.uconvert(t.u64_, t.x), b.uconvert(t.u64_, t.y));
            let hi = b.shift_left(t.u64_, hi, by);
            let wide = b.bitwise_or(t.u64_, lo, hi);
            let c = b.ugt(t.bool_, t.z, four);
            let w = b.select(t.u64_, c, wide, other);
            let w = if high { b.shift_right_logical(t.u64_, w, by) } else { w };
            b.uconvert(t.u32_, w)
        }));
        // Of the words the test itself reads, the half nobody asks for goes too.
        assert_eq!([Op::UConvert, Op::BitwiseOr, Op::Select].map(|o| count(&new, o)), [2, 0, 1], "{high}");
    }
}

#[test]
fn two_halves_come_from_one_unpack_and_compares_go_narrow() {
    let new = same(&module(|b, t| {
        let glsl = b.ext_inst_import("GLSL.std.450");
        let pair = b.vector(t.f32_, 2);
        let [mask, by] = [0xffff, 16].map(|k| b.constant_u32(k));
        let parts = [b.bitwise_and(t.u32_, t.x, mask), b.shift_right_logical(t.u32_, t.x, by)];
        let [p, q] = parts.map(|h| {
            let v = b.ext_inst(pair, glsl, super::super::late_fold_parts::GLSL_UNPACK_HALF, &[h]);
            let v = b.composite_extract(t.f32_, v, 0);
            b.bitcast(t.u32_, v)
        });
        let k = b.constant_u64(92);
        let wide = b.uconvert(t.u64_, t.y);
        let c = b.ule(t.bool_, k, wide);
        b.select(t.u32_, c, p, q)
    }));
    assert_eq!([Op::ExtInst, Op::BitwiseAnd, Op::ShiftRightLogical, Op::UConvert].map(|o| count(&new, o)), [1, 0, 0, 2]);
}

/// `x + 0` of the other signedness is a value of another type: it stays, and the module stays valid.
#[test]
fn a_value_of_another_type_is_not_the_same_value() {
    let new = same(&module(|b, t| {
        let s = b.bitcast(t.i32_, t.x);
        let four = b.constant_u32(4);
        let c = b.ugt(t.bool_, t.y, four);
        let zero = b.constant_u32(0);
        let r = b.iadd(t.u32_, s, zero);
        b.select(t.u32_, c, r, t.z)
    }));
    assert_eq!([Op::Bitcast, Op::IAdd].map(|o| count(&new, o)), [1, 1]);
}

#[test]
fn on_by_default_and_uncalled_functions_go() {
    let spv = module(|b, t| b.bitwise_xor(t.u32_, t.x, t.y));
    let mut kept = spv.clone();
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_LATE_FOLD", "0") };
    super::apply(&mut kept);
    assert!(kept == spv, "VICTORY_LATE_FOLD=0 must disable the pass");
    unsafe { std::env::remove_var("VICTORY_LATE_FOLD") };
    super::apply(&mut kept);
    assert_eq!((count(&spv, Op::Function), count(&kept, Op::Function)), (2, 1));
    assert_eq!(kept, same(&spv));
}

/// Every module of `LATE_FOLD_SPV`: counts, `spirv-val`, no memory access or barrier gained or lost in what runs, and a second run says the same.
#[test]
fn late_fold_sweep() {
    use rayon::prelude::*;
    let Ok(dir) = std::env::var("LATE_FOLD_SPV") else { return };
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(|e| Some(e.ok()?.path())).collect();
    files.retain(|p| p.extension().is_some_and(|e| e == "spv"));
    files.sort();
    let rows: Vec<_> = files.par_iter().map(|p| {
        let old = std::fs::read(p).unwrap();
        let live = super::super::uncalled::strip(&old).unwrap_or_else(|| old.clone());
        let new = super::run(&old).unwrap_or_else(|| old.clone());
        let why = crate::validate::validate(&new).reason().map(str::to_owned);
        let effects = |m: &[u8]| [Op::ControlBarrier, Op::ImageWrite, Op::AtomicIAdd, Op::FunctionCall].map(|o| count(m, o));
        assert_eq!(effects(&live), effects(&new), "{}", p.display());
        assert!(super::run(&old).is_none_or(|again| again == new), "{} is not the same twice", p.display());
        (p.file_stem().unwrap().to_string_lossy().into_owned(), [&old, &live, &new].map(|m| body_len(m)), why)
    }).collect();
    let show = files.len() <= 40;
    let mut sum = [0; 3];
    for (name, n, why) in &rows {
        (0..3).for_each(|k| sum[k] += n[k]);
        if show || why.is_some() {
            println!("{name}  {} -> without uncalled {} -> folded {}  {}", n[0], n[1], n[2], why.as_deref().unwrap_or("valid"));
        }
    }
    println!("{} modules: {} -> {} -> {}", rows.len(), sum[0], sum[1], sum[2]);
    assert!(rows.iter().all(|r| r.2.is_none()));
}
