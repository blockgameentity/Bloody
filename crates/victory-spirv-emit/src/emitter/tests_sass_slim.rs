//! `sass_slim`: each rule on edge words against the simulator and `spirv-val`, the shapes it has to leave alone, and a sweep
//! over modules taken from a run's cache (`SASS_SLIM_SPV=<dir of .spv> ... sass_slim_sweep --no-capture`;
//! `SASS_SLIM_OUT=<dir>` writes the new ones as `victory shader-stats --spirv-dir` reads them).

use victory_spirv::Id;
use victory_spirv::builder::Builder;
use victory_spirv::ops::Op;

use super::super::late_fold::tests::{EDGES, T, count, module, same_by};

/// Widths of a channel by its 2-bit format, and the words a test runs: every format and kind below varied high bits.
const WIDTHS: [u32; 4] = [8, 16, 10, 24];

fn selectors() -> Vec<u32> {
    (0..32).map(|k| k | k << 9 | 0x8123_0000).chain(EDGES).collect()
}

fn same(spv: &[u8]) -> Vec<u8> {
    same_by(spv, super::run, &EDGES)
}

fn raw(b: &mut Builder, op: Op, ty: Id, args: &[Id]) -> Id {
    let id = b.module.id();
    let ops: Vec<u32> = args.iter().map(|x| x.0).collect();
    b.module.op(op, Some(ty), Some(id), &ops);
    id
}

fn bits(b: &mut Builder, t: &T, x: Id, from: u32, n: u32) -> Id {
    let (from, n) = (b.constant_u32(from), b.constant_u32(n));
    raw(b, Op::BitFieldUExtract, t.u32_, &[x, from, n])
}

/// `k == 0 ? of[0] : k == 1 ? of[1] : ...`
fn pick(b: &mut Builder, ty: Id, bool_: Id, k: Id, of: [Id; 4]) -> Id {
    (0..3).rev().fold(of[3], |rest, n| {
        let n_id = b.constant_u32(n);
        let is = b.iequal(bool_, k, n_id);
        b.select(ty, is, of[n as usize], rest)
    })
}

#[test]
fn a_field_of_a_chosen_width_is_two_shifts() {
    for signed in [false, true] {
        let new = same(&module(|b, t| {
            let [zero, four, p, q] = [0, 4, 31, 1].map(|k| b.constant_u32(k));
            let c = b.ugt(t.bool_, t.y, four);
            let n = b.select(t.u32_, c, p, q);
            if signed {
                let s = b.bitcast(t.i32_, t.x);
                let v = raw(b, Op::BitFieldSExtract, t.i32_, &[s, zero, n]);
                b.bitcast(t.u32_, v)
            } else {
                raw(b, Op::BitFieldUExtract, t.u32_, &[t.x, zero, n])
            }
        }));
        let ops = [Op::BitFieldUExtract, Op::BitFieldSExtract, Op::ShiftLeftLogical, Op::ShiftRightLogical, Op::ShiftRightArithmetic];
        assert_eq!(ops.map(|o| count(&new, o)), [0, 0, 1, usize::from(!signed), usize::from(signed)]);
    }
}

/// A width of 0 or 32 (a shift by 32 is undefined), an unknown one, and a field that does not start at bit 0.
#[test]
fn a_field_that_may_be_empty_or_whole_is_left_alone() {
    for (from, p, q) in [(0, 0, 8), (0, 32, 8), (1, 8, 16)] {
        let spv = module(|b, t| {
            let [from, four, p, q] = [from, 4, p, q].map(|k| b.constant_u32(k));
            let c = b.ugt(t.bool_, t.y, four);
            let n = b.select(t.u32_, c, p, q);
            raw(b, Op::BitFieldUExtract, t.u32_, &[t.x, from, n])
        });
        assert!(super::run(&spv).is_none(), "{from} {p} {q}");
    }
    let spv = module(|b, t| {
        let zero = b.constant_u32(0);
        raw(b, Op::BitFieldUExtract, t.u32_, &[t.x, zero, t.y])
    });
    assert!(super::run(&spv).is_none());
}

/// The whole of a typed fetch: width by format, field, and the divisor by format and kind.
fn fetch(wrong: bool) -> Vec<u8> {
    module(|b, t| {
        let format = bits(b, t, t.y, 0, 2);
        let kind = bits(b, t, t.y, 2, 3);
        let zero = b.constant_u32(0);
        let widths = WIDTHS.map(|n| b.constant_u32(n));
        let n = pick(b, t.u32_, t.bool_, format, widths);
        let raw = raw(b, Op::BitFieldUExtract, t.u32_, &[t.x, zero, n]);
        let unorm = b.iequal(t.bool_, kind, zero);
        let max = |less: u32| WIDTHS.map(|n| ((1u32 << (n - less)) - 1) as f32);
        let mut full = max(0);
        if wrong {
            full[2] += 1.0;
        }
        let whole = full.map(|v| b.constant_f32(v));
        let half = max(1).map(|v| b.constant_f32(v));
        let whole = pick(b, t.f32_, t.bool_, format, whole);
        let half = pick(b, t.f32_, t.bool_, format, half);
        let by = b.select(t.f32_, unorm, whole, half);
        let f = b.convert_u_to_f(t.f32_, raw);
        let r = b.fdiv(t.f32_, f, by);
        b.bitcast(t.u32_, r)
    })
}

#[test]
fn widths_come_from_a_table_and_divisors_from_widths() {
    let new = same_by(&fetch(false), super::run, &selectors());
    assert_eq!([Op::BitFieldUExtract, Op::Select, Op::IEqual].map(|o| count(&new, o)), [2, 1, 1]);
    // A divisor that is not `2^n - 1` for one format: its selects stay, the rest is still said the short way.
    let new = same_by(&fetch(true), super::run, &selectors());
    assert_eq!(count(&new, Op::Select), 7);
}

/// A selector of three bits does not fit a table of four bytes.
#[test]
fn a_wide_selector_makes_no_table() {
    let spv = module(|b, t| {
        let format = bits(b, t, t.y, 0, 3);
        let widths = WIDTHS.map(|n| b.constant_u32(n));
        pick(b, t.u32_, t.bool_, format, widths)
    });
    assert!(super::run(&spv).is_none());
}

#[test]
fn a_saturating_sum_is_a_minimum_and_a_sum() {
    for swapped in [false, true] {
        let new = same(&module(|b, t| {
            let sum = if swapped { b.iadd(t.u32_, t.y, t.x) } else { b.iadd(t.u32_, t.x, t.y) };
            let wraps = b.ult(t.bool_, sum, t.x);
            let all = b.constant_u32(u32::MAX);
            b.select(t.u32_, wraps, all, sum)
        }));
        assert_eq!([Op::Select, Op::ULessThan, Op::IAdd, Op::ExtInst].map(|o| count(&new, o)), [0, 0, 1, 1]);
    }
}

#[test]
fn a_saturating_difference_is_two_maxima() {
    let less = |number: u32, c: u32| {
        module(|b, t| {
            let glsl = b.ext_inst_import("GLSL.std.450");
            let c = b.constant_u32(c);
            let m = b.ext_inst(t.u32_, glsl, number, &[t.x, c]);
            b.isub(t.u32_, m, c)
        })
    };
    for c in [1, 64, 0x7fff_ffff] {
        assert_eq!(count(&same(&less(super::GLSL_SMAX, c)), Op::ExtInst), 2);
    }
    // Unsigned, or by a negative number: another function.
    assert!(super::run(&less(41, 64)).is_none());
    assert!(super::run(&less(super::GLSL_SMAX, 0x8000_0000)).is_none());
}

const FLOATS: [u32; 18] = [
    0, 0x8000_0000, 1, 0x8000_0001, 0x007f_ffff, 0x0080_0000, 0x3f80_0000, 0xbf80_0001, 0x3eaa_aaab, 0x4b7f_ffff, 0x7f7f_ffff,
    0xff7f_ffff, 0x7f80_0000, 0xff80_0000, 0x4049_0fdb, 0xc049_0fdb, 0x3f7f_ffff, 0x3380_0000,
];

/// `q * y + z` with `q` of -1, 0 or 1.
#[test]
fn a_product_with_a_sign_joins_its_sum() {
    for two in [false, true] {
        let new = same_by(&module(|b, t| {
            let [zero, one, minus] = [0.0, 1.0, -1.0].map(|v| b.constant_f32(v));
            let four = b.constant_u32(4);
            let (y, z) = (b.bitcast(t.f32_, t.y), b.bitcast(t.f32_, t.z));
            let (p, m) = (b.ugt(t.bool_, t.x, four), b.ult(t.bool_, t.y, t.x));
            let q = if two {
                let p = b.select(t.f32_, p, one, zero);
                let m = b.select(t.f32_, m, one, zero);
                b.fsub(t.f32_, p, m)
            } else {
                let m = b.select(t.f32_, m, minus, zero);
                b.select(t.f32_, p, one, m)
            };
            let v = b.fmul(t.f32_, q, y);
            let v = b.fadd(t.f32_, v, z);
            b.bitcast(t.u32_, v)
        }), super::run, &FLOATS);
        assert_eq!([Op::FMul, Op::FAdd, Op::ExtInst].map(|o| count(&new, o)), [0, 0, 1]);
    }
}

/// `1 / n * k + z`: exact for a power of two, not for any other factor, and not for an unknown quotient.
#[test]
fn a_reciprocal_times_a_power_of_two_joins_its_sum() {
    let of = |k: f32, whole: bool| {
        module(move |b, t| {
            let (one, k) = (b.constant_f32(1.0), b.constant_f32(k));
            let n = if whole { b.convert_u_to_f(t.f32_, t.x) } else { b.bitcast(t.f32_, t.x) };
            let z = b.bitcast(t.f32_, t.z);
            let r = b.fdiv(t.f32_, one, n);
            let v = b.fmul(t.f32_, r, k);
            let v = b.fadd(t.f32_, v, z);
            b.bitcast(t.u32_, v)
        })
    };
    let words: Vec<u32> = FLOATS.into_iter().chain([2, 3, 7, 255, 1920, 65_535]).collect();
    for k in [16.0, -0.5, 256.0] {
        assert_eq!(count(&same_by(&of(k, true), super::run, &words), Op::FMul), 0, "{k}");
    }
    assert!(super::run(&of(3.0, true)).is_none());
    assert!(super::run(&of(1e-30, true)).is_none());
    assert!(super::run(&of(16.0, false)).is_none());
}

/// A product something else reads as well would be computed twice.
#[test]
fn a_shared_product_stays() {
    let spv = module(|b, t| {
        let [zero, one] = [0.0, 1.0].map(|v| b.constant_f32(v));
        let (y, z) = (b.bitcast(t.f32_, t.y), b.bitcast(t.f32_, t.z));
        let c = b.ult(t.bool_, t.x, t.y);
        let q = b.select(t.f32_, c, one, zero);
        let p = b.fmul(t.f32_, q, y);
        let v = b.fadd(t.f32_, p, z);
        let v = b.fdiv(t.f32_, v, p);
        b.bitcast(t.u32_, v)
    });
    assert!(super::run(&spv).is_none());
}

#[test]
fn on_by_default() {
    let spv = fetch(false);
    let mut kept = spv.clone();
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_SASS_SLIM", "0") };
    super::apply(&mut kept);
    assert!(kept == spv, "VICTORY_SASS_SLIM=0 must disable the pass");
    unsafe { std::env::remove_var("VICTORY_SASS_SLIM") };
    super::apply(&mut kept);
    assert!(kept != spv);
}

/// Every module of `SASS_SLIM_SPV`: `spirv-val`, the same reads, writes, barriers and branches, and the same words twice.
#[test]
fn sass_slim_sweep() {
    use rayon::prelude::*;
    let Ok(dir) = std::env::var("SASS_SLIM_SPV") else { return };
    let out = std::env::var("SASS_SLIM_OUT").ok();
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(|e| Some(e.ok()?.path())).collect();
    files.retain(|p| p.extension().is_some_and(|e| e == "spv"));
    files.sort();
    let rows: Vec<_> = files.par_iter().map(|p| {
        let old = std::fs::read(p).unwrap();
        let name = p.file_stem().unwrap().to_string_lossy().into_owned();
        let Some(new) = super::run(&old) else { return (name, 0, old.len(), None) };
        assert!(super::run(&old).is_some_and(|again| again == new), "{name} is not the same twice");
        let effects = |m: &[u8]| {
            [Op::ControlBarrier, Op::ImageWrite, Op::AtomicIAdd, Op::FunctionCall, Op::Store, Op::BranchConditional, Op::Label]
                .map(|o| count(m, o))
        };
        assert_eq!(effects(&old), effects(&new), "{name}");
        assert!(count(&new, Op::Load) <= count(&old, Op::Load), "{name}");
        if let Some(out) = &out {
            let at = format!("{out}/{}", &name[..2]);
            std::fs::create_dir_all(&at).unwrap();
            std::fs::write(format!("{at}/{name}.spv"), &new).unwrap();
            std::fs::write(format!("{at}/{name}.zst"), []).unwrap();
        }
        let why = crate::validate::validate(&new).reason().map(str::to_owned);
        (name, old.len(), new.len(), why)
    }).collect();
    let changed: Vec<_> = rows.iter().filter(|r| r.1 != 0).collect();
    for r in changed.iter().filter(|r| r.3.is_some() || changed.len() <= 40) {
        println!("{}  {} -> {} bytes  {}", r.0, r.1, r.2, r.3.as_deref().unwrap_or("valid"));
    }
    println!("{} modules, {} change", rows.len(), changed.len());
    assert!(changed.iter().all(|r| r.3.is_none()));
}
