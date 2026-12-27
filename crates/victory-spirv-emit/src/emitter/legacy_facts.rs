//! `VICTORY_LEGACY_MUL_FACTS` (default on, `=0` = the previous emission; keyed in both shader
//! caches): the operand facts `v_mul_legacy_f32` / `v_mad_legacy_f32` take from the instruction
//! alone, each one *exact* against the expansion `(|a| < 2^-126 || |c| < 2^-126) ? +0 : a * c`
//! for every bit pattern, denormals, infinities and NaN included:
//!
//! - **same value** (`SameValue`): both factors read one SSA value with the same `neg`/`abs`
//!   (`x * x`, `-x * -x`, `|x| * |x|`). `x*x` is `+0` for `+-0` and for any `x` whose square
//!   underflows (a denormal included), `NaN` only for NaN, `+inf` for `+-inf`: the DX9 answer
//!   with no test at all, so it is a plain `OpFMul`.
//! - **same value, other modifiers** (`SameMagnitude`): `x * -x`, `|x| * x`. `|a| == |c|`, so one
//!   magnitude test stands for both (the second compare and the `or` drop out).
//! - **a constant zero side** (`ZeroConstant`): a literal or inline constant whose exponent field
//!   is zero (`+-0`, a denormal, an inline integer read as a float) is zero to the console
//!   whatever the other side holds: the product is the constant `+0.0`.
//! - **`AddZero` as one `fma`** (`FmaAddZero`): where `finite` proves both factors finite the
//!   product is `fma(a, c, +0.0)`, one instruction where `fmul` + `fadd +0.0` were two. It rounds
//!   once, like `fmul`, so a product of two nonzero factors that underflows to `-0.0` stays
//!   `-0.0` as in the expansion (the `fmul` + `fadd` pair turned it into `+0.0`); a zero factor
//!   gives `(+-0) + (+0) = +0`. `SignedZeroInfNanPreserve` (declared where the device offers it,
//!   as the `fadd` form already needed) keeps the driver from folding the `+0.0`.
//!
//! - **one finite factor** (`OneSideSure`, `OneSideFinite`; compute and mesh, `=two-sided` leaves
//!   these two and `legacy_one_side` out): `legacy.rs`'s `one_sided` drops the test of the *other*
//!   factor, and both when the finite one is never zero.
//!
//! Denormals: to the expansion a denormal factor is a zero, so a rule without that factor's test
//! (`FmaAddZero` and the one-sided ones) is exact where the host's `fma` flushes its inputs. RADV
//! and Intel declare it (`DenormFlushToZero 32`); the RTX 4090 offers no such mode but does it:
//! every `FFMA` of 39 disassembled programs is `.FTZ`, and 8.4 M factor pairs run on the card (2.9 M
//! with a denormal, the rest with every infinity, NaN and edge) gave the expansion's own bits each
//! time. Its `FMUL` is *not* always `.FTZ`: these rules must emit `fma`, never `fmul`.
//!
//! What stays out: `VICTORY_LEGACY_ASSUME_FINITE`, which takes unknown factors as finite.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::gfx10::{Operand, Valu};
use victory_shader::ir::Inst;

use super::operands::{const_value, register_of};

/// Whether the facts of this module are on (default; `0` or empty is off).
pub fn enabled() -> bool {
    !std::env::var_os("VICTORY_LEGACY_MUL_FACTS").is_some_and(|v| v.is_empty() || v == "0")
}

/// Whether a product with one finite factor loses the other's test in a module of `stage`. Timed on an RTX
/// 4090 (2026-12-24): 15 compute kernels -2.7 % and -3.1 % (two sets, weighted by their share of a frame), mesh
/// programs a little, pixel programs nothing, so those keep the expansion unless [`all_stages`];
/// vertex programs were not timed.
pub(crate) fn one_sided(stage: crate::module::Stage) -> bool {
    use crate::module::Stage;
    (matches!(stage, Stage::Compute | Stage::Mesh) || all_stages()) && both_sides()
}

/// `VICTORY_LEGACY_MUL_OPT=1` (default off; keyed in both shader caches): pixel and vertex programs take the
/// one-sided and floor rules too. Exact on the same terms as in compute: the host's `fma` flushes its inputs.
pub(crate) fn all_stages() -> bool {
    std::env::var_os("VICTORY_LEGACY_MUL_OPT").is_some_and(|v| v == "1")
}

/// Whether `legacy_one_side` runs at all: the facts are on and not held to the two-sided emission.
pub(crate) fn both_sides() -> bool {
    enabled() && std::env::var_os("VICTORY_LEGACY_MUL_FACTS").is_none_or(|v| v != "two-sided")
}

/// How the two factors of a legacy product relate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Relation {
    /// Not known to be one value.
    Apart,
    /// One value, equal `neg`/`abs`: `x * x`.
    Same,
    /// One value, different modifiers: `x * -x`, `|x| * x`. `|a| == |c|`.
    SameMagnitude,
}

/// The rules, in the order of [`hits`].
#[derive(Clone, Copy)]
pub(crate) enum Rule {
    SameValue,
    SameMagnitude,
    ZeroConstant,
    FmaAddZero,
    OneSideSure,
    OneSideFinite,
}

static HITS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

thread_local! {
    static LOCAL: std::cell::Cell<[u64; 6]> = const { std::cell::Cell::new([0; 6]) };
}

pub(crate) fn hit(rule: Rule) {
    HITS[rule as usize].fetch_add(1, Ordering::Relaxed);
    LOCAL.with(|c| {
        let mut v = c.get();
        v[rule as usize] += 1;
        c.set(v);
    });
}

/// `[same value, same magnitude, zero constant, fma add-zero, one side sure, one side finite]` over the process.
pub fn hits() -> [u64; 6] {
    std::array::from_fn(|i| HITS[i].load(Ordering::Relaxed))
}

/// This thread's counters, same order (tests read them).
pub fn local_hits() -> [u64; 6] {
    LOCAL.with(std::cell::Cell::get)
}

/// How the factors of `v` relate: the same SSA value read through two operands (no SDWA/DPP).
pub(crate) fn relation(inst: &Inst, v: &Valu) -> Relation {
    let (Some(&x), Some(&y)) = (v.src.first(), v.src.get(1)) else {
        return Relation::Apart;
    };
    let register = |o: Operand| matches!(o, Operand::Vector { .. } | Operand::Scalar { .. });
    if v.sdwa.is_some() || v.dpp.is_some() || !register(x) || !register(y) {
        return Relation::Apart;
    }
    let (Some(vx), Some(vy)) = (inst.read(register_of(x)), inst.read(register_of(y))) else {
        return Relation::Apart;
    };
    if vx != vy {
        Relation::Apart
    } else if (v.neg & 1) == (v.neg >> 1 & 1) && (v.abs & 1) == (v.abs >> 1 & 1) {
        Relation::Same
    } else {
        Relation::SameMagnitude
    }
}

/// Whether source `at` is a literal or inline constant the console reads as zero (exponent field
/// zero: `+-0`, a denormal, an inline integer 1..64 as a float).
pub(crate) fn zero_constant(v: &Valu, at: usize) -> bool {
    if v.sdwa.is_some() || v.dpp.is_some() {
        return false;
    }
    let bits = match v.src.get(at) {
        Some(&Operand::Literal(word)) => word,
        Some(&Operand::Const(code)) => const_value(code) as u32,
        _ => return false,
    };
    bits >> 23 & 0xff == 0
}
