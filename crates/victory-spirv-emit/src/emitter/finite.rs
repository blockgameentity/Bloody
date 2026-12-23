//! `VICTORY_LIFT_LEGACY_MUL`: which operands of `v_mul_legacy_f32` /
//! `v_mad_legacy_f32` cannot tell the DX9 rule from IEEE, so a plain
//! `OpFMul` / `OpFma` gives the console's bits.
//!
//! The legacy product differs from IEEE in exactly one place: an operand
//! that is zero (denormals are flushed to zero by the hardware) meeting an
//! infinity or a NaN gives `+0.0` where IEEE gives NaN. Zero times a finite
//! value is the ordinary signed product. A small lattice over the IR's SSA
//! values records four facts, each of which only ever claims what holds for
//! every lane and every bit pattern the value can take:
//!
//! - `FIN`: not infinite, not NaN (a denormal is finite);
//! - `NZN`: nonzero *after* flush, i.e. at least the smallest normal in
//!   magnitude (infinities and NaN count);
//! - `NONNEG`: not NaN and `>= 0` (`-0.0` counts);
//! - `BND`: `|x| < 2^100`, small enough that `tau * x` stays finite (what
//!   `sin`/`cos` need to give a finite answer).
//!
//! `mul` is plain when `(a.NZN or c.FIN) and (c.NZN or a.FIN)`: neither
//! operand can be a zero facing a non-finite value. `mad` is plain only when
//! both are `NZN`, because `fma(+-0, c, d)` and `0 + d` differ in the sign of
//! a zero `d`. Facts flow through copies, conversions from integers,
//! `fract`/`floor`/..., `min`/`max`, `cndmask`, `rcp`/`rsq`/`sqrt` of a
//! known-good input, `sin`/`cos` of a bounded one, phis (greatest fixpoint
//! over the loop-carried values) and the VOP3 modifiers; everything else is
//! "nothing known". The switch is `VICTORY_LIFT_LEGACY_MUL` (default on).

use victory_spirv::det::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::gfx10::{Fields, Operand, Valu};
use victory_shader::ir::{Inst, Program, Value};

use super::operands::{const_value, register_of};

pub(crate) const FIN: u8 = 1;
pub(crate) const NZN: u8 = 2;
pub(crate) const NONNEG: u8 = 4;
pub(crate) const BND: u8 = 8;
/// Not NaN and the sign bit clear: `+0.0` or a positive value (never `-0.0`; `NONNEG` admits it).
pub(crate) const POSZ: u8 = 16;
const TOP: u8 = 31;

/// Legacy multiplies seen / emitted plain, and legacy mads seen / plain, over
/// the process (a census reads them; they are not part of any translation).
pub static COUNTS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// `[mul, mul plain, mad, mad plain]`.
pub fn counts() -> [u64; 4] {
    std::array::from_fn(|i| COUNTS[i].load(Ordering::Relaxed))
}

/// Whether `VICTORY_LIFT_LEGACY_MUL` is on (default; `0` or empty is off).
pub fn enabled() -> bool {
    !std::env::var_os("VICTORY_LIFT_LEGACY_MUL").is_some_and(|v| v.is_empty() || v == "0")
}

/// The facts a 32-bit float pattern carries.
pub(crate) fn classify(bits: u32) -> u8 {
    let exp = bits >> 23 & 0xff;
    let mant = bits & 0x7f_ffff;
    let negative = bits >> 31 != 0;
    if exp == 255 {
        // Infinity or NaN: never zero; `+inf` is the only non-negative one.
        return NZN | if mant == 0 && !negative { NONNEG | POSZ } else { 0 };
    }
    let mut facts = FIN | if negative { 0 } else { POSZ };
    if exp != 0 {
        facts |= NZN;
    }
    if exp < 127 + 100 {
        facts |= BND;
    }
    if !negative || (exp == 0 && mant == 0) {
        facts |= NONNEG;
    }
    facts
}

/// Facts of every float value the program computes with a modelled op.
#[derive(Default)]
pub(crate) struct Facts {
    /// Set by [`Facts::analyze`] once the switch is on and the fixpoint has
    /// settled; a default `Facts` answers "nothing known" for every operand,
    /// constants included.
    on: bool,
    map: HashMap<Value, u8>,
}

impl Facts {
    /// The greatest fixpoint of the transfer functions over `ir`; empty
    /// (nothing known) when the switch is off or the iteration does not settle.
    pub(crate) fn analyze(ir: &Program) -> Facts {
        if !enabled() {
            return Facts::default();
        }
        if super::finite_flow::enabled() {
            return match super::finite_flow::analyze(ir) {
                Some(map) => Facts { on: true, map },
                None => Facts::default(),
            };
        }
        let mut facts = Facts { on: true, map: HashMap::default() };
        for block in &ir.blocks {
            for phi in &block.phis {
                facts.map.insert(phi.value, TOP);
            }
            for inst in &block.insts {
                let modelled = modelled(inst);
                for (_, value) in &inst.writes {
                    facts.map.insert(*value, if modelled { TOP } else { 0 });
                }
            }
        }
        for _ in 0..24 {
            let mut changed = false;
            for block in &ir.blocks {
                for phi in &block.phis {
                    let met = phi.args.iter().fold(TOP, |acc, a| acc & facts.get(*a));
                    changed |= facts.lower(phi.value, met);
                }
                for inst in &block.insts {
                    let Some((value, new)) = facts.transfer(inst) else {
                        continue;
                    };
                    changed |= facts.lower(value, new);
                }
            }
            if !changed {
                return facts;
            }
        }
        Facts::default()
    }

    fn get(&self, value: Value) -> u8 {
        self.map.get(&value).copied().unwrap_or(0)
    }

    /// Keeps only the facts both the old and the new answer hold.
    fn lower(&mut self, value: Value, new: u8) -> bool {
        let old = self.get(value);
        let kept = old & new;
        if kept == old {
            return false;
        }
        self.map.insert(value, kept);
        true
    }

    /// Source `at` of a VALU instruction as it enters the operation: the
    /// register's, constant's facts with the VOP3 negate and absolute applied.
    pub(crate) fn operand(&self, inst: &Inst, v: &Valu, at: usize) -> u8 {
        if !self.on || v.sdwa.is_some() || v.dpp.is_some() {
            return 0;
        }
        let Some(&operand) = v.src.get(at) else {
            return 0;
        };
        let mut facts = match operand {
            Operand::Literal(word) => classify(word),
            Operand::Const(code) => classify(const_value(code) as u32),
            Operand::Vector { .. } | Operand::Scalar { .. } => inst
                .read(register_of(operand))
                .map_or(0, |value| self.get(value)),
            Operand::Attr { .. } => 0,
        };
        if v.abs >> at & 1 != 0 {
            facts = (facts & (FIN | NZN | BND)) | if facts & (FIN | NONNEG) != 0 { NONNEG } else { 0 };
        }
        if v.neg >> at & 1 != 0 {
            facts &= !(NONNEG | POSZ);
        }
        facts
    }

    /// The facts of the destination of a modelled instruction.
    fn transfer(&self, inst: &Inst) -> Option<(Value, u8)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        if !modelled(inst) {
            return None;
        }
        let dst = register_of(v.dst?);
        let value = inst.write(dst)?;
        if v.sdwa.is_some() || v.dpp.is_some() {
            return Some((value, 0));
        }
        let name = inst.name();
        if v.clamp && !is_named(name) {
            return Some((value, FIN | BND | NONNEG));
        }
        let s = |at: usize| self.operand(inst, v, at);
        let raw = match name {
            "v_mov_b32" | "v_cndmask_b32" if v.neg | v.abs != 0 => 0,
            "v_mov_b32" => self.operand(inst, v, 0),
            "v_cndmask_b32" => s(0) & s(1),
            "v_cvt_f32_i32" => FIN | BND,
            // An unsigned integer converts to `+0.0` or a positive value, never `-0.0`.
            "v_cvt_f32_u32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                FIN | BND | NONNEG | POSZ
            }
            "v_rcp_f32" => {
                let a = s(0);
                if a & FIN != 0 && a & NZN != 0 { FIN | a & NONNEG } else { 0 }
            }
            "v_rsq_f32" => {
                let a = s(0);
                if a & (FIN | NZN | NONNEG) == FIN | NZN | NONNEG { FIN | NONNEG } else { 0 }
            }
            "v_sqrt_f32" => {
                let a = s(0);
                if a & (FIN | NONNEG) == FIN | NONNEG { FIN | NONNEG } else { 0 }
            }
            "v_sin_f32" | "v_cos_f32" => {
                if s(0) & BND != 0 { FIN | BND } else { 0 }
            }
            "v_fract_f32" => {
                if s(0) & FIN != 0 { FIN | BND | NONNEG } else { 0 }
            }
            "v_floor_f32" | "v_ceil_f32" | "v_trunc_f32" | "v_rndne_f32" => {
                s(0) & (FIN | BND | NONNEG)
            }
            "v_min_f32" | "v_max_f32" => {
                let (a, c) = (s(0), s(1));
                let mut out = a & c & (FIN | BND | NONNEG);
                if name == "v_max_f32" && (a | c) & NONNEG != 0 {
                    out |= NONNEG;
                }
                out
            }
            _ => 0,
        };
        let result = if matches!(name, "v_mov_b32" | "v_cndmask_b32") {
            raw
        } else {
            apply_output(raw, v)
        };
        Some((value, result))
    }
}

/// Instructions `transfer` has an answer for: the named ones, and any float
/// result the VOP3 clamp bit saturates to [0, 1].
fn modelled(inst: &Inst) -> bool {
    let clamped = matches!(&inst.fields, Fields::Valu(v) if v.clamp)
        && super::Emitter::produces_float(inst.name());
    (is_named(inst.name()) || clamped) && matches!(&inst.fields, Fields::Valu(v) if v.dst.is_some())
}

fn is_named(name: &str) -> bool {
    matches!(
        name,
        "v_mov_b32"
            | "v_cndmask_b32"
            | "v_cvt_f32_i32"
            | "v_cvt_f32_u32"
            | "v_cvt_f32_ubyte0"
            | "v_cvt_f32_ubyte1"
            | "v_cvt_f32_ubyte2"
            | "v_cvt_f32_ubyte3"
            | "v_rcp_f32"
            | "v_rsq_f32"
            | "v_sqrt_f32"
            | "v_sin_f32"
            | "v_cos_f32"
            | "v_fract_f32"
            | "v_floor_f32"
            | "v_ceil_f32"
            | "v_trunc_f32"
            | "v_rndne_f32"
            | "v_min_f32"
            | "v_max_f32"
    )
}

/// The VOP3 clamp and output modifier on facts.
fn apply_output(facts: u8, v: &Valu) -> u8 {
    if v.clamp {
        return FIN | BND | NONNEG;
    }
    match v.omod {
        0 => facts,
        // x2, x4: stays nonzero and non-negative, finite only when bounded.
        1 | 2 => (facts & (NZN | NONNEG)) | if facts & BND != 0 { FIN } else { 0 },
        // /2 keeps finiteness, sign and bound; a normal may become denormal.
        _ => facts & (FIN | BND | NONNEG),
    }
}

/// How a legacy multiply (and the product of a legacy mad) is emitted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Lift {
    /// Neither operand can be zero (after the denormal flush): the IEEE
    /// product is the legacy product, infinities and NaN included.
    Plain,
    /// Both finite: the IEEE product, plus `+0.0`, which turns a `-0.0`
    /// product (a zero operand) into the `+0.0` the rule demands and changes
    /// no other value. The one exception is a product of two nonzero factors
    /// that underflows to `-0.0`, which becomes `+0.0` too.
    AddZero,
    /// Anything else: the exact expansion.
    No,
}

/// `VICTORY_LIFT_LEGACY_POS` (on unless `0`, keyed in both shader caches): two finite factors that
/// are each `+0.0` or positive ([`POSZ`]) multiply plain, without the `+0.0` add.
///
/// vodka #1065 (`fold_scaled_integer_guards`): an integer channel converted to float and scaled by
/// a positive constant is `x * k`, its zero check redundant. With both factors positive-or-`+0`,
/// the IEEE product is `+0.0` when one is zero (never `-0.0`, which is all the add repaired) and
/// the same number otherwise, so it equals the DX9 product.
pub fn positive() -> bool {
    std::env::var_os("VICTORY_LIFT_LEGACY_POS").is_none_or(|v| v != "0")
}

/// The legacy multiply's lift for operands with facts `a` and `c`.
pub(crate) fn lift_of(a: u8, c: u8) -> Lift {
    if a & NZN != 0 && c & NZN != 0 {
        Lift::Plain
    } else if a & FIN != 0 && c & FIN != 0 {
        if a & c & POSZ != 0 && positive() { Lift::Plain } else { Lift::AddZero }
    } else {
        Lift::No
    }
}

/// Whether `VICTORY_LIFT_LEGACY_WIDE=1` (default off) widens [`lift_of`]: see
/// [`lift_wide`]. Keyed in both shader caches.
pub fn wide() -> bool {
    enabled() && std::env::var_os("VICTORY_LIFT_LEGACY_WIDE").is_some_and(|v| v == "1")
}

/// `VICTORY_LEGACY_ASSUME_FINITE` (default off, keyed in both shader caches): for a legacy
/// multiply the lattice cannot prove, `1` emits `a * c + 0.0` and `2` the plain `a * c`, as if
/// neither factor could be an infinity or a NaN. **Not bit-exact**: it differs from the console
/// only when a zero faces an infinity or a NaN (the console's `+0.0`, here a NaN) and, for a
/// denormal factor, in the console's flush. `1` keeps the sign of every zero. The exact
/// expansion costs ~3 extra ALU instructions per multiply on NVIDIA (two compares, an or, a
/// select); the title's HLSL `*` is `v_mul_legacy_f32` everywhere (873 of them in
/// `PS_Textured_Eight`, ~650 of which nothing proves), so this is the A/B for what exactness costs.
pub fn assume_finite() -> u8 {
    if !enabled() {
        return 0;
    }
    match std::env::var("VICTORY_LEGACY_ASSUME_FINITE").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    }
}

/// [`lift_of`] / [`lift_wide`]'s answer, with [`assume_finite`] applied to what stayed `No`.
pub(crate) fn assume(lift: Lift) -> Lift {
    match (lift, assume_finite()) {
        (Lift::No, 1) => Lift::AddZero,
        (Lift::No, 2) => Lift::Plain,
        (other, _) => other,
    }
}

/// The two operands of one legacy product read the same register.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Same {
    /// Different sources (or not known to be the same).
    No,
    /// Same register, same `neg`/`abs` modifiers: `x * x`.
    Exact,
    /// Same register, different modifiers: `x * -x`, `|x| * x`.
    Modified,
}

/// [`lift_of`] plus two cases it leaves to the expansion although the IEEE
/// product gives the DX9 answer (`VICTORY_LIFT_LEGACY_WIDE=1`):
///
/// - one factor finite *and* nonzero (`FIN | NZN`, e.g. any normal literal),
///   the other anything: a zero meets only a finite value, so the product is a
///   signed zero, which `+0.0` turns into the rule's `+0.0`; an infinity or a
///   NaN meets a nonzero value, where IEEE and DX9 agree -> `AddZero`;
/// - both factors the same register: `x * x` is `+0.0` for either zero and
///   never `-0.0`, NaN only for a NaN `x` -> `Plain`; with different modifiers
///   (`x * -x`) a zero gives `-0.0` -> `AddZero`.
///
/// Against the exact expansion `(a == 0 || c == 0) ? +0.0 : a * c` both forms
/// give the same bits except the sign of a product of two nonzero factors that
/// underflows to `-0.0` (the exception [`Lift::AddZero`] already has).
pub(crate) fn lift_wide(a: u8, c: u8, same: Same) -> Lift {
    let base = lift_of(a, c);
    if base != Lift::No {
        return base;
    }
    match same {
        Same::Exact => return Lift::Plain,
        Same::Modified => return Lift::AddZero,
        Same::No => {}
    }
    let finite_nonzero = |x: u8| x & (FIN | NZN) == FIN | NZN;
    if finite_nonzero(a) || finite_nonzero(c) { Lift::AddZero } else { Lift::No }
}

thread_local! {
    static LOCAL: std::cell::Cell<[u64; 4]> = const { std::cell::Cell::new([0; 4]) };
}

/// Bumps counter `which` (`0` mul, `1` lifted mul, `2` mad, `3` lifted mad),
/// globally and for this thread (tests read the latter).
pub(crate) fn count(which: usize) {
    COUNTS[which].fetch_add(1, Ordering::Relaxed);
    LOCAL.with(|c| {
        let mut v = c.get();
        v[which] += 1;
        c.set(v);
    });
}

/// This thread's counters, same order as [`counts`].
pub fn local_counts() -> [u64; 4] {
    LOCAL.with(std::cell::Cell::get)
}
