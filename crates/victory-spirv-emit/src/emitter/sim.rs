//! A one-invocation SPIR-V interpreter, for tests.
//!
//! `spirv-val` says a module is well formed; it cannot say `v_lshl_add_u32`
//! computes `(a << b) + c`. This runs the entry function of a module the
//! emitter built, on one invocation (subgroup operations are the identity),
//! and hands back every function variable, which are the register file. It
//! knows the instructions the emitter writes for scalar and vector ALU code
//! and LDS, and stops with a panic on any other, so a test never passes by
//! skipping something.

use std::collections::HashMap;


#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    Bool(bool),
    Int(u32),
    Long(u64),
    Half(u16),
    Float(f32),
    Double(f64),
    Comp(Vec<Val>),
    /// A variable and the indices into it.
    Ptr(u32, Vec<usize>),
    /// A physical-storage-buffer address (`OpConvertUToPtr`).
    Phys(u64),
}

impl Val {
    /// The dword a register local holds: an optimised one may be typed `f32`, its bits are the register.
    pub fn bits(&self) -> Option<u32> {
        match self {
            Val::Int(v) => Some(*v),
            Val::Float(v) => Some(v.to_bits()),
            _ => None,
        }
    }
    fn h(&self) -> u16 {
        match self {
            Val::Half(v) => *v,
            other => panic!("not a half: {other:?}"),
        }
    }
    fn u(&self) -> u32 {
        match self {
            Val::Int(v) => *v,
            Val::Bool(b) => u32::from(*b),
            // A 64-bit shift amount or a truncating conversion.
            Val::Long(l) => *l as u32,
            other => panic!("not an int: {other:?}"),
        }
    }
    fn f(&self) -> f32 {
        match self {
            Val::Float(v) => *v,
            other => panic!("not a float: {other:?}"),
        }
    }
    fn b(&self) -> bool {
        match self {
            Val::Bool(v) => *v,
            other => panic!("not a bool: {other:?}"),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Ty {
    Void,
    Bool,
    Int(u32),
    Half,
    Float,
    Double,
    Vector(u32, u32),
    Array(u32, u32),
    Struct(Vec<u32>),
    Pointer(u32),
    Other,
}

/// What a run leaves behind.
pub struct Outcome {
    /// Every variable's final value, by id.
    pub vars: HashMap<u32, Val>,
    /// Every variable as it stood at each `OpEmitVertex`, in order.
    pub emitted: Vec<HashMap<u32, Val>>,
    /// How many stores each variable received.
    pub stores: HashMap<u32, u32>,
}

pub fn f16_to_f32(h: u32) -> f32 {
    let (sign, exp, man) = ((h >> 15) & 1, (h >> 10) & 0x1F, h & 0x3FF);
    let magnitude = match exp {
        0 => man as f32 * 2f32.powi(-24),
        31 if man == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + man as f32 / 1024.0) * 2f32.powi(exp as i32 - 15),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

/// Round to nearest even, as the host's pack does.
pub fn f32_to_f16(x: f32) -> u32 {
    if x.is_nan() {
        return 0x7E00;
    }
    let sign = u32::from(x.is_sign_negative()) << 15;
    let a = x.abs();
    if a >= 65520.0 {
        return sign | 0x7C00;
    }
    if a < 2f32.powi(-14) {
        // Subnormal: a multiple of 2^-24.
        return sign | (a * 2f32.powi(24)).round_ties_even() as u32;
    }
    let exp = a.log2().floor() as i32;
    let scaled = (a / 2f32.powi(exp) - 1.0) * 1024.0;
    let man = scaled.round_ties_even() as u32;
    sign | (((exp + 15) as u32) << 10).wrapping_add(man)
}

pub fn run(module: &[u8]) -> Outcome {
    run_with(module, &[])
}

/// [`run`], with the `Input` built-ins named in `builtins` (by their
/// `BuiltIn` number) holding the given values instead of zero.
pub fn run_with(module: &[u8], builtins: &[(u32, Val)]) -> Outcome {
    run_hooked(module, builtins, &mut mem::NoMemory)
}

/// [`run_with`] over a fake memory: `hooks` answers physical loads and stores,
/// the contents of descriptor-bound storage buffers and the invocation's lane.
pub fn run_hooked(
    module: &[u8],
    builtins: &[(u32, Val)],
    hooks: &mut dyn mem::Hooks,
) -> Outcome {
    let g = group::run_group(module, &[builtins.to_vec()], 64, 1, hooks);
    let mut vars = g.vars.into_iter().next().unwrap_or_default();
    vars.extend(g.shared);
    Outcome { vars, emitted: g.emitted, stores: g.stores.into_iter().next().unwrap_or_default() }
}

fn zero_of(types: &HashMap<u32, Ty>, ty: u32) -> Val {
    match &types[&ty] {
        Ty::Bool => Val::Bool(false),
        Ty::Int(64) => Val::Long(0),
        Ty::Int(_) => Val::Int(0),
        Ty::Half => Val::Half(0),
        Ty::Float => Val::Float(0.0),
        Ty::Double => Val::Double(0.0),
        Ty::Vector(e, n) => Val::Comp((0..*n).map(|_| zero_of(types, *e)).collect()),
        // A runtime array has no length; a small stand-in is plenty for tests.
        Ty::Array(e, n) => Val::Comp((0..(*n).max(1)).map(|_| zero_of(types, *e)).collect()),
        Ty::Struct(fields) => Val::Comp(fields.iter().map(|f| zero_of(types, *f)).collect()),
        // An image, sampler or sampled image: an opaque handle.
        Ty::Other => Val::Int(0),
        other => panic!("no zero for {other:?}"),
    }
}

fn store(at: &mut Val, path: &[usize], value: Val) {
    match path.split_first() {
        None => *at = value,
        Some((k, rest)) => {
            let Val::Comp(parts) = at else {
                panic!("indexing a scalar")
            };
            store(&mut parts[*k], rest, value);
        }
    }
}

mod ops;
pub mod rayq;
mod ftz;
pub mod mem;


pub mod group;
pub(crate) mod prep;
pub(crate) mod race;
mod step;

thread_local! {
    /// `Some(seed)`: a variable read before any store holds random bits that
    /// differ per host subgroup (what a GPU register left over from other work
    /// looks like), not zero. Set by [`with_poison`].
    static POISON: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with undefined variables poisoned from `seed`.
pub fn with_poison<T>(seed: u64, f: impl FnOnce() -> T) -> T {
    let old = POISON.replace(Some(seed));
    let out = f();
    POISON.set(old);
    out
}

/// The poison stream for variable `var` of an invocation in host subgroup `sg`,
/// or `None` when poisoning is off.
pub(crate) fn poison_seed(var: u32, sg: usize) -> Option<u64> {
    POISON.get().map(|s| s ^ (u64::from(var) << 20) ^ ((sg as u64 + 1) << 44))
}

/// Random bits in the shape of the scalar `like`, `None` when poisoning is off.
pub(crate) fn poisoned(like: &Val, at: usize) -> Option<Val> {
    let bits = (poison_seed(0x5bff, at)?.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as u32;
    match like {
        Val::Int(_) => Some(Val::Int(bits)),
        Val::Float(_) => Some(Val::Float(f32::from_bits(bits))),
        Val::Bool(_) => Some(Val::Bool(bits & 1 != 0)),
        _ => None,
    }
}

/// A value of type `ty` made of the random bits `seed` drives (splitmix64).
pub(crate) fn poison_of(types: &HashMap<u32, Ty>, ty: u32, seed: &mut u64) -> Val {
    let mut next = || {
        *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    match &types[&ty] {
        Ty::Bool => Val::Bool(next() & 1 != 0),
        Ty::Int(64) => Val::Long(next()),
        Ty::Int(_) => Val::Int(next() as u32),
        Ty::Half => Val::Half(next() as u16),
        Ty::Float => Val::Float(f32::from_bits(next() as u32)),
        Ty::Double => Val::Double(f64::from_bits(next())),
        Ty::Vector(e, n) => Val::Comp((0..*n).map(|_| poison_of(types, *e, seed)).collect()),
        Ty::Array(e, n) => Val::Comp((0..(*n).max(1)).map(|_| poison_of(types, *e, seed)).collect()),
        Ty::Struct(fields) => Val::Comp(fields.iter().map(|f| poison_of(types, *f, seed)).collect()),
        _ => zero_of(types, ty),
    }
}
