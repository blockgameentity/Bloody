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

use victory_spirv::parse::parse;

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
enum Ty {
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
    let mut funcs: HashMap<u32, usize> = HashMap::new();
    let mut slots: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut calls: Vec<(usize, u32, u32, u32)> = Vec::new();
    let mut stores: HashMap<u32, u32> = HashMap::new();
    let insts = parse(module).expect("a module");
    let mut types: HashMap<u32, Ty> = HashMap::new();
    let mut vals: HashMap<u32, Val> = HashMap::new();
    let mut vars: HashMap<u32, Val> = HashMap::new();
    let mut var_types: HashMap<u32, u32> = HashMap::new();
    let mut glsl_sets: Vec<u32> = Vec::new();
    let mut preset: Vec<(u32, Val)> = Vec::new();
    // Where the function body starts.
    let mut body = None;
    for (at, i) in insts.iter().enumerate() {
        let o = &i.operands;
        match i.op {
            11 => glsl_sets.push(o[0]),
            71 if o.get(1) == Some(&34) => slots.entry(o[0]).or_default().0 = o[2],
            71 if o.get(1) == Some(&33) => slots.entry(o[0]).or_default().1 = o[2],
            // `OpDecorate %id BuiltIn n`: a built-in a test may preset.
            71 if o.get(1) == Some(&11) => {
                if let Some((_, value)) = builtins.iter().find(|(n, _)| Some(n) == o.get(2)) {
                    preset.push((o[0], value.clone()));
                }
            }
            19 => {
                types.insert(o[0], Ty::Void);
            }
            20 => {
                types.insert(o[0], Ty::Bool);
            }
            21 => {
                types.insert(o[0], Ty::Int(o[1]));
            }
            22 => {
                types.insert(
                    o[0],
                    match o[1] {
                        16 => Ty::Half,
                        64 => Ty::Double,
                        _ => Ty::Float,
                    },
                );
            }
            23 => {
                types.insert(o[0], Ty::Vector(o[1], o[2]));
            }
            28 => {
                let length = vals.get(&o[2]).map_or(0, Val::u);
                types.insert(o[0], Ty::Array(o[1], length));
            }
            29 => {
                types.insert(o[0], Ty::Array(o[1], 0));
            }
            30 => {
                types.insert(o[0], Ty::Struct(o[1..].to_vec()));
            }
            32 => {
                types.insert(o[0], Ty::Pointer(o[2]));
            }
            33 | 24 | 25 | 26 | 27 => {
                types.insert(o[0], Ty::Other);
            }
            41 => {
                vals.insert(o[1], Val::Bool(true));
            }
            42 => {
                vals.insert(o[1], Val::Bool(false));
            }
            43 => {
                let v = match &types[&o[0]] {
                    Ty::Int(64) => {
                        Val::Long(u64::from(o[2]) | u64::from(*o.get(3).unwrap_or(&0)) << 32)
                    }
                    Ty::Half => Val::Half(o[2] as u16),
                    Ty::Float => Val::Float(f32::from_bits(o[2])),
                    Ty::Double => Val::Double(f64::from_bits(
                        u64::from(o[2]) | u64::from(*o.get(3).unwrap_or(&0)) << 32,
                    )),
                    _ => Val::Int(o[2]),
                };
                vals.insert(o[1], v);
            }
            44 => {
                vals.insert(
                    o[1],
                    Val::Comp(o[2..].iter().map(|p| vals[p].clone()).collect()),
                );
            }
            // A module-scope `OpUndef` (an export's disabled channel): zero.
            1 | 46 => {
                let zero = zero_of(&types, o[0]);
                vals.insert(o[1], zero);
            }
            // Images and samplers (`UniformConstant`) are not simulated.
            59 if body.is_none() && o[2] == 0 => {}
            59 if body.is_none() => {
                let Ty::Pointer(pointee) = types[&o[0]].clone() else {
                    panic!("variable of a non-pointer")
                };
                let init = match o.get(3) {
                    Some(c) => vals[c].clone(),
                    None => zero_of(&types, pointee),
                };
                // A `StorageBuffer` the fake memory serves (the root block).
                let init = match slots.get(&o[1]).filter(|_| o[2] == 12) {
                    Some(&(set, binding)) => match hooks.storage(set, binding) {
                        Some(words) => {
                            Val::Comp(vec![Val::Comp(words.into_iter().map(Val::Long).collect())])
                        }
                        None => init,
                    },
                    None => init,
                };
                let init = match (&init, o[2]) {
                    (Val::Comp(w), 4) if w.len() == 5 && w.iter().all(|x| matches!(x, Val::Int(_))) => {
                        match hooks.mesh_sync() {
                            Some(words) => Val::Comp(words.into_iter().map(Val::Int).collect()),
                            None => init,
                        }
                    }
                    _ => init,
                };
                vars.insert(o[1], init);
                vals.insert(o[1], Val::Ptr(o[1], vec![]));
                var_types.insert(o[1], pointee);
            }
            54 if body.is_none() => {
                body = Some(at + 1);
                funcs.insert(o[1], at + 1);
            }
            54 => {
                funcs.insert(o[1], at + 1);
            }
            _ => {}
        }
    }
    for (id, value) in preset {
        vars.insert(id, value);
    }
    let body = body.expect("a function");
    // Block starts.
    let mut labels: HashMap<u32, usize> = HashMap::new();
    for (at, i) in insts.iter().enumerate().skip(body) {
        if i.op == 248 {
            labels.insert(i.operands[0], at);
        }
    }
    let mut pc = body;
    let mut prev = 0u32;
    let mut current = 0u32;
    let mut steps = 0u64;
    let mut emitted: Vec<HashMap<u32, Val>> = Vec::new();
    loop {
        steps += 1;
        assert!(steps < hooks.step_limit(), "the module does not stop");
        let i = &insts[pc];
        let o = &i.operands;
        pc += 1;
        let get = |vals: &HashMap<u32, Val>, id: u32| -> Val {
            vals.get(&id)
                .unwrap_or_else(|| panic!("no value %{id}"))
                .clone()
        };
        match i.op {
            248 => {
                prev = current;
                current = o[0];
            }
            // Variables inside the function: declared where they are.
            59 => {
                let Ty::Pointer(pointee) = types[&o[0]].clone() else {
                    panic!("variable of a non-pointer")
                };
                vars.insert(o[1], zero_of(&types, pointee));
                vals.insert(o[1], Val::Ptr(o[1], vec![]));
                var_types.insert(o[1], pointee);
            }
            // A call: the callee's parameters take the arguments; the frame
            // saves where to come back to. Ids are unique, so no frame copies.
            57 => {
                let entry = funcs[&o[2]];
                let mut k = entry;
                for arg in &o[3..] {
                    assert_eq!(insts[k].op, 55, "a parameter per argument");
                    vals.insert(insts[k].operands[1], get(&vals, *arg));
                    k += 1;
                }
                calls.push((pc, o[1], prev, current));
                pc = k;
            }
            253 | 254 | 56 if !calls.is_empty() => {
                let (back, result, p, c) = calls.pop().expect("a frame");
                if i.op == 254 {
                    let value = get(&vals, o[0]);
                    vals.insert(result, value);
                }
                (pc, prev, current) = (back, p, c);
            }
            // Physical storage buffer addresses (`archdiff`'s fake memory).
            120 => {
                let address = match get(&vals, o[2]) {
                    Val::Long(a) => a,
                    Val::Int(a) => u64::from(a),
                    other => panic!("OpConvertUToPtr of {other:?}"),
                };
                vals.insert(o[1], Val::Phys(address));
            }
            117 => {
                let Val::Phys(a) = get(&vals, o[2]) else { panic!("PtrToU of a non-address") };
                vals.insert(o[1], Val::Long(a));
            }
            61 if matches!(get(&vals, o[2]), Val::Phys(_)) => {
                let Val::Phys(address) = get(&vals, o[2]) else { unreachable!() };
                let value = load_phys(&types, hooks, o[0], address);
                vals.insert(o[1], value);
            }
            // Atomics through a physical address: a plain read-modify-write.
            229..=242 if matches!(get(&vals, o[2]), Val::Phys(_)) => {
                let Val::Phys(address) = get(&vals, o[2]) else { unreachable!() };
                let old = load_phys(&types, hooks, o[0], address);
                let word = |k: usize| o.get(k).map(|id| get(&vals, *id).u());
                let new = ops::atomic_new(i.op, old.u(), word(5).unwrap_or(0), word(6), word(7));
                store_phys(hooks, address, &Val::Int(new));
                vals.insert(o[1], old);
            }
            // `OpAtomicLoad` (the CAS loops' first read) through a physical address.
            227 if matches!(get(&vals, o[2]), Val::Phys(_)) => {
                let Val::Phys(address) = get(&vals, o[2]) else { unreachable!() };
                let value = load_phys(&types, hooks, o[0], address);
                vals.insert(o[1], value);
            }
            62 if matches!(get(&vals, o[0]), Val::Phys(_)) => {
                let Val::Phys(address) = get(&vals, o[0]) else { unreachable!() };
                let value = get(&vals, o[1]);
                store_phys(hooks, address, &value);
            }
            65 | 66 if matches!(get(&vals, o[2]), Val::Phys(_)) => {
                let Val::Phys(address) = get(&vals, o[2]) else { unreachable!() };
                let Ty::Pointer(pointee) = types[&o[0]].clone() else { panic!("a pointer type") };
                assert_eq!(o.len(), 4, "a physical chain with one index");
                let index = u64::from(get(&vals, o[3]).u());
                let at = address.wrapping_add(index * u64::from(size_of_ty(&types, pointee)));
                vals.insert(o[1], Val::Phys(at));
            }
            // `OpGroupNonUniformBallot`: this invocation is the one lane.
            339 => {
                let lane = hooks.lane();
                let bit = get(&vals, o[3]).b();
                let mut words = vec![Val::Int(0); 4];
                words[(lane / 32) as usize] = Val::Int(u32::from(bit) << (lane % 32));
                vals.insert(o[1], Val::Comp(words));
            }
            56 | 253 => break,
            249 => pc = labels[&o[0]],
            250 => {
                let target = if get(&vals, o[0]).b() { o[1] } else { o[2] };
                pc = labels[&target];
            }
            251 => {
                let selector = get(&vals, o[0]).u();
                let mut target = o[1];
                for pair in o[2..].chunks(2) {
                    if pair[0] == selector {
                        target = pair[1];
                    }
                }
                pc = labels[&target];
            }
            255 => panic!("reached OpUnreachable"),
            245 => {
                let value = o[2..]
                    .chunks(2)
                    .find(|p| p[1] == prev)
                    .map(|p| get(&vals, p[0]));
                vals.insert(
                    o[1],
                    value.expect("a phi with no edge from the previous block"),
                );
            }
            218 => emitted.push(vars.clone()),
            219 | 246 | 247 | 71 | 72 | 5 | 6 => {}
            61 => {
                let Val::Ptr(var, path) = get(&vals, o[2]) else {
                    panic!("load through a non-pointer")
                };
                let mut at = &vars[&var];
                for &k in &path {
                    let Val::Comp(parts) = at else {
                        panic!("indexing a scalar")
                    };
                    at = &parts[k];
                }
                vals.insert(o[1], at.clone());
            }
            62 => {
                let Val::Ptr(var, path) = get(&vals, o[0]) else {
                    panic!("store through a non-pointer")
                };
                let value = get(&vals, o[1]);
                *stores.entry(var).or_default() += 1;
                store(vars.get_mut(&var).expect("a variable"), &path, value);
            }
            65 | 66 => {
                let Val::Ptr(var, mut path) = get(&vals, o[2]) else {
                    panic!("access chain of a non-pointer")
                };
                for index in &o[3..] {
                    path.push(get(&vals, *index).u() as usize);
                }
                vals.insert(o[1], Val::Ptr(var, path));
            }
            _ => {
                let result = exec(&types, &vals, &glsl_sets, &mut vars, i.op, o);
                if let Some((id, value)) = result {
                    vals.insert(id, value);
                }
            }
        }
        let _ = (&var_types, current);
    }
    Outcome { vars, emitted, stores }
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
pub mod mem;
use mem::{load_phys, size_of_ty, store_phys};
use ops::exec;
