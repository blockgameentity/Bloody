//! The value-producing instructions of the test interpreter.

use std::collections::HashMap;

use super::ftz::ftz;
use super::{Ty, Val, f16_to_f32, f32_to_f16};

type Result2 = Option<(u32, Val)>;

fn int(v: u32) -> Val {
    Val::Int(v)
}

fn read(vars: &HashMap<u32, Val>, pointer: &Val) -> Val {
    let Val::Ptr(var, path) = pointer else {
        panic!("a pointer")
    };
    let mut at = &vars[var];
    for k in path {
        let Val::Comp(parts) = at else {
            panic!("indexing a scalar")
        };
        at = &parts[*k];
    }
    at.clone()
}

fn write(vars: &mut HashMap<u32, Val>, pointer: &Val, value: Val) {
    let Val::Ptr(var, path) = pointer else {
        panic!("a pointer")
    };
    super::store(vars.get_mut(var).expect("a variable"), path, value);
}

/// `GLSL.std.450` instruction `which` over `a`.
fn glsl(which: u32, a: &[Val]) -> Val {
    if which != 58
        && let Val::Comp(first) = &a[0]
    {
        let n = first.len();
        let elems = (0..n)
            .map(|lane| {
                let slice: Vec<Val> = a
                    .iter()
                    .map(|arg| match arg {
                        Val::Comp(parts) => parts[lane].clone(),
                        other => other.clone(),
                    })
                    .collect();
                glsl(which, &slice)
            })
            .collect();
        return Val::Comp(elems);
    }
    if let Val::Half(_) = a[0] {
        return glsl_half(which, a);
    }
    if let Val::Double(_) = a[0] {
        return glsl_double(which, a);
    }
    let f = |k: usize| ftz(a[k].f());
    let float = |v: f32| Val::Float(ftz(v));
    match which {
        1 => float(f(0).round()),
        2 => float(f(0).round_ties_even()),
        3 => float(f(0).trunc()),
        4 => float(f(0).abs()),
        8 => float(f(0).floor()),
        9 => float(f(0).ceil()),
        10 => float(f(0) - f(0).floor()),
        13 => float(f(0).sin()),
        14 => float(f(0).cos()),
        29 => float(f(0).exp2()),
        30 => float(f(0).log2()),
        31 => float(f(0).sqrt()),
        32 => float((1.0 / f64::from(f(0)).sqrt()) as f32),
        37 | 79 => float(if f(0).is_nan() {
            f(1)
        } else if f(1).is_nan() {
            f(0)
        } else if f(0) == 0.0 && f(1) == 0.0 {
            if f(0).is_sign_negative() || f(1).is_sign_negative() {
                -0.0
            } else {
                0.0
            }
        } else {
            f(0).min(f(1))
        }),
        38 => int(a[0].u().min(a[1].u())),
        39 => int((a[0].u() as i32).min(a[1].u() as i32) as u32),
        41 => int(a[0].u().max(a[1].u())),
        42 => int((a[0].u() as i32).max(a[1].u() as i32) as u32),
        40 | 80 => float(if f(0).is_nan() {
            f(1)
        } else if f(1).is_nan() {
            f(0)
        } else if f(0) == 0.0 && f(1) == 0.0 {
            if f(0).is_sign_positive() || f(1).is_sign_positive() {
                0.0
            } else {
                -0.0
            }
        } else {
            f(0).max(f(1))
        }),
        50 => float(f(0).mul_add(f(1), f(2))),
        58 => {
            let Val::Comp(parts) = &a[0] else {
                panic!("a vec2")
            };
            int(f32_to_f16(parts[0].f()) | f32_to_f16(parts[1].f()) << 16)
        }
        62 => {
            let bits = a[0].u();
            Val::Comp(vec![
                Val::Float(f16_to_f32(bits & 0xFFFF)),
                Val::Float(f16_to_f32(bits >> 16)),
            ])
        }
        71 => float(f(0) * (a[1].u() as i32 as f32).exp2()),
        73 => int(if a[0].u() == 0 {
            u32::MAX
        } else {
            a[0].u().trailing_zeros()
        }),
        // The highest bit that differs from the sign.
        74 => {
            let v = a[0].u() as i32;
            let x = if v < 0 { !v } else { v } as u32;
            int(if x == 0 {
                u32::MAX
            } else {
                31 - x.leading_zeros()
            })
        }
        75 => int(if a[0].u() == 0 {
            u32::MAX
        } else {
            31 - a[0].u().leading_zeros()
        }),
        other => panic!("GLSL.std.450 instruction {other} is not simulated"),
    }
}

/// The word an atomic leaves in memory: `old` combined with `value` by `op`
/// (`cmp_new` and `cmp` are the exchange value and comparator of op 230).
pub(super) fn atomic_new(op: u32, old: u32, value: u32, cmp_new: Option<u32>, cmp: Option<u32>) -> u32 {
    let (o_u, o_s, s5) = (old, old as i32, value as i32);
    match op {
        229 => value,
        230 => {
            if Some(o_u) == cmp {
                cmp_new.unwrap_or(o_u)
            } else {
                o_u
            }
        }
        232 => o_u.wrapping_add(1),
        233 => o_u.wrapping_sub(1),
        234 => o_u.wrapping_add(value),
        235 => o_u.wrapping_sub(value),
        236 => o_s.min(s5) as u32,
        237 => o_u.min(value),
        238 => o_s.max(s5) as u32,
        239 => o_u.max(value),
        240 => o_u & value,
        241 => o_u | value,
        _ => o_u ^ value,
    }
}

pub(super) fn exec(
    types: &HashMap<u32, Ty>,
    vals: &HashMap<u32, Val>,
    glsl_sets: &[u32],
    vars: &mut HashMap<u32, Val>,
    op: u32,
    o: &[u32],
) -> Result2 {
    let v = |k: usize| -> Val {
        vals.get(&o[k])
            .unwrap_or_else(|| panic!("no value %{}", o[k]))
            .clone()
    };
    let id = o.get(1).copied().unwrap_or(0);
    let ty = o.first().copied().unwrap_or(0);
    let signed = |k: usize| v(k).u() as i32;
    let out = |val: Val| Some((id, val));
    let bool_ = |b: bool| Some((id, Val::Bool(b)));
    let _shift = |k: usize| v(k).u() & 31;
    match op {
        1 => out(match &types[&ty] {
            Ty::Half => Val::Half(0),
            Ty::Float => Val::Float(0.0),
            _ => int(0),
        }),
        12 => {
            assert!(
                glsl_sets.contains(&o[2]),
                "an extended set that is not GLSL.std.450"
            );
            let args: Vec<Val> = o[4..].iter().map(|a| vals[a].clone()).collect();
            out(glsl(o[3], &args))
        }
        79 => {
            let (Val::Comp(a), Val::Comp(b)) = (v(2), v(3)) else {
                panic!("OpVectorShuffle of non-vectors")
            };
            let elems = o[4..]
                .iter()
                .map(|&idx| {
                    let i = idx as usize;
                    if i < a.len() {
                        a[i].clone()
                    } else {
                        b[i - a.len()].clone()
                    }
                })
                .collect();
            out(Val::Comp(elems))
        }
        80 => out(Val::Comp(o[2..].iter().map(|p| vals.get(p).unwrap_or_else(|| panic!("composite construct of undefined id {p}")).clone()).collect())),
        81 => {
            let mut at = v(2);
            for k in &o[3..] {
                let Val::Comp(parts) = at else {
                    panic!("extract from a scalar")
                };
                at = parts[*k as usize].clone();
            }
            out(at)
        }
        82 => {
            fn insert(target: &mut Val, path: &[u32], value: Val) {
                match path.split_first() {
                    None => *target = value,
                    Some((&k, rest)) => {
                        let Val::Comp(parts) = target else {
                            panic!("insert into a scalar")
                        };
                        insert(&mut parts[k as usize], rest, value);
                    }
                }
            }
            let mut composite = v(3);
            insert(&mut composite, &o[4..], v(2));
            out(composite)
        }
        83 => out(v(2)),
        124 => out(match (&types[&ty], v(2)) {
            // An image fetch can join float and integer aliases as a raw
            // vector. Preserve every lane's bits, including NaNs and -0.
            (Ty::Vector(e, n), Val::Comp(parts)) if parts.len() == *n as usize => {
                Val::Comp(parts.into_iter().map(|lane| match (&types[e], lane) {
                    (Ty::Int(32), Val::Float(f)) => int(f.to_bits()),
                    (Ty::Int(32), Val::Int(w)) => int(w),
                    (Ty::Float, Val::Int(w)) => Val::Float(f32::from_bits(w)),
                    (target, v) => panic!("bitcast lane {v:?} to {target:?}"),
                }).collect())
            }
            (Ty::Double, Val::Long(l)) => Val::Double(f64::from_bits(l)),
            (Ty::Int(64), Val::Double(d)) => Val::Long(d.to_bits()),
            (Ty::Int(64), Val::Long(l)) => Val::Long(l),
            (Ty::Vector(e, 2), Val::Int(b)) if matches!(types[e], Ty::Half) => {
                Val::Comp(vec![Val::Half(b as u16), Val::Half((b >> 16) as u16)])
            }
            (Ty::Int(32), Val::Comp(parts))
                if parts.len() == 2 && matches!(parts[0], Val::Half(_)) =>
            {
                int(u32::from(parts[0].h()) | (u32::from(parts[1].h()) << 16))
            }
            (Ty::Float, Val::Int(b)) => Val::Float(f32::from_bits(b)),
            (Ty::Int(32), Val::Float(f)) => int(f.to_bits()),
            (Ty::Int(32), Val::Int(b)) => int(b),
            // A physical-storage pointer re-typed (the guard reads a table word as a `u64`).
            (Ty::Pointer(_), Val::Phys(a)) => Val::Phys(a),
            (other, value) => panic!("bitcast of {value:?} to {other:?}"),
        }),
        109 | 110 => {
            let f = match v(2) {
                Val::Double(d) => d,
                other => f64::from(other.f()),
            };
            // Rust casts saturate, hiding undefined SPIR-V conversions in differential tests.
            if let Some(mut seed) = super::poison_seed(id, 0) {
                let valid = if op == 109 { 0.0..4294967296.0 } else { -2147483648.0..2147483648.0 };
                if !valid.contains(&f.trunc()) {
                    return out(super::poison_of(types, ty, &mut seed));
                }
            }
            out(int(if op == 109 { f as u32 } else { f as i32 as u32 }))
        }
        111 => out(match &types[&ty] {
            Ty::Double => Val::Double(f64::from(signed(2))),
            _ => Val::Float(signed(2) as f32),
        }),
        112 => out(match &types[&ty] {
            Ty::Double => Val::Double(f64::from(v(2).u())),
            _ => Val::Float(v(2).u() as f32),
        }),
        113 if matches!(types[&ty], Ty::Int(8 | 16)) => {
            let Ty::Int(bits) = types[&ty] else { unreachable!() };
            out(int(v(2).u() & ((1 << bits) - 1)))
        }
        113 => out(match v(2) {
            Val::Int(b) => Val::Long(u64::from(b)),
            Val::Long(l) => int(l as u32),
            other => panic!("UConvert of {other:?}"),
        }),
        126 => out(int(signed(2).wrapping_neg() as u32)),
        127 => out(fnegate_val(v(2))),
        115 => out(match (&types[&ty], v(2)) {
            (Ty::Double, Val::Float(f)) => Val::Double(f64::from(f)),
            (Ty::Float, Val::Double(d)) => Val::Float(d as f32),
            (other, value) => panic!("FConvert of {value:?} to {other:?}"),
        }),
        128 => out(match (v(2), v(3)) {
            (Val::Long(a), Val::Long(b)) => Val::Long(a.wrapping_add(b)),
            (a, b) => int(a.u().wrapping_add(b.u())),
        }),
        130 => out(match (v(2), v(3)) {
            (Val::Long(a), Val::Long(b)) => Val::Long(a.wrapping_sub(b)),
            (a, b) => int(a.u().wrapping_sub(b.u())),
        }),
        132 => out(match (v(2), v(3)) {
            (Val::Long(a), Val::Long(b)) => Val::Long(a.wrapping_mul(b)),
            (a, b) => int(a.u().wrapping_mul(b.u())),
        }),
        // OpSConvert: a signed widening (or a truncation).
        114 => out(match v(2) {
            Val::Int(b) => Val::Long(i64::from(b as i32) as u64),
            Val::Long(l) => int(l as u32),
            other => panic!("SConvert of {other:?}"),
        }),
        134 => out(int(v(2).u() / v(3).u())),
        135 => out(int((signed(2).wrapping_div(signed(3))) as u32)),
        137 => out(int(v(2).u() % v(3).u())),
        129 | 131 | 133 | 136 => out(fbinop_val(op, v(2), v(3))),
        151 => {
            let wide = u64::from(v(2).u()) * u64::from(v(3).u());
            out(Val::Comp(vec![int(wide as u32), int((wide >> 32) as u32)]))
        }
        152 => {
            let wide = (i64::from(signed(2)) * i64::from(signed(3))) as u64;
            out(Val::Comp(vec![int(wide as u32), int((wide >> 32) as u32)]))
        }
        156 => bool_(match v(2) {
            Val::Double(d) => d.is_nan(),
            other => other.f().is_nan(),
        }),
        157 => bool_(match v(2) {
            Val::Double(d) => d.is_infinite(),
            other => other.f().is_infinite(),
        }),
        164 => bool_(v(2).b() == v(3).b()),
        165 => bool_(v(2).b() != v(3).b()),
        166 => bool_(v(2).b() || v(3).b()),
        167 => bool_(v(2).b() && v(3).b()),
        168 => bool_(!v(2).b()),
        169 => match v(2) {
            // A vector condition picks per component.
            Val::Comp(cond) => {
                let (Val::Comp(a), Val::Comp(b)) = (v(3), v(4)) else {
                    panic!("a vector select of scalars")
                };
                out(Val::Comp(
                    cond.iter()
                        .zip(a.into_iter().zip(b))
                        .map(|(c, (x, y))| if c.b() { x } else { y })
                        .collect(),
                ))
            }
            c => out(if c.b() { v(3) } else { v(4) }),
        },
        170 | 171 | 172 | 174 | 178 => {
            // 64-bit operands compare whole (an address against a limit).
            let (a, b) = match (v(2), v(3)) {
                (Val::Long(a), Val::Long(b)) => (a, b),
                (a, b) => (u64::from(a.u()), u64::from(b.u())),
            };
            bool_(match op {
                170 => a == b,
                171 => a != b,
                172 => a > b,
                174 => a >= b,
                _ => a <= b,
            })
        }
        173 => bool_(signed(2) > signed(3)),
        175 => bool_(signed(2) >= signed(3)),
        176 => match (v(2), v(3)) {
            (Val::Long(a), Val::Long(b)) => bool_(a < b),
            (a, b) => bool_(a.u() < b.u()),
        },
        177 => bool_(signed(2) < signed(3)),
        179 => bool_(signed(2) <= signed(3)),
        180..=191 => match (v(2), v(3)) {
            (Val::Double(a), Val::Double(b)) => {
                let unordered = a.is_nan() || b.is_nan();
                let (ordered_result, is_unord) = match op {
                    180 | 181 => (a == b, op == 181),
                    182 | 183 => (a != b, op == 183),
                    184 | 185 => (a < b, op == 185),
                    186 | 187 => (a > b, op == 187),
                    188 | 189 => (a <= b, op == 189),
                    _ => (a >= b, op == 191),
                };
                bool_(if unordered { is_unord } else { ordered_result })
            }
            (va, vb) => {
                let (a, b) = (ftz(va.f()), ftz(vb.f()));
                let unordered = a.is_nan() || b.is_nan();
                let (ordered_result, is_unord) = match op {
                    180 | 181 => (a == b, op == 181),
                    182 | 183 => (a != b, op == 183),
                    184 | 185 => (a < b, op == 185),
                    186 | 187 => (a > b, op == 187),
                    188 | 189 => (a <= b, op == 189),
                    _ => (a >= b, op == 191),
                };
                bool_(if unordered { is_unord } else { ordered_result })
            }
        },
        194 => out(match v(2) {
            Val::Long(l) => Val::Long(if v(3).u() >= 64 { 0 } else { l >> v(3).u() }),
            a => int(if v(3).u() >= 32 { 0 } else { a.u() >> v(3).u() }),
        }),
        195 => out(match v(2) {
            Val::Long(l) => Val::Long(if v(3).u() >= 64 {
                ((l as i64) >> 63) as u64
            } else {
                ((l as i64) >> v(3).u()) as u64
            }),
            _ => int(if v(3).u() >= 32 {
                (signed(2) >> 31) as u32
            } else {
                (signed(2) >> v(3).u()) as u32
            }),
        }),
        196 => out(match v(2) {
            Val::Long(l) => Val::Long(if v(3).u() >= 64 { 0 } else { l << v(3).u() }),
            a => int(if v(3).u() >= 32 { 0 } else { a.u() << v(3).u() }),
        }),
        197 => out(match (v(2), v(3)) {
            (Val::Long(a), Val::Long(b)) => Val::Long(a | b),
            (a, b) => int(a.u() | b.u()),
        }),
        198 => out(int(v(2).u() ^ v(3).u())),
        199 => out(match (v(2), v(3)) {
            (Val::Long(a), Val::Long(b)) => Val::Long(a & b),
            (a, b) => int(a.u() & b.u()),
        }),
        200 => out(int(!v(2).u())),
        202 => {
            let base = v(2).u();
            let offset = v(3).u();
            let count = v(4).u();
            let val = if count == 0 || offset >= 32 {
                0
            } else if count >= 32 {
                base
            } else if offset + count >= 32 {
                ((base as i32) >> offset) as u32
            } else {
                let sh = 32 - (offset + count);
                (((base << sh) as i32) >> (sh + offset)) as u32
            };
            out(int(val))
        }
        203 => {
            let base = v(2).u();
            let offset = v(3).u();
            let count = v(4).u();
            let val = if count == 0 || offset >= 32 {
                0
            } else if count >= 32 || offset + count >= 32 {
                base >> offset
            } else {
                (base >> offset) & ((1u32 << count) - 1)
            };
            out(int(val))
        }
        204 => out(int(v(2).u().reverse_bits())),
        205 => out(int(v(2).u().count_ones())),
        // Atomics on one invocation are plain read-modify-writes.
        227 => out(read(vars, &v(2))),
        228 => {
            write(vars, &v(0), v(3));
            None
        }
        229..=242 => {
            let pointer = v(2);
            let old = read(vars, &pointer);
            let new = atomic_new(op, old.u(), v(5).u(), o.get(6).map(|_| v(6).u()), o.get(7).map(|_| v(7).u()));
            write(vars, &pointer, int(new));
            out(old)
        }
        // Subgroup operations: this invocation is the whole subgroup.
        333 | 338 => out(v(3)),
        345 | 346 | 365 => out(v(3)),
        // Barriers; `OpSetMeshOutputsEXT` only declares counts.
        224 | 225 | 5295 => None,
        other => panic!("SPIR-V instruction {other} is not simulated"),
    }
}

/// `GLSL.std.450` instruction `which` over doubles.
fn glsl_double(which: u32, a: &[Val]) -> Val {
    let d = |k: usize| match a[k] {
        Val::Double(v) => v,
        ref other => panic!("not a double: {other:?}"),
    };
    let nan_aware = |x: f64, y: f64, pick: fn(f64, f64) -> f64| {
        if x.is_nan() {
            y
        } else if y.is_nan() {
            x
        } else {
            pick(x, y)
        }
    };
    Val::Double(match which {
        2 => d(0).round_ties_even(),
        3 => d(0).trunc(),
        4 => d(0).abs(),
        8 => d(0).floor(),
        9 => d(0).ceil(),
        31 => d(0).sqrt(),
        32 => 1.0 / d(0).sqrt(),
        50 => d(0).mul_add(d(1), d(2)),
        79 => nan_aware(d(0), d(1), f64::min),
        80 => nan_aware(d(0), d(1), f64::max),
        other => panic!("GLSL.std.450 instruction {other} on doubles is not simulated"),
    })
}

fn fnegate_val(val: Val) -> Val {
    match val {
        Val::Half(h) => Val::Half(h ^ 0x8000),
        Val::Double(d) => Val::Double(-d),
        Val::Float(f) => Val::Float(-f),
        Val::Comp(parts) => Val::Comp(parts.into_iter().map(fnegate_val).collect()),
        other => panic!("OpFNegate of {other:?}"),
    }
}

fn fbinop_val(op: u32, a: Val, b: Val) -> Val {
    match (a, b) {
        (Val::Comp(xs), Val::Comp(ys)) => Val::Comp(
            xs.into_iter()
                .zip(ys)
                .map(|(x, y)| fbinop_val(op, x, y))
                .collect(),
        ),
        (Val::Half(a), Val::Half(b)) => {
            let (fa, fb) = (f16_to_f32(u32::from(a)), f16_to_f32(u32::from(b)));
            let res = match op {
                129 => fa + fb,
                131 => fa - fb,
                133 => fa * fb,
                _ => fa / fb,
            };
            Val::Half(f32_to_f16(res) as u16)
        }
        (Val::Double(a), Val::Double(b)) => Val::Double(match op {
            129 => a + b,
            131 => a - b,
            133 => a * b,
            _ => a / b,
        }),
        (a, b) => {
            let (a, b) = (ftz(a.f()), ftz(b.f()));
            Val::Float(ftz(match op {
                129 => a + b,
                131 => a - b,
                133 => a * b,
                _ => a / b,
            }))
        }
    }
}

/// `GLSL.std.450` instruction `which` over halves.
fn glsl_half(which: u32, a: &[Val]) -> Val {
    let h = |k: usize| a[k].h();
    let f = |k: usize| f16_to_f32(u32::from(h(k)));
    Val::Half(match which {
        4 => h(0) & 0x7FFF,
        37 | 79 => {
            let (fa, fb) = (f(0), f(1));
            if fa.is_nan() {
                if fb.is_nan() { 0x7E00 } else { h(1) }
            } else if fb.is_nan() {
                h(0)
            } else if fa == 0.0 && fb == 0.0 {
                if fa.is_sign_negative() || fb.is_sign_negative() {
                    0x8000
                } else {
                    0x0000
                }
            } else if fa < fb {
                h(0)
            } else {
                h(1)
            }
        }
        40 | 80 => {
            let (fa, fb) = (f(0), f(1));
            if fa.is_nan() {
                if fb.is_nan() { 0x7E00 } else { h(1) }
            } else if fb.is_nan() {
                h(0)
            } else if fa == 0.0 && fb == 0.0 {
                if fa.is_sign_positive() || fb.is_sign_positive() {
                    0x0000
                } else {
                    0x8000
                }
            } else if fa > fb {
                h(0)
            } else {
                h(1)
            }
        }
        50 => f32_to_f16(f(0).mul_add(f(1), f(2))) as u16,
        other => panic!("GLSL.std.450 instruction {other} on halves is not simulated"),
    })
}
