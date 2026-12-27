//! DX9 products whose zero tests something else in the finished module makes needless.
//!
//! `legacy.rs` drops the tests the IR's facts settle; this is the second look, with `finite_flow_spv`'s ranges, which
//! see through the phis and selects that inlining and `mem2reg` left, and with the product's readers in sight. For
//! `Select(|a| < 2^-126 || |c| < 2^-126, +0.0, a * c)`:
//!
//! - **one side sure**: a factor finite and never zero gives `fma(a, c, +0.0)`; a factor finite keeps only its own test
//!   (the proof is with `legacy.rs`'s `one_sided`);
//! - **both finite**: `fma(a, c, +0.0)` with no test at all, in every stage: no zero can meet a non-finite value;
//! - **a floor below**: `fma(a, c, +0.0)` alone when every reader answers a NaN as it answers `+0.0`. The plain product
//!   differs from the expansion in one way: it is a NaN where the expansion is `+0.0`. `NMax(x, k)`, `NClamp(x, k, ..)`
//!   and `x > k` for a constant `k >= +0.0` cannot tell the two apart, and a further product read only by such readers
//!   hands the same difference on (`+0.0 * e` is `+0.0`, `NaN * e` a NaN).

use std::collections::HashMap;

use super::compute_opt::visit_value_uses;
use super::finite_flow::Domain;
use super::guard_spv::{
    GLSL_FABS, Inst, OP_EXT_INST, OP_FNEGATE, OP_FORD_LT, OP_LOGICAL_OR, OP_SELECT, def_id, encode, ops_of,
};
use victory_spirv::ops::Op;

const FMUL: u32 = Op::FMul as u32;
const FORD_GT: u32 = Op::FOrdGreaterThan as u32;
const FORD_GTE: u32 = Op::FOrdGreaterThanEqual as u32;
const FORD_LTE: u32 = Op::FOrdLessThanEqual as u32;
const OP_PHI: u32 = Op::Phi as u32;
const GLSL_FMA: u32 = 50;
const GLSL_NMAX: u32 = 80;
const GLSL_NCLAMP: u32 = 81;

/// Whether the module's stage takes the one-sided and floor rules (`legacy_facts::one_sided`); the rule for two
/// finite factors needs only `legacy_facts::both_sides`.
pub(super) fn wanted(w: &[u32], insts: &[Inst]) -> bool {
    use crate::module::Stage;
    let model = insts.iter().find(|i| i.op == Op::EntryPoint as u32).map(|&i| ops_of(w, i)[0]);
    [Stage::Compute, Stage::Mesh, Stage::Pixel, Stage::Vertex].into_iter().any(|s| Some(s.model() as u32) == model && super::legacy_facts::one_sided(s))
}

/// The module's ids the rules need.
pub(super) struct Ids<'a> {
    pub(super) f32_: u32,
    pub(super) glsl: u32,
    /// Bits of every `f32` constant.
    pub(super) consts: &'a HashMap<u32, u32>,
}

/// One product: its factors, its `+0.0`, and the magnitudes tested with their tests.
struct Product {
    factors: [u32; 2],
    zero: u32,
    tests: Vec<(u32, u32)>,
}

struct Function<'a> {
    w: &'a [u32],
    insts: &'a [Inst],
    ids: &'a Ids<'a>,
    def: HashMap<u32, usize>,
    users: HashMap<u32, Vec<usize>>,
    products: HashMap<u32, Product>,
}

/// The replacements of one function's products, by instruction index; `bound` grows with the ids they take.
pub(super) fn rewrites(
    w: &[u32],
    insts: &[Inst],
    (start, end): (usize, usize),
    ids: &Ids,
    one_sided: bool,
    domain: impl Fn(u32) -> Domain,
    bound: &mut u32,
) -> HashMap<usize, Vec<u32>> {
    let mut out = HashMap::new();
    if ids.glsl == 0 {
        return out;
    }
    let mut f = Function { w, insts, ids, def: HashMap::new(), users: HashMap::new(), products: HashMap::new() };
    for (k, &i) in insts.iter().enumerate().take(end).skip(start) {
        let o = ops_of(w, i);
        let users = &mut f.users;
        if !visit_value_uses(i.op as u16, o, |x| users.entry(x).or_default().push(k)) {
            return out;
        }
        if let Some(id) = def_id(w, i) {
            f.def.insert(id, k);
            if let Some(p) = f.product(i, o) {
                f.products.insert(id, p);
            }
        }
    }
    let mut floored = HashMap::new();
    for (&id, p) in super::guard_spv::in_order(&f.products) {
        let fma = |id: u32| encode(OP_EXT_INST, &[ids.f32_, id, ids.glsl, GLSL_FMA, p.factors[0], p.factors[1], p.zero]);
        let k = f.def[&id];
        if p.factors.iter().all(|&x| domain(x).is_finite()) {
            out.insert(k, fma(id));
            continue;
        }
        if !one_sided {
            continue;
        }
        if f.floored(id, &domain, &mut floored) {
            out.insert(k, fma(id));
            continue;
        }
        let [a, c] = p.factors.map(|x| f.magnitude(x));
        let test = |x: u32| p.tests.iter().find(|t| t.0 == x).map(|t| t.1);
        // A test may go only where it was there: a factor nothing tests was settled by other facts.
        let sides = [(a, c), (c, a)].map(|(x, y)| (domain(x), test(x), test(y)));
        let mut finite = sides.iter().filter(|(d, _, other)| a != c && d.is_finite() && other.is_some());
        if finite.clone().any(|(d, ..)| !d.may_zero_or_denorm) {
            out.insert(k, fma(id));
        } else if let Some(own) = finite.find_map(|(_, own, _)| *own) {
            *bound += 1;
            let mut words = fma(*bound - 1);
            words.extend(encode(OP_SELECT, &[ids.f32_, id, own, p.zero, *bound - 1]));
            out.insert(k, words);
        }
    }
    out
}

impl Function<'_> {
    fn of(&self, id: u32) -> Option<(Inst, &[u32])> {
        let i = self.insts[*self.def.get(&id)?];
        Some((i, ops_of(self.w, i)))
    }

    fn glsl(&self, i: Inst, o: &[u32], which: u32) -> bool {
        i.op == OP_EXT_INST && o.len() > 4 && o[2] == self.ids.glsl && o[3] == which
    }

    /// `a` and `c` of `a * c` or `fma(a, c, +0.0)`.
    fn factors(&self, i: Inst, o: &[u32]) -> Option<[u32; 2]> {
        if i.op == FMUL {
            return Some([o[2], o[3]]);
        }
        (self.glsl(i, o, GLSL_FMA) && self.ids.consts.get(&o[6]) == Some(&0)).then(|| [o[4], o[5]])
    }

    fn product(&self, i: Inst, o: &[u32]) -> Option<Product> {
        if i.op != OP_SELECT || o[0] != self.ids.f32_ || self.ids.consts.get(&o[3]) != Some(&0) {
            return None;
        }
        let (j, m) = self.of(o[4])?;
        let factors = self.factors(j, m)?;
        let mut tests = Vec::new();
        self.zero_tests(o[2], &mut tests)?;
        let sides = factors.map(|x| self.magnitude(x));
        tests.iter().all(|t| sides.contains(&t.0)).then_some(Product { factors, zero: o[3], tests })
    }

    /// `x` without its sign.
    fn magnitude(&self, mut x: u32) -> u32 {
        while let Some((i, o)) = self.of(x) {
            x = if i.op == OP_FNEGATE { o[2] } else if self.glsl(i, o, GLSL_FABS) { o[4] } else { break };
        }
        x
    }

    /// Splits `|x| < 2^-126 || ..` into its magnitudes and their tests; `None` for any other condition.
    fn zero_tests(&self, cond: u32, out: &mut Vec<(u32, u32)>) -> Option<()> {
        let (i, o) = self.of(cond)?;
        match i.op {
            OP_LOGICAL_OR => {
                self.zero_tests(o[2], out)?;
                self.zero_tests(o[3], out)
            }
            OP_FORD_LT if self.ids.consts.get(&o[3]) == Some(&f32::MIN_POSITIVE.to_bits()) => {
                let (j, p) = self.of(o[2])?;
                self.glsl(j, p, GLSL_FABS).then(|| out.push((self.magnitude(o[2]), cond)))
            }
            _ => None,
        }
    }

    /// Whether every reader of `x` answers a NaN as it answers `+0.0`.
    fn floored(&self, x: u32, domain: &impl Fn(u32) -> Domain, known: &mut HashMap<u32, bool>) -> bool {
        if let Some(&k) = known.get(&x) {
            return k;
        }
        known.insert(x, false);
        let users = self.users.get(&x).map_or(&[][..], Vec::as_slice);
        let mut read = false;
        let all = users.iter().all(|&u| {
            let (i, o) = (self.insts[u], ops_of(self.w, self.insts[u]));
            let floor = |k: u32| self.ids.consts.get(&k).is_some_and(|&b| b < f32::INFINITY.to_bits());
            let pos_floor = |k: u32| {
                self.ids
                    .consts
                    .get(&k)
                    .is_some_and(|&b| b >= f32::MIN_POSITIVE.to_bits() && b < f32::INFINITY.to_bits())
            };
            let nonneg_posz = |d: Domain| d.has_non_nan() && d.lo >= 0.0 && !d.may_neg_zero;
            // The zero tests of products that all go.
            if self.glsl(i, o, GLSL_FABS) {
                return self.only_tests(o[1], domain, known);
            }
            read = true;
            match i.op {
                OP_FORD_LT => floor(o[2]) && o[3] == x,
                FORD_GT => floor(o[3]) && o[2] == x,
                FORD_GTE => pos_floor(o[3]) && o[2] == x,
                FORD_LTE => pos_floor(o[2]) && o[3] == x,
                OP_SELECT => o[2] != x && (o[3] == x || o[4] == x) && self.floored(o[1], domain, known),
                OP_PHI => o[0] == self.ids.f32_ && self.floored(o[1], domain, known),
                _ if self.glsl(i, o, GLSL_NMAX) => {
                    let other = if o[4] == x { o[5] } else { o[4] };
                    if other != x && floor(other) {
                        return true;
                    }
                    let dy = domain(other);
                    if other != x && !dy.may_nan && nonneg_posz(dy) {
                        true
                    } else if other == x
                        || (dy.may_nan && (!dy.has_non_nan() || nonneg_posz(dy)))
                    {
                        self.floored(o[1], domain, known)
                    } else {
                        false
                    }
                }
                _ if self.glsl(i, o, GLSL_NCLAMP) => {
                    o[4] == x
                        && o[5] != x
                        && o[6] != x
                        && (floor(o[5]) || {
                            let dy = domain(o[5]);
                            !dy.may_nan && nonneg_posz(dy)
                        })
                }
                _ if self.factors(i, o).is_some() => self.product_of(o[1], domain, known),
                _ => false,
            }
        });
        known.insert(x, all && read);
        all && read
    }

    /// Whether the raw product `m` is read by floored values only: by its select, or itself where nothing tests it.
    fn product_of(&self, m: u32, domain: &impl Fn(u32) -> Domain, known: &mut HashMap<u32, bool>) -> bool {
        let selects = |u: &usize| {
            let o = ops_of(self.w, self.insts[*u]);
            self.insts[*u].op == OP_SELECT && o[4] == m && self.products.contains_key(&o[1])
        };
        match self.users.get(&m) {
            Some(users) if users.iter().all(selects) => {
                users.iter().all(|&u| self.floored(ops_of(self.w, self.insts[u])[1], domain, known))
            }
            // An `fma(x, e, +0.0)` no test guards passes the difference on; a bare `x * e` could make `-0.0` of it.
            _ => self.of(m).is_some_and(|(i, _)| i.op == OP_EXT_INST) && self.floored(m, domain, known),
        }
    }

    /// Whether `|x|` is read only by zero tests of floored products.
    fn only_tests(&self, id: u32, domain: &impl Fn(u32) -> Domain, known: &mut HashMap<u32, bool>) -> bool {
        self.users.get(&id).is_some_and(|users| {
            users.iter().all(|&u| {
                let (i, o) = (self.insts[u], ops_of(self.w, self.insts[u]));
                match i.op {
                    OP_SELECT => o[2] == id && self.products.contains_key(&o[1]) && self.floored(o[1], domain, known),
                    OP_LOGICAL_OR => self.only_tests(o[1], domain, known),
                    OP_FORD_LT => {
                        o[2] == id
                            && self.zero_tests(o[1], &mut Vec::new()).is_some()
                            && self.only_tests(o[1], domain, known)
                    }
                    _ => false,
                }
            })
        })
    }
}
