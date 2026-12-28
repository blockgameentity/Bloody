//! Lifting AMD's unsigned divide back to `OpUDiv`/`OpUMod`.
//!
//! The title ships native RDNA2 code, where `n / d` is LLVM's expansion: a
//! reciprocal estimate, a Newton step, a multiply-high and two corrections
//! (~30 instructions). The intent is one divide, which a NVIDIA compiler
//! turns into its own best form. [`find`] recognises the sequence and proves
//! that nothing outside it reads what it computes; this module emits the
//! divide at the instruction that made the quotient estimate and has the
//! sequence's last selects store the results to their registers.
//!
//! `VICTORY_LIFT_UDIV=0` turns it off. A zero divisor gives what the AMD
//! sequence gives (derived in [`Emitter::udiv_lift`]), so results stay
//! bit-exact.

mod decode;
mod find;

use std::collections::{HashMap, HashSet};

use victory_shader::ir::Program;
use victory_shader::structure::Structured;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use self::decode::Arg;
use self::find::Pos;
use super::Emitter;

use self::find::replaceable;

#[cfg(test)]
mod tests;

/// Whether the lift is on (default); tests may force it.
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = test_force::get() {
        return v;
    }
    !std::env::var_os("VICTORY_LIFT_UDIV").is_some_and(|v| v.is_empty() || v == "0")
}

/// Whether `r` is derived from `q` (`n - q * d`) when both outputs are needed (`VICTORY_LIFT_UDIV=mul`).
fn derive_rem() -> bool {
    #[cfg(test)]
    if let Some(v) = test_force::get_derive_rem() {
        return v;
    }
    std::env::var_os("VICTORY_LIFT_UDIV").is_some_and(|v| v == "mul")
}

#[derive(Clone, Copy)]
struct Lift {
    n: Arg,
    d: Arg,
    q: bool,
    r: bool,
    /// The instruction that made the estimate product is still wanted: write it too.
    keep_at: bool,
}

/// What the emitter does at each site of a lifted divide.
#[derive(Default)]
pub(crate) struct Plan {
    skip: HashSet<Pos>,
    lifts: HashMap<Pos, Lift>,
    /// An output select: the divide it belongs to and whether it is the quotient.
    outs: HashMap<Pos, (Pos, bool)>,
    temps: HashMap<Pos, (Option<Id>, Option<Id>)>,
    /// How many divides were lifted.
    pub(crate) lifted: usize,
}

impl Plan {
    pub(crate) fn build(ir: &Program, st: &Structured) -> Plan {
        let mut plan = Plan::default();
        let has_anchor = ir
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| i.name() == "v_rcp_iflag_f32"));
        if !enabled() || !has_anchor {
            return plan;
        }
        for c in replaceable(ir, Some(st)) {
            let outs: Vec<(Pos, bool)> = c
                .q
                .iter()
                .map(|o| (o.pos, true))
                .chain(c.r.iter().map(|o| (o.pos, false)))
                .collect();
            for &p in &c.set {
                if p != c.at && !c.keep.contains(&p) && !outs.iter().any(|o| o.0 == p) {
                    plan.skip.insert(p);
                }
            }
            for (p, is_q) in outs {
                plan.outs.insert(p, (c.at, is_q));
            }
            plan.lifts.insert(c.at, Lift { n: c.n, d: c.d, q: c.q.is_some(), r: c.r.is_some(), keep_at: c.keep.contains(&c.at) });
            plan.lifted += 1;
        }
        plan
    }

    pub(crate) fn skips(&self, at: Pos) -> bool {
        self.skip.contains(&at)
    }
}

impl<'a> Emitter<'a> {
    fn udiv_arg(&mut self, b: &mut Builder, a: Arg) -> Option<Id> {
        match a {
            Arg::Val(_, v) => self.load_i32(b, v),
            Arg::Imm(k) => Some(b.constant_i32(k as i32)),
        }
    }

    /// Emits the lifted divide, or the store of one of its results, when the
    /// instruction being written is part of one. True when it was.
    pub(super) fn udiv_instruction(&mut self, b: &mut Builder) -> bool {
        let site = self.site;
        if let Some((at, is_q)) = self.udiv.outs.get(&site).copied() {
            let Some(&(q, r)) = self.udiv.temps.get(&at) else { return self.udiv_failed() };
            let Some(var) = (if is_q { q } else { r }) else { return self.udiv_failed() };
            let reg = self.ir.blocks[site.0].insts[site.1].writes[0].0;
            let v = b.load(self.types.i32_, var);
            self.store_i32(b, reg, v);
            return true;
        }
        let Some(Lift { n, d, q, r, keep_at }) = self.udiv.lifts.get(&site).copied() else {
            return false;
        };
        if !q && !r {
            self.udiv.temps.insert(site, (None, None));
            return !keep_at;
        }
        let (Some(n), Some(d)) = (self.udiv_arg(b, n), self.udiv_arg(b, d)) else {
            return self.udiv_failed();
        };
        let (qv, rv) = self.udiv_lift(b, n, d, q, r);
        if (q && qv.is_none()) || (r && rv.is_none()) {
            return self.udiv_failed();
        }
        let mut temp = |this: &mut Self, v: Option<Id>| -> Option<Id> {
            v.map(|v| {
                let var = this.new_variable(b, this.types.i32_);
                let v = b.bitcast(this.types.i32_, v);
                b.store(var, v);
                var
            })
        };
        let tq = temp(self, qv);
        let tr = temp(self, rv);
        self.udiv.temps.insert(site, (tq, tr));
        !keep_at
    }

    /// `(n / d, n % d)` as AMD's sequence computes them, `u32` ids, emitting
    /// only the outputs actually needed (`want_q`, `want_r`).
    ///
    /// For `d = 0` the estimate is `0xffffffff` (`rcp(0) = inf`, saturated),
    /// so `q0 = mulhi(n, 0xffffffff)` is `n - 1` (0 for `n = 0`), the product
    /// `q0 * 0` is 0 and the remainder is `n`; both corrections see `0 <= n`
    /// and add one: the quotient is `n + 1` (wrapping), or 2 for `n = 0`, and
    /// the remainder `n`.
    ///
    /// When both outputs are requested and `VICTORY_LIFT_UDIV=mul` is set, the
    /// remainder is derived from the quotient (`n - q * d`) instead of a second
    /// divide (`OpUMod`): for `d = 0`, `q * 0 == 0` so `n - 0 == n` without an
    /// extra select.
    fn udiv_lift(
        &mut self,
        b: &mut Builder,
        n: Id,
        d: Id,
        want_q: bool,
        want_r: bool,
    ) -> (Option<Id>, Option<Id>) {
        if !want_q && !want_r {
            return (None, None);
        }
        let (u, bl) = (self.types.u32_, self.types.bool_);
        let n = b.bitcast(u, n);
        let d = b.bitcast(u, d);
        let (zero, one) = (b.constant_u32(0), b.constant_u32(1));
        let d_zero = b.iequal(bl, d, zero);
        let safe = b.select(u, d_zero, one, d);
        let q = if want_q {
            let q_div = b.udiv(u, n, safe);
            let n_zero = b.iequal(bl, n, zero);
            let np1 = b.iadd(u, n, one);
            let two = b.constant_u32(2);
            let q_at_zero = b.select(u, n_zero, two, np1);
            Some(b.select(u, d_zero, q_at_zero, q_div))
        } else {
            None
        };
        let r = if want_r {
            Some(match q {
                Some(qv) if derive_rem() => {
                    let qd = b.imul(u, qv, d);
                    b.isub(u, n, qd)
                }
                _ => {
                    let r_mod = b.umod(u, n, safe);
                    b.select(u, d_zero, n, r_mod)
                }
            })
        } else {
            None
        };
        (q, r)
    }
}

impl<'a> Emitter<'a> {
    /// A lifted site that could not be written: the shader must not run with
    /// half a divide, so it is refused (the lift can be turned off).
    fn udiv_failed(&mut self) -> bool {
        if self.gap.is_none() {
            let offset = self.ir.blocks[self.site.0].insts[self.site.1].machine.offset;
            self.gap = Some(crate::Error::Unsupported { offset, what: "lifted unsigned divide" });
        }
        true
    }
}

/// Positions `(block, index)` of every instruction of a lifted divide that the emitter does not
/// write itself (the sequence's `skip` set), in `ir`: the lane reads of an estimate among them
/// make no exchange.
#[allow(dead_code)] pub(crate) fn skipped_sites(ir: &Program, st: &Structured) -> HashSet<(usize, usize)> {
    Plan::build(ir, st).skip
}

/// The divides in a program, for a census: `(anchors, lifted, quotient-only,
/// remainder-only, both, uniform estimate)`.
pub fn census(ir: &Program) -> [usize; 8] {
    let anchors = find::Index::new(ir).estimates().len();
    let ix = find::Index::new(ir);
    // `0x5f7ffffc` scales the 64-bit expansion's estimate.
    let mut out = [anchors, 0, 0, 0, 0, 0, 0, ix.literals(0x5f7f_fffc)];
    for c in replaceable(ir, None) {
        // A signed divide takes absolute values first: `(x + s) ^ s`.
        out[6] += usize::from([c.n, c.d].iter().any(|a| ix.name_of(*a).ends_with("xor_b32")));
        out[1] += 1;
        match (c.q.is_some(), c.r.is_some()) {
            (true, false) => out[2] += 1,
            (false, true) => out[3] += 1,
            _ => out[4] += 1,
        }
        out[5] += usize::from(c.uniform);
    }
    out
}

/// Offsets of the reciprocal estimates no lifted divide covers, and how many
/// of them had a divide of the right shape that was refused (`shaped`).
pub fn unmatched(ir: &Program) -> (Vec<usize>, usize) {
    let ix = find::Index::new(ir);
    let shaped: HashSet<Pos> = ix.cores().iter().flat_map(|c| c.set.iter().copied()).collect();
    let lifted: HashSet<Pos> = replaceable(ir, None).iter().flat_map(|c| c.set.iter().copied()).collect();
    let mut offs = Vec::new();
    let mut refused = 0;
    for (p, _) in ix.estimates() {
        if lifted.contains(&p) {
            continue;
        }
        if shaped.contains(&p) {
            refused += 1;
        }
        offs.push(ir.blocks[p.0].insts[p.1].machine.offset);
    }
    (offs, refused)
}

#[cfg(test)]
pub(crate) mod test_force {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU8, Ordering};
    static FORCE: AtomicU8 = AtomicU8::new(0);
    thread_local! {
        static LOCAL_FORCE: Cell<Option<bool>> = const { Cell::new(None) };
        static DERIVE_REM: Cell<Option<bool>> = const { Cell::new(None) };
    }
    pub fn set(v: Option<bool>) {
        FORCE.store(v.map_or(0, |b| 1 + u8::from(b)), Ordering::SeqCst);
    }
    pub fn get() -> Option<bool> {
        if let Some(v) = LOCAL_FORCE.with(Cell::get) {
            return Some(v);
        }
        match FORCE.load(Ordering::SeqCst) {
            0 => None,
            v => Some(v == 2),
        }
    }
    pub(super) fn set_local(v: Option<bool>) {
        LOCAL_FORCE.with(|c| c.set(v));
    }
    pub(super) fn set_derive_rem(v: Option<bool>) {
        DERIVE_REM.with(|c| c.set(v));
    }
    pub(super) fn get_derive_rem() -> Option<bool> {
        DERIVE_REM.with(Cell::get)
    }
}
