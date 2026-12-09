//! The SCC bit the scalar ALU writes beside its result.
//!
//! `victory_shader::ir` names SCC among the writes of every SOP1/SOP2
//! arithmetic, bitwise, shift and bit-count instruction (`writes_scc`), and
//! compiled code branches on it directly: `s_and_b32 s1, s0, 1;
//! s_cbranch_scc1` tests the low bit without an `s_cmp`. The emitter stored
//! SCC only for `s_add_u32`/`s_sub_u32`/`addc`/`subb` and the compares, so
//! such a branch read whatever SCC an earlier instruction had left -- in a
//! loop, an exit that never came (the loop ran to `VICTORY_LOOP_LIMIT`).
//!
//! What each writes (RDNA2 ISA, SOP1/SOP2):
//! - bitwise (`and or xor andn2 orn2 nand nor xnor not`), shifts, `bfe`,
//!   `bcnt0/1`, `abs`, `absdiff`, `quadmask`: SCC = result != 0, over the whole
//!   64-bit result for `_b64`/`_u64`/`_i64`;
//! - `min_*`: SCC = S0 < S1, `max_*`: SCC = S0 > S1 (signedness of the op);
//! - `add_i32`/`sub_i32`: SCC = signed overflow;
//! - `lshl{1..4}_add_u32`: SCC = the 64-bit sum `(S0 << n) + S1` >= 2^32.
//!
//! The mask forms (`saveexec`, `wrexec`, `wqm`) are not here: their SCC is
//! "any lane of the new mask", a wave-wide fact the structurizer turns into a
//! per-lane condition at the branch (`structure::conds`).

use super::{Builder, Id};

use super::Emitter;

/// The source operands an SCC rule needs, read before the destination was
/// written (a destination may be a source).
#[derive(Clone, Copy)]
pub(super) struct SccInputs {
    pub a: Id,
    pub c: Option<Id>,
}

/// What `name` computes into SCC, given its 32-bit `result` and, for a 64-bit
/// op, the high dword `high`; `None` when the instruction does not write SCC
/// here (handled elsewhere, or not at all).
pub(super) fn scc_of(
    e: &mut Emitter<'_>,
    b: &mut Builder,
    name: &str,
    inputs: SccInputs,
    result: Id,
    high: Option<Id>,
) -> Option<Id> {
    let bool_ = e.types.bool_;
    let i32_ = e.types.i32_;
    let u32_ = e.types.u32_;
    let stem = name.split('_').nth(1).unwrap_or("");
    let nonzero = |b: &mut Builder| {
        let zero = b.constant_i32(0);
        let whole = match high {
            Some(h) if name.ends_with("64") => b.bitwise_or(i32_, result, h),
            _ => result,
        };
        b.inotequal(bool_, whole, zero)
    };
    match stem {
        "and" | "or" | "xor" | "andn2" | "orn2" | "nand" | "nor" | "xnor" | "not" | "lshl"
        | "lshr" | "ashr" | "bfe" | "bcnt0" | "bcnt1" | "abs" | "absdiff" | "quadmask"
            if !name.contains("saveexec") && !name.contains("wrexec") =>
        {
            Some(nonzero(b))
        }
        "min" | "max" => {
            let c = inputs.c?;
            let signed = name.ends_with("i32");
            Some(match (stem, signed) {
                ("min", true) => b.slt(bool_, inputs.a, c),
                ("min", false) => b.ult(bool_, inputs.a, c),
                ("max", true) => b.sgt(bool_, inputs.a, c),
                _ => b.ugt(bool_, inputs.a, c),
            })
        }
        "add" | "sub" if name.ends_with("i32") => {
            // Signed overflow: the operands agree in sign (add) or differ
            // (sub) and the result's sign differs from S0's.
            let c = inputs.c?;
            let a_r = b.bitwise_xor(i32_, inputs.a, result);
            let other = if stem == "add" {
                b.bitwise_xor(i32_, c, result)
            } else {
                b.bitwise_xor(i32_, inputs.a, c)
            };
            let both = b.bitwise_and(i32_, a_r, other);
            let zero = b.constant_i32(0);
            Some(b.slt(bool_, both, zero))
        }
        "lshl1" | "lshl2" | "lshl3" | "lshl4" => {
            // `(S0 << n) + S1` carries out of 32 bits when S0's top n bits
            // were set or the 32-bit add wrapped.
            let c = inputs.c?;
            let n: u32 = stem[4..].parse().ok()?;
            let a_u = b.bitcast(u32_, inputs.a);
            let top_sh = b.constant_u32(32 - n);
            let top = b.shift_right_logical(u32_, a_u, top_sh);
            let zero_u = b.constant_u32(0);
            let lost = b.inotequal(bool_, top, zero_u);
            let r_u = b.bitcast(u32_, result);
            let c_u = b.bitcast(u32_, c);
            let wrapped = b.ult(bool_, r_u, c_u);
            Some(b.logical_or(bool_, lost, wrapped))
        }
        _ => None,
    }
}

impl Emitter<'_> {
    /// SCC = the 64-bit value `(lo, hi)` is not zero (64-bit shifts, `bfe`).
    pub(super) fn store_scc_nonzero64(&mut self, b: &mut Builder, lo: Id, hi: Id) {
        let any = b.bitwise_or(self.types.i32_, lo, hi);
        let zero = b.constant_i32(0);
        let nonzero = b.inotequal(self.types.bool_, any, zero);
        self.store_bit(b, victory_shader::ir::Reg::Scc, nonzero);
    }
}

impl Emitter<'_> {
    /// `s_addk_i32`: SCC = signed overflow of `old + imm` (RDNA2 ISA:
    /// `SCC = (tmp[31] == SIMM16[15]) && (tmp[31] != D[31])`).
    pub(super) fn store_scc_addk(&mut self, b: &mut Builder, old: Id, imm: Id, sum: Id) {
        let i32_ = self.types.i32_;
        let a_r = b.bitwise_xor(i32_, old, sum);
        let c_r = b.bitwise_xor(i32_, imm, sum);
        let both = b.bitwise_and(i32_, a_r, c_r);
        let zero = b.constant_i32(0);
        let overflow = b.slt(self.types.bool_, both, zero);
        self.store_bit(b, victory_shader::ir::Reg::Scc, overflow);
    }
}
