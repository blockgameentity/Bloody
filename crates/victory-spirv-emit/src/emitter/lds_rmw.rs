//! The LDS read-modify-write instructions, as the atomics they are.
//!
//! Every lane of a wave that executes `ds_add_u32` adds into LDS, and two lanes
//! naming one address both land: that is an atomic add, not a load and a
//! store (which loses all but one of them). Where SPIR-V has the operation
//! (`add`, `sub`, `min`/`max` on integers, `and`, `or`, `xor`, exchange) it is
//! the one atomic instruction. The rest (`rsub`, `inc`, `dec`, `mskor`, the
//! float forms) are a compare-and-swap loop around the same arithmetic: read,
//! compute, swap in if nobody changed it, else go again. The `_rtn_` forms
//! return the value from before the operation, which both give.

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use super::trans::Glsl;

/// `Scope::Workgroup`: LDS is shared by the workgroup and nothing wider.
const WORKGROUP: u32 = 2;

/// What an LDS read-modify-write does with the old value and the data.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Combine {
    Add,
    Sub,
    /// `data - old`.
    Rsub,
    /// `old >= data ? 0 : old + 1`: a counter that wraps at `data`.
    Inc,
    /// `old == 0 || old > data ? data : old - 1`.
    Dec,
    MinS,
    MaxS,
    MinU,
    MaxU,
    MinF,
    MaxF,
    AddF,
    And,
    Or,
    Xor,
    /// `(old & ~data0) | data1`.
    MskOr,
    /// `old == data[1] ? data[0] : old` (float compare): `*_atomic_fcmpswap`.
    FCmpSwap,
    /// The old value out, `data` in.
    Exchange,
}

impl Combine {
    /// Whether the instruction takes a second data operand.
    pub(crate) fn two_operands(self) -> bool {
        self == Combine::MskOr || self == Combine::FCmpSwap
    }
}

/// The operation a mnemonic names, and whether it reads the old value back.
///
/// The mnemonic is `ds_<op>[_rtn]_<type>`. The operation and the type go
/// together (`min_u32` is a different instruction from `min_i32`), so both are
/// read before an operation is named; the 64-bit and `src2` forms, which this
/// does not do, name no operation.
pub(crate) fn ds_rmw(name: &str) -> Option<(Combine, bool)> {
    let mut parts = name.strip_prefix("ds_")?.split('_');
    let op = parts.next()?;
    let mut ty = parts.next()?;
    let rtn = ty == "rtn";
    if rtn {
        ty = parts.next()?;
    }
    if parts.next().is_some() {
        return None;
    }
    let combine = match (op, ty) {
        ("add", "u32") => Combine::Add,
        ("add", "f32") => Combine::AddF,
        ("sub", "u32") => Combine::Sub,
        ("rsub", "u32") => Combine::Rsub,
        ("inc", "u32") => Combine::Inc,
        ("dec", "u32") => Combine::Dec,
        ("min", "i32") => Combine::MinS,
        ("max", "i32") => Combine::MaxS,
        ("min", "u32") => Combine::MinU,
        ("max", "u32") => Combine::MaxU,
        ("min", "f32") => Combine::MinF,
        ("max", "f32") => Combine::MaxF,
        ("and", "b32") => Combine::And,
        ("or", "b32") => Combine::Or,
        ("xor", "b32") => Combine::Xor,
        ("mskor", "b32") => Combine::MskOr,
        // Only the returning form exists.
        ("wrxchg", "b32") if rtn => Combine::Exchange,
        _ => return None,
    };
    Some((combine, rtn))
}

impl Emitter<'_> {
    /// The new value a compare-and-swap loop stores: `old` combined with the
    /// lane's data (`data[1]` is the second operand, for `mskor`).
    pub(crate) fn ds_arithmetic(&mut self, b: &mut Builder, operation: Combine, old: Id, data: &[Id]) -> Id {
        let u32_ = self.types.u32_;
        let f32_ = self.types.f32_;
        let bool_ = self.types.bool_;
        let value = data[0];
        match operation {
            Combine::FCmpSwap => {
                let a = b.bitcast(f32_, old);
                let c = b.bitcast(f32_, data[1]);
                let same = b.ford_equal(bool_, a, c);
                b.select(u32_, same, value, old)
            }
            Combine::Rsub => b.isub(u32_, value, old),
            Combine::Inc => {
                let zero = b.constant_u32(0);
                let one = b.constant_u32(1);
                let wraps = b.uge(bool_, old, value);
                let next = b.iadd(u32_, old, one);
                b.select(u32_, wraps, zero, next)
            }
            Combine::Dec => {
                let zero = b.constant_u32(0);
                let one = b.constant_u32(1);
                let empty = b.iequal(bool_, old, zero);
                let over = b.ugt(bool_, old, value);
                let reset = b.logical_or(bool_, empty, over);
                let next = b.isub(u32_, old, one);
                b.select(u32_, reset, value, next)
            }
            Combine::MinF | Combine::MaxF | Combine::AddF => {
                let a = b.bitcast(f32_, old);
                let c = b.bitcast(f32_, value);
                let out = match operation {
                    Combine::MinF => self.glsl(b, f32_, Glsl::NMin, &[a, c]),
                    Combine::MaxF => self.glsl(b, f32_, Glsl::NMax, &[a, c]),
                    _ => b.fadd(f32_, a, c),
                };
                b.bitcast(u32_, out)
            }
            Combine::MskOr => {
                let kept_mask = b.bitwise_not(u32_, value);
                let kept = b.bitwise_and(u32_, old, kept_mask);
                b.bitwise_or(u32_, kept, data[1])
            }
            other => unreachable!("{other:?} is a single atomic instruction"),
        }
    }

    /// The operation on the LDS dword at `pointer`, atomically, with `data`
    /// as the lane's operands. Returns the dword from before it.
    pub(crate) fn ds_atomic(
        &mut self,
        b: &mut Builder,
        operation: Combine,
        pointer: Id,
        data: &[Id],
    ) -> Id {
        let u32_ = self.types.u32_;
        let scope = b.constant_u32(WORKGROUP).0;
        let relaxed = b.constant_u32(0).0;
        let value = data[0];
        match operation {
            Combine::Add => b.atomic_iadd(u32_, pointer, scope, relaxed, value),
            Combine::Sub => b.atomic_isub(u32_, pointer, scope, relaxed, value),
            Combine::MinS => b.atomic_smin(u32_, pointer, scope, relaxed, value),
            Combine::MaxS => b.atomic_smax(u32_, pointer, scope, relaxed, value),
            Combine::MinU => b.atomic_umin(u32_, pointer, scope, relaxed, value),
            Combine::MaxU => b.atomic_umax(u32_, pointer, scope, relaxed, value),
            Combine::And => b.atomic_and(u32_, pointer, scope, relaxed, value),
            Combine::Or => b.atomic_or(u32_, pointer, scope, relaxed, value),
            Combine::Xor => b.atomic_xor(u32_, pointer, scope, relaxed, value),
            Combine::Exchange => b.atomic_exchange(u32_, pointer, scope, relaxed, value),
            _ => self.cas_loop(b, operation, pointer, data, WORKGROUP),
        }
    }

    /// Read, compute, swap in if the dword is still what was read, else go
    /// again; the dword that was there when the swap landed comes back.
    pub(crate) fn cas_loop(
        &mut self,
        b: &mut Builder,
        operation: Combine,
        pointer: Id,
        data: &[Id],
        scope: u32,
    ) -> Id {
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        let scope = b.constant_u32(scope).0;
        let relaxed = b.constant_u32(0).0;
        let before = self.new_variable(b, u32_);
        let header = b.reserve_label().label;
        let body = b.reserve_label().label;
        let tail = b.reserve_label().label;
        let merge = b.reserve_label().label;
        let (header_block, body_block, tail_block, merge_block) =
            (b.at(header), b.at(body), b.at(tail), b.at(merge));
        b.branch(header_block);

        b.label(header);
        self.block = header;
        b.loop_merge(merge_block, tail_block, 0);
        b.branch(body_block);

        b.label(body);
        self.block = body;
        let old = b.atomic_load(u32_, pointer, scope, relaxed);
        let new = self.ds_arithmetic(b, operation, old, data);
        let seen = b.atomic_compare_exchange(u32_, pointer, scope, relaxed, relaxed, new, old);
        b.store(before, seen);
        let swapped = b.iequal(bool_, seen, old);
        b.branch(tail_block);

        b.label(tail);
        self.block = tail;
        b.branch_conditional(swapped, merge_block, header_block);

        b.label(merge);
        self.block = merge;
        b.load(u32_, before)
    }
}
