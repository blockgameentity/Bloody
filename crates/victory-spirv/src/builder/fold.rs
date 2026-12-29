//! Folding at the builder: an instruction whose operands are all known
//! scalar constants is never emitted, and a boolean with a constant operand
//! collapses to the other operand.
//!
//! The translator spells the console's operand modifiers and the DX9 "zero
//! times anything is zero" rule out as instructions on every operand, so a
//! literal operand (`v_mul_legacy_f32 v1, 0x3e800000, v2`) used to cost a
//! bitcast of the constant, two compares against zero, an `OpLogicalOr` and an
//! `OpSelect` before the multiply even started. With the constant known, the
//! test of that operand is a constant too and drops out.

use crate::module::Id;
use crate::ops::Op;

use super::Builder;

impl Builder {
    /// The `(type, word)` of a one-word scalar constant this builder made.
    #[inline]
    fn scalar32_of(&self, id: Id) -> Option<(u32, u32)> {
        let entry = *self.scalar32.get(id.0 as usize)?;
        (entry.0 != 0).then_some(entry)
    }

    /// The value of a 32-bit integer constant this builder made (signed or not).
    #[inline]
    pub fn int32_value(&self, id: Id) -> Option<u32> {
        let (ty, word) = self.scalar32_of(id)?;
        let is_i = self.declared.int_i32.is_some_and(|t| t.0 == ty)
            || self.declared.int_u32.is_some_and(|t| t.0 == ty);
        is_i.then_some(word)
    }

    /// The value of a boolean constant.
    pub fn bool_of(&self, id: Id) -> Option<bool> {
        if self.declared.bool_true == Some(id) {
            Some(true)
        } else if self.declared.bool_false == Some(id) {
            Some(false)
        } else {
            None
        }
    }

    /// Whether `ty` is a 32-bit integer or float scalar type.
    #[inline]
    fn is_scalar32_type(&self, ty: Id) -> bool {
        self.declared.int_i32 == Some(ty)
            || self.declared.int_u32 == Some(ty)
            || self.declared.f32_ == Some(ty)
    }

    /// `OpBitcast`: the same bits under another type. A constant is declared
    /// again under the new type instead.
    pub fn bitcast(&mut self, ty: Id, value: Id) -> Id {
        if let Some((from, word)) = self.scalar32_of(value)
            && self.is_scalar32_type(ty)
        {
            if from == ty.0 {
                return value;
            }
            return self.constant_typed(ty, &[word]);
        }
        let id = self.module.id();
        self.module.op(Op::Bitcast, Some(ty), Some(id), &[value.0]);
        id
    }

    /// `OpFOrdEqual`; two `f32` constants compare now.
    pub fn ford_equal(&mut self, ty: Id, a: Id, b: Id) -> Id {
        let float = self.declared.f32_.map(|t| t.0);
        if let (Some((ta, wa)), Some((tb, wb))) = (self.scalar32_of(a), self.scalar32_of(b))
            && Some(ta) == float
            && Some(tb) == float
        {
            return self.constant_bool(f32::from_bits(wa) == f32::from_bits(wb));
        }
        let id = self.module.id();
        self.module
            .op(Op::FOrdEqual, Some(ty), Some(id), &[a.0, b.0]);
        id
    }

    /// `OpLogicalOr`; a constant operand either decides it or drops out.
    pub fn logical_or(&mut self, ty: Id, a: Id, b: Id) -> Id {
        match (self.bool_of(a), self.bool_of(b)) {
            (Some(true), _) => return a,
            (_, Some(true)) => return b,
            (Some(false), _) => return b,
            (_, Some(false)) => return a,
            _ => {}
        }
        let id = self.module.id();
        self.module
            .op(Op::LogicalOr, Some(ty), Some(id), &[a.0, b.0]);
        id
    }

    /// `OpLogicalAnd`; a constant operand either decides it or drops out.
    pub fn logical_and(&mut self, ty: Id, a: Id, b: Id) -> Id {
        match (self.bool_of(a), self.bool_of(b)) {
            (Some(false), _) => return a,
            (_, Some(false)) => return b,
            (Some(true), _) => return b,
            (_, Some(true)) => return a,
            _ => {}
        }
        let id = self.module.id();
        self.module
            .op(Op::LogicalAnd, Some(ty), Some(id), &[a.0, b.0]);
        id
    }

    /// `OpLogicalNot`; a constant flips now.
    pub fn logical_not(&mut self, ty: Id, a: Id) -> Id {
        if let Some(value) = self.bool_of(a) {
            return self.constant_bool(!value);
        }
        let id = self.module.id();
        self.module.op(Op::LogicalNot, Some(ty), Some(id), &[a.0]);
        id
    }

    /// `OpSelect`: `condition` picks between `a` and `b`; a constant
    /// condition picks now.
    pub fn select(&mut self, ty: Id, condition: Id, a: Id, b: Id) -> Id {
        match self.bool_of(condition) {
            Some(true) => return a,
            Some(false) => return b,
            None => {}
        }
        let id = self.module.id();
        self.module
            .op(Op::Select, Some(ty), Some(id), &[condition.0, a.0, b.0]);
        id
    }
}

/// Whether `VICTORY_FOLD_INT` is on (default; `=0` emits every integer instruction as asked).
fn fold_int_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(forced) = FORCED.with(std::cell::Cell::get) {
        return forced;
    }
    *ON.get_or_init(|| !std::env::var_os("VICTORY_FOLD_INT").is_some_and(|v| v == "0"))
}

thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Forces integer folding on or off for this thread until the guard drops (tests that count
/// the instructions a translation emits as asked, whatever `VICTORY_FOLD_INT` says).
pub struct FoldGuard(Option<bool>);

impl FoldGuard {
    pub fn force(on: bool) -> Self {
        Self(FORCED.with(|f| f.replace(Some(on))))
    }
}

impl Drop for FoldGuard {
    fn drop(&mut self) {
        FORCED.with(|f| f.set(self.0));
    }
}

/// What a folded integer instruction became.
enum Folded {
    /// The word of a 32-bit integer result (declared under the instruction's own type).
    Word(u32),
    /// The result of a compare.
    Flag(bool),
    /// One of the operands unchanged.
    Operand(Id),
}

/// The 32-bit integer binary operations the builder folds, with the arithmetic of each. A shift by 32
/// or more is `OpShift*`'s undefined case and is left as asked.
fn eval(op: Op, a: u32, b: u32) -> Option<Folded> {
    Some(match op {
        Op::IAdd => Folded::Word(a.wrapping_add(b)),
        Op::ISub => Folded::Word(a.wrapping_sub(b)),
        Op::IMul => Folded::Word(a.wrapping_mul(b)),
        Op::BitwiseAnd => Folded::Word(a & b),
        Op::BitwiseOr => Folded::Word(a | b),
        Op::BitwiseXor => Folded::Word(a ^ b),
        Op::ShiftRightLogical if b < 32 => Folded::Word(a >> b),
        Op::ShiftRightArithmetic if b < 32 => Folded::Word(((a as i32) >> b) as u32),
        Op::ShiftLeftLogical if b < 32 => Folded::Word(a << b),
        Op::IEqual => Folded::Flag(a == b),
        Op::INotEqual => Folded::Flag(a != b),
        Op::ULessThan => Folded::Flag(a < b),
        Op::ULessThanEqual => Folded::Flag(a <= b),
        Op::UGreaterThan => Folded::Flag(a > b),
        Op::UGreaterThanEqual => Folded::Flag(a >= b),
        Op::SLessThan => Folded::Flag((a as i32) < b as i32),
        Op::SLessThanEqual => Folded::Flag(a as i32 <= b as i32),
        Op::SGreaterThan => Folded::Flag(a as i32 > b as i32),
        Op::SGreaterThanEqual => Folded::Flag(a as i32 >= b as i32),
        _ => return None,
    })
}

impl Builder {
    /// A 32-bit integer binary instruction with both operands constant is its value; with one operand
    /// the identity of the operation (`x + 0`, `x | 0`, `x & ~0`, `x << 0`, `x * 1`) it is `x` when
    /// `x` has the result type, and `x & 0` / `x * 0` are zero. `None`: emit it.
    fn fold_int(&mut self, op: Op, ty: Id, a: Id, b: Id) -> Option<Id> {
        if !fold_int_enabled() {
            return None;
        }
        match (self.int32_value(a), self.int32_value(b)) {
            (Some(x), Some(y)) => match eval(op, x, y)? {
                Folded::Word(w) if self.is_int32_type(ty) => Some(self.constant_typed(ty, &[w])),
                Folded::Flag(f) if self.declared.bool_ == Some(ty) => Some(self.constant_bool(f)),
                _ => None,
            },
            (None, Some(y)) => self.identity(op, ty, a, y, false),
            (Some(x), None) => self.identity(op, ty, b, x, true),
            (None, None) => None,
        }
    }

    /// `op(x, c)` (or `op(c, x)` when `flipped`) where `c` makes it `x` or a zero.
    fn identity(&mut self, op: Op, ty: Id, x: Id, c: u32, flipped: bool) -> Option<Id> {
        let same_type = self.module.type_of(x) == Some(ty);
        let keep = match op {
            Op::IAdd | Op::BitwiseOr | Op::BitwiseXor => c == 0,
            Op::ISub => c == 0 && !flipped,
            Op::IMul => c == 1,
            Op::BitwiseAnd => c == u32::MAX,
            Op::ShiftLeftLogical | Op::ShiftRightLogical | Op::ShiftRightArithmetic => c == 0 && !flipped,
            _ => false,
        };
        if keep && same_type {
            return Some(x);
        }
        let zero = match op {
            Op::BitwiseAnd | Op::IMul => c == 0,
            _ => false,
        };
        (zero && self.is_int32_type(ty)).then(|| self.constant_typed(ty, &[0]))
    }

    /// Whether `ty` is a 32-bit integer scalar type.
    #[inline]
    fn is_int32_type(&self, ty: Id) -> bool {
        self.declared.int_i32 == Some(ty) || self.declared.int_u32 == Some(ty)
    }
}

/// The integer binary instructions [`Builder::fold_int`] folds.
macro_rules! folded {
    ($($name:ident => $op:ident,)*) => {
        impl Builder {
            $(
                #[doc = concat!("`Op", stringify!($op), "`; constants fold ([`fold_int`](Self::fold_int)).")]
                pub fn $name(&mut self, ty: Id, a: Id, b: Id) -> Id {
                    if let Some(id) = self.fold_int(Op::$op, ty, a, b) {
                        return id;
                    }
                    let id = self.module.id();
                    self.module.op(Op::$op, Some(ty), Some(id), &[a.0, b.0]);
                    id
                }
            )*
        }
    };
}

folded! {
    iadd => IAdd,
    isub => ISub,
    imul => IMul,
    shift_right_logical => ShiftRightLogical,
    shift_right_arithmetic => ShiftRightArithmetic,
    shift_left => ShiftLeftLogical,
    bitwise_or => BitwiseOr,
    bitwise_xor => BitwiseXor,
    bitwise_and => BitwiseAnd,
    iequal => IEqual,
    inotequal => INotEqual,
    ult => ULessThan,
    slt => SLessThan,
    ule => ULessThanEqual,
    sle => SLessThanEqual,
    ugt => UGreaterThan,
    sgt => SGreaterThan,
    uge => UGreaterThanEqual,
    sge => SGreaterThanEqual,
}
