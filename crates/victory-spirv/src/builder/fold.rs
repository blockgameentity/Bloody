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
    fn scalar32_of(&self, id: Id) -> Option<(u32, u32)> {
        self.scalar32.get(&id.0).copied()
    }

    /// The value of a 32-bit integer constant this builder made (signed or not).
    pub fn int32_value(&self, id: Id) -> Option<u32> {
        let (ty, word) = self.scalar32_of(id)?;
        let ints = [self.declared.ints.get(&(32, true)), self.declared.ints.get(&(32, false))];
        ints.iter().any(|t| t.is_some_and(|t| t.0 == ty)).then_some(word)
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
    fn is_scalar32_type(&self, ty: Id) -> bool {
        self.declared.ints.get(&(32, true)) == Some(&ty)
            || self.declared.ints.get(&(32, false)) == Some(&ty)
            || self.declared.floats.get(&32) == Some(&ty)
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
        let float = self.declared.floats.get(&32).map(|t| t.0);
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
