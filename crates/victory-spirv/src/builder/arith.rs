//! Arithmetic, comparisons, bit operations and composites: one method per
//! instruction a translated shader emits.

use crate::enums::Decoration;
use crate::module::Id;
use crate::ops::Op;

use super::Builder;

/// Declares `method` as an instruction with a result type and n operands.
macro_rules! binary {
    ($($name:ident => $op:ident,)*) => {
        impl Builder {
            $(
                #[doc = concat!("`Op", stringify!($op), "`.")]
                pub fn $name(&mut self, ty: Id, a: Id, b: Id) -> Id {
                    let id = self.module.id();
                    self.module.op(Op::$op, Some(ty), Some(id), &[a.0, b.0]);
                    id
                }
            )*
        }
    };
}

/// Declares `method` as a float instruction the driver must not fuse with another:
/// `NoContraction`. RDNA runs a `v_mul_f32` then a `v_add_f32` as two roundings (the
/// console's compiler wrote `v_fma`/`v_fmac` where it wanted one), and a driver that
/// contracts one shader's pair and not another's gives two passes different depth
/// for one triangle: the G-buffer's GREATER_OR_EQUAL then fails against its own
/// depth prepass on every face but the edges.
macro_rules! exact {
    ($($name:ident => $op:ident,)*) => {
        impl Builder {
            $(
                #[doc = concat!("`Op", stringify!($op), "`, decorated `NoContraction`.")]
                pub fn $name(&mut self, ty: Id, a: Id, b: Id) -> Id {
                    let id = self.module.id();
                    self.module.op(Op::$op, Some(ty), Some(id), &[a.0, b.0]);
                    self.decorate(id, Decoration::NoContraction, &[]);
                    id
                }
            )*
        }
    };
}

exact! {
    fadd => FAdd,
    fsub => FSub,
    fmul => FMul,
}

/// Declares `method` as a unary instruction.
macro_rules! unary {
    ($($name:ident => $op:ident,)*) => {
        impl Builder {
            $(
                #[doc = concat!("`Op", stringify!($op), "`.")]
                pub fn $name(&mut self, ty: Id, a: Id) -> Id {
                    let id = self.module.id();
                    self.module.op(Op::$op, Some(ty), Some(id), &[a.0]);
                    id
                }
            )*
        }
    };
}

binary! {
    udiv => UDiv,
    sdiv => SDiv,
    umod => UMod,
    srem => SRem,
    smod => SMod,
    fdiv => FDiv,
    frem => FRem,
    fmod => FMod,
    dot => Dot,
    ford_not_equal => FOrdNotEqual,
    ford_less_than => FOrdLessThan,
    ford_less_than_equal => FOrdLessThanEqual,
    ford_greater_than => FOrdGreaterThan,
    ford_greater_than_equal => FOrdGreaterThanEqual,
    funord_equal => FUnordEqual,
    funord_not_equal => FUnordNotEqual,
    funord_less_than => FUnordLessThan,
    funord_less_than_equal => FUnordLessThanEqual,
    funord_greater_than => FUnordGreaterThan,
    funord_greater_than_equal => FUnordGreaterThanEqual,
    logical_equal => LogicalEqual,
    logical_not_equal => LogicalNotEqual,
    vector_times_scalar => VectorTimesScalar,
    matrix_times_vector => MatrixTimesVector,
    matrix_times_scalar => MatrixTimesScalar,
    bit_field_insert => BitFieldInsert,
    bit_field_s_extract => BitFieldSExtract,
    bit_field_u_extract => BitFieldUExtract,
}

unary! {
    fnegate => FNegate,
    snegate => SNegate,
    bitwise_not => Not,
    any => Any,
    all => All,
    isnan => IsNan,
    isinf => IsInf,
    isfinite => IsFinite,
    isnormal => IsNormal,
    bit_count => BitCount,
    bit_reverse => BitReverse,
    dpdx => DPdx,
    dpdy => DPdy,
    fwidth => Fwidth,
    dpdx_fine => DPdxFine,
    dpdy_fine => DPdyFine,
    fwidth_fine => FwidthFine,
    dpdx_coarse => DPdxCoarse,
    dpdy_coarse => DPdyCoarse,
    fwidth_coarse => FwidthCoarse,
    quantize_to_f16 => QuantizeToF16,
    transpose => Transpose,
}

impl Builder {
    /// `OpUMulExtended`: the 64-bit unsigned product as a struct of its two
    /// 32-bit halves.
    pub fn umul_extended(&mut self, ty: Id, a: Id, b: Id) -> Id {
        let id = self.module.id();
        self.module
            .op(Op::UMulExtended, Some(ty), Some(id), &[a.0, b.0]);
        id
    }

    /// `OpCompositeConstruct`.
    pub fn composite_construct(&mut self, ty: Id, parts: &[Id]) -> Id {
        let id = self.module.id();
        self.module
            .op_with(Op::CompositeConstruct, Some(ty), Some(id), |o| {
                o.extend_ids(parts);
            });
        id
    }

    /// `OpCompositeExtract` of member `index` (a constant id).
    pub fn composite_extract(&mut self, ty: Id, composite: Id, index: u32) -> Id {
        let id = self.module.id();
        self.module.op(
            Op::CompositeExtract,
            Some(ty),
            Some(id),
            &[composite.0, index],
        );
        id
    }

    /// `OpCompositeInsert`: `object` into `composite` at `index`.
    pub fn composite_insert(&mut self, ty: Id, object: Id, composite: Id, index: u32) -> Id {
        let id = self.module.id();
        self.module.op(
            Op::CompositeInsert,
            Some(ty),
            Some(id),
            &[object.0, composite.0, index],
        );
        id
    }

    /// `OpVectorShuffle`.
    pub fn vector_shuffle(&mut self, ty: Id, a: Id, b: Id, components: &[u32]) -> Id {
        let id = self.module.id();
        self.module
            .op_with(Op::VectorShuffle, Some(ty), Some(id), |o| {
                o.push(a.0);
                o.push(b.0);
                o.extend(components);
            });
        id
    }

    /// `OpVectorExtractDynamic`.
    pub fn vector_extract_dynamic(&mut self, ty: Id, vector: Id, index: Id) -> Id {
        let id = self.module.id();
        self.module.op(
            Op::VectorExtractDynamic,
            Some(ty),
            Some(id),
            &[vector.0, index.0],
        );
        id
    }

    /// `OpVectorInsertDynamic`: `component` into `vector` at `index`.
    pub fn vector_insert_dynamic(&mut self, ty: Id, vector: Id, component: Id, index: Id) -> Id {
        let id = self.module.id();
        self.module.op(
            Op::VectorInsertDynamic,
            Some(ty),
            Some(id),
            &[vector.0, component.0, index.0],
        );
        id
    }

    /// `OpGroupNonUniformShuffle`: the value the lane at `index` holds.
    ///
    /// `index` is a lane within the subgroup, which for a console wave is the
    /// wave's own lane numbering, so a permutation *inside* one wave is this
    /// one instruction with a computed index.
    pub fn group_shuffle(&mut self, ty: Id, group: Id, value: Id, index: Id) -> Id {
        let id = self.module.id();
        self.module.op(
            Op::GroupNonUniformShuffle,
            Some(ty),
            Some(id),
            &[group.0, value.0, index.0],
        );
        id
    }

    /// `OpGroupNonUniformShuffleXor`: the value lane `own ^ mask` holds.
    pub fn group_shuffle_xor(&mut self, ty: Id, group: Id, value: Id, mask: Id) -> Id {
        let id = self.module.id();
        self.module.op(Op::GroupNonUniformShuffleXor, Some(ty), Some(id), &[group.0, value.0, mask.0]);
        id
    }

    /// `OpGroupNonUniformQuadBroadcast`: the value lane `index` (a constant
    /// 0-3) of the own quad holds. Needs `GroupNonUniformQuad`.
    pub fn group_quad_broadcast(&mut self, ty: Id, group: Id, value: Id, index: Id) -> Id {
        let id = self.module.id();
        self.module.op(Op::GroupNonUniformQuadBroadcast, Some(ty), Some(id), &[group.0, value.0, index.0]);
        id
    }

    /// `OpGroupNonUniformQuadSwap`: the value of the quad's other lane in `direction` (a constant:
    /// 0 across, 1 down, 2 diagonal). Needs `GroupNonUniformQuad`.
    pub fn group_quad_swap(&mut self, ty: Id, group: Id, value: Id, direction: Id) -> Id {
        let id = self.module.id();
        self.module.op(Op::GroupNonUniformQuadSwap, Some(ty), Some(id), &[group.0, value.0, direction.0]);
        id
    }

    /// `OpGroupNonUniform<op>` with group operation Reduce (0): `op` over the
    /// active invocations of `group`, every lane. `op` is one of the integer
    /// arithmetic or bitwise group opcodes.
    pub fn group_reduce(&mut self, ty: Id, op: Op, group: Id, value: Id) -> Id {
        let id = self.module.id();
        self.module.op(op, Some(ty), Some(id), &[group.0, 0, value.0]);
        id
    }

    /// `OpGroupNonUniform<op>` with group operation ExclusiveScan (2): `op` over the active
    /// invocations of `group` before this one, and the identity in the first.
    pub fn group_exclusive_scan(&mut self, ty: Id, op: Op, group: Id, value: Id) -> Id {
        let id = self.module.id();
        self.module.op(op, Some(ty), Some(id), &[group.0, 2, value.0]);
        id
    }

    /// `OpGroupNonUniformElect`: true in the first active lane only.
    pub fn group_elect(&mut self, bool_ty: Id, group: Id) -> Id {
        let id = self.module.id();
        self.module.op(Op::GroupNonUniformElect, Some(bool_ty), Some(id), &[group.0]);
        id
    }

    /// `OpGroupNonUniformBroadcastFirst`: one lane's value, every lane.
    pub fn group_broadcast_first(&mut self, ty: Id, group: Id, value: Id) -> Id {
        let id = self.module.id();
        self.module.op(
            Op::GroupNonUniformBroadcastFirst,
            Some(ty),
            Some(id),
            &[group.0, value.0],
        );
        id
    }

    /// `OpGroupNonUniformBallot`: per-lane boolean to `uvec4` subgroup bitmask.
    pub fn group_ballot(&mut self, uvec4_ty: Id, group: Id, predicate: Id) -> Id {
        let id = self.module.id();
        self.module.op(
            Op::GroupNonUniformBallot,
            Some(uvec4_ty),
            Some(id),
            &[group.0, predicate.0],
        );
        id
    }

    /// `OpGroupNonUniformBallotBitCount`: bitcount / scan (`op`: 0=Reduce,
    /// 1=InclusiveScan, 2=ExclusiveScan) of a `uvec4` ballot mask.
    pub fn group_ballot_bit_count(&mut self, u32_ty: Id, group: Id, op: u32, ballot: Id) -> Id {
        let id = self.module.id();
        self.module.op(
            Op::GroupNonUniformBallotBitCount,
            Some(u32_ty),
            Some(id),
            &[group.0, op, ballot.0],
        );
        id
    }

    /// `OpConvertUToPtr`: an address as a physical pointer.
    pub fn convert_u_to_ptr(&mut self, ty: Id, value: Id) -> Id {
        let id = self.module.id();
        self.module
            .op(Op::ConvertUToPtr, Some(ty), Some(id), &[value.0]);
        id
    }

    /// `OpConvertPtrToU`: a physical pointer back as an address.
    pub fn convert_ptr_to_u(&mut self, ty: Id, value: Id) -> Id {
        let id = self.module.id();
        self.module
            .op(Op::ConvertPtrToU, Some(ty), Some(id), &[value.0]);
        id
    }

    /// `OpConvertFToU`.
    pub fn convert_f_to_u(&mut self, ty: Id, value: Id) -> Id {
        let id = self.module.id();
        self.module
            .op(Op::ConvertFToU, Some(ty), Some(id), &[value.0]);
        id
    }

    /// `OpConvertFToS`.
    pub fn convert_f_to_s(&mut self, ty: Id, value: Id) -> Id {
        let id = self.module.id();
        self.module
            .op(Op::ConvertFToS, Some(ty), Some(id), &[value.0]);
        id
    }

    /// `OpConvertSToF`.
    pub fn convert_s_to_f(&mut self, ty: Id, value: Id) -> Id {
        let id = self.module.id();
        self.module
            .op(Op::ConvertSToF, Some(ty), Some(id), &[value.0]);
        id
    }

    /// `OpConvertUToF`.
    pub fn convert_u_to_f(&mut self, ty: Id, value: Id) -> Id {
        let id = self.module.id();
        self.module
            .op(Op::ConvertUToF, Some(ty), Some(id), &[value.0]);
        id
    }

    /// `OpUConvert`: an unsigned integer of another width.
    pub fn uconvert(&mut self, ty: Id, value: Id) -> Id {
        let id = self.module.id();
        self.module.op(Op::UConvert, Some(ty), Some(id), &[value.0]);
        id
    }

    /// `OpSConvert`: a signed integer of another width.
    pub fn sconvert(&mut self, ty: Id, value: Id) -> Id {
        let id = self.module.id();
        self.module.op(Op::SConvert, Some(ty), Some(id), &[value.0]);
        id
    }

    /// `OpFConvert`: a float of another width.
    pub fn fconvert(&mut self, ty: Id, value: Id) -> Id {
        let id = self.module.id();
        self.module.op(Op::FConvert, Some(ty), Some(id), &[value.0]);
        id
    }
}
