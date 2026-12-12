//! `SPV_KHR_ray_query` (and its position fetch): the types and instructions a
//! translated walk becomes (`docs/rt-plan.md` 2.4 and 2.5). The top level is
//! never a descriptor here: a program reads the structure's 64-bit device
//! address from a block slot and turns it into a structure with
//! [`Builder::convert_u_to_acceleration_structure`].

use crate::module::Id;
use crate::ops::Op;

use super::Builder;

/// Which intersection a getter reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Intersection {
    Candidate = 0,
    Committed = 1,
}

impl Builder {
    /// `OpTypeRayQueryKHR`, declared once.
    pub fn type_ray_query(&mut self) -> Id {
        if let Some(t) = self.declared.ray_query {
            return t;
        }
        let t = self.module.id();
        self.module.op(Op::TypeRayQueryKHR, None, Some(t), &[]);
        self.declared.ray_query = Some(t);
        t
    }

    /// `OpTypeAccelerationStructureKHR`, declared once.
    pub fn type_acceleration_structure(&mut self) -> Id {
        if let Some(t) = self.declared.acceleration_structure {
            return t;
        }
        let t = self.module.id();
        self.module.op(Op::TypeAccelerationStructureKHR, None, Some(t), &[]);
        self.declared.acceleration_structure = Some(t);
        t
    }

    /// `OpConvertUToAccelerationStructureKHR`: a structure from its device
    /// address (a 64-bit integer or a two-component 32-bit vector).
    pub fn convert_u_to_acceleration_structure(&mut self, address: Id) -> Id {
        let ty = self.type_acceleration_structure();
        let id = self.module.id();
        self.module.op(Op::ConvertUToAccelerationStructureKHR, Some(ty), Some(id), &[address.0]);
        id
    }

    /// `OpRayQueryInitializeKHR`: `query` is a pointer to a ray query (a
    /// `Private` or `Function` variable); flags and mask are 32-bit integers
    /// (the mask's low 8 bits count), origin and direction 3-vectors of
    /// 32-bit floats, t min and t max floats.
    #[allow(clippy::too_many_arguments)]
    pub fn ray_query_initialize(
        &mut self,
        query: Id,
        structure: Id,
        flags: Id,
        mask: Id,
        origin: Id,
        tmin: Id,
        direction: Id,
        tmax: Id,
    ) {
        self.module.op(
            Op::RayQueryInitializeKHR,
            None,
            None,
            &[query.0, structure.0, flags.0, mask.0, origin.0, tmin.0, direction.0, tmax.0],
        );
    }

    /// `OpRayQueryProceedKHR`: true while there is a candidate to decide.
    pub fn ray_query_proceed(&mut self, query: Id) -> Id {
        let ty = self.bool();
        let id = self.module.id();
        self.module.op(Op::RayQueryProceedKHR, Some(ty), Some(id), &[query.0]);
        id
    }

    /// `OpRayQueryConfirmIntersectionKHR`: commit the candidate triangle.
    pub fn ray_query_confirm(&mut self, query: Id) {
        self.module.op(Op::RayQueryConfirmIntersectionKHR, None, None, &[query.0]);
    }

    /// `OpRayQueryTerminateKHR`: the next proceed returns false.
    pub fn ray_query_terminate(&mut self, query: Id) {
        self.module.op(Op::RayQueryTerminateKHR, None, None, &[query.0]);
    }

    /// A getter of an intersection (`op` one of the
    /// `RayQueryGetIntersection*KHR`), of type `ty`.
    pub fn ray_query_get(&mut self, op: Op, ty: Id, query: Id, which: Intersection) -> Id {
        let id = self.module.id();
        let which = self.constant_u32(which as u32);
        self.module.op(op, Some(ty), Some(id), &[query.0, which.0]);
        id
    }

    /// A getter of the ray (`RayQueryGetRayTMinKHR`, `...RayFlagsKHR`,
    /// `...WorldRay*KHR`), of type `ty`.
    pub fn ray_query_get_ray(&mut self, op: Op, ty: Id, query: Id) -> Id {
        let id = self.module.id();
        self.module.op(op, Some(ty), Some(id), &[query.0]);
        id
    }
}
