//! A console BVH walk as a Vulkan ray query: the lowering a substituted walk
//! site becomes (`docs/rt-plan.md` 2.5 (A), step 7), on the builder alone so
//! it is checked by `spirv-val` without a program around it.
//!
//! [`trace`] emits, at the walk's entry E:
//!
//! - t min taken as `max(t min, 0)` (the walk's box test takes no box behind
//!   the origin), and the query run only where `t min < t max` and no part of
//!   the ray is NaN (an empty interval takes nothing: the miss, count 0);
//! - `OpConvertUToAccelerationStructureKHR` of the top level's 64-bit device
//!   address (what the block slot holds: no descriptor, `rt-plan.md` 2.4);
//! - `OpRayQueryInitializeKHR` with the site's flags and mask, then a
//!   `Proceed` loop: each candidate is counted, the console's stop is tested
//!   on the passes made so far (`cap > count`, else the query is terminated:
//!   vodka's `Abort`), a non-opaque triangle candidate runs the site's
//!   candidate body (the title's own decision, e.g. an alpha test) and is
//!   confirmed where it decides so, and with accept-first a commit ends the
//!   query;
//! - the committed fields after the loop ([`Traced`]).
//!
//! [`output`] is what each register the code after the walk's exit X reads
//! holds, by its [`Meaning`] in the site table. The contract is vodka's, as
//! the header of each of its `shaders/replace/*RTShadowTrace32*.hlsl` states
//! it (<https://github.com/skuza-oss/vodka>, GPL-3.0 like this project; the
//! lowering is ported in shape from `crates/larp-shader/src/emit/rayquery.rs`
//! and those headers): node pointers are 1 on a hit and 0 on a miss (the code
//! only tests them against 0 and addresses the committed fields through
//! them), t is the committed t on a hit else the walk's t max at E, the
//! barycentrics I and J are the committed `.x` and `.y` on a hit else their
//! value at E, the hit kind is 0xFE on a front face and 0xFF on a back face
//! else its value at E, the count is the candidate loop's count, and
//! scratch registers keep their value at E. A host candidate is at most one
//! console node visit, so the host's stop never ends a ray the console would
//! not have ended.

use victory_spirv::builder::ray_query::Intersection;
use victory_spirv::builder::Builder;
use victory_spirv::module::Id;
use victory_spirv::ops::{Capability, Op};

/// `RayFlags` bits the sites use.
pub mod flags {
    pub const OPAQUE: u32 = 0x1;
    pub const NO_OPAQUE: u32 = 0x2;
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;
    pub const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
    pub const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
    pub const CULL_OPAQUE: u32 = 0x40;
    pub const CULL_NO_OPAQUE: u32 = 0x80;
    pub const SKIP_AABBS: u32 = 0x200;
}

/// Declares what a module with ray queries needs; `position_fetch` adds the
/// hit-vertex read (`VK_KHR_ray_tracing_position_fetch`).
pub fn declare(b: &mut Builder, position_fetch: bool) {
    b.capability(Capability::Int64);
    b.capability(Capability::RayQueryKHR);
    b.extension("SPV_KHR_ray_query");
    if position_fetch {
        b.capability(Capability::RayQueryPositionFetchKHR);
        b.extension("SPV_KHR_ray_tracing_position_fetch");
    }
}

/// One walk's ray and query, as ids of the program at E.
#[derive(Clone, Copy, Debug)]
pub struct Walk {
    /// The ray-query variable (`Private` or `Function` of
    /// `OpTypeRayQueryKHR`).
    pub query: Id,
    /// The top level's device address, a 64-bit unsigned integer.
    pub structure: Id,
    /// 32-bit unsigned: the site's flags (a constant or a per-lane register).
    pub flags: Id,
    pub mask: Id,
    /// 32-bit floats.
    pub origin: [Id; 3],
    pub direction: [Id; 3],
    pub tmin: Id,
    pub tmax: Id,
    /// The console's stop on passes (`v_cmp_gt_u32 vcc, cap, count`).
    pub cap: Option<u32>,
    pub accept_first: bool,
}

/// What the query left, at the block after the walk.
#[derive(Clone, Copy, Debug)]
pub struct Traced {
    /// bool: a triangle was committed.
    pub hit: Id,
    /// f32.
    pub t: Id,
    /// f32 each: committed barycentrics `.x` (I) and `.y` (J).
    pub bary: [Id; 2],
    /// bool.
    pub front: Id,
    /// u32 each.
    pub instance_id: Id,
    pub instance_custom: Id,
    pub contribution: Id,
    pub geometry: Id,
    pub primitive: Id,
    /// u32: candidates the loop took (0 for a ray not traced).
    pub count: Id,
}

/// What a register read after the walk means: the site table's.
pub use victory_shader::rt_sites::Meaning;

/// The value a register of meaning `m` holds after the walk, as a 32-bit
/// integer of type `int` (the emitter's register type); `entry` is the
/// register's value at E, of that type.
pub fn output(b: &mut Builder, int: Id, m: Meaning, traced: &Traced, entry: Id) -> Id {
    let f32_ty = b.float(32);
    let as_int = |b: &mut Builder, v: Id| b.bitcast(int, v);
    match m {
        Meaning::Hit | Meaning::Instance => {
            let (one, zero) = (b.constant_u32(1), b.constant_u32(0));
            let u32_ty = b.int(32, false);
            let v = b.select(u32_ty, traced.hit, one, zero);
            as_int(b, v)
        }
        Meaning::CommittedTOrEntry | Meaning::BaryI | Meaning::BaryJ => {
            let value = match m {
                Meaning::CommittedTOrEntry => traced.t,
                Meaning::BaryI => traced.bary[0],
                _ => traced.bary[1],
            };
            let at_entry = b.bitcast(f32_ty, entry);
            let v = b.select(f32_ty, traced.hit, value, at_entry);
            as_int(b, v)
        }
        Meaning::HitKind => {
            let u32_ty = b.int(32, false);
            let (fe, ff) = (b.constant_u32(0xfe), b.constant_u32(0xff));
            let kind = b.select(u32_ty, traced.front, fe, ff);
            let kind = as_int(b, kind);
            b.select(int, traced.hit, kind, entry)
        }
        Meaning::Count => as_int(b, traced.count),
        Meaning::Scratch => entry,
        Meaning::Zero | Meaning::T => unreachable!("refused by the cut's input"),
    }
}

/// The candidate body: given the query, emits the title's decision for the
/// current non-opaque triangle candidate and returns a bool (commit or not).
pub type Body<'a> = &'a mut dyn FnMut(&mut Builder, Id) -> Id;

/// A structured `if cond { then }` around what `then` emits.
fn when(b: &mut Builder, cond: Id, then: impl FnOnce(&mut Builder)) {
    let (go, end) = (b.reserve_label(), b.reserve_label());
    b.selection_merge(end, 0);
    b.branch_conditional(cond, go, end);
    b.label(go.label);
    then(b);
    b.branch(end);
    b.label(end.label);
}

/// Emits the walk as a ray query; see the module comment.
pub fn trace(b: &mut Builder, walk: &Walk, mut body: Option<Body<'_>>) -> Traced {
    let (bool_ty, u32_ty, f32_ty) = (b.bool(), b.int(32, false), b.float(32));
    let v3 = b.vector(f32_ty, 3);
    let v2 = b.vector(f32_ty, 2);
    // t min at least 0; traced only on a non-empty, NaN-free interval.
    let zero_f = b.constant_f32(0.0);
    let negative = b.ford_less_than(bool_ty, walk.tmin, zero_f);
    let tmin = b.select(f32_ty, negative, zero_f, walk.tmin);
    let mut valid = b.ford_less_than(bool_ty, tmin, walk.tmax);
    // A view with no host top level stamps address 0 (`dxr_record::top_level_address`):
    // a miss, never a query on a null structure.
    let null = b.constant_u64(0);
    let present = b.inotequal(bool_ty, walk.structure, null);
    valid = b.logical_and(bool_ty, valid, present);
    for v in walk.origin.iter().chain(&walk.direction) {
        let nan = b.isnan(bool_ty, *v);
        let infinite = b.isinf(bool_ty, *v);
        let invalid = b.logical_or(bool_ty, nan, infinite);
        let ok = b.logical_not(bool_ty, invalid);
        valid = b.logical_and(bool_ty, valid, ok);
    }
    let start = b.current_label().expect("trace inside a block");
    let (run, header, test, step, cont, after, merge) = (
        b.reserve_label(),
        b.reserve_label(),
        b.reserve_label(),
        b.reserve_label(),
        b.reserve_label(),
        b.reserve_label(),
        b.reserve_label(),
    );
    b.selection_merge(merge, 0);
    b.branch_conditional(valid, run, merge);

    b.label(run.label);
    let structure = b.convert_u_to_acceleration_structure(walk.structure);
    let origin = b.composite_construct(v3, &walk.origin);
    let direction = b.composite_construct(v3, &walk.direction);
    b.ray_query_initialize(walk.query, structure, walk.flags, walk.mask, origin, tmin, direction, walk.tmax);
    b.branch(header);

    // header: count = phi(0 from run, next from cont)
    b.label(header.label);
    let zero = b.constant_u32(0);
    let next = b.id();
    let count = b.phi(u32_ty, &[(zero, run), (next, cont)]);
    b.loop_merge(after, cont, 0);
    b.branch(test);
    b.label(test.label);
    let more = b.ray_query_proceed(walk.query);
    b.branch_conditional(more, step, after);

    b.label(step.label);
    let one = b.constant_u32(1);
    let id_next = b.iadd(u32_ty, count, one);
    let within = match walk.cap {
        Some(cap) => {
            let cap = b.constant_u32(cap);
            b.ugt(bool_ty, cap, count)
        }
        None => b.constant_bool(true),
    };
    let (go, stop, step_end) = (b.reserve_label(), b.reserve_label(), b.reserve_label());
    b.selection_merge(step_end, 0);
    b.branch_conditional(within, go, stop);
    b.label(stop.label);
    b.ray_query_terminate(walk.query);
    b.branch(step_end);
    b.label(go.label);
    // A candidate the query hands us is a non-opaque triangle (type 0) or an
    // AABB (type 1, never built here): the body decides a triangle; without a
    // body it is taken as opaque.
    let kind = b.ray_query_get(Op::RayQueryGetIntersectionTypeKHR, u32_ty, walk.query, Intersection::Candidate);
    let triangle = b.iequal(bool_ty, kind, zero);
    let accept_first = walk.accept_first;
    let query = walk.query;
    when(b, triangle, |b| {
        let commit = match body.as_mut() {
            Some(body) => body(b, query),
            None => b.constant_bool(true),
        };
        when(b, commit, |b| {
            b.ray_query_confirm(query);
            if accept_first {
                b.ray_query_terminate(query);
            }
        });
    });
    b.branch(step_end);
    b.label(step_end.label);
    b.branch(cont);
    b.label(cont.label);
    // `next` was reserved for the header's phi: define it here.
    b.module.op(Op::CopyObject, Some(u32_ty), Some(next), &[id_next.0]);
    b.branch(header);

    b.label(after.label);
    let get = |b: &mut Builder, op: Op, ty: Id| b.ray_query_get(op, ty, query, Intersection::Committed);
    let committed = get(b, Op::RayQueryGetIntersectionTypeKHR, u32_ty);
    // Committed triangle fields are undefined on a miss. Keep the reads
    // inside the hit branch, including the instance identifiers.
    let triangle_kind = b.constant_u32(1);
    let hit = b.iequal(bool_ty, committed, triangle_kind);
    let (fields, resolved) = (b.reserve_label(), b.reserve_label());
    b.selection_merge(resolved, 0);
    b.branch_conditional(hit, fields, resolved);
    b.label(fields.label);
    let t = get(b, Op::RayQueryGetIntersectionTKHR, f32_ty);
    let bary = get(b, Op::RayQueryGetIntersectionBarycentricsKHR, v2);
    let front = get(b, Op::RayQueryGetIntersectionFrontFaceKHR, bool_ty);
    let instance_id = get(b, Op::RayQueryGetIntersectionInstanceIdKHR, u32_ty);
    let instance_custom = get(b, Op::RayQueryGetIntersectionInstanceCustomIndexKHR, u32_ty);
    let contribution = get(b, Op::RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR, u32_ty);
    let geometry = get(b, Op::RayQueryGetIntersectionGeometryIndexKHR, u32_ty);
    let primitive = get(b, Op::RayQueryGetIntersectionPrimitiveIndexKHR, u32_ty);
    let bx = b.composite_extract(f32_ty, bary, 0);
    let by = b.composite_extract(f32_ty, bary, 1);
    b.branch(resolved);
    b.label(resolved.label);
    let no = b.constant_bool(false);
    let on_hit = |b: &mut Builder, ty: Id, value: Id, fallback: Id| {
        b.phi(ty, &[(value, fields), (fallback, after)])
    };
    let t = on_hit(b, f32_ty, t, zero_f);
    let bx = on_hit(b, f32_ty, bx, zero_f);
    let by = on_hit(b, f32_ty, by, zero_f);
    let front = on_hit(b, bool_ty, front, no);
    let instance_id = on_hit(b, u32_ty, instance_id, zero);
    let instance_custom = on_hit(b, u32_ty, instance_custom, zero);
    let contribution = on_hit(b, u32_ty, contribution, zero);
    let geometry = on_hit(b, u32_ty, geometry, zero);
    let primitive = on_hit(b, u32_ty, primitive, zero);
    b.branch(merge);

    b.label(merge.label);
    let start = b.at(start);
    let phi = |b: &mut Builder, ty: Id, traced: Id, missed: Id| b.phi(ty, &[(traced, resolved), (missed, start)]);
    let undef_f = b.undef(f32_ty);
    let zero_u = zero;
    Traced {
        hit: phi(b, bool_ty, hit, no),
        t: phi(b, f32_ty, t, undef_f),
        bary: [phi(b, f32_ty, bx, undef_f), phi(b, f32_ty, by, undef_f)],
        front: phi(b, bool_ty, front, no),
        instance_id: phi(b, u32_ty, instance_id, zero_u),
        instance_custom: phi(b, u32_ty, instance_custom, zero_u),
        contribution: phi(b, u32_ty, contribution, zero_u),
        geometry: phi(b, u32_ty, geometry, zero_u),
        primitive: phi(b, u32_ty, primitive, zero_u),
        count: phi(b, u32_ty, count, zero_u),
    }
}

/// The committed triangle's three vertices (`position_fetch` declared), an
/// array of three 3-vectors of f32: read only on a hit.
pub fn committed_positions(b: &mut Builder, query: Id) -> Id {
    let f32_ty = b.float(32);
    let v3 = b.vector(f32_ty, 3);
    let ty = b.array(v3, 3);
    b.ray_query_get(Op::RayQueryGetIntersectionTriangleVertexPositionsKHR, ty, query, Intersection::Committed)
}

#[cfg(test)]
#[path = "rt_walk_tests.rs"]
mod tests;
