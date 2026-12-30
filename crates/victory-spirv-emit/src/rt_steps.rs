//! A ray query taken one step at a time, for a walk cut into a loop
//! (`victory_shader::rt_sites::cut`): the title's candidate body stays in the
//! program between [`proceed`] and [`confirm`]. The single-block form is
//! [`crate::rt_walk::trace`]; the semantics are the same and described there.

use victory_shader::rt_sites::Meaning;
use victory_shader::rt_sites::cut::Word;
use victory_spirv::builder::Builder;
use victory_spirv::builder::ray_query::Intersection;
use victory_spirv::module::Id;
use victory_spirv::ops::Op;

use crate::rt_walk::Walk;

/// The module's state of the walk a lane is in, all `Function` variables.
#[derive(Clone, Copy, Debug)]
pub struct State {
    /// The ray query.
    pub query: Id,
    /// bool: the query was initialized, so it may be read.
    pub live: Id,
    /// bool: it must not be asked for another candidate.
    pub done: Id,
    /// u32: candidates taken.
    pub count: Id,
    /// u32 each: the committed instance contribution, geometry word and
    /// primitive index, kept from walk to walk as the console's registers are.
    pub contribution: Id,
    pub geometry: Id,
    pub primitive: Id,
    pub custom: Id,
    pub instance: Id,
    /// Optional `vec3<f32>` Function variables holding committed object-space vertex
    /// positions (`VK_KHR_ray_tracing_position_fetch`), allocated only when used.
    pub vertices: Option<[Id; 3]>,
    /// Optional `vec3<f32>` Function variables holding committed `WorldToObject` columns
    /// `0..3` (`transpose(WorldToObject) * n`), allocated only when used.
    pub w2o_cols: Option<[Id; 3]>,
}

/// A structured `if cond { then }`.
fn when(b: &mut Builder, cond: Id, then: impl FnOnce(&mut Builder)) {
    let (go, end) = (b.reserve_label(), b.reserve_label());
    b.selection_merge(end, 0);
    b.branch_conditional(cond, go, end);
    b.label(go.label);
    then(b);
    b.branch(end);
    b.label(end.label);
}

/// Starts `walk`, where its ray is one a query takes: a structure, finite
/// origin and direction, and `max(t min, 0) < t max`.
pub fn begin(b: &mut Builder, state: &State, walk: &Walk) {
    let (bool_ty, f32_ty) = (b.bool(), b.float(32));
    let v3 = b.vector(f32_ty, 3);
    let zero_f = b.constant_f32(0.0);
    let negative = b.ford_less_than(bool_ty, walk.tmin, zero_f);
    let tmin = b.select(f32_ty, negative, zero_f, walk.tmin);
    let mut valid = b.ford_less_than(bool_ty, tmin, walk.tmax);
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
    let zero = b.constant_u32(0);
    b.store(state.live, valid);
    let dead = b.logical_not(bool_ty, valid);
    b.store(state.done, dead);
    b.store(state.count, zero);
    when(b, valid, |b| {
        let structure = b.convert_u_to_acceleration_structure(walk.structure);
        let origin = b.composite_construct(v3, &walk.origin);
        let direction = b.composite_construct(v3, &walk.direction);
        b.ray_query_initialize(state.query, structure, walk.flags, walk.mask, origin, tmin, direction, walk.tmax);
    });
}

/// Runs the query to its next non-opaque triangle candidate: u32 1 with one
/// pending, 0 when the walk is over (or has taken `cap` candidates).
pub fn proceed(b: &mut Builder, state: &State, cap: u32) -> Id {
    let (bool_ty, u32_ty) = (b.bool(), b.int(32, false));
    let (zero, one) = (b.constant_u32(0), b.constant_u32(1));
    let yes = b.constant_bool(true);
    let (header, check, cont, after) = (b.reserve_label(), b.reserve_label(), b.reserve_label(), b.reserve_label());
    b.branch(header);
    b.label(header.label);
    b.loop_merge(after, cont, 0);
    b.branch(check);
    b.label(check.label);
    // Leaving the loop: the block left from, and the result it gives.
    let mut left = Vec::new();
    let mut leave_if = |b: &mut Builder, cond: Id, result: Id, finish: bool| {
        let (go, stay) = (b.reserve_label(), b.reserve_label());
        b.selection_merge(stay, 0);
        b.branch_conditional(cond, go, stay);
        b.label(go.label);
        if finish {
            b.store(state.done, yes);
        }
        left.push((result, go));
        b.branch(after);
        b.label(stay.label);
    };
    let done = b.load(bool_ty, state.done);
    leave_if(b, done, zero, false);
    let more = b.ray_query_proceed(state.query);
    let over = b.logical_not(bool_ty, more);
    leave_if(b, over, zero, true);
    let count = b.load(u32_ty, state.count);
    let next = b.iadd(u32_ty, count, one);
    b.store(state.count, next);
    let cap = b.constant_u32(cap);
    let past = b.uge(bool_ty, count, cap);
    let (stop, within) = (b.reserve_label(), b.reserve_label());
    b.selection_merge(within, 0);
    b.branch_conditional(past, stop, within);
    b.label(stop.label);
    b.ray_query_terminate(state.query);
    b.store(state.done, yes);
    b.branch(within);
    b.label(within.label);
    leave_if(b, past, zero, false);
    let kind = b.ray_query_get(Op::RayQueryGetIntersectionTypeKHR, u32_ty, state.query, Intersection::Candidate);
    let triangle = b.iequal(bool_ty, kind, zero);
    leave_if(b, triangle, one, false);
    b.branch(cont);
    b.label(cont.label);
    b.branch(header);
    b.label(after.label);
    b.phi(u32_ty, &left)
}

/// Commits the pending candidate and ends the query where `decision`.
pub fn confirm(b: &mut Builder, state: &State, decision: Id, terminate: bool) {
    let yes = b.constant_bool(true);
    when(b, decision, |b| {
        b.ray_query_confirm(state.query);
        if terminate {
            b.ray_query_terminate(state.query);
            b.store(state.done, yes);
        }
    });
}

/// bool: the walk committed a triangle.
fn hit(b: &mut Builder, state: &State) -> Id {
    let (bool_ty, u32_ty) = (b.bool(), b.int(32, false));
    let live = b.load(bool_ty, state.live);
    let no = b.constant_bool(false);
    let start = b.current_label().expect("inside a block");
    let (read, end) = (b.reserve_label(), b.reserve_label());
    b.selection_merge(end, 0);
    b.branch_conditional(live, read, end);
    b.label(read.label);
    let kind = b.ray_query_get(Op::RayQueryGetIntersectionTypeKHR, u32_ty, state.query, Intersection::Committed);
    let one = b.constant_u32(1);
    let triangle = b.iequal(bool_ty, kind, one);
    b.branch(end);
    b.label(end.label);
    let start = b.at(start);
    b.phi(bool_ty, &[(triangle, read), (no, start)])
}

/// `if hit { read } else { fallback }`, the read only made on a hit.
fn on_hit(b: &mut Builder, hit: Id, ty: Id, fallback: Id, read: impl FnOnce(&mut Builder) -> Id) -> Id {
    let start = b.current_label().expect("inside a block");
    let (go, end) = (b.reserve_label(), b.reserve_label());
    b.selection_merge(end, 0);
    b.branch_conditional(hit, go, end);
    b.label(go.label);
    let value = read(b);
    b.branch(end);
    b.label(end.label);
    let start = b.at(start);
    b.phi(ty, &[(value, go), (fallback, start)])
}

/// The value of a register of meaning `m` after the walk, as the 32-bit
/// integer type `int`; `entry` is its value at E. A miss gives the committed t
/// as `tmax`, the walk's constant t max, or else the register's value at E.
pub fn output(b: &mut Builder, state: &State, int: Id, m: Meaning, entry: Id, tmax: Option<f32>) -> Id {
    let (u32_ty, f32_ty) = (b.int(32, false), b.float(32));
    let get = |b: &mut Builder, op: Op, ty: Id| b.ray_query_get(op, ty, state.query, Intersection::Committed);
    match m {
        Meaning::Count => {
            let count = b.load(u32_ty, state.count);
            b.bitcast(int, count)
        }
        Meaning::Scratch => entry,
        Meaning::Zero => b.constant_i32(0),
        // No matcher lists a candidate's t as an output.
        Meaning::T => unreachable!("refused by both matchers"),
        Meaning::Hit | Meaning::Instance => {
            let hit = hit(b, state);
            let (one, zero) = (b.constant_i32(1), b.constant_i32(0));
            b.select(int, hit, one, zero)
        }
        Meaning::CommittedTOrEntry => {
            let hit = hit(b, state);
            let miss = match tmax {
                Some(t) => b.constant_f32(t),
                None => b.bitcast(f32_ty, entry),
            };
            let t = on_hit(b, hit, f32_ty, miss, |b| get(b, Op::RayQueryGetIntersectionTKHR, f32_ty));
            b.bitcast(int, t)
        }
        Meaning::BaryI | Meaning::BaryJ => {
            let hit = hit(b, state);
            let at_entry = b.bitcast(f32_ty, entry);
            let v2 = b.vector(f32_ty, 2);
            let v = on_hit(b, hit, f32_ty, at_entry, |b| {
                let bary = get(b, Op::RayQueryGetIntersectionBarycentricsKHR, v2);
                b.composite_extract(f32_ty, bary, u32::from(m == Meaning::BaryJ))
            });
            b.bitcast(int, v)
        }
        Meaning::HitKind => {
            let hit = hit(b, state);
            let bool_ty = b.bool();
            on_hit(b, hit, int, entry, |b| {
                let front = get(b, Op::RayQueryGetIntersectionFrontFaceKHR, bool_ty);
                let (fe, ff) = (b.constant_i32(0xfe), b.constant_i32(0xff));
                b.select(int, front, fe, ff)
            })
        }
    }
}

/// Keeps the committed fields of a walk that hit.
pub fn commit(b: &mut Builder, state: &State) {
    let (u32_ty, f32_ty) = (b.int(32, false), b.float(32));
    let v3 = b.vector(f32_ty, 3);
    let hit = hit(b, state);
    when(b, hit, |b| {
        let get = |b: &mut Builder, op: Op| b.ray_query_get(op, u32_ty, state.query, Intersection::Committed);
        let contribution = get(b, Op::RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR);
        b.store(state.contribution, contribution);
        let geometry = get(b, Op::RayQueryGetIntersectionGeometryIndexKHR);
        let eight = b.constant_u32(8);
        let geometry = b.shift_left(u32_ty, geometry, eight);
        b.store(state.geometry, geometry);
        let primitive = get(b, Op::RayQueryGetIntersectionPrimitiveIndexKHR);
        b.store(state.primitive, primitive);
        let custom = get(b, Op::RayQueryGetIntersectionInstanceCustomIndexKHR);
        b.store(state.custom, custom);
        let instance = get(b, Op::RayQueryGetIntersectionInstanceIdKHR);
        b.store(state.instance, instance);
        if let Some(verts) = state.vertices {
            let positions = crate::rt_walk::committed_positions(b, state.query);
            for (k, var) in verts.into_iter().enumerate() {
                let p = b.composite_extract(v3, positions, k as u32);
                b.store(var, p);
            }
        }
        if let Some(cols) = state.w2o_cols {
            let mat_ty = b.matrix(v3, 4);
            let w2o = b.id();
            let which = b.constant_u32(Intersection::Committed as u32);
            // `OpRayQueryGetIntersectionWorldToObjectKHR` (`spirv::Op = 6032`, SPV_KHR_ray_query).
            let at = b.module.function_len();
            b.module.insert_function_words(at, &[(5u32 << 16) | 6032, mat_ty.0, w2o.0, state.query.0, which.0]);
            for (k, var) in cols.into_iter().enumerate() {
                let col = b.composite_extract(v3, w2o, k as u32);
                b.store(var, col);
            }
        }
    });
}

/// The u32 a node load after the walk reads.
pub fn committed(b: &mut Builder, state: &State, word: Word) -> Id {
    let u32_ty = b.int(32, false);
    match word {
        Word::Contribution => b.load(u32_ty, state.contribution),
        Word::Geometry => b.load(u32_ty, state.geometry),
        Word::Primitive => b.load(u32_ty, state.primitive),
        Word::CustomIndex => b.load(u32_ty, state.custom),
        Word::InstanceIndex => b.load(u32_ty, state.instance),
        Word::Zero | Word::VertexPos(_) | Word::WorldToObjectCol(_) => b.constant_u32(0),
    }
}

/// The 3 or 4 `i32` bit words of a committed vector load (`VertexPos` / `WorldToObjectCol`).
pub fn committed_vec(b: &mut Builder, state: &State, word: Word) -> Option<Vec<Id>> {
    let (f32_ty, i32_ty) = (b.float(32), b.int(32, true));
    let v3 = b.vector(f32_ty, 3);
    match word {
        Word::VertexPos(k) => {
            let var = state.vertices?[(k as usize).min(2)];
            let p = b.load(v3, var);
            let mut out = Vec::with_capacity(3);
            for c in 0..3u32 {
                let f = b.composite_extract(f32_ty, p, c);
                out.push(b.bitcast(i32_ty, f));
            }
            Some(out)
        }
        Word::WorldToObjectCol(k) => {
            let var = state.w2o_cols?[(k as usize).min(2)];
            let col = b.load(v3, var);
            let mut out = Vec::with_capacity(4);
            for c in 0..3u32 {
                let f = b.composite_extract(f32_ty, col, c);
                out.push(b.bitcast(i32_ty, f));
            }
            out.push(b.constant_i32(0));
            Some(out)
        }
        _ => None,
    }
}

/// The u32 a node load of the candidate body reads, for the pending candidate.
pub fn candidate(b: &mut Builder, state: &State, word: Word) -> Id {
    let u32_ty = b.int(32, false);
    let op = match word {
        Word::CustomIndex => Op::RayQueryGetIntersectionInstanceCustomIndexKHR,
        Word::Contribution => Op::RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR,
        Word::Geometry => Op::RayQueryGetIntersectionGeometryIndexKHR,
        Word::Primitive => Op::RayQueryGetIntersectionPrimitiveIndexKHR,
        Word::InstanceIndex => Op::RayQueryGetIntersectionInstanceIdKHR,
        Word::Zero | Word::VertexPos(_) | Word::WorldToObjectCol(_) => return b.constant_u32(0),
    };
    let value = b.ray_query_get(op, u32_ty, state.query, Intersection::Candidate);
    if word == Word::Geometry {
        let eight = b.constant_u32(8);
        b.shift_left(u32_ty, value, eight)
    } else {
        value
    }
}

/// The pending candidate's hit kind, 0xfe front or 0xff back.
pub fn candidate_kind(b: &mut Builder, state: &State) -> Id {
    let (bool_ty, u32_ty) = (b.bool(), b.int(32, false));
    let front = b.ray_query_get(Op::RayQueryGetIntersectionFrontFaceKHR, bool_ty, state.query, Intersection::Candidate);
    let (fe, ff) = (b.constant_u32(0xfe), b.constant_u32(0xff));
    b.select(u32_ty, front, fe, ff)
}

/// The pending candidate's barycentric `n`.
pub fn candidate_bary(b: &mut Builder, state: &State, n: u8) -> Id {
    let f32_ty = b.float(32);
    let v2 = b.vector(f32_ty, 2);
    let bary = b.ray_query_get(Op::RayQueryGetIntersectionBarycentricsKHR, v2, state.query, Intersection::Candidate);
    b.composite_extract(f32_ty, bary, u32::from(n))
}

/// The pending candidate's t.
pub fn candidate_t(b: &mut Builder, state: &State) -> Id {
    let f32_ty = b.float(32);
    b.ray_query_get(Op::RayQueryGetIntersectionTKHR, f32_ty, state.query, Intersection::Candidate)
}
