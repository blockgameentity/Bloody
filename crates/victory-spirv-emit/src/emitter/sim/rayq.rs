//! `OpRayQuery*KHR` over a list of world-space triangles given by the hooks.
//!
//! The rules are Vulkan's: a triangle is a hit for `tmin < t < ` the committed
//! t (first `tmax`), an opaque one commits by itself, another one is a
//! candidate until it is confirmed. What the specification leaves to the
//! caller panics here: initialize with a NaN, an infinite origin or direction,
//! `tmin < 0`, `tmin > tmax` or a null structure; any other operation on a
//! query that was not initialized; a candidate getter without a candidate; a
//! committed getter (but the type) without a committed hit. Triangle order is
//! list order, which a real traversal does not promise.

use super::mem::Hooks;
use super::step::Inv;
use super::Val;

/// One triangle of the scene a structure holds, in world space.
#[derive(Clone, Copy, Debug)]
pub struct RayTriangle {
    pub vertices: [[f32; 3]; 3],
    pub opaque: bool,
    pub geometry: u32,
    pub primitive: u32,
    pub instance: u32,
    pub custom: u32,
    pub contribution: u32,
    pub mask: u8,
    /// Object to world, as an instance record gives it; `vertices` are object
    /// space.
    pub transform: [[f32; 4]; 3],
    /// The D3D12 instance flags: cull disable 1, flip facing 2, force opaque
    /// 4, force non-opaque 8.
    pub flags: u8,
}

/// The transform of an instance that moves nothing.
pub const IDENTITY: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

#[derive(Clone, Copy, Debug)]
struct Hit {
    triangle: usize,
    t: f32,
    bary: [f32; 2],
    front: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Query {
    scene: std::rc::Rc<Vec<RayTriangle>>,
    flags: u32,
    mask: u32,
    origin: [f32; 3],
    direction: [f32; 3],
    tmin: f32,
    tmax: f32,
    next: usize,
    candidate: Option<Hit>,
    committed: Option<Hit>,
    done: bool,
}

const FORCE_OPAQUE: u32 = 1;
const FORCE_NON_OPAQUE: u32 = 2;
const FIRST_HIT: u32 = 4;
const CULL_BACK: u32 = 0x10;
const CULL_FRONT: u32 = 0x20;
const CULL_OPAQUE: u32 = 0x40;
const CULL_NON_OPAQUE: u32 = 0x80;
const SKIP_TRIANGLES: u32 = 0x100;

const CULL_DISABLE: u8 = 1;
const FLIP_FACING: u8 = 2;
const INSTANCE_OPAQUE: u8 = 4;
const INSTANCE_NON_OPAQUE: u8 = 8;

/// `(t, [u, v], clockwise)` where the ray meets the triangle, by Möller and
/// Trumbore in double precision: a routine of its own, sharing nothing with
/// the node test the console side runs (`bvh::triangle`).
fn meet(vertices: &[[f32; 3]; 3], origin: [f64; 3], direction: [f64; 3]) -> Option<(f64, [f64; 2], bool)> {
    let sub = |p: [f64; 3], q: [f64; 3]| [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
    let cross = |p: [f64; 3], q: [f64; 3]| [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
    let dot = |p: [f64; 3], q: [f64; 3]| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    let [a, b, c] = vertices.map(|v| v.map(f64::from));
    let (e1, e2) = (sub(b, a), sub(c, a));
    let p = cross(direction, e2);
    let det = dot(e1, p);
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let s = sub(origin, a);
    let q = cross(s, e1);
    let (u, v, t) = (dot(s, p) / det, dot(direction, q) / det, dot(e2, q) / det);
    // `det` is minus the normal along the ray: positive for a triangle seen
    // clockwise, the front.
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0).then_some((t, [u, v], det > 0.0))
}

/// The ray in the space of an instance placed by `m`: the adjugate inverse.
fn object_ray(m: &[[f32; 4]; 3], origin: [f32; 3], direction: [f32; 3]) -> ([f64; 3], [f64; 3]) {
    let a = |r: usize, c: usize| f64::from(m[r][c]);
    let cofactor = |r: usize, c: usize| {
        let (r1, r2, c1, c2) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
        a(r1, c1) * a(r2, c2) - a(r1, c2) * a(r2, c1)
    };
    let det: f64 = (0..3).map(|c| a(0, c) * cofactor(0, c)).sum();
    let inverse = |v: [f64; 3]| [0, 1, 2].map(|r| (0..3).map(|c| cofactor(c, r) * v[c]).sum::<f64>() / det);
    let moved = [0, 1, 2].map(|r| f64::from(origin[r]) - a(r, 3));
    (inverse(moved), inverse(direction.map(f64::from)))
}

impl Query {
    fn crossing(&self, k: usize) -> Option<Hit> {
        let tri = &self.scene[k];
        if u32::from(tri.mask) & self.mask == 0 || self.flags & SKIP_TRIANGLES != 0 {
            return None;
        }
        let (origin, direction) = object_ray(&tri.transform, self.origin, self.direction);
        let (t, bary, clockwise) = meet(&tri.vertices, origin, direction)?;
        let t = t as f32;
        let limit = self.committed.map_or(self.tmax, |c| c.t);
        if !(t.is_finite() && t > self.tmin && t < limit) {
            return None;
        }
        // Facing is the object space winding (clockwise is the front), so a
        // mirroring transform leaves it; the instance may turn it over.
        let front = clockwise != (tri.flags & FLIP_FACING != 0);
        let culled = if front { CULL_FRONT } else { CULL_BACK };
        let kept = tri.flags & CULL_DISABLE != 0 || self.flags & culled == 0;
        kept.then_some(Hit { triangle: k, t, bary: bary.map(|x| x as f32), front })
    }

    fn proceed(&mut self) -> bool {
        self.candidate = None;
        while !self.done && self.next < self.scene.len() {
            let k = self.next;
            self.next += 1;
            let Some(hit) = self.crossing(k) else { continue };
            // The ray's force flags go before the instance's, those before the
            // geometry's bit.
            let tri = self.scene[k];
            let instance = match tri.flags {
                f if f & INSTANCE_OPAQUE != 0 => true,
                f if f & INSTANCE_NON_OPAQUE != 0 => false,
                _ => tri.opaque,
            };
            let opaque = self.flags & FORCE_OPAQUE != 0 || (self.flags & FORCE_NON_OPAQUE == 0 && instance);
            if self.flags & (if opaque { CULL_OPAQUE } else { CULL_NON_OPAQUE }) != 0 {
                continue;
            }
            if !opaque {
                self.candidate = Some(hit);
                return true;
            }
            self.commit(hit);
        }
        self.done = true;
        false
    }

    fn commit(&mut self, hit: Hit) {
        self.committed = Some(hit);
        self.done |= self.flags & FIRST_HIT != 0;
    }
}

fn float(v: &Val) -> f32 {
    match v {
        Val::Float(f) => *f,
        other => f32::from_bits(other.u()),
    }
}

fn floats(v: &Val) -> [f32; 3] {
    let Val::Comp(p) = v else { panic!("a ray vector that is not a vector") };
    [float(&p[0]), float(&p[1]), float(&p[2])]
}

/// Whether `op` is one this module runs.
pub(crate) fn is_ray_query(op: u32) -> bool {
    matches!(op, 4447 | 4473..=4479 | 6016..=6025)
}

pub(crate) fn step(inv: &mut Inv, hooks: &mut dyn Hooks, op: u32, o: &[u32]) {
    match op {
        // ConvertUToAccelerationStructure: the address itself.
        4447 => {
            let v = inv.get(o[2]);
            inv.vals.insert(o[1], v);
        }
        4473 => {
            let structure = match inv.get(o[1]) {
                Val::Long(a) | Val::Phys(a) => a,
                other => panic!("a structure from {other:?}"),
            };
            assert!(structure != 0, "ray query: initialized with a null structure");
            let (flags, mask) = (inv.get(o[2]).u(), inv.get(o[3]).u() & 0xff);
            let (origin, direction) = (floats(&inv.get(o[4])), floats(&inv.get(o[6])));
            let (tmin, tmax) = (float(&inv.get(o[5])), float(&inv.get(o[7])));
            assert!(origin.iter().chain(&direction).all(|x| x.is_finite()), "ray query: ray {origin:?} {direction:?}");
            assert!(tmin >= 0.0 && tmin <= tmax, "ray query: range {tmin}..{tmax}");
            let scene = hooks.ray_scene(structure).unwrap_or_else(|| panic!("no structure at {structure:#x}"));
            let scene = std::rc::Rc::new(scene);
            let query = Query { scene, flags, mask, origin, direction, tmin, tmax, next: 0, candidate: None, committed: None, done: false };
            inv.queries.insert(pointer(inv, o[0]), query);
        }
        4474 => query(inv, o[0]).done = true,
        4476 => {
            let q = query(inv, o[0]);
            let hit = q.candidate.expect("ray query: confirm without a candidate");
            q.commit(hit);
        }
        4477 => {
            let more = query(inv, o[2]).proceed();
            inv.vals.insert(o[1], Val::Bool(more));
        }
        _ => {
            let value = get(inv, op, o);
            inv.vals.insert(o[1], value);
        }
    }
}

fn pointer(inv: &Inv, id: u32) -> u32 {
    match inv.vals.get(&id) {
        Some(Val::Ptr(var, _)) => *var,
        _ => id,
    }
}

fn query(inv: &mut Inv, id: u32) -> &mut Query {
    let var = pointer(inv, id);
    inv.queries.get_mut(&var).expect("ray query: used before initialize")
}

fn get(inv: &mut Inv, op: u32, o: &[u32]) -> Val {
    // The ray getters take no intersection operand.
    let committed = o.get(3).map(|&id| inv.get(id).u() == 1);
    let q = query(inv, o[2]);
    match op {
        6016 => return Val::Float(q.tmin),
        6017 => return Val::Int(q.flags),
        _ => {}
    }
    let committed = committed.expect("an intersection getter");
    if op == 4479 {
        // Committed: none 0, triangle 1. Candidate: triangle 0.
        return Val::Int(u32::from(committed && q.committed.is_some()));
    }
    let hit = if committed { q.committed } else { q.candidate };
    let hit = hit.unwrap_or_else(|| panic!("ray query: getter {op} without a {} hit", if committed { "committed" } else { "candidate" }));
    let tri = q.scene[hit.triangle];
    match op {
        6018 => Val::Float(hit.t),
        6019 => Val::Int(tri.custom),
        6020 => Val::Int(tri.instance),
        6021 => Val::Int(tri.contribution),
        6022 => Val::Int(tri.geometry),
        6023 => Val::Int(tri.primitive),
        6024 => Val::Comp(vec![Val::Float(hit.bary[0]), Val::Float(hit.bary[1])]),
        6025 => Val::Bool(hit.front),
        other => panic!("ray query operation {other} is not simulated"),
    }
}
