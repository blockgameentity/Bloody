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
use victory_shader::bvh;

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
}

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

impl Query {
    fn crossing(&self, k: usize) -> Option<Hit> {
        let tri = &self.scene[k];
        if u32::from(tri.mask) & self.mask == 0 || self.flags & SKIP_TRIANGLES != 0 {
            return None;
        }
        let ray = bvh::Ray::new(self.origin, self.direction, self.tmax);
        let [n, d, i, j] = bvh::triangle(&tri.vertices, &ray);
        let t = n / d;
        let limit = self.committed.map_or(self.tmax, |c| c.t);
        if !(t.is_finite() && t > self.tmin && t < limit) {
            return None;
        }
        let [a, b, c] = tri.vertices;
        let e = |p: [f32; 3]| [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
        let (u, v) = (e(b), e(c));
        let normal = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        // Clockwise seen from the origin is the front (DXR's default, Vulkan's too).
        let front = normal.iter().zip(self.direction).map(|(n, d)| n * d).sum::<f32>() < 0.0;
        let culled = if front { CULL_FRONT } else { CULL_BACK };
        (self.flags & culled == 0).then_some(Hit { triangle: k, t, bary: [i / d, j / d], front })
    }

    fn proceed(&mut self) -> bool {
        self.candidate = None;
        while !self.done && self.next < self.scene.len() {
            let k = self.next;
            self.next += 1;
            let Some(hit) = self.crossing(k) else { continue };
            let opaque = self.flags & FORCE_OPAQUE != 0 || (self.flags & FORCE_NON_OPAQUE == 0 && self.scene[k].opaque);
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
