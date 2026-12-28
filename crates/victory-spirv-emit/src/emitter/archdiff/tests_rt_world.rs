//! Structures of several placed instances in the console's node format, and
//! the same scene as the simulated ray query takes it.
//!
//! What the two sides share is the list of object space triangles, each
//! instance's placement and the world ray. The console side reads a world to
//! object matrix written here from the placement's parts, transforms the ray
//! by the title's own code and meets the triangles with `bvh::triangle`; the
//! query side gets the object to world matrix, inverts it itself and meets
//! them by Möller and Trumbore (`sim/rayq.rs`).

use super::*;
use crate::emitter::sim::rayq::{IDENTITY, RayTriangle};

type Matrix = [[f32; 4]; 3];

/// Byte offsets: the instance records in the top level, a bottom level's span.
const INSTANCES: u64 = 256;
const INSTANCE_BYTES: u64 = 128;
const BOTTOM_SPAN: u64 = 0x1000;
/// The instance mask bytes: all, the walks' own masks, and some they miss.
const MASKS: [u8; 12] = [0xff, 0xff, 0xff, 0xff, 0xd5, 0x58, 0x40, 0x80, 0x48, 0x01, 0x22, 0x00];

#[derive(Clone, Copy, Debug)]
pub(super) struct Instance {
    object_to_world: Matrix,
    world_to_object: Matrix,
    /// The record says its transform is the translation alone (bit 31 of the
    /// root), so a walk adds it and keeps the direction.
    translation_only: bool,
    pub custom: u32,
    pub contribution: u32,
    pub mask: u8,
    pub flags: u8,
    /// The inverse of a transform that has none, as the builder writes it:
    /// 1 all zero, 2 a NaN translation, 3 an infinite basis and a NaN
    /// translation. 0 is an instance with its inverse.
    pub lost: u8,
}

impl Instance {
    fn apply(m: &Matrix, p: [f32; 3], w: f32) -> [f32; 3] {
        [0, 1, 2].map(|r| m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3] * w)
    }

    /// The world ray in this instance's space.
    pub(super) fn ray(&self, origin: [f32; 3], direction: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        (Self::apply(&self.world_to_object, origin, 1.0), Self::apply(&self.world_to_object, direction, 0.0))
    }

    /// Whether the placement turns a left hand into a right one.
    pub(super) fn mirrored(&self) -> bool {
        let m = &self.object_to_world;
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        det < 0.0
    }

    /// Rotation by `angles`, then `scale`, then `shift`, and the inverse from
    /// the same parts (`scale^-1 rotation^T (p - shift)`).
    fn placed(angles: [f32; 3], scale: [f32; 3], shift: [f32; 3]) -> (Matrix, Matrix) {
        let [(sx, cx), (sy, cy), (sz, cz)] = angles.map(f32::sin_cos);
        let rotation = [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ];
        let forward = [0, 1, 2].map(|r| [rotation[r][0] * scale[0], rotation[r][1] * scale[1], rotation[r][2] * scale[2], shift[r]]);
        let back = [0, 1, 2].map(|r| {
            let row = [0, 1, 2].map(|c| rotation[c][r] / scale[r]);
            [row[0], row[1], row[2], -(row[0] * shift[0] + row[1] * shift[1] + row[2] * shift[2])]
        });
        (forward, back)
    }

    fn random(r: &mut Random) -> Instance {
        let kind = r.next() % 10;
        let mut shift = [r.within(-0.7, 0.7), r.within(-0.7, 0.7), r.within(-0.7, 0.7)];
        let (mut angles, mut scale) = ([0.0; 3], [1.0; 3]);
        if kind == 0 {
            shift = [0.0; 3];
        }
        if kind >= 3 {
            angles = [r.within(-3.1, 3.1), r.within(-1.5, 1.5), r.within(-3.1, 3.1)];
            scale = [r.within(0.4, 2.5), r.within(0.4, 2.5), r.within(0.4, 2.5)];
            if r.next() % 2 == 0 {
                scale[(r.next() % 3) as usize] *= -1.0;
            }
        }
        let (object_to_world, world_to_object) = Self::placed(angles, scale, shift);
        Instance {
            object_to_world,
            world_to_object,
            translation_only: kind < 3,
            custom: r.next() % 48,
            contribution: r.next() % 48,
            mask: MASKS[r.next() as usize % MASKS.len()],
            // Force opaque and force non-opaque together are not a valid instance.
            flags: if r.next() % 2 == 0 { 0 } else { one_force((r.next() % 16) as u8) },
            lost: 0,
        }
    }
}

impl Scene {
    /// Two to four instances, each a bottom level of one to three triangles,
    /// laid over one another along the ray.
    pub(super) fn instanced(seed: u64) -> Scene {
        let mut scene = Scene::random(seed);
        let mut r = Random(seed.wrapping_mul(0xD134_2543_DE82_EF95) | 1);
        scene.triangles.clear();
        for i in 0..2 + r.next() as usize % 3 {
            let instance = Instance::random(&mut r);
            for k in 0..1 + r.next() % 3 {
                let z = r.within(1.0, 4.0);
                let (x, y) = (r.within(-1.0, 1.0), r.within(-1.0, 1.0));
                let size = r.within(0.7, 2.5);
                let world = [[x - size, y - size, z], [x, y + size, z + r.within(-0.3, 0.3)], [x + size, y - size, z]];
                scene.triangles.push(Triangle {
                    vertices: world.map(|v| Instance::apply(&instance.world_to_object, v, 1.0)),
                    opaque: r.next() % 3 == 0,
                    geometry: r.next() % 3,
                    primitive: k * 2,
                    instance: i,
                });
            }
            scene.instances.push(instance);
        }
        scene
    }

    /// The scene as a ray query sees it.
    pub(super) fn ray_triangles(&self) -> Vec<RayTriangle> {
        self.triangles
            .iter()
            .map(|t| {
                let placed = self.instances.get(t.instance);
                RayTriangle {
                    vertices: t.vertices,
                    opaque: t.opaque,
                    geometry: t.geometry,
                    primitive: t.primitive,
                    instance: t.instance as u32,
                    custom: placed.map_or(self.custom, |i| i.custom),
                    contribution: placed.map_or(self.contribution, |i| i.contribution),
                    // Such an instance is inactive for the ray query.
                    mask: placed.map_or(0xff, |i| if i.lost == 0 { i.mask } else { 0 }),
                    transform: placed.map_or(IDENTITY, |i| i.object_to_world),
                    // The host takes the four the interface has.
                    flags: placed.map_or(0, |i| i.flags & 0xf),
                }
            })
            .collect()
    }

    /// The two levels of an instanced scene: header, a top box node, the
    /// instance records, and a bottom level each.
    pub(super) fn write_instances(&self, mem: &mut Mem) {
        let mut word = |at: u64, v: u32| mem.poke(at, 4, u64::from(v));
        let spans = (0..self.instances.len()).map(|i| BLAS + BOTTOM_SPAN * i as u64);
        for base in spans.chain([TLAS]) {
            for at in (0..0x400).step_by(4) {
                word(base + at, 0);
            }
        }
        word(TLAS + 48, 1 << 3 | 5);
        let top = TLAS + 64;
        for i in 0..4 {
            let placed = self.instances.get(i);
            let record = INSTANCES + INSTANCE_BYTES * i as u64;
            word(top + 4 * i as u64, placed.map_or(bvh::NONE, |_| ((record / 64) as u32 * 8) | 6));
            let Some(instance) = placed else { continue };
            let own: Vec<&Triangle> = self.triangles.iter().filter(|t| t.instance == i).collect();
            let world = own.iter().flat_map(|t| t.vertices.map(|v| Instance::apply(&instance.object_to_world, v, 1.0)));
            bounds(&mut word, top, i, world);
            let at = TLAS + record;
            let bottom = BLAS + BOTTOM_SPAN * i as u64;
            word(at + 48, u32::from(instance.mask) << 24 | instance.custom);
            word(at + 52, u32::from(instance.flags) << 24 | instance.contribution);
            word(at + 56, (1 << 3 | 5) | u32::from(instance.translation_only) << 31);
            word(at + 60, (bottom >> 8) as u32);
            for (r, row) in instance.world_to_object.iter().enumerate() {
                word(at + 64 + 4 * r as u64, row[3].to_bits());
                for (c, &val) in row.iter().enumerate().take(3) {
                    word(at + 76 + 4 * (3 * r + c) as u64, val.to_bits());
                }
            }
            if instance.lost != 0 {
                // `tests_rt_instance` reads these from the builder itself.
                let poison = [f32::NAN, f32::NAN, f32::NAN];
                for r in 0..3 {
                    word(at + 64 + 4 * r as u64, if instance.lost == 1 { 0 } else { poison[r].to_bits() });
                    for c in 0..3 {
                        let on = instance.lost == 3 && r == c || instance.lost == 2 && [[0.0, 2.0, 0.0], [-0.5, 0.0, 0.0], [0.0, 0.0, -0.3]][r][c] != 0.0;
                        let value = if !on { 0.0 } else if instance.lost == 3 { f32::INFINITY } else { [2.0, -0.5, -0.3][r] };
                        word(at + 76 + 4 * (3 * r + c) as u64, value.to_bits());
                    }
                }
                word(at + 56, 1 << 3 | 5);
            }
            word(at + 112, i as u32);
            let node = bottom + 64;
            for k in 0..4 {
                word(node + 4 * k as u64, own.get(k).map_or(bvh::NONE, |_| (4 + k as u32) << 3));
                if let Some(t) = own.get(k) {
                    bounds(&mut word, node, k, t.vertices.into_iter());
                }
            }
            for (k, t) in own.iter().enumerate() {
                let at = bottom + 64 * (4 + k as u64);
                for (n, v) in t.vertices.iter().flatten().enumerate() {
                    word(at + 4 * n as u64, v.to_bits());
                }
                word(at + 48, t.geometry << 8 | u32::from(t.opaque));
                word(at + 52, t.primitive);
                word(at + 56, t.primitive);
                word(at + 60, 1 | 2 << 2);
            }
        }
    }
}

/// Child `k`'s box of the box node at `node`, around `points` with room for
/// the rounding of a transform.
fn bounds(word: &mut impl FnMut(u64, u32), node: u64, k: usize, points: impl Iterator<Item = [f32; 3]>) {
    let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in points {
        for a in 0..3 {
            low[a] = low[a].min(p[a]);
            high[a] = high[a].max(p[a]);
        }
    }
    for a in 0..3 {
        word(node + 16 + 24 * k as u64 + 4 * a as u64, (low[a] - 0.05).to_bits());
        word(node + 28 + 24 * k as u64 + 4 * a as u64, (high[a] + 0.05).to_bits());
    }
}

fn one_force(flags: u8) -> u8 {
    if flags & 12 == 12 {
        flags & !8
    } else {
        flags
    }
}
