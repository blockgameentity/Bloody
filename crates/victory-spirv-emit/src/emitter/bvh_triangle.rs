//! The node test's triangle half: the watertight ray/triangle test, and the
//! node vertices it is asked about.
//!
//! Split from `bvh_node.rs` for the line cap. This is one of the two halves
//! `victory_shader::bvh` states; `bvh_node.rs` decides which half a node's
//! kind asks for.

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;
use super::bvh_node::{nmax, nmin, pick};

impl<'a> Emitter<'a> {
    /// The triangle test: the watertight one `victory_shader::bvh::triangle`
    /// states, in the same order of operations, so its four dwords are the
    /// reference's dword for dword.
    ///
    /// Triangle `kind` uses the node's
    /// `TRIANGLE_VERTICES[kind]`, and the id dword's byte for that triangle
    /// picks which vertex the barycentrics weigh: slot 0 is the one neither
    /// does, slot 1 the one I weighs, slot 2 the one J weighs.
    pub(super) fn triangle_result(
        &mut self,
        b: &mut Builder,
        node: Id,
        kind: Id,
        ray: &[Id; 10],
    ) -> [Id; 4] {
        let (u32_, i32_, bool_) = (self.types.u32_, self.types.i32_, self.types.bool_);
        // `id = words[15] >> (8 * kind)`, its low two bits I's vertex and the
        // next two J's; the vertex neither weighs is `3 - I - J`.
        let word = self.node_word(b, node, 15);
        let eight = b.constant_u32(8);
        let eight_i = b.constant_i32(8);
        let shift = b.imul(i32_, kind, eight_i);
        let shift = b.bitcast(u32_, shift);
        let thirty_one = b.constant_u32(31);
        let shift = b.bitwise_and(u32_, shift, thirty_one);
        let id = b.shift_right_logical(u32_, word, shift);
        let mask = b.constant_i32(3);
        let i = b.bitwise_and(i32_, id, mask);
        let two = b.constant_i32(2);
        let j = b.shift_right_logical(i32_, id, two);
        let j = b.bitwise_and(i32_, j, mask);
        let three = b.constant_i32(3);
        let rest = b.isub(i32_, three, i);
        let first = b.isub(i32_, rest, j);
        let mut vertices = [b.constant_f32(0.0); 9];
        for (n, slot) in [first, i, j].into_iter().enumerate() {
            for c in 0..3u32 {
                vertices[3 * n + c as usize] = self.node_vertex(b, node, kind, slot, c);
            }
        }
        let _ = eight;
        let _ = bool_;
        self.triangle_arithmetic(b, ray, &vertices)
    }

    /// Component `c` of the node vertex that slot `slot` of triangle `kind`
    /// names: `TRIANGLE_VERTICES[kind][slot]`, a small constant per triangle
    /// selected on the run-time kind and slot.
    fn node_vertex(&mut self, b: &mut Builder, node: Id, kind: Id, slot: Id, c: u32) -> Id {
        let (u32_, i32_, f32_, bool_) = (
            self.types.u32_,
            self.types.i32_,
            self.types.f32_,
            self.types.bool_,
        );
        // `TRIANGLE_VERTICES`: {0, 1, 2}, {1, 3, 2}, {2, 3, 4}, {2, 4, 0}.
        const MAPS: [[u32; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];
        let mut out = b.constant_f32(0.0);
        for (k, map) in MAPS.iter().enumerate() {
            let literal = b.constant_i32(k as i32);
            let is_kind = b.iequal(bool_, kind, literal);
            let mut chosen = b.constant_u32(0);
            for (n, vertex) in map.iter().enumerate() {
                let word = self.node_word(b, node, 3 * vertex + c);
                let literal = b.constant_i32(n as i32);
                let here = b.iequal(bool_, slot, literal);
                chosen = b.select(u32_, here, word, chosen);
            }
            let value = b.bitcast(f32_, chosen);
            out = b.select(f32_, is_kind, value, out);
        }
        let _ = i32_;
        out
    }

    /// The watertight ray/triangle test over `vertices` (x y z of each of the
    /// three), as `victory_shader::bvh::triangle` states it.
    fn triangle_arithmetic(
        &mut self,
        b: &mut Builder,
        ray: &[Id; 10],
        vertices: &[Id; 9],
    ) -> [Id; 4] {
        let (u32_, i32_, f32_, bool_) = (
            self.types.u32_,
            self.types.i32_,
            self.types.f32_,
            self.types.bool_,
        );
        let glsl = self.glsl_set;
        let origin = [ray[1], ray[2], ray[3]];
        let direction = [ray[4], ray[5], ray[6]];
        let inverse = [ray[7], ray[8], ray[9]];
        let zero = b.constant_f32(0.0);
        let mut size = [zero; 3];
        for a in 0..3usize {
            size[a] = b.ext_inst(f32_, glsl, 4, &[direction[a]]);
        }
        // The largest axis, ties toward the lower one, exactly as the
        // reference's `if a >= b` chain decides them.
        let xy = b.ford_greater_than_equal(bool_, size[0], size[1]);
        let xz = b.ford_greater_than_equal(bool_, size[0], size[2]);
        let yz = b.ford_greater_than_equal(bool_, size[1], size[2]);
        let one_i = b.constant_i32(1);
        let two_i = b.constant_i32(2);
        let zero_i = b.constant_i32(0);
        let where_x = b.select(i32_, xz, zero_i, two_i);
        let where_y = b.select(i32_, yz, one_i, two_i);
        let kz = b.select(i32_, xy, where_x, where_y);
        // The other two axes in an order that keeps the winding, swapped when
        // the ray runs backwards along the largest one.
        let step = |b: &mut Builder, from: Id, by: i32| -> Id {
            let by = b.constant_i32(by);
            let sum = b.iadd(i32_, from, by);
            let three = b.constant_i32(3);
            b.bitwise_and(i32_, sum, three)
        };
        let toward_x = step(b, kz, 1);
        let toward_y = step(b, kz, 2);
        let back = self.pick_float(b, &direction, kz);
        let negative = b.ford_less_than(bool_, back, zero);
        let crossed_x = step(b, kz, 2);
        let crossed_y = step(b, kz, 1);
        let kx = b.select(i32_, negative, crossed_x, toward_x);
        let ky = b.select(i32_, negative, crossed_y, toward_y);
        let sz = self.pick_float(b, &inverse, kz);
        let dx = self.pick_float(b, &direction, kx);
        let dy = self.pick_float(b, &direction, ky);
        let sx = b.fmul(f32_, dx, sz);
        let sy = b.fmul(f32_, dy, sz);
        // The vertices, sheared so the ray runs along its largest axis.
        let mut sheared = [zero; 9];
        for n in 0..3usize {
            let mut r = [zero; 3];
            for c in 0..3usize {
                r[c] = b.fsub(f32_, vertices[3 * n + c], origin[c]);
            }
            let z = self.pick_float(b, &r, kz);
            let x = self.pick_float(b, &r, kx);
            let y = self.pick_float(b, &r, ky);
            let sxz = b.fmul(f32_, sx, z);
            let syz = b.fmul(f32_, sy, z);
            sheared[3 * n] = b.fsub(f32_, x, sxz);
            sheared[3 * n + 1] = b.fsub(f32_, y, syz);
            sheared[3 * n + 2] = b.fmul(f32_, sz, z);
        }
        let (ax, ay, az) = (sheared[0], sheared[1], sheared[2]);
        let (bx, by, bz) = (sheared[3], sheared[4], sheared[5]);
        // The three edge functions; their signs are what decides the hit.
        let cxb_y = b.fmul(f32_, sheared[6], by);
        let cyb_x = b.fmul(f32_, sheared[7], bx);
        let u = b.fsub(f32_, cxb_y, cyb_x);
        let axc_y = b.fmul(f32_, ax, sheared[7]);
        let ayc_x = b.fmul(f32_, ay, sheared[6]);
        let v = b.fsub(f32_, axc_y, ayc_x);
        let bxa_y = b.fmul(f32_, bx, ay);
        let bya_x = b.fmul(f32_, by, ax);
        let w = b.fsub(f32_, bxa_y, bya_x);
        let u_neg = b.ford_less_than(bool_, u, zero);
        let v_neg = b.ford_less_than(bool_, v, zero);
        let w_neg = b.ford_less_than(bool_, w, zero);
        let u_pos = b.ford_greater_than(bool_, u, zero);
        let v_pos = b.ford_greater_than(bool_, v, zero);
        let w_pos = b.ford_greater_than(bool_, w, zero);
        let any_neg = b.logical_or(bool_, u_neg, v_neg);
        let behind = b.logical_or(bool_, any_neg, w_neg);
        let any_pos = b.logical_or(bool_, u_pos, v_pos);
        let before = b.logical_or(bool_, any_pos, w_pos);
        let wrong_side = b.logical_and(bool_, behind, before);
        let inside = b.logical_not(bool_, wrong_side);
        let vw = b.fadd(f32_, v, w);
        let det = b.fadd(f32_, u, vw);
        let uaz = b.fmul(f32_, u, az);
        let vbz = b.fmul(f32_, v, bz);
        let wcz = b.fmul(f32_, w, sheared[8]);
        let t0 = b.fadd(f32_, uaz, vbz);
        let t = b.fadd(f32_, t0, wcz);
        let det_pos = b.ford_greater_than(bool_, det, zero);
        let det_neg = b.ford_less_than(bool_, det, zero);
        let t_pos = b.ford_greater_than_equal(bool_, t, zero);
        let t_neg = b.ford_less_than_equal(bool_, t, zero);
        let ahead_pos = b.logical_and(bool_, det_pos, t_pos);
        let ahead_neg = b.logical_and(bool_, det_neg, t_neg);
        let ahead = b.logical_or(bool_, ahead_pos, ahead_neg);
        let hit = b.logical_and(bool_, inside, ahead);
        let values = [t, det, v, w];
        let miss = [f32::INFINITY.to_bits(), 1.0f32.to_bits(), 0u32, 0u32];
        let _ = (u32_, i32_);
        std::array::from_fn(|k| {
            let wanted = b.constant_i32(miss[k] as i32);
            let value = b.bitcast(i32_, values[k]);
            b.select(i32_, hit, value, wanted)
        })
    }

    /// `values[index]` over three floats.
    fn pick_float(&mut self, b: &mut Builder, values: &[Id; 3], index: Id) -> Id {
        let (f32_, bool_) = (self.types.f32_, self.types.bool_);
        pick(b, f32_, bool_, values, index)
    }
}
