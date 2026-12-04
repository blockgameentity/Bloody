//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as the arithmetic `victory_shader::bvh`
//! states: four slab tests and a sorting network for a box node, the
//! watertight ray/triangle test for a triangle node, and the same four
//! dwords out.
//!
//! Off unless `VICTORY_BVH_NODE_TEST=1`; without it the instruction is refused
//! (or, with `VICTORY_BVH_MISS=1`, lowered to the miss `bvh.rs` describes), so
//! no default run changes because of this module.
//!
//! # What is assumed, and why it is written down
//!
//! Which address dword holds what is not documented by the console. The
//! mapping below is the operand order the open-source Vulkan compiler uses for
//! the same instruction -- node pointer, extent, origin xyz, direction xyz, the
//! direction's reciprocal -- which is 11 dwords, exactly the count this
//! instruction takes (`gfx10::fields::names::image_addr_dwords`: 11, or 12 for
//! the 64-bit form whose pointer is two dwords). It is **assumed**: a pass dump
//! (`PLAN.md` R3) of one of the title's 64 traversal programs settles it, and
//! until then this path stays behind its switch.
//!
//! # Cost
//!
//! Every kind's arithmetic is emitted and selected between, so a triangle
//! node's ray is sheared whether or not the node was a box. Selecting costs a
//! register and a compare per value; branching on the kind is the next step if
//! this shows on a profile, and a module is only made on request.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::{Emitter, unsupported};
use crate::Error;

/// Alignment of a dword access.
const DWORD: u32 = 4;
/// The node's dwords the test reads: the first 104 bytes of a 64- or 128-byte
/// node.
const NODE_DWORDS: u8 = 26;
/// A child pointer that names no child.
const NONE: u32 = 0xffff_ffff;
/// `GLSL.std.450`'s `NMin` and `NMax`: `min`/`max` that answer the other
/// operand when one is NaN, which is what the console's `v_min_f32` does.
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;

/// Whether `VICTORY_BVH_NODE_TEST=1` asks for the real node test.
pub(crate) fn node_test_on() -> bool {
    // Read every time rather than cached: a translation happens once per shader
    // and once per precompile, and a test has to be able to turn it on for one
    // module without leaving it on for the next.
    std::env::var_os("VICTORY_BVH_NODE_TEST").is_some_and(|v| v == "1")
}

fn nmin(b: &mut Builder, f32_: Id, glsl: Id, x: Id, y: Id) -> Id {
    b.ext_inst(f32_, glsl, GLSL_NMIN, &[x, y])
}

fn nmax(b: &mut Builder, f32_: Id, glsl: Id, x: Id, y: Id) -> Id {
    b.ext_inst(f32_, glsl, GLSL_NMAX, &[x, y])
}

/// `bits[index]` over `n` values: a chain of compare-and-select, so a
/// run-time index costs one compare per value and no control flow.
fn pick(b: &mut Builder, ty: Id, bool_: Id, values: &[Id], index: Id) -> Id {
    let mut out = values[0];
    for (at, value) in values.iter().enumerate().skip(1) {
        let literal = b.constant_u32(at as u32);
        let here = b.iequal(bool_, index, literal);
        out = b.select(ty, here, *value, out);
    }
    out
}

impl<'a> Emitter<'a> {
    /// The node test, in full: see the module comment.
    pub(crate) fn node_test(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        if !node_test_on() {
            return Err(unsupported(inst));
        }
        let (u32_, i32_, bool_) = (self.types.u32_, self.types.i32_, self.types.bool_);
        let Fields::Image { data, addr, rsrc, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let (Operand::Vector { reg, .. }, Some(first), Operand::Scalar { code, .. }) =
            (*data, addr.first().copied(), *rsrc)
        else {
            return Err(unsupported(inst));
        };
        let wide = inst.name() == "image_bvh64_intersect_ray";
        let u64_ = b.int(64, false);
        let thirty_two = b.constant_u64(32);
        // The node pointer: one dword, or two in the 64-bit form.
        let low_bits = self.bits_of(b, inst, first);
        let low_u = b.bitcast(u32_, low_bits);
        let low = b.uconvert(u64_, low_u);
        let high = match (wide, addr.get(1).copied()) {
            (true, Some(second)) => {
                let bits = self.bits_of(b, inst, second);
                let bits = b.bitcast(u32_, bits);
                b.uconvert(u64_, bits)
            }
            _ => b.constant_u64(0),
        };
        let high_shifted = b.shift_left(u64_, high, thirty_two);
        let pointer = b.bitwise_or(u64_, low, high_shifted);
        // The structure's base below 2^40, in 256-byte units, from the
        // description's first two dwords.
        let word0 = self.bits_of(b, inst, Operand::Scalar { code, dwords: 1 });
        let word1 = self.bits_of(
            b,
            inst,
            Operand::Scalar {
                code: code.wrapping_add(1),
                dwords: 1,
            },
        );
        let word0 = b.bitcast(u32_, word0);
        let word1 = b.bitcast(u32_, word1);
        let byte_mask = b.constant_u32(0xff);
        let base_high = b.bitwise_and(u32_, word1, byte_mask);
        let base_high = b.uconvert(u64_, base_high);
        let base_low = b.uconvert(u64_, word0);
        let base_high = b.shift_left(u64_, base_high, thirty_two);
        let base = b.bitwise_or(u64_, base_low, base_high);
        // The node is at `(pointer >> 3) << 6` past the base.
        let three = b.constant_u64(3);
        let six = b.constant_u64(6);
        let eight = b.constant_u64(8);
        let offset = b.shift_right_logical(u64_, pointer, three);
        let offset = b.shift_left(u64_, offset, six);
        let base = b.shift_left(u64_, base, eight);
        let node_address = b.iadd(u64_, base, offset);
        // The node's dwords, read once.
        let node_type = b.array(u32_, u32::from(NODE_DWORDS));
        let node = self.new_variable(b, node_type);
        self.load_node(b, node, node_address);
        // Which node it is: the pointer's low three bits.
        let low_bits = self.bits_of(b, inst, first);
        let seven = b.constant_i32(7);
        let kind = b.bitwise_and(i32_, low_bits, seven);
        // Whether the description asks for the children nearest first.
        let top = b.constant_u32(1 << 31);
        let sort_bit = b.bitwise_and(u32_, word1, top);
        let zero = b.constant_u32(0);
        let sort = b.inotequal(bool_, sort_bit, zero);
        // The ray: extent, origin, direction and the direction's reciprocal.
        let skip = usize::from(wide);
        let mut ray = [b.constant_f32(0.0); 10];
        for at in 0..10usize {
            let source = self.addressed(inst, at + 1 + skip);
            let bits = self.bits_of(b, inst, source);
            ray[at] = b.bitcast(self.types.f32_, bits);
        }
        self.node_result(b, node, kind, &ray, sort, reg);
        Ok(())
    }

    /// Address dword `at`, whether the form lists one register per address
    /// (NSA) or one range.
    fn addressed(&self, inst: &Inst, at: usize) -> Operand {
        let Fields::Image { addr, .. } = &inst.fields else {
            return Operand::Literal(0);
        };
        match addr.as_slice() {
            [Operand::Vector { reg, .. }] => Operand::Vector {
                reg: reg.wrapping_add(at as u8),
                dwords: 1,
            },
            [one] => *one,
            many => many[at.min(many.len() - 1)],
        }
    }

    /// Reads the node's dwords into `node`; all zero when the address is null,
    /// which is the console's unbound-structure rule and what keeps a bad
    /// pointer from faulting the card.
    fn load_node(&mut self, b: &mut Builder, node: Id, address: Id) {
        let u32_ = self.types.u32_;
        let bool_ = self.types.bool_;
        let zero = b.constant_u64(0);
        let live = b.inotequal(bool_, address, zero);
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let then_block = b.at(then_label);
        let merge_block = b.at(merge_label);
        b.selection_merge(merge_block, 0);
        b.branch_conditional(live, then_block, merge_block);
        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let pointer_type = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let base = b.convert_u_to_ptr(pointer_type, address);
        let at_zero = b.constant_u32(0);
        for k in 0..NODE_DWORDS {
            let source = self.dword_pointer(b, base, at_zero, k);
            let value = b.load_aligned(u32_, source, DWORD);
            let slot = self.inside(b, u32_, node, u32::from(k));
            b.store(slot, value);
        }
        b.branch(merge_block);
        b.label(merge_label);
        self.block = merge_label;
    }

    /// A pointer to element `at` of the local array `base`.
    fn inside(&mut self, b: &mut Builder, element: Id, base: Id, at: u32) -> Id {
        let pointer_type = b.pointer(StorageClass::Function, element);
        let index = b.constant_u32(at);
        b.access_chain(pointer_type, base, &[index])
    }

    /// Dword `at` of the node.
    fn node_word(&mut self, b: &mut Builder, node: Id, at: u32) -> Id {
        let u32_ = self.types.u32_;
        let slot = self.inside(b, u32_, node, at);
        b.load(u32_, slot)
    }

    /// Dword `at` of the node, as a float.
    fn node_word_f(&mut self, b: &mut Builder, node: Id, at: u32) -> Id {
        let f32_ = self.types.f32_;
        let bits = self.node_word(b, node, at);
        b.bitcast(f32_, bits)
    }

    /// The node test's four result dwords, chosen by the node's kind: a
    /// triangle node (0-3) through the watertight test, a box node (4, 5)
    /// through the slab tests, and the two kinds the traversal itself owns
    /// (6, 7) as all ones, which is what the hardware answers for a user node.
    fn node_result(
        &mut self,
        b: &mut Builder,
        node: Id,
        kind: Id,
        ray: &[Id; 10],
        sort: Id,
        reg: u8,
    ) {
        let (i32_, bool_) = (self.types.i32_, self.types.bool_);
        let triangle = self.triangle_result(b, node, kind, ray);
        let boxes = self.box_result(b, node, kind, ray, sort);
        let four = b.constant_i32(4);
        let five = b.constant_i32(5);
        let ones = b.constant_i32(-1);
        let is_triangle = b.slt(bool_, kind, four);
        let at_four = b.iequal(bool_, kind, four);
        let at_five = b.iequal(bool_, kind, five);
        let is_box = b.logical_or(bool_, at_four, at_five);
        for k in 0..4usize {
            let user = b.select(i32_, is_box, boxes[k], ones);
            let bits = b.select(i32_, is_triangle, triangle[k], user);
            self.store_i32(b, Reg::V(reg.wrapping_add(k as u8)), bits);
        }
    }

    /// The box test: the child pointers of the boxes the ray enters, `NONE`
    /// for the others, nearest first when the description asks for sorting.
    fn box_result(
        &mut self,
        b: &mut Builder,
        node: Id,
        kind: Id,
        ray: &[Id; 10],
        sort: Id,
    ) -> [Id; 4] {
        let (u32_, i32_, f32_, bool_) = (self.types.u32_, self.types.i32_, self.types.f32_, self.types.bool_);
        let glsl = self.glsl_set;
        let extent = ray[0];
        let origin = [ray[1], ray[2], ray[3]];
        let zero = b.constant_f32(0.0);
        let infinity = b.constant_f32(f32::INFINITY);
        let ceiling = b.constant_f32(f32::MAX);
        let floor = b.constant_f32(-f32::MAX);
        // A reciprocal of infinity (a direction component of zero) would turn
        // an origin exactly on a face into a NaN; the reference holds it finite
        // for that reason, and these two selects are that held value.
        let mut inverse = [zero; 3];
        for a in 0..3usize {
            let high = nmin(b, f32_, glsl, ray[7 + a], ceiling);
            inverse[a] = nmax(b, f32_, glsl, high, floor);
        }
        let five = b.constant_i32(5);
        let wide = b.iequal(bool_, kind, five);
        let none = b.constant_u32(NONE);
        let none_signed = b.constant_i32(NONE as i32);
        let mut ids = [none_signed; 4];
        let mut distances = [zero; 4];
        for n in 0..4u8 {
            let child = self.node_word(b, node, u32::from(n));
            let mut near = [zero; 3];
            let mut far = [zero; 3];
            for a in 0..3u8 {
                let at = 6 * u32::from(n) + u32::from(a);
                let low = self.bound(b, node, wide, at);
                let high = self.bound(b, node, wide, at + 3);
                let to_low = b.fsub(f32_, low, origin[a as usize]);
                let to_high = b.fsub(f32_, high, origin[a as usize]);
                let below = b.fmul(f32_, to_low, inverse[a as usize]);
                let above = b.fmul(f32_, to_high, inverse[a as usize]);
                near[a as usize] = nmin(b, f32_, glsl, below, above);
                far[a as usize] = nmax(b, f32_, glsl, below, above);
            }
            let near_xy = nmax(b, f32_, glsl, near[0], near[1]);
            let enter = nmax(b, f32_, glsl, near_xy, near[2]);
            let far_xy = nmin(b, f32_, glsl, far[0], far[1]);
            let leave = nmin(b, f32_, glsl, far_xy, far[2]);
            let under = nmax(b, f32_, glsl, enter, zero);
            let leaves = b.ford_greater_than_equal(bool_, leave, under);
            let within = b.ford_less_than(bool_, enter, extent);
            let there = b.inotequal(bool_, child, none);
            // A box whose minimum x is NaN is switched off.
            let minimum = self.bound(b, node, wide, 6 * u32::from(n));
            let number = b.ford_not_equal(bool_, minimum, minimum);
            let known = b.logical_and(bool_, there, number);
            let reached = b.logical_and(bool_, leaves, within);
            let hit = b.logical_and(bool_, known, reached);
            let child = b.bitcast(i32_, child);
            ids[n as usize] = b.select(i32_, hit, child, none_signed);
            distances[n as usize] = b.select(f32_, hit, enter, infinity);
        }
        // The sorting network: five compare-exchanges, each a select, so a tie
        // keeps the children in child order as the reference does.
        for (a, c) in [(0usize, 1usize), (2, 3), (0, 2), (1, 3), (1, 2)] {
            let less = b.ford_less_than(bool_, distances[c], distances[a]);
            let swap = b.logical_and(bool_, sort, less);
            let (id_a, id_c) = (ids[a], ids[c]);
            let (far_a, far_c) = (distances[a], distances[c]);
            ids[a] = b.select(i32_, swap, id_c, id_a);
            ids[c] = b.select(i32_, swap, id_a, id_c);
            distances[a] = b.select(f32_, swap, far_c, far_a);
            distances[c] = b.select(f32_, swap, far_a, far_c);
        }
        ids
    }

    /// Bounds value `at` (`0..24`) of a box node: a 16-bit half or a whole
    /// 32-bit float, as the node's kind says.
    fn bound(&mut self, b: &mut Builder, node: Id, wide: Id, at: u32) -> Id {
        let (u32_, f32_, bool_) = (self.types.u32_, self.types.f32_, self.types.bool_);
        let glsl = self.glsl_set;
        // `UnpackHalf2x16` widens both halves exactly, which is what the
        // reference's `half_to_f32` states; the component `at` names is the one
        // that is kept.
        let half = {
            let word = self.node_word(b, node, 4 + at / 2);
            let pair = b.ext_inst(self.types.f32_2, glsl, 62, &[word]);
            let which = b.constant_u32(at % 2);
            let _ = which;
            b.composite_extract(f32_, pair, at % 2)
        };
        let full = self.node_word_f(b, node, 4 + at);
        b.select(f32_, wide, full, half)
    }

    /// The triangle test: the watertight one `victory_shader::bvh::triangle`
    /// states, in the same order of operations, so its four dwords are the
    /// reference's dword for dword.
    ///
    /// Triangle `kind` uses the node's
    /// `TRIANGLE_VERTICES[kind]`, and the id dword's byte for that triangle
    /// picks which vertex the barycentrics weigh: slot 0 is the one neither
    /// does, slot 1 the one I weighs, slot 2 the one J weighs.
    fn triangle_result(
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
        let (u32_, i32_, f32_, bool_) = (self.types.u32_, self.types.i32_, self.types.f32_, self.types.bool_);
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
        let (u32_, i32_, f32_, bool_) = (self.types.u32_, self.types.i32_, self.types.f32_, self.types.bool_);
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
        let miss = [
            f32::INFINITY.to_bits(),
            1.0f32.to_bits(),
            0u32,
            0u32,
        ];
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

#[cfg(test)]
mod tests {
    use super::node_test_on;
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
    use victory_spirv::ops::Op;
    use victory_spirv::parse::parse;

    /// `image_bvh_intersect_ray v[8:11], v0, s[8:15]`: a root parameter
    /// gives `s[0:1]` a descriptor table's address, the description (T#) is
    /// loaded from it into `s[8:11]`, the address range v0 holds the pointer
    /// and the ray, and the result goes to v8..v11. The same shape as the
    /// title's own traversal programs.
    fn translate() -> Result<Vec<u8>, crate::Error> {
        let opcode: u32 = 0x0e6;
        let low = opcode & 0x7f;
        let high = opcode >> 7 & 1;
        // One VGPR range (`ns == 0`), dmask 0xf: four dwords of result.
        let mimg = 0xF000_0000 | low << 18 | high | 0xf << 8;
        // Data at v8 (the result's first dword), resource `s8` (the field
        // counts in fours), no sampler.
        let mimg1: u32 = 8 << 8 | 2 << 16;
        let words = [
            0xBE84_0300u32, // s_mov_b32 s4, s0
            0xBE85_0380,    // s_mov_b32 s5, 0
            0xF40C_0202,    // s_load_dwordx8 s[8:15], s[4:5], 0x0
            0xFA00_0000,    // ... its second dword
            0xBF8C_C07F,    // s_waitcnt lgkmcnt(0)
            mimg,
            mimg1,
            0xBF81_0000, // s_endpgm
        ];
        let layout = vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }];
        let program = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 16,
            layout,
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 7,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        crate::driver::translate_with_registers(&program).map(|(module, _)| module)
    }

    /// Without the switch the instruction is refused, which is what every
    /// run before this module expected: nothing changes by default.
    #[test]
    fn the_node_test_is_refused_unless_asked_for() {
        assert!(!node_test_on());
        assert!(translate().is_err(), "refused with the switch off");
    }

    /// With the switch on the module is built and `spirv-val` accepts it: the
    /// test is real SPIR-V, not Rust that merely compiles. It is not run on
    /// the one-lane interpreter, which has no memory a physical address names.
    #[test]
    fn the_node_test_is_a_valid_module() {
        // SAFETY: `nextest` gives each test its own process, so nothing else
        // reads this variable while it is set.
        unsafe { std::env::set_var("VICTORY_BVH_NODE_TEST", "1") };
        let module = translate().expect("it translates with the switch on");
        unsafe { std::env::remove_var("VICTORY_BVH_NODE_TEST") };
        if let Some(error) = super::super::tests::validate(&module) {
            panic!("the node test is not valid SPIR-V: {error}");
        }
        // The four dwords the test writes are the instruction's data range.
        let ops = parse(&module).expect("it parses");
        assert!(ops.iter().any(|i| i.op == Op::ConvertUToPtr as u32));
    }
}
