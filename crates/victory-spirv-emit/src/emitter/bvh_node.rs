//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as the arithmetic `victory_shader::bvh`
//! states: four slab tests and a sorting network for a box node, the
//! watertight ray/triangle test for a triangle node, and the same four
//! dwords out.
//!
//! Used only when the node test is not the miss `bvh.rs` describes
//! (`victory_shader::bvh_miss`: the miss is the default while we build no BVH;
//! `VICTORY_BVH_MISS=0` or the builder on selects this), and `VICTORY_BVH_NODE_TEST=0`
//! refuses it.
//!
//! # What is assumed, and why it is written down
//!
//! Which address dword holds what is not documented by the console. The
//! mapping below is the operand order the open-source Vulkan compiler uses for
//! the same instruction -- node pointer, extent, origin xyz, direction xyz, the
//! direction's reciprocal -- which is 11 dwords, exactly the count this
//! instruction takes (`gfx10::fields::names::image_addr_dwords`: 11, or 12 for
//! the 64-bit form whose pointer is two dwords).
//!
//! # Dispatch & exactness
//!
//! The node pointer's low three bits (`kind = low & 7`) decide the format up
//! front: user/instance nodes (`6, 7`) return `[-1; 4]` without computing an
//! address or reading memory; triangle (`0..=3`) and 16-bit box (`4`) nodes read
//! only 64 bytes (`16` dwords); 32-bit box (`5`) nodes read `112` bytes (`28`
//! dwords). All reads stay in SSA values (no `Function` local array), box16
//! halves unpack once per dword, and uniform `sort` branches around the sorting
//! network.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::{Block, Builder};
use victory_spirv::enums::StorageClass;
use victory_spirv::module::Id;

use super::{Emitter, unsupported};
use crate::Error;

/// Alignment of a dword access.
const DWORD: u32 = 4;
/// A child pointer that names no child.
const NONE: u32 = 0xffff_ffff;
/// `GLSL.std.450`'s `NMin` and `NMax`: `min`/`max` that answer the other
/// operand when one is NaN, which is what the console's `v_min_f32` does.
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;

/// Whether the console's node test is lowered to its real arithmetic rather
/// than refused.
///
/// **On by default.** `VICTORY_BVH_NODE_TEST=0` restores the refusal. Read every
/// time rather than cached so a test can flip it between modules.
pub(crate) fn node_test_on() -> bool {
    !std::env::var_os("VICTORY_BVH_NODE_TEST").is_some_and(|v| v == "0")
}

fn cur_block(b: &mut Builder, fallback: Id) -> Block {
    let label = b.current_label().unwrap_or(fallback);
    b.at(label)
}

fn nmin(b: &mut Builder, f32_: Id, glsl: Id, x: Id, y: Id) -> Id {
    b.ext_inst(f32_, glsl, GLSL_NMIN, &[x, y])
}

fn nmax(b: &mut Builder, f32_: Id, glsl: Id, x: Id, y: Id) -> Id {
    b.ext_inst(f32_, glsl, GLSL_NMAX, &[x, y])
}

impl<'a> Emitter<'a> {
    /// The node test, in full: see the module comment.
    pub(crate) fn node_test(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        if !node_test_on() {
            return Err(unsupported(inst));
        }
        let (u32_, i32_, f32_, bool_) = (self.types.u32_, self.types.i32_, self.types.f32_, self.types.bool_);
        let Fields::Image { data, addr, rsrc, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        let (Operand::Vector { reg, .. }, Some(first), Operand::Scalar { code, .. }) =
            (*data, addr.first().copied(), *rsrc)
        else {
            return Err(unsupported(inst));
        };
        let wide = inst.name() == "image_bvh64_intersect_ray";
        // Read all register/descriptor inputs in the entry block so `ssa_cache`
        // dominance holds across internal branches.
        let low_bits = self.bits_of(b, inst, first);
        let low_u = b.bitcast(u32_, low_bits);
        let high_u = wide.then(|| {
            let second = self.addressed(inst, 1);
            let bits = self.bits_of(b, inst, second);
            b.bitcast(u32_, bits)
        });
        let scalar = |d: u8| Operand::Scalar { code: code.wrapping_add(d), dwords: 1 };
        let word0_bits = self.bits_of(b, inst, scalar(0));
        let word0 = b.bitcast(u32_, word0_bits);
        let word1_bits = self.bits_of(b, inst, scalar(1));
        let word1 = b.bitcast(u32_, word1_bits);
        let skip = usize::from(wide);
        let ray: [Id; 10] = std::array::from_fn(|at| {
            let src = self.addressed(inst, at + 1 + skip);
            let bits = self.bits_of(b, inst, src);
            b.bitcast(f32_, bits)
        });
        let seven = b.constant_u32(7);
        let kind = b.bitwise_and(u32_, low_u, seven);
        let six_u = b.constant_u32(6);
        let is_user = b.uge(bool_, kind, six_u);
        let entry_block = cur_block(b, self.block);
        let non_user_label = b.reserve_label().label;
        let done_label = b.reserve_label().label;
        let (non_user_block, done_block) = (b.at(non_user_label), b.at(done_label));
        b.selection_merge(done_block, 0);
        b.branch_conditional(is_user, done_block, non_user_block);

        b.label(non_user_label);
        self.block = non_user_label;
        let node_address = self.node_byte_address(b, word0, word1, low_u, high_u);
        let min_addr = b.constant_u64(super::memory_guard::MIN_DEVICE_ADDRESS);
        let live = b.uge(bool_, node_address, min_addr);
        let four_u = b.constant_u32(4);
        let is_box = b.uge(bool_, kind, four_u);
        let tri_label = b.reserve_label().label;
        let box_label = b.reserve_label().label;
        let non_user_merge_label = b.reserve_label().label;
        let (tri_block, box_block, non_user_merge_block) =
            (b.at(tri_label), b.at(box_label), b.at(non_user_merge_label));
        b.selection_merge(non_user_merge_block, 0);
        b.branch_conditional(is_box, box_block, tri_block);

        b.label(tri_label);
        self.block = tri_label;
        let ok_tri = self.emit_guard_check(b, node_address, live, 16 * u64::from(DWORD));
        let tri_chk_end = cur_block(b, self.block);
        let tri_work_label = b.reserve_label().label;
        let tri_merge_label = b.reserve_label().label;
        let (tri_work_block, tri_merge_block) = (b.at(tri_work_label), b.at(tri_merge_label));
        b.selection_merge(tri_merge_block, 0);
        b.branch_conditional(ok_tri, tri_work_block, tri_merge_block);
        b.label(tri_work_label);
        self.block = tri_work_label;
        let tri_words: [Id; 16] = self.bvh_load_dwords(b, node_address);
        let tri_vals = self.triangle_result(
            b, &tri_words, kind,
            [ray[1], ray[2], ray[3]], [ray[4], ray[5], ray[6]], [ray[7], ray[8], ray[9]],
        );
        let tri_work_end = cur_block(b, self.block);
        b.branch(tri_merge_block);
        b.label(tri_merge_label);
        self.block = tri_merge_label;
        let miss_tri = [f32::INFINITY.to_bits() as i32, 1.0f32.to_bits() as i32, 0, 0];
        let tri_out: [Id; 4] = std::array::from_fn(|k| {
            let m = b.constant_i32(miss_tri[k]);
            b.phi(i32_, &[(tri_vals[k], tri_work_end), (m, tri_chk_end)])
        });
        b.branch(non_user_merge_block);

        b.label(box_label);
        self.block = box_label;
        let top = b.constant_u32(1 << 31);
        let sort_bit = b.bitwise_and(u32_, word1, top);
        let zero_u = b.constant_u32(0);
        let sort = b.inotequal(bool_, sort_bit, zero_u);
        let box_out = self.box_node_result(b, node_address, live, kind, &ray, sort);
        let box_end = cur_block(b, self.block);
        b.branch(non_user_merge_block);

        b.label(non_user_merge_label);
        self.block = non_user_merge_label;
        let non_user_out: [Id; 4] =
            std::array::from_fn(|k| b.phi(i32_, &[(tri_out[k], tri_merge_block), (box_out[k], box_end)]));
        b.branch(done_block);

        b.label(done_label);
        self.block = done_label;
        let ones = b.constant_i32(-1);
        let final_out: [Id; 4] =
            std::array::from_fn(|k| b.phi(i32_, &[(ones, entry_block), (non_user_out[k], non_user_merge_block)]));
        for (k, value) in final_out.into_iter().enumerate() {
            self.store_i32(b, Reg::V(reg.wrapping_add(k as u8)), value);
        }
        Ok(())
    }

    /// The node byte address `((word1 & 0xff) << 32 | word0) << 8 + ((pointer >> 3) << 6)`.
    fn node_byte_address(
        &mut self,
        b: &mut Builder,
        word0: Id,
        word1: Id,
        low_u: Id,
        high_u: Option<Id>,
    ) -> Id {
        let u32_ = self.types.u32_;
        let u64_ = b.int(64, false);
        let thirty_two = b.constant_u64(32);
        let byte_mask = b.constant_u32(0xff);
        let base_high = b.bitwise_and(u32_, word1, byte_mask);
        let base_high = b.uconvert(u64_, base_high);
        let base_low = b.uconvert(u64_, word0);
        let base_high = b.shift_left(u64_, base_high, thirty_two);
        let base = b.bitwise_or(u64_, base_low, base_high);
        let eight = b.constant_u64(8);
        let base = b.shift_left(u64_, base, eight);
        let six = b.constant_u64(6);
        let offset = match high_u {
            Some(hi) => {
                let low = b.uconvert(u64_, low_u);
                let high = b.uconvert(u64_, hi);
                let high = b.shift_left(u64_, high, thirty_two);
                let ptr = b.bitwise_or(u64_, low, high);
                let three = b.constant_u64(3);
                let shifted = b.shift_right_logical(u64_, ptr, three);
                b.shift_left(u64_, shifted, six)
            }
            None => {
                let three_u = b.constant_u32(3);
                let shifted = b.shift_right_logical(u32_, low_u, three_u);
                let shifted = b.uconvert(u64_, shifted);
                b.shift_left(u64_, shifted, six)
            }
        };
        b.iadd(u64_, base, offset)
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

    /// `live && ptr_check_admits(..., span)`, skipping the guard scan on null pointers.
    fn emit_guard_check(&mut self, b: &mut Builder, address: Id, live: Id, span: u64) -> Id {
        let Some(check) = self.ptr_check else {
            return live;
        };
        let bool_ = self.types.bool_;
        let false_id = b.constant_bool(false);
        let at_zero = b.constant_u32(0);
        let entry_block = cur_block(b, self.block);
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (then_block, merge_block) = (b.at(then_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(live, then_block, merge_block);
        b.label(then_label);
        self.block = then_label;
        let inside = self.ptr_check_admits(b, check, address, at_zero, span);
        let then_end = cur_block(b, self.block);
        b.branch(merge_block);
        b.label(merge_label);
        self.block = merge_label;
        b.phi(bool_, &[(inside, then_end), (false_id, entry_block)])
    }

    /// Loads `N` consecutive 4-byte-aligned dwords from physical `address`.
    fn bvh_load_dwords<const N: usize>(&mut self, b: &mut Builder, address: Id) -> [Id; N] {
        let u32_ = self.types.u32_;
        let at_zero = b.constant_u32(0);
        let array = self.physical_array(b);
        let pointer_type = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let base = self.direct_ptr(b, pointer_type, address);
        std::array::from_fn(|k| {
            let source = self.dword_pointer(b, base, at_zero, k as u8);
            b.load_aligned(u32_, source, DWORD)
        })
    }

    /// Loads and decodes a box node's 4 child pointers and 24 float bounds, or
    /// zeros when the guard refuses the access.
    fn load_box_dwords(
        &mut self,
        b: &mut Builder,
        address: Id,
        live: Id,
        wide: bool,
    ) -> ([Id; 4], [Id; 24]) {
        let (u32_, f32_) = (self.types.u32_, self.types.f32_);
        let span = if wide { 28 } else { 16 } * u64::from(DWORD);
        let ok = self.emit_guard_check(b, address, live, span);
        let chk_end = cur_block(b, self.block);
        let load_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let (load_block, merge_block) = (b.at(load_label), b.at(merge_label));
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, load_block, merge_block);

        b.label(load_label);
        self.block = load_label;
        let (loaded_children, loaded_bounds): ([Id; 4], [Id; 24]) = if wide {
            let w: [Id; 28] = self.bvh_load_dwords(b, address);
            ([w[0], w[1], w[2], w[3]], std::array::from_fn(|k| b.bitcast(f32_, w[4 + k])))
        } else {
            let w: [Id; 16] = self.bvh_load_dwords(b, address);
            let glsl = self.glsl_set;
            let pairs: [Id; 12] = std::array::from_fn(|k| b.ext_inst(self.types.f32_2, glsl, 62, &[w[4 + k]]));
            let bounds = std::array::from_fn(|k| b.composite_extract(f32_, pairs[k / 2], (k % 2) as u32));
            ([w[0], w[1], w[2], w[3]], bounds)
        };
        let load_end = cur_block(b, self.block);
        b.branch(merge_block);

        b.label(merge_label);
        self.block = merge_label;
        let (zero_u, zero_f) = (b.constant_u32(0), b.constant_f32(0.0));
        let children = std::array::from_fn(|n| b.phi(u32_, &[(loaded_children[n], load_end), (zero_u, chk_end)]));
        let bounds = std::array::from_fn(|k| b.phi(f32_, &[(loaded_bounds[k], load_end), (zero_f, chk_end)]));
        (children, bounds)
    }

    /// The box test: the child pointers of the boxes the ray enters, `NONE`
    /// for the others, nearest first when the description asks for sorting.
    fn box_node_result(
        &mut self,
        b: &mut Builder,
        address: Id,
        live: Id,
        kind: Id,
        ray: &[Id; 10],
        sort: Id,
    ) -> [Id; 4] {
        let (u32_, i32_, f32_, bool_) = (self.types.u32_, self.types.i32_, self.types.f32_, self.types.bool_);
        let five = b.constant_u32(5);
        let wide = b.iequal(bool_, kind, five);
        let box32_label = b.reserve_label().label;
        let box16_label = b.reserve_label().label;
        let slab_label = b.reserve_label().label;
        let (box32_block, box16_block, slab_block) = (b.at(box32_label), b.at(box16_label), b.at(slab_label));
        b.selection_merge(slab_block, 0);
        b.branch_conditional(wide, box32_block, box16_block);

        b.label(box32_label);
        self.block = box32_label;
        let (c32, b32) = self.load_box_dwords(b, address, live, true);
        let box32_end = cur_block(b, self.block);
        b.branch(slab_block);

        b.label(box16_label);
        self.block = box16_label;
        let (c16, b16) = self.load_box_dwords(b, address, live, false);
        let box16_end = cur_block(b, self.block);
        b.branch(slab_block);

        b.label(slab_label);
        self.block = slab_label;
        let children: [Id; 4] = std::array::from_fn(|n| b.phi(u32_, &[(c32[n], box32_end), (c16[n], box16_end)]));
        let bounds: [Id; 24] = std::array::from_fn(|k| b.phi(f32_, &[(b32[k], box32_end), (b16[k], box16_end)]));

        let glsl = self.glsl_set;
        let extent = ray[0];
        let origin = [ray[1], ray[2], ray[3]];
        let zero = b.constant_f32(0.0);
        let infinity = b.constant_f32(f32::INFINITY);
        let ceiling = b.constant_f32(f32::MAX);
        let floor = b.constant_f32(-f32::MAX);
        // Clamp infinite reciprocals to +/-f32::MAX so `0 * inf` on a face is 0, not NaN.
        let inverse: [Id; 3] = std::array::from_fn(|a| {
            let high = nmin(b, f32_, glsl, ray[7 + a], ceiling);
            nmax(b, f32_, glsl, high, floor)
        });
        let none = b.constant_u32(NONE);
        let none_signed = b.constant_i32(NONE as i32);
        let mut ids = [none_signed; 4];
        let mut distances = [zero; 4];
        for n in 0..4usize {
            let child = children[n];
            let mut near = [zero; 3];
            let mut far = [zero; 3];
            for a in 0..3usize {
                let at = 6 * n + a;
                let to_low = b.fsub(f32_, bounds[at], origin[a]);
                let to_high = b.fsub(f32_, bounds[at + 3], origin[a]);
                let below = b.fmul(f32_, to_low, inverse[a]);
                let above = b.fmul(f32_, to_high, inverse[a]);
                near[a] = nmin(b, f32_, glsl, below, above);
                far[a] = nmax(b, f32_, glsl, below, above);
            }
            let near_xy = nmax(b, f32_, glsl, near[0], near[1]);
            let enter = nmax(b, f32_, glsl, near_xy, near[2]);
            let far_xy = nmin(b, f32_, glsl, far[0], far[1]);
            let leave = nmin(b, f32_, glsl, far_xy, far[2]);
            let under = nmax(b, f32_, glsl, enter, zero);
            let leaves = b.ford_greater_than_equal(bool_, leave, under);
            let within = b.ford_less_than(bool_, enter, extent);
            let there = b.inotequal(bool_, child, none);
            let minimum = bounds[6 * n];
            let number = b.ford_equal(bool_, minimum, minimum);
            let known = b.logical_and(bool_, there, number);
            let reached = b.logical_and(bool_, leaves, within);
            let hit = b.logical_and(bool_, known, reached);
            let child = b.bitcast(i32_, child);
            ids[n] = b.select(i32_, hit, child, none_signed);
            distances[n] = b.select(f32_, hit, enter, infinity);
        }
        let unsorted = ids;
        let slab_end = cur_block(b, self.block);
        let sort_label = b.reserve_label().label;
        let done_label = b.reserve_label().label;
        let (sort_block, done_block) = (b.at(sort_label), b.at(done_label));
        b.selection_merge(done_block, 0);
        b.branch_conditional(sort, sort_block, done_block);

        b.label(sort_label);
        self.block = sort_label;
        for (a, c) in [(0usize, 1usize), (2, 3), (0, 2), (1, 3)] {
            let less = b.ford_less_than(bool_, distances[c], distances[a]);
            let (id_a, id_c) = (ids[a], ids[c]);
            let (far_a, far_c) = (distances[a], distances[c]);
            ids[a] = b.select(i32_, less, id_c, id_a);
            ids[c] = b.select(i32_, less, id_a, id_c);
            distances[a] = b.select(f32_, less, far_c, far_a);
            distances[c] = b.select(f32_, less, far_a, far_c);
        }
        // Stage 5 `(1, 2)`: `distances[1]` and `distances[2]` are dead afterwards.
        let less = b.ford_less_than(bool_, distances[2], distances[1]);
        let (id_a, id_c) = (ids[1], ids[2]);
        ids[1] = b.select(i32_, less, id_c, id_a);
        ids[2] = b.select(i32_, less, id_a, id_c);
        let sort_end = cur_block(b, self.block);
        b.branch(done_block);

        b.label(done_label);
        self.block = done_label;
        std::array::from_fn(|k| b.phi(i32_, &[(ids[k], sort_end), (unsorted[k], slab_end)]))
    }
}

#[cfg(test)]
mod tests {
    use super::node_test_on;
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
    use victory_spirv::enums::StorageClass;
    use victory_spirv::ops::Op;
    use victory_spirv::parse::parse;

    fn translate_opcode(opcode: u32) -> Result<Vec<u8>, crate::Error> {
        let low = opcode & 0x7f;
        let high = opcode >> 7 & 1;
        let mimg = 0xF000_0000 | low << 18 | high | 0xf << 8;
        let mimg1: u32 = 8 << 8 | 2 << 16;
        let words = [
            0xBE84_0300u32, // s_mov_b32 s4, s0
            0xBE85_0380,    // s_mov_b32 s5, 0
            0xF40C_0202,    // s_load_dwordx8 s[8:15], s[4:5], 0x0
            0xFA00_0000,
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
            float_mode: None,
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

    fn translate() -> Result<Vec<u8>, crate::Error> {
        translate_opcode(0x0e6)
    }

    fn with_miss<T>(val: Option<&str>, body: impl FnOnce() -> T) -> T {
        let before = std::env::var_os("VICTORY_BVH_MISS");
        // SAFETY: tests isolate env changes or run under nextest.
        unsafe {
            match val {
                Some(v) => std::env::set_var("VICTORY_BVH_MISS", v),
                None => std::env::remove_var("VICTORY_BVH_MISS"),
            }
        }
        let out = body();
        unsafe {
            match before {
                Some(v) => std::env::set_var("VICTORY_BVH_MISS", v),
                None => std::env::remove_var("VICTORY_BVH_MISS"),
            }
        }
        out
    }

    fn translate_node_test() -> Result<Vec<u8>, crate::Error> {
        with_miss(Some("0"), translate)
    }

    fn reads_a_node(module: &[u8]) -> bool {
        parse(module)
            .expect("it parses")
            .iter()
            .any(|i| i.op == Op::ExtInst as u32 && i.operands.get(3) == Some(&super::GLSL_NMIN))
    }

    #[test]
    fn the_node_test_is_refused_when_switched_off() {
        assert!(node_test_on(), "on by default");
        let before_nt = std::env::var_os("VICTORY_BVH_NODE_TEST");
        // SAFETY: nextest isolates each test in its own process.
        unsafe { std::env::set_var("VICTORY_BVH_NODE_TEST", "0") };
        let refused = translate_node_test().is_err();
        let missed = with_miss(None, translate);
        unsafe {
            match before_nt {
                Some(v) => std::env::set_var("VICTORY_BVH_NODE_TEST", v),
                None => std::env::remove_var("VICTORY_BVH_NODE_TEST"),
            }
        }
        assert!(refused, "refused with VICTORY_BVH_NODE_TEST=0 VICTORY_BVH_MISS=0");
        assert!(missed.is_ok(), "the default miss needs no node test");
    }

    #[test]
    fn the_default_is_the_miss_while_no_bvh_is_built() {
        // SAFETY: nextest gives each test its own process.
        unsafe {
            std::env::remove_var("VICTORY_BVH_MISS");
            std::env::remove_var("VICTORY_BVH_BUILDER");
            std::env::remove_var("VICTORY_BINARY_SHADERS");
        }
        let default = translate().expect("the miss translates");
        assert!(!reads_a_node(&default), "the default miss reads no node");
        if let Some(error) = super::super::tests::validate(&default) {
            panic!("the miss is not valid SPIR-V: {error}");
        }
        unsafe { std::env::set_var("VICTORY_BVH_BUILDER", "1") };
        let built = translate().expect("the node test translates");
        unsafe { std::env::remove_var("VICTORY_BVH_BUILDER") };
        assert!(reads_a_node(&built), "with the builder on the node is read");
        with_miss(Some("1"), || assert!(!reads_a_node(&translate().unwrap()), "=1 is the miss"));
        with_miss(Some("0"), || assert!(reads_a_node(&translate().unwrap()), "=0 is the node test"));
    }

    #[test]
    fn both_32_and_64_bit_node_tests_validate_without_local_node_array() {
        for opcode in [0x0e6u32, 0x0e7u32] {
            let module = with_miss(Some("0"), || translate_opcode(opcode)).expect("translates");
            if let Some(error) = super::super::tests::validate(&module) {
                panic!("opcode {opcode:#x} invalid SPIR-V: {error}");
            }
            let ops = parse(&module).expect("it parses");
            assert!(ops.iter().any(|i| i.op == Op::ConvertUToPtr as u32));
            let has_array_var = ops.iter().any(|i| {
                if i.op != Op::Variable as u32 || i.operands.get(2) != Some(&(StorageClass::Function as u32)) {
                    return false;
                }
                let ptr_ty = i.operands[0];
                let pointee = ops.iter().find(|p| p.op == Op::TypePointer as u32 && p.operands[0] == ptr_ty).map(|p| p.operands[2]);
                pointee.is_some_and(|ty| ops.iter().any(|a| a.op == Op::TypeArray as u32 && a.operands[0] == ty))
            });
            assert!(!has_array_var, "node dwords stay in SSA values, not a local array");
            let unpacks = ops
                .iter()
                .filter(|i| i.op == Op::ExtInst as u32 && i.operands.get(3) == Some(&62))
                .count();
            assert_eq!(unpacks, 12, "box16 unpacks its 12 bound dwords once");
        }
    }
}
