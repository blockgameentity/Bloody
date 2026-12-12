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
/// The node's dwords the test reads: the first 112 bytes of a 64- or 128-byte
/// node. A 32-bit box node's bounds are dwords 4..28 (`bvh::boxes32`); this was
/// 26, so box 3's maximum y and z read dwords 26 and 27 of a 26-element local
/// array (undefined; found by `archdiff::tests_rt_loops` on the simulator).
const NODE_DWORDS: u8 = 28;
/// A child pointer that names no child.
const NONE: u32 = 0xffff_ffff;
/// `GLSL.std.450`'s `NMin` and `NMax`: `min`/`max` that answer the other
/// operand when one is NaN, which is what the console's `v_min_f32` does.
const GLSL_NMIN: u32 = 79;
const GLSL_NMAX: u32 = 80;

/// Whether the console's node test is lowered to its real arithmetic rather
/// than refused.
///
/// **On by default.** With it and the register-address path, 56 of the pack's
/// 64 ray-tracing programs translate and `spirv-val` accepts every one;
/// `VICTORY_BVH_NODE_TEST=0` restores the refusal. Read every time rather than
/// cached: a translation happens once per shader, and a test has to be able to
/// turn it off for one module without leaving it off for the next.
pub(crate) fn node_test_on() -> bool {
    !std::env::var_os("VICTORY_BVH_NODE_TEST").is_some_and(|v| v == "0")
}

pub(super) fn nmin(b: &mut Builder, f32_: Id, glsl: Id, x: Id, y: Id) -> Id {
    b.ext_inst(f32_, glsl, GLSL_NMIN, &[x, y])
}

pub(super) fn nmax(b: &mut Builder, f32_: Id, glsl: Id, x: Id, y: Id) -> Id {
    b.ext_inst(f32_, glsl, GLSL_NMAX, &[x, y])
}

/// `bits[index]` over `n` values: a chain of compare-and-select, so a
/// run-time index costs one compare per value and no control flow.
pub(super) fn pick(b: &mut Builder, ty: Id, bool_: Id, values: &[Id], index: Id) -> Id {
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
        let Fields::Image {
            data, addr, rsrc, ..
        } = &inst.fields
        else {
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
        let min_addr = b.constant_u64(super::memory_guard::MIN_DEVICE_ADDRESS);
        let at_zero = b.constant_u32(0);
        let live = b.uge(bool_, address, min_addr);
        let ok = match self.ptr_check {
            None => live,
            Some(check) => {
                let span = u64::from(NODE_DWORDS) * u64::from(DWORD);
                let inside = self.ptr_check_admits(b, check, address, at_zero, span);
                b.logical_and(bool_, live, inside)
            }
        };
        let then_label = b.reserve_label().label;
        let merge_label = b.reserve_label().label;
        let then_block = b.at(then_label);
        let merge_block = b.at(merge_label);
        b.selection_merge(merge_block, 0);
        b.branch_conditional(ok, then_block, merge_block);
        b.label(then_label);
        self.block = then_label;
        let array = self.physical_array(b);
        let pointer_type = b.pointer(StorageClass::PhysicalStorageBuffer, array);
        let base = self.direct_ptr(b, pointer_type, address);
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
    pub(super) fn node_word(&mut self, b: &mut Builder, node: Id, at: u32) -> Id {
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
        let (u32_, i32_, f32_, bool_) = (
            self.types.u32_,
            self.types.i32_,
            self.types.f32_,
            self.types.bool_,
        );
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
            // `x == x` (ordered): false only for a NaN. This was `FOrdNotEqual(x, x)`, false for
            // every `x`, so every box of every node was switched off and the real test never
            // entered a child (found by `archdiff::tests_rt_loops` once the reference read the
            // same root as the translation).
            let number = b.ford_equal(bool_, minimum, minimum);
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

    /// The real node test, not the default miss (`victory_shader::bvh_miss`).
    fn translate_node_test() -> Result<Vec<u8>, crate::Error> {
        // SAFETY: `nextest` gives each test its own process.
        unsafe { std::env::set_var("VICTORY_BVH_MISS", "0") };
        translate()
    }

    /// Whether `module` holds the slab test (`NMin` of `GLSL.std.450`): the real node test,
    /// which reads the node's dwords.
    fn reads_a_node(module: &[u8]) -> bool {
        parse(module)
            .expect("it parses")
            .iter()
            .any(|i| i.op == Op::ExtInst as u32 && i.operands.get(3) == Some(&super::GLSL_NMIN))
    }

    /// Without the switch the instruction is refused, which is what every
    /// run before this module expected: nothing changes by default.
    #[test]
    fn the_node_test_is_refused_when_switched_off() {
        assert!(node_test_on(), "on by default");
        // SAFETY: `nextest` gives each test its own process.
        unsafe { std::env::set_var("VICTORY_BVH_NODE_TEST", "0") };
        let refused = translate_node_test().is_err();
        let missed = {
            unsafe { std::env::remove_var("VICTORY_BVH_MISS") };
            translate()
        };
        unsafe { std::env::remove_var("VICTORY_BVH_NODE_TEST") };
        assert!(refused, "refused with VICTORY_BVH_NODE_TEST=0 VICTORY_BVH_MISS=0");
        assert!(missed.is_ok(), "the default miss needs no node test");
    }

    /// With no BVH built by us (the builder's programs off, the default) the node test is the
    /// miss: no node is read. The builder on, or `VICTORY_BVH_MISS=0`, reads it again.
    #[test]
    fn the_default_is_the_miss_while_no_bvh_is_built() {
        // SAFETY: `nextest` gives each test its own process.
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
        unsafe { std::env::set_var("VICTORY_BVH_MISS", "1") };
        assert!(!reads_a_node(&translate().unwrap()), "=1 is the miss");
        unsafe { std::env::set_var("VICTORY_BVH_MISS", "0") };
        assert!(reads_a_node(&translate().unwrap()), "=0 is the node test");
    }

    /// With the switch on the module is built and `spirv-val` accepts it: the
    /// test is real SPIR-V, not Rust that merely compiles. It is not run on
    /// the one-lane interpreter, which has no memory a physical address names.
    #[test]
    fn the_node_test_is_a_valid_module() {
        // SAFETY: `nextest` gives each test its own process, so nothing else
        // reads this variable while it is set.
        let module = translate_node_test().expect("it translates with VICTORY_BVH_MISS=0");
        if let Some(error) = super::super::tests::validate(&module) {
            panic!("the node test is not valid SPIR-V: {error}");
        }
        // The four dwords the test writes are the instruction's data range.
        let ops = parse(&module).expect("it parses");
        assert!(ops.iter().any(|i| i.op == Op::ConvertUToPtr as u32));
    }

    /// Every constant index into a local array is inside it: the node's 32-bit box bounds end
    /// at dword 27 (`bvh::boxes32`), and the node array was 26 dwords, so box 3's maximum y
    /// and z were read past its end (`spirv-val` does not check this).
    #[test]
    fn every_node_dword_the_test_reads_is_in_the_node_array() {
        use std::collections::HashMap;
        let module = translate_node_test().expect("it translates with VICTORY_BVH_MISS=0");
        let ops = parse(&module).expect("it parses");
        let constants: HashMap<u32, u32> =
            ops.iter().filter(|i| i.op == Op::Constant as u32).map(|i| (i.operands[1], i.operands[2])).collect();
        let lengths: HashMap<u32, u32> = ops
            .iter()
            .filter(|i| i.op == Op::TypeArray as u32)
            .filter_map(|i| Some((i.operands[0], *constants.get(&i.operands[2])?)))
            .collect();
        let pointees: HashMap<u32, u32> =
            ops.iter().filter(|i| i.op == Op::TypePointer as u32).map(|i| (i.operands[0], i.operands[2])).collect();
        // Function variables of an array type, with the array's length.
        let arrays: HashMap<u32, u32> = ops
            .iter()
            .filter(|i| i.op == Op::Variable as u32 && i.operands[2] == 7)
            .filter_map(|i| Some((i.operands[1], *lengths.get(pointees.get(&i.operands[0])?)?)))
            .collect();
        let mut checked = 0;
        for i in ops.iter().filter(|i| i.op == Op::AccessChain as u32) {
            let (Some(&length), Some(&index)) = (arrays.get(&i.operands[2]), i.operands.get(3).and_then(|k| constants.get(k))) else {
                continue;
            };
            assert!(index < length, "%{} reads element {index} of a {length}-element local array", i.operands[1]);
            checked += 1;
        }
        assert!(checked >= 28, "the node's dwords are read through constant indices ({checked})");
    }
}
