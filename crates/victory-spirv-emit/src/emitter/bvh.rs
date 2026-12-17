//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as a ray that misses: **the default whenever we build no BVH**
//! (`victory_shader::bvh_miss`: the builder's programs are off unless `VICTORY_BVH_BUILDER=1` or
//! `VICTORY_BINARY_SHADERS=1`; `VICTORY_BVH_MISS=1` forces the miss, `=0` the real test).
//!
//! The title does not use a ray-tracing API: 64 compute programs (shadow
//! masks, indirect light, probes) walk the console's own BVH and call this
//! one instruction per node (`docs/decisions/0008-ray-tracing.md`). Without the miss the
//! instruction is the real test (`bvh_node.rs`) or refused. With it, the result is what the node
//! test returns when nothing is entered, so every traversal ends at its first
//! node and the program shades "nothing hit": it translates and runs, and
//! its picture is the title's own no-hit light (the same stand-in that
//! `VICTORY_AMBIENT` improves on).
//!
//! The result depends on the node's kind, the low three bits of the pointer
//! in the first address register: a triangle node (0..=3) returns
//! `(+inf, 1, 0, 0)`, any other (box) node returns `0xffff_ffff` in all four
//! dwords, "no child entered". [`miss`] states that and is checked against
//! the reference test in `victory_shader::bvh`.

use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_spirv::builder::Builder;

use super::Emitter;
use super::body::unsupported;
use crate::Error;

/// Whether the node test is translated as a miss (`victory_shader::bvh_miss::miss`).
pub(crate) fn miss_on() -> bool {
    victory_shader::bvh_miss::miss()
}

/// Whether `name` is one of the two node-test instructions.
pub(crate) fn is_node_test(name: &str) -> bool {
    matches!(
        name,
        "image_bvh_intersect_ray" | "image_bvh64_intersect_ray"
    )
}

/// The four result dwords of a node test that enters nothing, for the node
/// pointer's low three bits.
pub(crate) fn miss(kind: u32) -> [u32; 4] {
    if kind < 4 {
        [f32::INFINITY.to_bits(), 1.0f32.to_bits(), 0, 0]
    } else {
        [u32::MAX; 4]
    }
}

impl<'a> Emitter<'a> {
    /// A node test that misses: see the module comment.
    pub(crate) fn image_bvh(&mut self, b: &mut Builder, inst: &Inst) -> Result<(), Error> {
        let Fields::Image { data, addr, .. } = &inst.fields else {
            return Err(unsupported(inst));
        };
        if !miss_on() {
            return Err(unsupported(inst));
        }
        let (Operand::Vector { reg, .. }, Some(pointer)) = (*data, addr.first().copied()) else {
            return Err(unsupported(inst));
        };
        let bits = self.bits_of(b, inst, pointer);
        let four = b.constant_i32(4);
        let masked = b.bitwise_and(self.types.i32_, bits, four);
        let zero = b.constant_i32(0);
        let triangle = b.iequal(self.types.bool_, masked, zero);
        let (tri, boxed) = (miss(0), miss(4));
        let (c_tri0, c_box0) = (b.constant_i32(tri[0] as i32), b.constant_i32(boxed[0] as i32));
        let (c_tri1, c_box1) = (b.constant_i32(tri[1] as i32), b.constant_i32(boxed[1] as i32));
        let (c_tri2, c_box2) = (b.constant_i32(tri[2] as i32), b.constant_i32(boxed[2] as i32));
        let w0 = b.select(self.types.i32_, triangle, c_tri0, c_box0);
        let w1 = b.select(self.types.i32_, triangle, c_tri1, c_box1);
        let w23 = b.select(self.types.i32_, triangle, c_tri2, c_box2);
        for (k, value) in [w0, w1, w23, w23].into_iter().enumerate() {
            self.store_i32(b, Reg::V(reg.wrapping_add(k as u8)), value);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::bvh;
    use victory_spirv::ops::Op;
    use victory_spirv::parse::parse;

    /// The miss the emitter writes is the reference test's, for an empty box
    /// node and for a triangle the ray cannot reach.
    #[test]
    fn the_miss_is_what_the_reference_returns() {
        let ray = bvh::Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0);
        let empty_box = [u32::MAX; 28];
        assert_eq!(bvh::intersect(&empty_box, 4, &ray, true), miss(4));
        let behind: [[f32; 3]; 3] = [[-1.0, -1.0, -5.0], [1.0, -1.0, -5.0], [0.0, 1.0, -5.0]];
        let mut words = [0u32; 28];
        for (i, v) in behind.iter().flatten().enumerate() {
            words[i] = v.to_bits();
        }
        let got = bvh::intersect(&words, 0, &ray, true);
        assert_eq!(got, miss(0), "{got:x?}");
    }

    #[test]
    fn only_the_two_node_tests_are_node_tests() {
        assert!(is_node_test("image_bvh_intersect_ray"));
        assert!(is_node_test("image_bvh64_intersect_ray"));
        assert!(!is_node_test("image_sample_l"));
    }

    #[test]
    fn miss_emits_three_selects_not_four() {
        use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
        let mimg = 0xF000_0000u32 | (0x0e6 & 0x7f) << 18 | (0x0e6 >> 7 & 1) | 0xf << 8;
        let mimg1 = 8u32 << 8 | 2 << 16;
        let words = [mimg, mimg1, 0xBF81_0000u32];
        let program = NativeProgram {
            float_mode: None,
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 16,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 7,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let before = std::env::var_os("VICTORY_BVH_MISS");
        // SAFETY: nextest isolates each test in its own process.
        unsafe { std::env::set_var("VICTORY_BVH_MISS", "1") };
        let res = crate::driver::translate_with_registers(&program);
        unsafe {
            match before {
                Some(v) => std::env::set_var("VICTORY_BVH_MISS", v),
                None => std::env::remove_var("VICTORY_BVH_MISS"),
            }
        }
        let (module, _) = res.expect("miss translates");
        if let Some(error) = super::super::tests::validate(&module) {
            panic!("the miss is not valid SPIR-V: {error}");
        }
        let ops = parse(&module).expect("valid SPIR-V");
        let selects = ops.iter().filter(|i| i.op == Op::Select as u32).count();
        assert_eq!(selects, 3, "words 2 and 3 share one OpSelect");
    }
}
