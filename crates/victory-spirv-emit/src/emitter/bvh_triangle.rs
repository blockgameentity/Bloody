//! The node test's triangle half: the watertight ray/triangle test, and the
//! node vertices it is asked about.
//!
//! Split from `bvh_node.rs` for the line cap. `bvh_node.rs` loads the 16
//! triangle-node dwords into SSA values and dispatches here for `kind < 4`.

use victory_spirv::builder::Builder;
use victory_spirv::module::Id;

use super::Emitter;

impl<'a> Emitter<'a> {
    /// The triangle test: the watertight one `victory_shader::bvh::triangle`
    /// states, in the same order of operations, so its four dwords are the
    /// reference's dword for dword.
    ///
    /// Triangle `kind` (`0..=3`) uses the node's `TRIANGLE_VERTICES[kind]`,
    /// and the id dword's byte for that triangle picks which vertex the
    /// barycentrics weigh: slot 0 is the one neither does, slot 1 the one I
    /// weighs, slot 2 the one J weighs.
    pub(super) fn triangle_result(
        &mut self,
        b: &mut Builder,
        words: &[Id; 16],
        kind: Id,
        origin: [Id; 3],
        direction: [Id; 3],
        inverse: [Id; 3],
    ) -> [Id; 4] {
        let (u32_, f32_, bool_) = (self.types.u32_, self.types.f32_, self.types.bool_);
        // `kind < 4`, so `8 * kind < 32` and a single shift gives the byte shift.
        let three_u = b.constant_u32(3);
        let shift = b.shift_left(u32_, kind, three_u);
        let id = b.shift_right_logical(u32_, words[15], shift);
        let two_u = b.constant_u32(2);
        let i = b.bitwise_and(u32_, id, three_u);
        let j_raw = b.shift_right_logical(u32_, id, two_u);
        let j = b.bitwise_and(u32_, j_raw, three_u);
        let rest = b.isub(u32_, three_u, i);
        let first = b.isub(u32_, rest, j);

        // Five node vertices (3 floats each), bitcast once from `words[0..15]`.
        let v: [[Id; 3]; 5] =
            std::array::from_fn(|n| std::array::from_fn(|c| b.bitcast(f32_, words[3 * n + c])));
        // `TRIANGLE_VERTICES`: {0, 1, 2}, {1, 3, 2}, {2, 3, 4}, {2, 4, 0}.
        let (zero_u, one_u) = (b.constant_u32(0), b.constant_u32(1));
        let k0 = b.iequal(bool_, kind, zero_u);
        let k3 = b.iequal(bool_, kind, three_u);
        let k01 = b.ult(bool_, kind, two_u);
        let slot_verts: [[Id; 3]; 3] = std::array::from_fn(|c| {
            let s0_01 = b.select(f32_, k0, v[0][c], v[1][c]);
            let s0 = b.select(f32_, k01, s0_01, v[2][c]);
            let s1_12 = b.select(f32_, k3, v[4][c], v[3][c]);
            let s1 = b.select(f32_, k0, v[1][c], s1_12);
            let s2_23 = b.select(f32_, k3, v[0][c], v[4][c]);
            let s2 = b.select(f32_, k01, v[2][c], s2_23);
            [s0, s1, s2]
        });
        let zero_f = b.constant_f32(0.0);
        let mut vertices = [zero_f; 9];
        for (n, slot) in [first, i, j].into_iter().enumerate() {
            let eq0 = b.iequal(bool_, slot, zero_u);
            let eq1 = b.iequal(bool_, slot, one_u);
            let eq2 = b.iequal(bool_, slot, two_u);
            for c in 0..3usize {
                let sv = slot_verts[c];
                let picked = b.select(f32_, eq0, sv[0], zero_f);
                let picked = b.select(f32_, eq1, sv[1], picked);
                vertices[3 * n + c] = b.select(f32_, eq2, sv[2], picked);
            }
        }
        self.triangle_arithmetic(b, origin, direction, inverse, &vertices)
    }

    /// The watertight ray/triangle test over `vertices` (x y z of each of the
    /// three), as `victory_shader::bvh::triangle` states it.
    fn triangle_arithmetic(
        &mut self,
        b: &mut Builder,
        origin: [Id; 3],
        direction: [Id; 3],
        inverse: [Id; 3],
        vertices: &[Id; 9],
    ) -> [Id; 4] {
        let (i32_, f32_, bool_) = (self.types.i32_, self.types.f32_, self.types.bool_);
        let glsl = self.glsl_set;
        let zero = b.constant_f32(0.0);
        let size: [Id; 3] = std::array::from_fn(|a| b.ext_inst(f32_, glsl, 4, &[direction[a]]));
        // Largest axis, ties toward the lower one, matching the reference `>=` chain.
        let xy = b.ford_greater_than_equal(bool_, size[0], size[1]);
        let xz = b.ford_greater_than_equal(bool_, size[0], size[2]);
        let yz = b.ford_greater_than_equal(bool_, size[1], size[2]);
        let not_xy = b.logical_not(bool_, xy);
        let is_0 = b.logical_and(bool_, xy, xz);
        let is_1 = b.logical_and(bool_, not_xy, yz);
        let pick_axis = |b: &mut Builder, a: [Id; 3]| -> Id {
            let t = b.select(f32_, is_1, a[1], a[2]);
            b.select(f32_, is_0, a[0], t)
        };
        let back = pick_axis(b, direction);
        let negative = b.ford_less_than(bool_, back, zero);
        let sz = pick_axis(b, inverse);
        let dx0 = pick_axis(b, [direction[1], direction[2], direction[0]]);
        let dy0 = pick_axis(b, [direction[2], direction[0], direction[1]]);
        let sx0 = b.fmul(f32_, dx0, sz);
        let sy0 = b.fmul(f32_, dy0, sz);
        // Shear in canonical `(kz+1, kz+2)` order, then swap `(x, y)` if `direction[kz] < 0`
        // so edge-hit `+0.0` signs match `bvh::triangle` bit-for-bit.
        let mut sheared = [zero; 9];
        for n in 0..3usize {
            let r: [Id; 3] =
                std::array::from_fn(|c| b.fsub(f32_, vertices[3 * n + c], origin[c]));
            let z = pick_axis(b, r);
            let rx0 = pick_axis(b, [r[1], r[2], r[0]]);
            let ry0 = pick_axis(b, [r[2], r[0], r[1]]);
            let sxz = b.fmul(f32_, sx0, z);
            let syz = b.fmul(f32_, sy0, z);
            let sh_u = b.fsub(f32_, rx0, sxz);
            let sh_v = b.fsub(f32_, ry0, syz);
            sheared[3 * n] = b.select(f32_, negative, sh_v, sh_u);
            sheared[3 * n + 1] = b.select(f32_, negative, sh_u, sh_v);
            sheared[3 * n + 2] = b.fmul(f32_, sz, z);
        }
        let (ax, ay, az) = (sheared[0], sheared[1], sheared[2]);
        let (bx, by, bz) = (sheared[3], sheared[4], sheared[5]);
        let (cx, cy, cz) = (sheared[6], sheared[7], sheared[8]);
        // Three edge functions; their signs decide the hit.
        let cxb_y = b.fmul(f32_, cx, by);
        let cyb_x = b.fmul(f32_, cy, bx);
        let u = b.fsub(f32_, cxb_y, cyb_x);
        let axc_y = b.fmul(f32_, ax, cy);
        let ayc_x = b.fmul(f32_, ay, cx);
        let v = b.fsub(f32_, axc_y, ayc_x);
        let bxa_y = b.fmul(f32_, bx, ay);
        let bya_x = b.fmul(f32_, by, ax);
        let w = b.fsub(f32_, bxa_y, bya_x);
        let vw = b.fadd(f32_, v, w);
        let det = b.fadd(f32_, u, vw);
        let uaz = b.fmul(f32_, u, az);
        let vbz = b.fmul(f32_, v, bz);
        let wcz = b.fmul(f32_, w, cz);
        let t0 = b.fadd(f32_, uaz, vbz);
        let t = b.fadd(f32_, t0, wcz);
        // Since `det > 0` implies at least one edge > 0, `!(behind && before) && det > 0`
        // is equivalent to `u >= 0 && v >= 0 && w >= 0 && det > 0` (exact for NaN, +/-0, Inf).
        let all_ge = |b: &mut Builder, c0: Id, c1: Id, c2: Id| -> Id {
            let p0 = b.ford_greater_than_equal(bool_, c0, zero);
            let p1 = b.ford_greater_than_equal(bool_, c1, zero);
            let p2 = b.ford_greater_than_equal(bool_, c2, zero);
            let p01 = b.logical_and(bool_, p0, p1);
            b.logical_and(bool_, p01, p2)
        };
        let all_le = |b: &mut Builder, c0: Id, c1: Id, c2: Id| -> Id {
            let n0 = b.ford_less_than_equal(bool_, c0, zero);
            let n1 = b.ford_less_than_equal(bool_, c1, zero);
            let n2 = b.ford_less_than_equal(bool_, c2, zero);
            let n01 = b.logical_and(bool_, n0, n1);
            b.logical_and(bool_, n01, n2)
        };
        let det_pos = b.ford_greater_than(bool_, det, zero);
        let t_pos = b.ford_greater_than_equal(bool_, t, zero);
        let pos_inside = all_ge(b, u, v, w);
        let pos_ahead = b.logical_and(bool_, det_pos, t_pos);
        let pos_hit = b.logical_and(bool_, pos_inside, pos_ahead);
        let det_neg = b.ford_less_than(bool_, det, zero);
        let t_neg = b.ford_less_than_equal(bool_, t, zero);
        let neg_inside = all_le(b, u, v, w);
        let neg_ahead = b.logical_and(bool_, det_neg, t_neg);
        let neg_hit = b.logical_and(bool_, neg_inside, neg_ahead);
        let hit = b.logical_or(bool_, pos_hit, neg_hit);
        let values = [t, det, v, w];
        let miss = [f32::INFINITY.to_bits(), 1.0f32.to_bits(), 0u32, 0u32];
        std::array::from_fn(|k| {
            let wanted = b.constant_i32(miss[k] as i32);
            let value = b.bitcast(i32_, values[k]);
            b.select(i32_, hit, value, wanted)
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::HashMap;
    use victory_shader::bvh::{self, BOX_SORT, NONE, Ray, TRIANGLE_VERTICES};
    use victory_shader::ir::Reg;
    use victory_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};

    use super::super::memory_guard::MIN_DEVICE_ADDRESS;
    use super::super::sim::{self, Val};
    use super::super::sim::mem::Hooks;
    use super::super::tests_ptr::with_ptr_check;
    use super::super::tests_valu::{mov, smov};

    struct NodeMem {
        words: HashMap<u64, u32>,
        reads: u32,
    }

    impl Hooks for NodeMem {
        fn storage(&mut self, _: u32, _: u32) -> Option<Vec<u64>> {
            None
        }
        fn load(&mut self, address: u64, bytes: u32) -> u64 {
            assert_eq!(bytes, 4, "bvh loads aligned dwords");
            self.reads += 1;
            u64::from(*self.words.get(&address).unwrap_or(&0))
        }
        fn store(&mut self, address: u64, _: u32, _: u64) {
            panic!("unexpected store to {address:#x}");
        }
        fn lane(&self) -> u32 {
            0
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_bvh(
        opcode: u32,
        word0: u32,
        word1: u32,
        pointer: u64,
        ray: &Ray,
        node_addr: u64,
        node_words: &[u32; 28],
        guard: bool,
    ) -> ([u32; 4], u32) {
        let mut mem = NodeMem {
            words: (0..28u64).map(|k| (node_addr + 4 * k, node_words[k as usize])).collect(),
            reads: 0,
        };
        let wide = opcode == 0x0e7;
        let skip = usize::from(wide);
        let mut code = Vec::new();
        code.extend(smov(8, word0));
        code.extend(smov(9, word1));
        for reg in 10..16 {
            code.extend(smov(reg, 0));
        }
        code.extend(mov(0, pointer as u32));
        if wide {
            code.extend(mov(1, (pointer >> 32) as u32));
        }
        let ray_dwords = [
            ray.extent.to_bits(),
            ray.origin[0].to_bits(),
            ray.origin[1].to_bits(),
            ray.origin[2].to_bits(),
            ray.direction[0].to_bits(),
            ray.direction[1].to_bits(),
            ray.direction[2].to_bits(),
            ray.inverse[0].to_bits(),
            ray.inverse[1].to_bits(),
            ray.inverse[2].to_bits(),
        ];
        for (k, w) in ray_dwords.into_iter().enumerate() {
            code.extend(mov((1 + skip + k) as u32, w));
        }
        code.push(0xF000_0000 | (opcode & 0x7f) << 18 | (opcode >> 7 & 1) | 0xf << 8);
        code.push(16 << 8 | 2 << 16);
        code.push(0xBF81_0000);
        let program = NativeProgram {
            float_mode: None,
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 24,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo { rsrc2: 1 << 7, threads: [64, 1, 1] }),
            code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let before_miss = std::env::var_os("VICTORY_BVH_MISS");
        let before_nt = std::env::var_os("VICTORY_BVH_NODE_TEST");
        // SAFETY: nextest isolates each test in its own process.
        unsafe {
            std::env::set_var("VICTORY_BVH_MISS", "0");
            std::env::remove_var("VICTORY_BVH_NODE_TEST");
        }
        let _fold = victory_spirv::builder::FoldGuard::force(false);
        let res = super::super::ptr_regs::tests::unforced(|| {
            with_ptr_check(guard, || crate::driver::translate_with_registers(&program))
        });
        unsafe {
            match before_miss {
                Some(v) => std::env::set_var("VICTORY_BVH_MISS", v),
                None => std::env::remove_var("VICTORY_BVH_MISS"),
            }
            match before_nt {
                Some(v) => std::env::set_var("VICTORY_BVH_NODE_TEST", v),
                None => std::env::remove_var("VICTORY_BVH_NODE_TEST"),
            }
        }
        let (module, regs) = res.expect("translates");
        if let Some(err) = super::super::tests::validate(&module) {
            panic!("invalid SPIR-V: {err}");
        }
        let out = sim::run_hooked(&module, &[], &mut mem);
        let got = std::array::from_fn(|k| match out.vars.get(&regs.iter().find(|(r, _)| *r == Reg::V(16 + k as u8)).map(|(_, id)| *id).expect("written")) {
            Some(Val::Int(v)) => *v,
            other => panic!("v{} = {other:?}", 16 + k),
        });
        (got, mem.reads)
    }

    fn tri_node(vertices: &[[f32; 3]], id: u32) -> [u32; 28] {
        let mut w = [0u32; 28];
        for (n, v) in vertices.iter().enumerate() {
            for (c, x) in v.iter().enumerate() {
                w[3 * n + c] = x.to_bits();
            }
        }
        w[15] = id;
        w
    }

    fn box32_node(children: [u32; 4], boxes: [[f32; 6]; 4]) -> [u32; 28] {
        let mut w = [0u32; 28];
        w[..4].copy_from_slice(&children);
        for (b, bx) in boxes.iter().enumerate() {
            for (k, x) in bx.iter().enumerate() {
                w[4 + 6 * b + k] = x.to_bits();
            }
        }
        w
    }

    fn f32_to_half_exact(x: f32) -> u16 {
        if x.is_nan() {
            return 0x7e00;
        }
        let sign = ((x.to_bits() >> 31) as u16) << 15;
        let ax = x.abs();
        if ax == 0.0 {
            return sign;
        }
        if ax.is_infinite() {
            return sign | 0x7c00;
        }
        let exp = (x.to_bits() >> 23 & 0xff) as i32 - 127 + 15;
        let man = (x.to_bits() >> 13) & 0x3ff;
        sign | ((exp as u16) << 10) | (man as u16)
    }

    fn box16_node(children: [u32; 4], boxes: [[f32; 6]; 4]) -> [u32; 28] {
        let mut w = [0u32; 28];
        w[..4].copy_from_slice(&children);
        for (b, bx) in boxes.iter().enumerate() {
            for (k, x) in bx.iter().enumerate() {
                let half = 6 * b + k;
                w[4 + half / 2] |= u32::from(f32_to_half_exact(*x)) << (16 * (half % 2));
            }
        }
        w
    }

    const TRI: [[f32; 3]; 3] = [[0.0, 2.0, 5.0], [2.0, -2.0, 5.0], [-2.0, -2.0, 5.0]];

    #[test]
    fn triangle_kinds_permutations_and_axes_match_reference() {
        let base = 0x10_0000u64;
        let (word0, word1) = ((base >> 8) as u32, (base >> 40) as u32);
        let far = [50.0, 50.0, 50.0];
        let ray = Ray::new([0.25, -0.5, 0.0], [0.0625, 0.125, 1.0], 100.0);
        for kind in 0..4u32 {
            for (i, j) in [(1u32, 2u32), (2, 0), (0, 1), (2, 1), (0, 2), (1, 0)] {
                let mut tri = [far; 3];
                tri[(3 - i - j) as usize] = TRI[0];
                tri[i as usize] = TRI[1];
                tri[j as usize] = TRI[2];
                let mut verts = [far; 5];
                let at = TRIANGLE_VERTICES[kind as usize];
                verts[at[0] as usize] = tri[0];
                verts[at[1] as usize] = tri[1];
                verts[at[2] as usize] = tri[2];
                let node = tri_node(&verts, (i | j << 2) << (8 * kind));
                let ptr32 = (0x40u64 >> 3) | u64::from(kind);
                let (got32, reads32) = run_bvh(0x0e6, word0, word1, ptr32, &ray, base + 0x40, &node, false);
                assert_eq!(got32, bvh::intersect(&node, kind, &ray, false), "k={kind} i={i} j={j}");
                assert!((1..=16).contains(&reads32), "triangle reads at most 64 bytes, got {reads32} dwords");

                let addr64 = 0x2_0000_0040u64;
                let ptr64 = (addr64 >> 3) | u64::from(kind);
                let (got64, reads64) = run_bvh(0x0e7, 0, 0, ptr64, &ray, addr64, &node, false);
                assert_eq!(got64, got32, "64-bit form matches 32-bit form");
                assert!((1..=16).contains(&reads64), "64-bit triangle reads at most 64 bytes, got {reads64} dwords");
            }
        }
        // Largest axis rotation and backward ray (`direction[kz] < 0`, backface).
        let turn = |v: [f32; 3], axis: usize, flip: bool| {
            let mut r = v;
            for _ in 0..axis {
                r = [r[2], r[0], r[1]];
            }
            if flip {
                let l = (2 + axis) % 3;
                r[l] = -r[l];
                r[(l + 1) % 3] = -r[(l + 1) % 3];
            }
            r
        };
        for axis in 0..3 {
            for flip in [false, true] {
                let p = TRI.map(|v| turn(v, axis, flip));
                let node = tri_node(&p, 9);
                let r = Ray::new(turn(ray.origin, axis, flip), turn(ray.direction, axis, flip), 100.0);
                let (got, _) = run_bvh(0x0e6, word0, word1, 8, &r, base + 64, &node, false);
                assert_eq!(got, bvh::intersect(&node, 0, &r, false), "axis={axis} flip={flip}");
            }
        }
        let back = Ray::new([0.0, 0.0, 10.0], [0.0, 0.0, -1.0], 100.0);
        let node = tri_node(&TRI, 9);
        let (got, _) = run_bvh(0x0e6, word0, word1, 8, &back, base + 64, &node, false);
        assert_eq!(got, bvh::intersect(&node, 0, &back, false));
    }

    #[test]
    fn triangle_shared_edge_zeros_misses_and_nans_match_reference() {
        let base = 0x10_0000u64;
        let (word0, word1) = ((base >> 8) as u32, (base >> 40) as u32);
        let node = tri_node(&TRI, 9);
        // Ray exactly on the v0-v1 edge with both +z and -z directions (+0.0 sign check).
        for (oz, dz) in [(0.0, 1.0), (10.0, -1.0)] {
            let edge_ray = Ray::new([1.0, 0.0, oz], [0.0, 0.0, dz], 100.0);
            let (got, _) = run_bvh(0x0e6, word0, word1, 8, &edge_ray, base + 64, &node, false);
            assert_eq!(got, bvh::intersect(&node, 0, &edge_ray, false), "edge oz={oz}");
        }
        let nan_node = tri_node(&[[f32::NAN, 2.0, 5.0], TRI[1], TRI[2]], 9);
        let misses = [
            (&node, Ray::new([3.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0)),
            (&node, Ray::new([0.0, 0.0, 6.0], [0.0, 0.0, 1.0], 100.0)),
            (&node, Ray::new([-5.0, 0.0, 5.0], [1.0, 0.0, 0.0], 100.0)),
            (&node, Ray::new([0.0; 3], [0.0; 3], 100.0)),
            (&nan_node, Ray::new([0.0; 3], [0.0, 0.0, 1.0], 100.0)),
        ];
        for (n, r) in misses {
            let (got, _) = run_bvh(0x0e6, word0, word1, 8, &r, base + 64, n, false);
            assert_eq!(got, bvh::intersect(n, 0, &r, false));
        }
    }

    #[test]
    fn box16_and_box32_sort_bounds_and_nans_match_reference() {
        let base = 0x10_0000u64;
        let (word0, word1) = ((base >> 8) as u32, (base >> 40) as u32);
        let unit = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
        let moved = |dx: f32, dy: f32| [dx - 1.0, dy - 1.0, -1.0, dx + 1.0, dy + 1.0, 1.0];
        let boxes = [moved(30.0, 0.0), moved(10.0, 0.0), moved(10.0, 5.0), moved(20.0, 0.0)];
        let children = [0x105, NONE, 0x304, 0x400];
        let b32 = box32_node(children, boxes);
        let b16 = box16_node(children, boxes);
        for ray in [
            Ray::new([0.0; 3], [1.0, 0.0, 0.0], 100.0),
            Ray::new([0.0; 3], [1.0, 0.0, 0.0], 19.0),
            Ray::new([0.0; 3], [-1.0, 0.0, 0.0], 100.0),
        ] {
            for sort in [false, true] {
                let w1 = word1 | if sort { BOX_SORT } else { 0 };
                let (g32, r32) = run_bvh(0x0e6, word0, w1, 8 | 5, &ray, base + 64, &b32, false);
                assert_eq!(g32, bvh::intersect(&b32, 5, &ray, sort));
                assert_eq!(r32, 28);
                let (g16, r16) = run_bvh(0x0e6, word0, w1, 8 | 4, &ray, base + 64, &b16, false);
                assert_eq!(g16, bvh::intersect(&b16, 4, &ray, sort));
                assert_eq!(r16, 16);
            }
        }
        // NaN box disabled, equal distances keep child order, axis-aligned -y/-0.0 face.
        let special = box16_node(
            [8, 16, 24, 32],
            [unit, [f32::NAN, -1.0, -1.0, 1.0, 1.0, 1.0], unit, unit],
        );
        for ray in [
            Ray::new([-5.0, -1.0, 0.0], [1.0, 0.0, 0.0], 100.0),
            Ray::new([-5.0, 1.0, 0.0], [1.0, -0.0, 0.0], 100.0),
        ] {
            let (got, _) = run_bvh(0x0e6, word0, word1 | BOX_SORT, 8 | 4, &ray, base + 64, &special, false);
            assert_eq!(got, bvh::intersect(&special, 4, &ray, true));
        }
    }

    #[test]
    fn user_kinds_and_null_pointers_skip_node_loads() {
        let base = 0x10_0000u64;
        let (word0, word1) = ((base >> 8) as u32, (base >> 40) as u32);
        let node = tri_node(&TRI, 9);
        let ray = Ray::new([0.0; 3], [0.0, 0.0, 1.0], 100.0);
        for kind in [6u32, 7u32] {
            for opcode in [0x0e6u32, 0x0e7u32] {
                let (got, reads) = run_bvh(opcode, word0, word1, 8 | u64::from(kind), &ray, base + 64, &node, true);
                assert_eq!(got, [u32::MAX; 4]);
                assert_eq!(reads, 0, "user kind {kind} skips loads");
            }
        }
        let below_floor = ((MIN_DEVICE_ADDRESS - 64) >> 3) | 4;
        for guard in [false, true] {
            for (kind, ptr) in [(0u32, 0u64), (4, 4), (5, 5), (4, below_floor)] {
                let (got, reads) = run_bvh(0x0e6, 0, BOX_SORT, ptr, &ray, 0, &node, guard);
                assert_eq!(got, bvh::intersect(&[0u32; 28], kind, &ray, true), "guard={guard} kind={kind}");
                assert_eq!(reads, 0, "null/below-floor pointer skips node loads");
            }
        }
    }
}
