//! The emitted node test against `victory_shader::bvh::intersect` on random and edge-case rays and
//! nodes (NaN, infinities, signed zeros, zero direction, inverted and switched-off boxes, extents),
//! both load forms, both instruction forms, sorted and not.

use victory_shader::bvh::{self, BOX_SORT, Ray};

use super::bvh_triangle::tests::run_bvh;

/// xorshift64*, seeded: the cases are the same in every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    /// Mostly small round values, so boxes are entered, faces touched and entries tie; sometimes
    /// a special one.
    fn float(&mut self) -> f32 {
        const SPECIAL: [u32; 9] = [0, 0x8000_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0xffc0_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x3f80_0000];
        if self.below(8) == 0 {
            f32::from_bits(SPECIAL[self.below(SPECIAL.len() as u64) as usize])
        } else {
            (self.below(33) as f32 - 16.0) / 4.0
        }
    }
    fn vec3(&mut self) -> [f32; 3] {
        std::array::from_fn(|_| self.float())
    }
}

/// An IEEE half of a small value or a special one.
fn half(rng: &mut Rng) -> u16 {
    const HALVES: [u16; 12] = [0, 0x8000, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0x7c00, 0xfc00, 0x7e00, 0x3800, 0x4800];
    HALVES[rng.below(HALVES.len() as u64) as usize]
}

fn node(rng: &mut Rng, kind: u32) -> [u32; 28] {
    let mut w = [0u32; 28];
    match kind {
        4 | 5 => {
            for (n, child) in w.iter_mut().take(4).enumerate() {
                *child = if rng.below(5) == 0 { bvh::NONE } else { (n as u32 + 1) << 3 | rng.below(8) as u32 };
            }
            for k in 0..24 {
                if kind == 5 {
                    w[4 + k] = rng.float().to_bits();
                } else {
                    w[4 + k / 2] |= u32::from(half(rng)) << (16 * (k % 2));
                }
            }
        }
        _ => {
            for x in w.iter_mut().take(15) {
                *x = rng.float().to_bits();
            }
            w[15] = rng.next() as u32;
        }
    }
    w
}

/// A ray; with `aim`, mostly one through a point inside that triangle, so triangles are hit too.
fn ray(rng: &mut Rng, aim: Option<[[f32; 3]; 3]>) -> Ray {
    let origin = rng.vec3();
    let mut direction = rng.vec3();
    if let Some([a, c, d]) = aim.filter(|_| rng.below(3) != 0) {
        direction = std::array::from_fn(|k| 0.5 * a[k] + 0.25 * c[k] + 0.25 * d[k] - origin[k]);
    }
    if rng.below(10) == 0 {
        direction = [0.0; 3];
    }
    let mut ray = Ray::new(origin, direction, rng.float().abs() * 8.0);
    // The program computes the reciprocal itself (`v_rcp_f32`); the instruction takes whatever it got.
    if rng.below(8) == 0 {
        ray.inverse = rng.vec3();
    }
    if rng.below(8) == 0 {
        ray.extent = rng.float();
    }
    ray
}

fn sweep(seed: u64, cases: u32, load4: &str) {
    // SAFETY: nextest isolates each test in its own process.
    unsafe { std::env::set_var("VICTORY_BVH_LOAD4", load4) };
    let mut rng = Rng(seed);
    let base = 0x10_0000u64;
    let (word0, word1) = ((base >> 8) as u32, (base >> 40) as u32);
    let mut hits = [0u32; 8];
    for case in 0..cases {
        let kind = rng.below(8) as u32;
        let words = node(&mut rng, kind);
        let aim = (kind < 4).then(|| bvh::triangle_vertices(&words, kind));
        let r = ray(&mut rng, aim);
        let sort = rng.below(2) == 0;
        let w1 = word1 | if sort { BOX_SORT } else { 0 };
        let (opcode, pointer) = if rng.below(2) == 0 {
            (0x0e6, 8 | u64::from(kind))
        } else {
            (0x0e7, (base + 64) >> 3 | u64::from(kind))
        };
        let (b0, b1) = if opcode == 0x0e7 { (0, w1 & BOX_SORT) } else { (word0, w1) };
        let (got, _) = run_bvh(opcode, b0, b1, pointer, &r, base + 64, &words, false);
        let want = bvh::intersect(&words, kind, &r, sort);
        assert_eq!(got, want, "case {case}: opcode {opcode:#x} kind {kind} sort {sort} ray {r:?} node {words:x?}");
        let miss = if kind < 4 { crate::emitter::bvh::miss(0) } else { [bvh::NONE; 4] };
        hits[kind as usize] += u32::from(kind < 6 && want != miss);
    }
    assert!(hits[..6].iter().all(|&h| h > 0), "every kind has a hit case: {hits:?}");
}

#[test]
fn random_rays_and_nodes_match_the_reference_in_16_byte_loads() {
    sweep(0x9e37_79b9_7f4a_7c15, 1500, "1");
}

#[test]
fn random_rays_and_nodes_match_the_reference_in_dword_loads() {
    sweep(0x1234_5678_9abc_def1, 400, "0");
}

/// Static operation counts of one node test (all three node formats are in the module): the
/// 16-byte form reads 4 + 4 + 7 pieces where the dword form reads 16 + 16 + 28 words.
#[test]
fn the_16_byte_form_has_a_quarter_of_the_loads() {
    use victory_spirv::ops::Op;
    let count = |load4: &str| {
        // SAFETY: nextest isolates each test in its own process.
        unsafe {
            std::env::set_var("VICTORY_BVH_LOAD4", load4);
            std::env::set_var("VICTORY_BVH_MISS", "0");
        }
        let program = super::bvh_node::tests::node_test_program(0x0e6);
        let (module, _) = crate::driver::translate_with_registers(&program).expect("translates");
        if let Some(error) = super::tests::validate(&module) {
            panic!("invalid SPIR-V: {error}");
        }
        let ops = victory_spirv::parse::parse(&module).expect("parses");
        let of = |op: Op| ops.iter().filter(|i| i.op == op as u32).count();
        let counts = (of(Op::Load), of(Op::AccessChain), of(Op::ConvertUToPtr), ops.len());
        println!("VICTORY_BVH_LOAD4={load4}: (loads, access chains, convert-to-ptr, instructions) = {counts:?}");
        counts
    };
    let (old, new) = (count("0"), count("1"));
    assert_eq!(old.0 - new.0, (16 + 16 + 28) - (4 + 4 + 7), "{old:?} -> {new:?}");
}
