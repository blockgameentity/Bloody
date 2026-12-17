//! `VS_TiledLighting` (`606e9beec814e224`), the tiled deferred-lighting rect
//! list's vertex shader, translated and run in the simulator for vertex ids
//! 0..N against an independent model of its ISA sequence: an integer divide
//! of the vertex id by the vertices per tile (`s22`), another of the tile by
//! the tiles per row (`s2`), then `(col + corner)` / `(row + corner)` scaled
//! into clip space. The constant-buffer and image loads are patched to
//! `s_mov`/`v_mov` of stand-in values (the simulator has no resources).

use victory_shader::native::{HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};

/// The program's 236 dwords, as stored in `shaders.rpf` (1088 B record).
#[rustfmt::skip]
const CODE: [u32; 236] = [
    0xD580757C, 0x03FE3564, 0x417DFFF7, 0xD580361D, 0x03FE9D6E, 0xEC29B61D,
    0xBFA00003, 0xBE9C0309, 0xBE890380, 0xBE9D0380, 0xF4080604, 0xFA001640,
    0xF40C030E, 0xFA0000E0, 0x7E1402C1, 0xBF8CC07F, 0xF428050C, 0xFA000000,
    0xF420008C, 0xFA000010, 0xBF8CC07F, 0x9A97FF0A, 0x88888889, 0xBE88047E,
    0x7E020C16, 0x81811680, 0x7E025701, 0x0E0202FF, 0x4F7FFFFE, 0x7E020F01,
    0x7E000501, 0x7E020C02, 0x93010001, 0x7E025701, 0x9A810100, 0x81000100,
    0x81810280, 0xD56A0002, 0x00000100, 0x0E0202FF, 0x4F7FFFFE, 0xD5690003,
    0x00002D02, 0x4A080481, 0x7E0A0F01, 0x7E000505, 0x4C000700, 0x93010001,
    0x7D860016, 0x4E060016, 0x9A810100, 0x81000100, 0x02020700, 0x02000902,
    0x7D860216, 0x4A040081, 0x02000500, 0xD56A0002, 0x00000100, 0xD5690003,
    0x00000502, 0x4A080481, 0x4C000700, 0xD4C30000, 0x00020002, 0x4E060002,
    0xD5010002, 0x00020902, 0xD5010000, 0x00020700, 0x4A080481, 0xD4C30000,
    0x00020002, 0x4E060002, 0xD5010008, 0x00020902, 0xD5010007, 0x00020700,
    0x90008417, 0x7E000C0A, 0x93009E00, 0xF0001108, 0x00030507, 0x8180000A,
    0x0E0000FF, 0x37800080, 0x8F000081, 0xBF8C3F70, 0x360C0A00, 0x7E0A030A,
    0x7DAA0C80, 0xBF880087, 0xF40C000E, 0xFA0000C0, 0xF40C030E, 0xFA000100,
    0xBF8CC07F, 0xF0001108, 0x00000407, 0x7E000000, 0x9380FF17, 0x00050004,
    0xBE82047E, 0x8F000081, 0xBF8C3F70, 0x36080800, 0x7DA40880, 0xBF880040,
    0xF420000C, 0xFA00003C, 0x7E1402C1, 0x7E0A030A, 0xBF8CC07F, 0x87008200,
    0xBF078000, 0xBF850038, 0xF0001108, 0x00030407, 0xBF06800B, 0x8584807E,
    0xBF06820B, 0xBF840007, 0xBF8C3F70, 0xD4020000, 0x00020880, 0x88800004,
    0xD5010006, 0x00010280, 0xBF82000D, 0xBF8C3F70, 0xD4010000, 0x00020880,
    0xBF06810B, 0xD5010004, 0x00110280, 0x8586807E, 0x88800004, 0xD5010005,
    0x00010280, 0xD5010006, 0x001A0B04, 0xBF800000, 0x7E1402C1, 0xBE84047E,
    0x7E0A030A, 0x7DAA0C80, 0xBF880018, 0x4E080216, 0x7E060B07, 0x7E040B08,
    0xD5030005, 0x00002814, 0x02020901, 0x4A080282, 0xD4C10000, 0x00020282,
    0xD5010001, 0x00020901, 0x34080281, 0x36020282, 0x36080882, 0x7E022301,
    0x7E082304, 0x560602F0, 0xD5030001, 0x00002A15, 0x560408F0, 0xD54B000A,
    0x03CE0705, 0xD54B0005, 0x23CA0501, 0xBEFE0404, 0x8AFE7E02, 0xBF880035,
    0xF0001108, 0x00030407, 0xBF06800B, 0x8584807E, 0xBF06820B, 0xBF840007,
    0xBF8C3F70, 0xD4020000, 0x00020880, 0x88800004, 0xD5010006, 0x00010280,
    0xBF82000D, 0xBF8C3F70, 0xD4010000, 0x00020880, 0xBF06810B, 0xD5010004,
    0x00110280, 0x8586807E, 0x88800004, 0xD5010005, 0x00010280, 0xD5010006,
    0x001A0B04, 0xBF800000, 0x7E1402C1, 0xBE80047E, 0x7E0A030A, 0x7DAA0C80,
    0xBF880016, 0x4E080216, 0x7E060B07, 0x7E040B08, 0xD5030005, 0x00002814,
    0x02020901, 0x4A080282, 0x7D820282, 0x02020901, 0x34080281, 0x36020282,
    0x36080882, 0x7E022301, 0x7E082304, 0x560602F0, 0xD5030001, 0x00002A15,
    0x560408F0, 0xD54B000A, 0x03CE0705, 0xD54B0005, 0x23CA0501, 0xBEFE0408,
    0x7E0602F2, 0xF80008CF, 0x0300050A, 0xBF8CFF0F, 0x7E000280, 0xF800020F,
    0x03000000, 0xBF810000, ];

const VERTEX_INDEX: u32 = 42;

fn s_mov(n: u32) -> u32 {
    0xBE80_03FF | (n << 16)
}
fn v_mov(n: u32) -> u32 {
    0x7E00_02FF | (n << 17)
}

/// The program with its loads replaced; `s22` vertices per tile, `s2` tiles
/// per row, `s20`/`s21` the reciprocal tile counts.
fn patched(s22: u32, s2: u32, s20: f32, s21: f32) -> Vec<u32> {
    let mut w = CODE.to_vec();
    let mut put = |byte: usize, ins: [u32; 2]| {
        w[byte / 4] = ins[0];
        w[byte / 4 + 1] = ins[1];
    };
    // 0x000/0x00c: a 24 B header of data words, replaced by the constants.
    put(0x000, [s_mov(20), s20.to_bits()]);
    put(0x008, [s_mov(21), s21.to_bits()]);
    put(0x010, [s_mov(10), 0]);
    put(0x028, [s_mov(24), 0]);
    put(0x030, [s_mov(12), 0]);
    put(0x040, [s_mov(22), s22]);
    put(0x048, [s_mov(2), s2]);
    put(0x144, [v_mov(5), u32::MAX]);
    put(0x170, [s_mov(7), 0]);
    put(0x178, [s_mov(13), 0]);
    put(0x184, [v_mov(4), 0]);
    put(0x1b0, [s_mov(0), 0]);
    put(0x1d0, [v_mov(4), 0]);
    put(0x2b8, [v_mov(4), 0]);
    w
}

fn program(code: &[u32]) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Vs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Vs { inputs: vec![], outputs: vec![], clip_cntl: 0 },
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Translates once; each call runs one vertex id and returns `gl_Position`.
struct Run {
    spirv: Vec<u8>,
}

impl Run {
    fn new(code: &[u32]) -> Run {
        let tr = crate::driver::translate_program(&program(code)).expect("translates");
        assert!(
            crate::validate::validate(&tr.spirv).reason().is_none(),
            "invalid SPIR-V"
        );
        Run { spirv: tr.spirv }
    }

    fn position(&self, vertex: u32) -> [f32; 4] {
        let out = sim::run_with(&self.spirv, &[(VERTEX_INDEX, Val::Int(vertex))]);
        // The variable `BuiltIn Position` decorates (directly or as member 0
        // of the `gl_PerVertex` block).
        let insts = victory_spirv::parse::parse(&self.spirv).expect("parses");
        let mut found = None;
        for i in &insts {
            let o = &i.operands;
            if (i.op == 71 && o.get(1) == Some(&11) && o.get(2) == Some(&0))
                || (i.op == 72 && o.get(2) == Some(&11) && o.get(3) == Some(&0))
            {
                found = Some(o[0]);
            }
        }
        let id = found.expect("a Position decoration");
        let value = out
            .vars
            .iter()
            .find_map(|(var, v)| {
                // The block's variable has the struct type whose id we hold.
                insts
                    .iter()
                    .any(|i| i.op == 59 && i.operands[1] == *var && (*var == id || ty_is(&insts, i.operands[0], id)))
                    .then(|| v.clone())
            })
            .expect("the position variable");
        let flat = match value {
            Val::Comp(parts) => match &parts[0] {
                Val::Comp(inner) => inner.clone(),
                _ => parts,
            },
            other => panic!("position is {other:?}"),
        };
        let f: Vec<f32> = flat
            .iter()
            .map(|v| match v {
                Val::Float(x) => *x,
                other => panic!("component {other:?}"),
            })
            .collect();
        [f[0], f[1], f[2], f[3]]
    }
}

/// Is the pointer type `ptr` to the struct `strukt`?
fn ty_is(insts: &[victory_spirv::parse::Instruction<'_>], ptr: u32, strukt: u32) -> bool {
    insts
        .iter()
        .any(|i| i.op == 32 && i.operands[0] == ptr && i.operands[2] == strukt)
}

/// The program's divide, instruction by instruction: `x / d` through the
/// reciprocal estimate, one integer Newton step and two corrections.
fn isa_div(x: u32, d: u32) -> (u32, u32) {
    let rcp = 1.0f32 / d as f32;
    let est = ((rcp * f32::from_bits(0x4f7f_fffe)) as u32) as i64; // v_cvt_u32_f32 saturates
    let neg = (0u32.wrapping_sub(d)) as i64 as u32 as u64;
    let est = est as u32;
    let adj = (est as u64 * neg) & 0xFFFF_FFFF;
    let hi = (est as u64 * adj) >> 32;
    let s0 = est.wrapping_add(hi as u32);
    let q0 = ((x as u64 * s0 as u64) >> 32) as u32;
    let r0 = x.wrapping_sub(q0.wrapping_mul(d));
    let (q1, r1) = if d <= r0 { (q0 + 1, r0 - d) } else { (q0, r0) };
    if d <= r1 { (q1 + 1, r1 - d) } else { (q1, r1) }
}

/// What the model says one vertex is: `(x, y)` in clip space.
fn model(vertex: u32, s22: u32, s2: u32, s20: f32, s21: f32) -> [f32; 2] {
    let (tile, corner) = isa_div(vertex, s22);
    let (row, col) = isa_div(tile, s2);
    assert_eq!((tile, corner), (vertex / s22, vertex % s22), "the model's divide");
    let c = if corner > 2 { corner + 2 } else { corner };
    let bx = (c & 2) as f32; // v_cvt_f32_ubyte0
    let by = ((c << 1) & 2) as f32;
    let u = col as f32 + 0.5 * bx;
    let v = row as f32 + 0.5 * by;
    [(s20 + s20).mul_add(u, -1.0), (-(s21 + s21)).mul_add(v, 1.0)]
}

#[test]
fn tiled_lighting_positions_match_the_isa_model() {
    let (s2, s20, s21) = (80u32, 1.0f32 / 80.0, 1.0f32 / 45.0);
    for s22 in [3u32, 4, 6] {
        let run = Run::new(&patched(s22, s2, s20, s21));
        let n = 12.max(s22 * s2 * 3 + s22 * 2);
        let mut report = String::new();
        for vertex in (0..n).filter(|v| *v < 14 || v % 37 == 0 || *v >= s22 * s2 - 4) {
            let got = run.position(vertex);
            let want = model(vertex, s22, s2, s20, s21);
            if vertex < 12 {
                report += &format!("s22={s22} v{vertex}: got {got:?} want {want:?}\n");
            }
            assert!(
                got[0] == want[0] && got[1] == want[1],
                "s22={s22} vertex {vertex}: got {got:?} want {want:?}\n{report}"
            );
        }
        eprintln!("{report}");
    }
}

/// The rectangle stage (`rect_gs`) on one tile's corners, as the vertex
/// shader hands them over: it must complete the fourth corner and emit two
/// triangles covering the whole tile.
fn gs_triangles(corners: [[f32; 2]; 3]) -> Vec<[[f32; 2]; 3]> {
    let spirv = crate::rect_gs::rect_list_gs(&[]);
    assert!(crate::validate::validate(&spirv).reason().is_none());
    let pos = |c: [f32; 2]| Val::Comp(vec![Val::Float(c[0]), Val::Float(c[1]), Val::Float(0.0), Val::Float(1.0)]);
    let input = Val::Comp(corners.iter().map(|c| pos(*c)).collect());
    let out = sim::run_with(&spirv, &[(0, input)]);
    let insts = victory_spirv::parse::parse(&spirv).expect("parses");
    let output = insts
        .iter()
        .find(|i| i.op == 59 && i.operands[2] == 3)
        .expect("an output")
        .operands[1];
    let xy: Vec<[f32; 2]> = out
        .emitted
        .iter()
        .map(|vars| {
            let Val::Comp(c) = &vars[&output] else { panic!("not a vector") };
            [c[0].clone(), c[1].clone()].map(|v| match v {
                Val::Float(f) => f,
                other => panic!("{other:?}"),
            })
        })
        .collect();
    assert_eq!(xy.len(), 6);
    xy.chunks(3).map(|t| [t[0], t[1], t[2]]).collect()
}

fn area(t: [[f32; 2]; 3]) -> f32 {
    ((t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1])) / 2.0
}

#[test]
fn rect_stage_completes_a_tiled_lighting_tile() {
    // (TL, BL, TR): the order VS_TiledLighting emits, right angle at v0.
    for (col, row) in [(0.0f32, 0.0f32), (3.0, 0.0), (0.0, 1.0), (79.0, 44.0)] {
        let (x0, x1) = (col / 40.0 - 1.0, (col + 1.0) / 40.0 - 1.0);
        let (y0, y1) = (1.0 - row / 22.5, 1.0 - (row + 1.0) / 22.5);
        let tris = gs_triangles([[x0, y0], [x0, y1], [x1, y0]]);
        let (a, b) = (area(tris[0]), area(tris[1]));
        let full = (x1 - x0) * (y0 - y1);
        assert!((a.abs() - full / 2.0).abs() < 1e-5 && (b.abs() - full / 2.0).abs() < 1e-5, "{tris:?}");
        assert!(a * b > 0.0, "the two triangles wind alike: {tris:?}");
        // The fourth corner is (x1, y1).
        let fourth = tris[1][2];
        assert!((fourth[0] - x1).abs() < 1e-6 && (fourth[1] - y1).abs() < 1e-6, "{tris:?}");
    }
    // A culled tile: three equal corners stay degenerate.
    let tris = gs_triangles([[-1.0, -1.0]; 3]);
    assert!(tris.iter().all(|t| area(*t) == 0.0));
}

#[test]
fn rect_stage_finds_the_right_angle_at_any_corner() {
    // Right angle at v1 (TL, BL, BR: the full-screen blit) and at v2
    // (BL, TR... order (TR, BL, BR)): the fourth corner is the opposite one.
    let (tl, tr, bl, br) = ([-1.0f32, 1.0], [1.0f32, 1.0], [-1.0f32, -1.0], [1.0f32, -1.0]);
    for (corners, fourth) in [([tl, bl, br], tr), ([bl, br, tr], tl), ([tr, tl, bl], br)] {
        let tris = gs_triangles(corners);
        assert_eq!(tris[1][2], fourth, "{corners:?} -> {tris:?}");
        assert!(area(tris[0]) * area(tris[1]) > 0.0, "{tris:?}");
        assert!((area(tris[0]).abs() + area(tris[1]).abs() - 4.0).abs() < 1e-5, "{tris:?}");
    }
}

/// The program's divide of the tile by the tiles per row is lifted to `OpUDiv`, the module
/// shrinks, and every vertex lands where it does with the sequence expanded.
#[test]
fn tiled_lighting_divides_are_lifted_and_agree_with_the_expansion() {
    use super::udiv::test_force;
    let code = patched(4, 80, 1.0 / 80.0, 1.0 / 45.0);
    let build = |lift: bool| {
        test_force::set(Some(lift));
        let run = Run::new(&code);
        test_force::set(None);
        run
    };
    let (off, on) = (build(false), build(true));
    let count = |run: &Run, op: u32| {
        victory_spirv::parse::parse(&run.spirv).unwrap().iter().filter(|i| i.op == op).count()
    };
    assert_eq!((count(&off, 134), count(&off, 137)), (0, 0));
    let divs = count(&on, 134);
    // The first divide (`vertex / s22`) also hands `r1`, the remainder after one
    // correction, to the code after it, so it stays expanded; the second goes.
    assert!(divs >= 1, "a divide lifted: {divs} OpUDiv");
    assert!(on.spirv.len() < off.spirv.len(), "{} < {}", on.spirv.len(), off.spirv.len());
    eprintln!("module bytes: expanded {} lifted {}", off.spirv.len(), on.spirv.len());
    for vertex in (0..4 * 80 * 3 + 8).filter(|v| *v < 40 || v % 13 == 0) {
        assert_eq!(on.position(vertex), off.position(vertex), "vertex {vertex}");
        let want = model(vertex, 4, 80, 1.0 / 80.0, 1.0 / 45.0);
        let got = on.position(vertex);
        assert!(got[0] == want[0] && got[1] == want[1], "vertex {vertex}: {got:?} vs {want:?}");
    }
}
