//! `exp pos1` is clip/cull distances, not a second position: whichever of the two exports comes last,
//! `gl_Position` is what `pos0` carried.

use victory_shader::native::{HwStage, MeshIo, NativeProgram, StageIo};

use super::sim::{self, Val};

const LOCAL_INVOCATION_INDEX: u32 = 29;
/// `exp pos<n> v<first>..v<first + 3>`.
fn exp_pos(n: u32, first: u32, done: bool) -> [u32; 2] {
    let v = |k| first + k;
    [
        0xF800_000F | (12 + n) << 4 | u32::from(done) << 11,
        v(0) | v(1) << 8 | v(2) << 16 | v(3) << 24,
    ]
}

/// v0..v3 = 1..4 (the position), v4..v7 = 10..13 (the distances), then `exports`.
fn code(mesh: bool, exports: [[u32; 2]; 2]) -> Vec<u8> {
    let mut words = Vec::new();
    if mesh {
        words.extend([0xBEFC_03FF, 1 << 12 | 4, 0xBF90_0009]); // m0 = counts, GS_ALLOC_REQ
    }
    for (reg, x) in (0u32..).zip([1.0f32, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0]) {
        words.extend([0x7E00_02FF | reg << 17, x.to_bits()]);
    }
    words.extend(exports.concat());
    words.push(0xBF81_0000);
    words.iter().flat_map(|w: &u32| w.to_le_bytes()).collect()
}

fn translate(io: StageIo, stage: HwStage, code: Vec<u8>) -> Vec<u8> {
    let program = NativeProgram {
        float_mode: None,
        stage,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io,
        code,
    };
    let tr = crate::driver::translate_program(&program).expect("translates");
    let verdict = crate::validate::validate(&tr.spirv);
    assert!(verdict.reason().is_none(), "invalid SPIR-V: {:?}", verdict.reason());
    tr.spirv
}

fn floats(v: &Val) -> Vec<f32> {
    match v {
        Val::Comp(parts) => parts.iter().flat_map(floats).collect(),
        Val::Int(x) => vec![f32::from_bits(*x)],
        Val::Float(x) => vec![*x],
        other => panic!("not a number: {other:?}"),
    }
}

fn mesh_vertex0(clip_cntl: u32, exports: [[u32; 2]; 2]) -> Vec<f32> {
    let io = StageIo::Ms(MeshIo {
        outputs: vec![],
        clip_cntl,
        threads: 64,
        max_vertices: 64,
        max_primitives: 64,
        topology: 2,
        lds_bytes: 0,
    });
    let spirv = translate(io, HwStage::Ms, code(true, exports));
    let out = sim::run_with(&spirv, &[(LOCAL_INVOCATION_INDEX, Val::Int(0))]);
    out.vars
        .values()
        .filter_map(|v| match v {
            Val::Comp(rows) if rows.len() == 64 => Some(floats(rows.first()?)),
            _ => None,
        })
        .find(|r| r.len() >= 4)
        .expect("a vertex block")
}

#[test]
fn a_mesh_vertex_keeps_its_position_whatever_the_export_order() {
    let (pos, dist) = (exp_pos(0, 0, false), exp_pos(1, 4, true));
    for exports in [[pos, dist], [dist, pos]] {
        assert_eq!(mesh_vertex0(0x40_000f, exports), [1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0]);
        assert_eq!(mesh_vertex0(0x40_0001, exports), [1.0, 2.0, 3.0, 4.0, 10.0]);
        // Clip 0 and cull 2: two arrays of one.
        assert_eq!(mesh_vertex0(0x40_0401, exports), [1.0, 2.0, 3.0, 4.0, 10.0, 12.0]);
        // Nothing enabled: the vector is not read.
        assert_eq!(mesh_vertex0(0, exports), [1.0, 2.0, 3.0, 4.0]);
    }
}

#[test]
fn a_vertex_shader_keeps_its_position_whatever_the_export_order() {
    let (pos, dist) = (exp_pos(0, 0, false), exp_pos(1, 4, true));
    for exports in [[pos, dist], [dist, pos]] {
        for (clip_cntl, want) in [(0x40_000f, vec![10.0, 11.0, 12.0, 13.0]), (0x40_0f00, vec![10.0, 11.0, 12.0, 13.0])] {
            let io = StageIo::Vs { inputs: vec![], outputs: vec![], clip_cntl };
            let spirv = translate(io, HwStage::Vs, code(false, exports));
            let out = sim::run_with(&spirv, &[]);
            let rows: Vec<Vec<f32>> =
                out.vars.values().filter(|v| matches!(v, Val::Comp(r) if r.len() == 4)).map(floats).collect();
            assert!(rows.contains(&vec![1.0, 2.0, 3.0, 4.0]), "position: {rows:?}");
            assert!(rows.contains(&want), "distances: {rows:?}");
        }
    }
}
