//! `VICTORY_MESH_PROBE`: the probed position export validates with
//! `spirv-val` (with and without a parameter block, i.e. with and without the
//! counting atomics) and drops exactly the degenerate vertices.

use victory_shader::native::{HwStage, MeshIo, NativeProgram, RootParam, RootType, StageIo};

use super::sim::{self, Val};

const ENDPGM: u32 = 0xBF81_0000;
const SENDMSG_ALLOC: u32 = 0xBF90_0009;
/// `exp pos0 v0, v1, v2, v3 done` (target 12, en = 0xf).
const EXP_POS0: [u32; 2] = [0xF800_08CF, 0x0302_0100];
const LOCAL_INVOCATION_INDEX: u32 = 29;

fn program(pos: [f32; 4], with_block: bool) -> NativeProgram {
    let mut code = vec![0xBEFC_03FF, (1 << 12) | 4, SENDMSG_ALLOC];
    for (k, v) in pos.iter().enumerate() {
        code.push(0x7E00_02FF | ((k as u32) << 17)); // v_mov_b32 vk, literal
        code.push(v.to_bits());
    }
    code.extend(EXP_POS0);
    code.push(ENDPGM);
    let layout = if with_block {
        vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 0, slot: 0 }]
    } else {
        vec![]
    };
    NativeProgram {
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 8,
        layout,
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![],
            clip_cntl: 0,
            threads: 64,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
            lds_bytes: 0,
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn vec4s(v: &Val, out: &mut Vec<[f32; 4]>) {
    if let Val::Comp(items) = v {
        if let [Val::Float(a), Val::Float(b), Val::Float(c), Val::Float(d)] = items.as_slice() {
            out.push([*a, *b, *c, *d]);
        } else {
            items.iter().for_each(|i| vec4s(i, out));
        }
    }
}

/// The first vertex's exported position under the probe.
fn exported(pos: [f32; 4]) -> [f32; 4] {
    let tr = crate::driver::translate_program(&program(pos, false)).expect("translates");
    assert!(crate::validate::validate(&tr.spirv).reason().is_none(), "invalid SPIR-V");
    let outcome = sim::run_with(&tr.spirv, &[(LOCAL_INVOCATION_INDEX, Val::Int(0))]);
    let mut found = Vec::new();
    outcome.vars.values().for_each(|v| vec4s(v, &mut found));
    found.into_iter().next().expect("a position was exported")
}

#[test]
fn the_probe_drops_degenerate_vertices_and_keeps_the_rest() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_MESH_PROBE", "wcull") };
    assert_eq!(exported([0.5, -0.25, 0.5, 1.0]), [0.5, -0.25, 0.5, 1.0]);
    assert_eq!(exported([100.0, 0.0, 0.5, 1.0]), [100.0, 0.0, 0.5, 1.0], "far is only counted under wcull");
    assert!(exported([0.5, 0.5, 0.5, 0.0]).iter().all(|c| c.is_nan()), "w = 0");
    assert!(exported([0.5, 0.5, 0.5, 1e-7]).iter().all(|c| c.is_nan()), "|w| < eps");
    assert!(exported([f32::INFINITY, 0.5, 0.5, 1.0]).iter().all(|c| c.is_nan()), "x not finite");
    assert_eq!(exported([0.5, 0.5, 0.5, -1.0]), [0.5, 0.5, 0.5, -1.0], "behind the eye is the clipper's");
}

#[test]
fn far_vertices_drop_under_wcull_far() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_MESH_PROBE", "wcull:far") };
    assert!(exported([100.0, 0.0, 0.5, 1.0]).iter().all(|c| c.is_nan()));
    assert_eq!(exported([10.0, 0.0, 0.5, 1.0]), [10.0, 0.0, 0.5, 1.0]);
}

#[test]
fn the_counting_atomics_validate() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::set_var("VICTORY_MESH_PROBE", "wcull:far") };
    let tr = victory_shader::emit::with_program("be45bb1201a39982", || {
        crate::driver::translate_program(&program([0.5, 0.5, 0.5, 1.0], true)).expect("translates")
    });
    assert!(crate::validate::validate(&tr.spirv).reason().is_none(), "invalid SPIR-V");
    let words: Vec<u32> = tr.spirv.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    // OpAtomicIAdd (234): one per counter.
    let adds = words.iter().filter(|w| **w & 0xffff == 234).count();
    assert!(adds >= 3, "{adds} OpAtomicIAdd");
}

#[test]
fn off_by_default_the_export_is_unchanged() {
    // SAFETY: nextest runs each test in a process of its own.
    unsafe { std::env::remove_var("VICTORY_MESH_PROBE") };
    assert_eq!(exported([0.5, 0.5, 0.5, 0.0]), [0.5, 0.5, 0.5, 0.0]);
}
