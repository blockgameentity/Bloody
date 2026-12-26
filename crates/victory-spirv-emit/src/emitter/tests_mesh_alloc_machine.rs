//! The mesh state machine allocates once: a second `GS_ALLOC_REQ`, reached in a
//! later step, must neither run `OpSetMeshOutputsEXT` again nor move the counts
//! that bound the exports.

use victory_shader::native::{HwStage, MeshIo, NativeProgram, StageIo};

use super::sim::{Val, group, mem};

const M0_LITERAL: u32 = 0xBEFC_03FF; // s_mov_b32 m0, literal
const SENDMSG_ALLOC: u32 = 0xBF90_0009;
/// `s_sendmsg MSG_GS_DONE`: emits nothing, but ends the block, so it is one step.
const ONE_STEP: u32 = 0xBF90_0003;
const EXP_POS0: [u32; 2] = [0xF800_00CF, 0x0302_0100]; // v0 = the lane's index
const ENDPGM: u32 = 0xBF81_0000;

const FIRST: (u32, u32) = (40, 5);
const SECOND: (u32, u32) = (3, 60);

fn counts((verts, prims): (u32, u32)) -> u32 {
    verts | (prims << 12)
}

/// Runs `code` as one 128-thread workgroup of 32-lane host subgroups, each
/// subgroup as far ahead of the next as the barriers let it, and checks that
/// the first allocation is the one that stands.
fn check_first_allocation_stands(code: &[u32]) {
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![],
            clip_cntl: 0,
            threads: 128,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
            lds_bytes: 0,
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let tr = victory_shader::emit::with_host_max_wave(32, || {
        crate::driver::translate_program(&program)
    })
    .expect("translates");
    if let Some(err) = super::tests::validate(&tr.spirv) {
        panic!("invalid mesh SPIR-V: {err}");
    }
    let verdict = crate::mesh_verify::verify(&tr.spirv, 64, 64);
    assert!(verdict.machine, "the program must run as the state machine");
    let unbounded: Vec<_> = verdict
        .violations
        .iter()
        .filter(|v| matches!(v.rule, "store_unguarded" | "count_unclamped"))
        .collect();
    assert!(unbounded.is_empty(), "{unbounded:?}");

    let lanes: Vec<_> = (0..128)
        .map(|i| group::builtins(i, [128, 1, 1], [0; 3], 32))
        .collect();
    let run = group::run_group(&tr.spirv, &lanes, 32, 32, &mut mem::NoMemory);
    let bad: Vec<_> = run
        .notes
        .iter()
        .filter(|n| n.starts_with("race") || n.starts_with("barrier"))
        .collect();
    assert!(bad.is_empty(), "{bad:?}");
    // The simulator keeps each lane's last allocation: a repeated one shows as `SECOND`.
    assert_eq!(run.mesh, vec![Some(FIRST); 128]);

    let x = |row: &Val| -> Option<u32> {
        let Val::Comp(block) = row else { return None };
        let Val::Comp(position) = block.first()? else {
            return None;
        };
        position.first()?.bits()
    };
    let positions: Vec<u32> = run
        .shared
        .values()
        .find_map(|v| match v {
            Val::Comp(rows) if rows.len() == 64 => rows.iter().map(x).collect::<Option<_>>(),
            _ => None,
        })
        .expect("the position output");
    // Lane 0 writes the zero the output starts as.
    for (lane, &bits) in (0u32..).zip(&positions).skip(1) {
        assert_eq!(bits == lane, lane < FIRST.0, "vertex {lane} holds {bits:#x}");
    }
}

/// Every lane sends two messages, one step apart.
#[test]
fn a_repeated_message_keeps_the_first_allocation() {
    let mut code = vec![
        M0_LITERAL,
        counts(FIRST),
        SENDMSG_ALLOC,
        M0_LITERAL,
        counts(SECOND),
        SENDMSG_ALLOC,
    ];
    code.extend(EXP_POS0);
    code.push(ENDPGM);
    check_first_allocation_stands(&code);
}

/// Wave 1 sends its message in the step in which wave 0 already exports.
#[test]
fn a_late_wave_message_keeps_the_first_allocation() {
    let mut code = vec![
        0x9000_9803, // s_lshr_b32 s0, s3, 24 (the wave's number in the group)
        0xBF06_8000, // s_cmp_eq_u32 s0, 0
        0xBF85_0005, // s_cbranch_scc1 -> wave 0
        ONE_STEP,
        M0_LITERAL,
        counts(SECOND),
        SENDMSG_ALLOC,
        0xBF82_0003, // s_branch -> the export
        M0_LITERAL,  // wave 0:
        counts(FIRST),
        SENDMSG_ALLOC,
    ];
    code.extend(EXP_POS0);
    code.push(ENDPGM);
    check_first_allocation_stands(&code);
}
