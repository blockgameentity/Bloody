//! Structured mesh shaders (`mesh_alloc`): `OpSetMeshOutputsEXT` once, in
//! uniform flow, before any output store, with exports bounded by the
//! allocated counts. No state machine (`OpSwitch`) for any of them.

use std::collections::HashMap;

use victory_shader::native::{HwStage, MeshIo, NativeProgram, StageIo};
use victory_spirv::ops::Op;
use victory_spirv::parse::parse;

const MOV_M0_0: u32 = 0xBEFC_0380;
const SENDMSG_ALLOC: u32 = 0xBF90_0009;
const BARRIER: u32 = 0xBF8A_0000;
const ENDPGM: u32 = 0xBF81_0000;
const CMP_TRUE: u32 = 0xBF06_8080; // s_cmp_eq_u32 0, 0
const EXP_POS0: [u32; 2] = [0xF800_00CF, 0x0302_0100];

fn program(words: &[u32]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 8,
        layout: vec![],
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
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// What the module's instruction stream says, in order.
struct Facts {
    switches: usize,
    barriers: usize,
    set_outputs: usize,
    /// Stores to `Output` memory before the `OpSetMeshOutputsEXT`.
    output_stores_before: usize,
    /// Stores to `Output` memory after it.
    output_stores_after: usize,
}

fn facts(spirv: &[u8]) -> Facts {
    const OUTPUT: u32 = 3;
    let mut class: HashMap<u32, u32> = HashMap::new();
    let mut f = Facts {
        switches: 0,
        barriers: 0,
        set_outputs: 0,
        output_stores_before: 0,
        output_stores_after: 0,
    };
    for i in parse(spirv).expect("valid SPIR-V").iter() {
        match i.op {
            x if x == Op::Variable as u32 => {
                class.insert(i.operands[1], i.operands[2]);
            }
            x if x == Op::AccessChain as u32 || x == Op::InBoundsAccessChain as u32 => {
                if let Some(c) = class.get(&i.operands[2]).copied() {
                    class.insert(i.operands[1], c);
                }
            }
            x if x == Op::Store as u32 && class.get(&i.operands[0]) == Some(&OUTPUT) => {
                if f.set_outputs == 0 {
                    f.output_stores_before += 1;
                } else {
                    f.output_stores_after += 1;
                }
            }
            x if x == Op::Switch as u32 => f.switches += 1,
            x if x == Op::ControlBarrier as u32 => f.barriers += 1,
            x if x == Op::SetMeshOutputsEXT as u32 => f.set_outputs += 1,
            _ => {}
        }
    }
    f
}

fn translate(words: &[u32]) -> Facts {
    let tr = crate::driver::translate_program(&program(words)).expect("translates");
    if let Some(err) = super::tests::validate(&tr.spirv) {
        panic!("invalid mesh SPIR-V: {err}");
    }
    facts(&tr.spirv)
}

/// The message in a block every lane runs: it allocates itself, no barrier is
/// added, and the export after it is the only output store.
#[test]
fn uniform_message_allocates_in_place() {
    let mut w = vec![MOV_M0_0, SENDMSG_ALLOC, BARRIER];
    w.extend(EXP_POS0);
    w.push(ENDPGM);
    let f = translate(&w);
    assert_eq!(f.switches, 0, "structured, not the state machine");
    assert_eq!(f.set_outputs, 1);
    assert_eq!(f.output_stores_before, 0);
    assert_eq!(f.output_stores_after, 1);
}

/// A conditional message (wave 0 only on the console) followed by a barrier
/// every lane reaches: counts are zeroed behind a barrier at entry, the
/// uniform barrier makes them visible, and `OpSetMeshOutputsEXT` follows it.
#[test]
fn conditional_message_allocates_after_the_uniform_barrier() {
    let mut w = vec![CMP_TRUE, 0xBF85_0002, MOV_M0_0, SENDMSG_ALLOC, BARRIER];
    w.extend(EXP_POS0);
    w.push(ENDPGM);
    let f = translate(&w);
    assert_eq!(f.switches, 0);
    assert_eq!(f.set_outputs, 1, "exactly once");
    assert_eq!(f.barriers, 2, "one to zero the counts, one to publish them");
    assert_eq!(f.output_stores_before, 0);
    assert!(f.output_stores_after >= 1);
}

/// The empty-meshlet path: a divergent barrier and an export before the
/// uniform barrier. The barrier is not emitted and the export waits for the
/// allocation, so no output is written before `OpSetMeshOutputsEXT`.
#[test]
fn early_export_and_divergent_barrier_wait_for_the_alloc_point() {
    let mut w = vec![CMP_TRUE, 0xBF85_0005, MOV_M0_0, SENDMSG_ALLOC, BARRIER];
    w.extend(EXP_POS0);
    w.push(BARRIER);
    w.extend(EXP_POS0);
    w.push(ENDPGM);
    let f = translate(&w);
    assert_eq!(f.switches, 0);
    assert_eq!(f.set_outputs, 1);
    assert_eq!(f.barriers, 2, "entry zeroing + the uniform barrier only");
    assert_eq!(f.output_stores_before, 0);
    assert!(
        f.output_stores_after >= 2,
        "both exports are still performed"
    );
}

/// A barrier in divergent flow with an LDS access after it cannot be merged
/// with the uniform round: the program keeps the state machine.
#[test]
fn divergent_barrier_followed_by_lds_keeps_the_machine() {
    // s_cmp; s_cbranch_scc1 over [mov m0; sendmsg; barrier; ds_write_b32]; barrier; endpgm
    let w = vec![
        CMP_TRUE,
        0xBF85_0005,
        MOV_M0_0,
        SENDMSG_ALLOC,
        BARRIER,
        0xD834_0000, // ds_write_b32 v0, v0
        0x0000_0000,
        BARRIER,
        ENDPGM,
    ];
    let tr = crate::driver::translate_program(&program(&w)).expect("translates");
    assert_eq!(facts(&tr.spirv).switches, 1);
}
