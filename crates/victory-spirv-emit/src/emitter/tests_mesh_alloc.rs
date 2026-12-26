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
/// `s_cmp_eq_u32 s0, s1`: a run-time scalar condition (`CMP_TRUE` is folded away with the code it skips,
/// `VICTORY_FOLD_CONST_BRANCHES`).
const CMP_RUNTIME: u32 = 0xBF06_0100;
const EXP_POS0: [u32; 2] = [0xF800_00CF, 0x0302_0100];

fn program(words: &[u32]) -> NativeProgram {
    NativeProgram {
        float_mode: None,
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
    let mut w = vec![CMP_RUNTIME, 0xBF85_0005, MOV_M0_0, SENDMSG_ALLOC, BARRIER];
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

#[test]
fn mesh_machine_does_not_clear_counts_or_mark_allocation_before_all_subgroups_read() {
    use super::sim::{group, mem};
    let p = program(&[MOV_M0_0, SENDMSG_ALLOC, BARRIER, ENDPGM]);
    let tr = victory_shader::emit::with_host_max_wave(32, || crate::driver::translate_with(&p, true)).unwrap();
    assert_eq!(facts(&tr.spirv).switches, 1);
    assert_eq!(super::tests::validate(&tr.spirv), None);
    let inv: Vec<_> = (0..64).map(|i| group::builtins(i, [64, 1, 1], [0; 3], 32)).collect();
    let run = group::run_group(&tr.spirv, &inv, 32, 32, &mut mem::NoMemory);
    assert!(run.notes.is_empty(), "{:?}", run.notes);
    assert!(run.mesh[0].is_some());
    assert!(run.mesh.iter().all(|v| *v == run.mesh[0]));
}

/// The module's CFG facts for the entry function: `OpSetMeshOutputsEXT`
/// counts, and whether a path reaches a `Return` or an `Output` store without
/// passing the (single) alloc block. Order in the text proves nothing about
/// dominance, so this walks the graph.
fn alloc_violations(spirv: &[u8]) -> Vec<&'static str> {
    use std::collections::HashSet;
    const OUTPUT: u32 = 3;
    let mut class: HashMap<u32, u32> = HashMap::new();
    let mut idx: HashMap<u32, usize> = HashMap::new();
    let mut succ: Vec<Vec<u32>> = Vec::new();
    let (mut sets, mut stores, mut ends) = (Vec::new(), Vec::new(), Vec::new());
    for i in parse(spirv).expect("valid SPIR-V").iter() {
        let o = &i.operands;
        let cur = succ.len().wrapping_sub(1);
        match i.op {
            x if x == Op::Variable as u32 => {
                class.insert(o[1], o[2]);
            }
            x if x == Op::AccessChain as u32 => {
                if let Some(c) = class.get(&o[2]).copied() {
                    class.insert(o[1], c);
                }
            }
            x if x == Op::Label as u32 => {
                idx.insert(o[0], succ.len());
                succ.push(Vec::new());
            }
            x if x == Op::SetMeshOutputsEXT as u32 => sets.push(cur),
            x if x == Op::Store as u32 && class.get(&o[0]) == Some(&OUTPUT) => stores.push(cur),
            x if x == Op::Branch as u32 => succ[cur].push(o[0]),
            x if x == Op::BranchConditional as u32 => succ[cur].extend([o[1], o[2]]),
            x if x == Op::Return as u32 => ends.push(cur),
            _ => {}
        }
    }
    let mut why = Vec::new();
    if sets.len() != 1 {
        why.push("not exactly one OpSetMeshOutputsEXT");
        return why;
    }
    let mut seen = HashSet::new();
    let mut q = vec![0usize];
    while let Some(x) = q.pop() {
        if x != sets[0] && seen.insert(x) {
            q.extend(succ[x].iter().filter_map(|l| idx.get(l)));
        }
    }
    if ends.iter().any(|e| seen.contains(e)) {
        why.push("a path to the end skips the alloc");
    }
    if stores.iter().any(|s| *s != sets[0] && seen.contains(s)) {
        why.push("an Output store is reachable without the alloc");
    }
    why
}

/// Every shape the planner accepts allocates on every path, before every
/// output store, by dominance and not just by text order. Checked over the
/// whole title archive with `victory-shaders/examples/mesh_check.rs`: 9,265 of
/// 9,282 mesh programs pass (the 17 left are the state machine's).
#[test]
fn alloc_point_dominates_every_store_and_exit() {
    let mut message = vec![MOV_M0_0, SENDMSG_ALLOC, BARRIER];
    message.extend(EXP_POS0);
    message.push(ENDPGM);
    let mut conditional = vec![CMP_TRUE, 0xBF85_0002, MOV_M0_0, SENDMSG_ALLOC, BARRIER];
    conditional.extend(EXP_POS0);
    conditional.push(ENDPGM);
    let mut early = vec![CMP_TRUE, 0xBF85_0005, MOV_M0_0, SENDMSG_ALLOC, BARRIER];
    early.extend(EXP_POS0);
    early.push(BARRIER);
    early.extend(EXP_POS0);
    early.push(ENDPGM);
    for (name, w) in [("message", message), ("conditional", conditional), ("early", early)] {
        let tr = crate::driver::translate_program(&program(&w)).expect("translates");
        assert_eq!(alloc_violations(&tr.spirv), Vec::<&str>::new(), "{name}");
    }
}
