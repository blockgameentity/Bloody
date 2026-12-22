//! A `pack2` FP16 output's second row comes from `PSV0` (`victory_shader::pack2`): which
//! `Location`s a vertex or mesh module declares, and how often it stores each.

use std::collections::BTreeMap;
use std::sync::Arc;

use victory_shader::native::{HwStage, MeshIo, NativeProgram, StageIo, Usage, VsOutput};
use victory_shader::psv::{Psv, PsvComponent, PsvElement, PsvInterp};
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

/// `Location` of row 0.
const BASE: u32 = 8;

fn psv(stage: u8, half: &[u8], full: &[u8]) -> Psv {
    let element = |row: u8, component| PsvElement {
        name: "TEXCOORD".into(),
        semantic_index: u32::from(row),
        rows: 1,
        start_row: row,
        cols: 4,
        start_col: 0,
        allocated: true,
        semantic_kind: 0,
        component,
        interp: PsvInterp::Linear,
        dynamic_mask: 0,
        stream: 0,
    };
    let outputs = half.iter().map(|&r| element(r, PsvComponent::F16)).chain(full.iter().map(|&r| element(r, PsvComponent::F32)));
    Psv { stage, outputs: outputs.collect(), ..Psv::default() }
}

/// A program exporting `param<n>` from `v0..v3` for each `(row, pack2)`.
fn program(stage: HwStage, rows: &[(u8, bool)]) -> NativeProgram {
    let outputs: Vec<VsOutput> = rows
        .iter()
        .enumerate()
        .map(|(n, &(row, pack2))| VsOutput { usage: Usage::Generic, row, param: n as u8, fp16: pack2, pack2 })
        .collect();
    let mut words = vec![0xF800_00CF, 0x0302_0100]; // exp pos0, v0, v1, v2, v3
    for n in 0..rows.len() as u32 {
        words.extend([0xF800_020F | (n << 4), 0x0302_0100]);
    }
    words.push(0xBF81_0000);
    let io = if stage == HwStage::Ms {
        words.drain(..2);
        StageIo::Ms(MeshIo {
            outputs,
            clip_cntl: 0,
            threads: 128,
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
            lds_bytes: 0,
        })
    } else {
        StageIo::Vs { inputs: vec![], outputs, clip_cntl: 0 }
    };
    NativeProgram {
        float_mode: None,
        stage,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io,
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn translate(program: &NativeProgram, psv: Psv) -> Vec<u8> {
    // These are the tests of the `PSV0` row rule, which `VICTORY_PACK2_CHANNELS` replaces.
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_PACK2_CHANNELS", "0") };
    let t = crate::driver::translate_full(program, false, Some(Arc::new(psv))).expect("translates");
    if let Some(err) = super::tests::validate(&t.spirv) {
        panic!("invalid SPIR-V: {err}");
    }
    t.spirv
}

/// `Location -> number of stores` of every `Output` variable with a `Location`; panics when one
/// `Location` is on two variables.
fn outputs(module: &[u8]) -> BTreeMap<u32, usize> {
    let parsed = victory_spirv::parse::parse(module).expect("valid SPIR-V");
    let output_vars: Vec<u32> = parsed
        .iter()
        .filter(|i| i.op == Op::Variable as u32 && i.operands.get(2) == Some(&(StorageClass::Output as u32)))
        .map(|i| i.operands[1])
        .collect();
    let mut stores = BTreeMap::new();
    let decorated = parsed
        .iter()
        .filter(|i| i.op == Op::Decorate as u32 && i.operands.get(1) == Some(&30) && output_vars.contains(&i.operands[0]));
    for d in decorated {
        let (variable, location) = (d.operands[0], d.operands[2]);
        let mut pointers = vec![variable];
        pointers.extend(
            parsed
                .iter()
                .filter(|i| i.op == Op::AccessChain as u32 && i.operands.get(2) == Some(&variable))
                .map(|i| i.operands[1]),
        );
        let n = parsed.iter().filter(|i| i.op == Op::Store as u32 && pointers.contains(&i.operands[0])).count();
        assert!(stores.insert(location, n).is_none(), "Location {location} on two outputs");
    }
    stores
}

fn expect(rows: &[u8]) -> BTreeMap<u32, usize> {
    rows.iter().map(|&r| (BASE + u32::from(r), 1)).collect()
}

/// Rows 1 (`pack2`), 2 (F32, exported) and 3 (F16, unnamed), the title's skinned ped.
#[test]
fn a_vertex_output_writes_its_non_adjacent_second_row() {
    let got = outputs(&translate(&program(HwStage::Vs, &[(1, true), (2, false)]), psv(1, &[1, 3], &[2])));
    assert_eq!(got, expect(&[1, 2, 3]));
}

/// The console's `PSV0` calls a mesh program stage 13.
#[test]
fn a_mesh_output_writes_its_non_adjacent_second_row() {
    for stage in [7, 13] {
        let got = outputs(&translate(&program(HwStage::Ms, &[(1, true), (2, false)]), psv(stage, &[1, 3], &[2])));
        assert_eq!(got, expect(&[1, 2, 3]), "PSV stage {stage}");
    }
}

#[test]
fn an_adjacent_second_row_is_the_module_of_row_plus_one() {
    for stage in [HwStage::Vs, HwStage::Ms] {
        let p = program(stage, &[(1, true)]);
        let kind = if stage == HwStage::Vs { 1 } else { 13 };
        let with = translate(&p, psv(kind, &[1, 2], &[]));
        assert_eq!(outputs(&with), expect(&[1, 2]));
        let without = crate::driver::translate_program(&p).expect("translates").spirv;
        assert_eq!(with, without, "{stage:?}");
    }
}

#[test]
fn two_pack2_outputs_take_two_rows() {
    for (stage, kind) in [(HwStage::Vs, 1), (HwStage::Ms, 13)] {
        let got = outputs(&translate(&program(stage, &[(1, true), (2, true)]), psv(kind, &[1, 2, 3, 4], &[])));
        assert_eq!(got, expect(&[1, 2, 3, 4]), "{stage:?}");
    }
}

/// `ptfx_VS`: the row after the `pack2` one is exported by itself and no half row is left.
#[test]
fn without_a_second_row_nothing_else_is_declared_or_written() {
    for (stage, kind) in [(HwStage::Vs, 1), (HwStage::Ms, 13)] {
        let got = outputs(&translate(&program(stage, &[(1, true), (2, false)]), psv(kind, &[1, 2], &[])));
        assert_eq!(got, expect(&[1, 2]), "{stage:?}");
        // Nor a row past the signature.
        let got = outputs(&translate(&program(stage, &[(1, true)]), psv(kind, &[1], &[])));
        assert_eq!(got, expect(&[1]), "{stage:?}");
    }
}

#[test]
fn the_switch_restores_row_plus_one() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_PACK2_PSV_ROW", "0") };
    let got = outputs(&translate(&program(HwStage::Vs, &[(1, true), (2, false)]), psv(1, &[1, 3], &[2])));
    // Row 2 is written twice: by its own export and by the high halves.
    assert_eq!(got, BTreeMap::from([(BASE + 1, 1), (BASE + 2, 2)]));
}
