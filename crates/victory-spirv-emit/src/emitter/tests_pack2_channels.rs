//! `VICTORY_PACK2_CHANNELS`: what a vertex or mesh module exports for each dword of a `pack2`
//! parameter arrives in the pixel program's `attr.k` low and high halves, whatever the signature
//! says about second rows (`victory_shader::pack2`).

use std::sync::Arc;

use victory_shader::ir::Reg;
use victory_shader::native::{HwStage, MeshIo, NativeProgram, PsInput, StageIo, Usage, VsOutput};
use victory_shader::psv::{Psv, PsvComponent, PsvElement, PsvInterp};
use victory_spirv::enums::StorageClass;
use victory_spirv::ops::Op;

use super::sim::{self, Val};
use super::tests::validate;
use super::tests_valu::{Mods, V0, V1, mov, vop1, vop3m};

const S_ENDPGM: u32 = 0xBF81_0000;

/// The dword `k` of `param<n>` holds `value(n, k, 0)` low and `value(n, k, 1)` high.
fn value(param: usize, dword: usize, half: usize) -> f32 {
    (1 + param * 8 + dword * 2 + half) as f32
}

fn native(stage: HwStage, io: StageIo, words: &[u32]) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage,
        wave64: false,
        vgprs: 64,
        layout: vec![],
        used: vec![],
        io,
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Exports every `pack2` row of `rows` as `param<n>`, four dwords each.
fn exporter(stage: HwStage, rows: &[u8]) -> NativeProgram {
    let outputs: Vec<VsOutput> = rows
        .iter()
        .enumerate()
        .map(|(n, &row)| VsOutput { usage: Usage::Generic, row, param: n as u8, fp16: true, pack2: true })
        .collect();
    let mut words = Vec::new();
    for n in 0..rows.len() {
        for k in 0..4 {
            let dword = sim::f32_to_f16(value(n, k, 0)) | sim::f32_to_f16(value(n, k, 1)) << 16;
            words.extend(mov((n * 4 + k) as u32, dword));
        }
        let first = (n * 4) as u32;
        words.extend([0xF800_020F | (n as u32) << 4, first | (first + 1) << 8 | (first + 2) << 16 | (first + 3) << 24]);
    }
    words.push(S_ENDPGM);
    let io = if stage == HwStage::Ms {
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
    native(stage, io, &words)
}

/// The register `attr<n>.<k>` half `h` is read into, as an f32.
fn register(attr: usize, dword: usize, half: usize) -> u8 {
    (16 + attr * 8 + dword * 2 + half) as u8
}

/// Reads every half of every dword of the attributes `(row, row2)` with `v_interp_p2_f16`.
fn reader(attrs: &[(u8, u8)]) -> NativeProgram {
    let inputs = attrs
        .iter()
        .enumerate()
        .map(|(n, &(row, row2))| PsInput { usage: Usage::Generic, row, mask: 3, attr: n as u8, flat: false, fp16: true, pack2: true, row2 })
        .collect();
    let mut words = Vec::new();
    for n in 0..attrs.len() {
        for k in 0..4 {
            for h in 0..2 {
                let src = (n | k << 6 | h << 8) as u32;
                words.extend(vop3m(0x342, 4, [src, V0, 0], Mods::default()));
                words.extend(vop3m(0x35a, 5, [src, V1, 256 + 4], Mods::default()));
                words.extend(vop1(0x00b, u32::from(register(n, k, h)), 256 + 5));
            }
        }
    }
    words.push(S_ENDPGM);
    native(HwStage::Ps, StageIo::Ps { inputs, input_addr: 2, db_shader_control: 0, cb_shader_mask: 0, patches: vec![] }, &words)
}

fn element(row: u8, col: u8, cols: u8, interp: PsvInterp) -> PsvElement {
    PsvElement {
        name: "TEXCOORD".into(),
        semantic_index: u32::from(row * 4 + col),
        rows: 1,
        start_row: row,
        cols,
        start_col: col,
        allocated: true,
        semantic_kind: 0,
        component: PsvComponent::F16,
        interp,
        dynamic_mask: 0,
        stream: 0,
    }
}

fn psv(stage: HwStage, elements: &[PsvElement]) -> Arc<Psv> {
    let mut p = Psv::default();
    if stage == HwStage::Ps {
        p.inputs = elements.to_vec();
    } else {
        p.stage = if stage == HwStage::Vs { 1 } else { 13 };
        p.outputs = elements.to_vec();
    }
    Arc::new(p)
}

fn translate(program: &NativeProgram, elements: &[PsvElement]) -> (Vec<u8>, Vec<(Reg, u32)>) {
    let t = crate::driver::translate_full(program, false, Some(psv(program.stage, elements))).expect("translates");
    if let Some(err) = validate(&t.spirv) {
        panic!("invalid SPIR-V: {err}");
    }
    let registers = if program.stage == HwStage::Ps {
        crate::driver::translate_with_registers(program).expect("translates").1
    } else {
        Vec::new()
    };
    (t.spirv, registers)
}

/// `(Location, variable, is Flat)` of every located variable of `class`.
fn located(module: &[u8], class: StorageClass) -> Vec<(u32, u32, bool)> {
    let parsed = victory_spirv::parse::parse(module).expect("parses");
    let vars: Vec<u32> = parsed
        .iter()
        .filter(|i| i.op == Op::Variable as u32 && i.operands.get(2) == Some(&(class as u32)))
        .map(|i| i.operands[1])
        .collect();
    let decorated = |v: u32, d: u32| parsed.iter().find(|i| i.op == Op::Decorate as u32 && i.operands[0] == v && i.operands[1] == d);
    let mut out: Vec<_> = vars
        .iter()
        .filter_map(|&v| Some((decorated(v, 30)?.operands[2], v, decorated(v, 14).is_some())))
        .collect();
    out.sort_unstable();
    out
}

/// Runs the exporter, hands each `Location` to the reader's input and checks every half.
fn link(stage: HwStage, rows: &[u8], attrs: &[(u8, u8)], elements: &[PsvElement]) {
    let (producer, _) = translate(&exporter(stage, rows), elements);
    let outcome = sim::run(&producer);
    let outputs = located(&producer, StorageClass::Output);
    let seeds: Vec<(u32, Val)> = outputs
        .iter()
        .map(|&(location, var, _)| {
            let value = match &outcome.vars[&var] {
                // A mesh output is an array over vertices; lane 0 wrote vertex 0.
                Val::Comp(vertices) if matches!(vertices[0], Val::Comp(_)) => vertices[0].clone(),
                other => other.clone(),
            };
            (0x1_0000 + location, value)
        })
        .collect();
    let program = reader(attrs);
    let (consumer, registers) = translate(&program, elements);
    for (location, ..) in located(&consumer, StorageClass::Input) {
        assert!(outputs.iter().any(|o| o.0 == location), "{stage:?}: Location {location} is never written");
    }
    let read = sim::run_with(&consumer, &seeds);
    for (n, &(row, _)) in attrs.iter().enumerate() {
        let param = rows.iter().position(|&r| r == row).expect("linked row");
        for k in 0..4 {
            for h in 0..2 {
                let reg = Reg::V(register(n, k, h));
                let id = registers.iter().find(|r| r.0 == reg).expect("register").1;
                let want = Some(value(param, k, h).to_bits());
                assert_eq!(read.vars[&id].bits(), want, "{stage:?} attr{n} row {row} dword {k} half {h}");
            }
        }
    }
}

/// `row2` as the console names it: the row itself, the next one, a later one.
#[test]
fn every_half_arrives_whatever_the_second_row() {
    for stage in [HwStage::Vs, HwStage::Ms] {
        for row2 in [1, 2, 4] {
            let elements = [element(1, 0, 4, PsvInterp::Linear), element(row2.max(2), 0, 4, PsvInterp::Linear)];
            link(stage, &[1], &[(1, row2)], &elements);
        }
    }
}

/// Two two-channel elements in one row, and two `pack2` rows (9 the title's ped, beside 0).
#[test]
fn two_elements_in_a_row_and_two_pack2_rows() {
    let elements = [element(0, 0, 2, PsvInterp::Linear), element(0, 2, 2, PsvInterp::Linear), element(9, 0, 3, PsvInterp::Linear)];
    for stage in [HwStage::Vs, HwStage::Ms] {
        link(stage, &[0, 9], &[(0, 0), (9, 9)], &elements);
        // The pixel program may name a subset.
        link(stage, &[0, 9], &[(9, 9)], &elements);
    }
}

#[test]
fn the_high_halves_of_a_flat_row_are_flat_at_both_ends() {
    let elements = [element(1, 0, 4, PsvInterp::Constant)];
    let (producer, _) = translate(&exporter(HwStage::Vs, &[1]), &elements);
    let (consumer, _) = translate(&reader(&[(1, 1)]), &elements);
    for module in [(producer, StorageClass::Output), (consumer, StorageClass::Input)] {
        let found: Vec<(u32, bool)> = located(&module.0, module.1).iter().map(|&(l, _, flat)| (l, flat)).collect();
        assert_eq!(found, [(victory_shader::pack2::high_location(1), true), (9, true)]);
    }
}

#[test]
fn high_locations_are_below_the_parameters() {
    for row in 0..18 {
        let high = victory_shader::pack2::high_row(row).expect("in the table");
        assert!(victory_shader::pack2::high_location(high) < 8, "row {row}");
    }
    assert_eq!(victory_shader::pack2::high_row(18), None);
}

/// The old transport reads the low half where `row2 == row`: what this switch fixes.
#[test]
#[should_panic(expected = "half 1")]
fn the_old_transport_loses_the_high_half_when_row2_is_the_row() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_PACK2_CHANNELS", "0") };
    link(HwStage::Vs, &[1], &[(1, 1)], &[element(1, 0, 4, PsvInterp::Linear), element(2, 0, 4, PsvInterp::Linear)]);
}
