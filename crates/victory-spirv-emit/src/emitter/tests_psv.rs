//! Signature types from the container's `PSV0` part: flat integer varyings and
//! integer render targets.

use std::sync::Arc;

use victory_shader::native::{HwStage, NativeProgram, PsInput, StageIo, Usage, VsOutput};
use victory_shader::psv::{Psv, PsvComponent, PsvElement, PsvInterp};
use victory_spirv::Op;
use victory_spirv::enums::Decoration;
use victory_spirv::parse::{Instruction, parse};

use super::tests::validate;

const S_ENDPGM: u32 = 0xBF81_0000;

fn element(row: u8, kind: u8, index: u32, component: PsvComponent, interp: PsvInterp) -> PsvElement {
    PsvElement {
        name: String::new(),
        semantic_index: index,
        rows: 1,
        start_row: row,
        cols: 4,
        start_col: 0,
        allocated: true,
        semantic_kind: kind,
        component,
        interp,
        dynamic_mask: 0,
        stream: 0,
    }
}

fn pixel(words: &[u32]) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 1,
                mask: 3,
                attr: 0,
                flat: true,
                fp16: false,
                pack2: false,
                row2: 1,
            }],
            input_addr: 2,
            db_shader_control: 0,
            cb_shader_mask: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `v_interp` of `attr0.x`, then `exp mrt0` of the result.
const PIXEL: [u32; 5] = [0xC808_0000, 0xC809_0001, 0xF800_180F, 0x0302_0102, S_ENDPGM];

fn vertex() -> NativeProgram {
    let words: Vec<u32> = vec![
        0xF800_00CF, 0x0302_0100, // exp pos0
        0xF800_020F, 0x0302_0100, // exp param0 (row 8)
        0xF800_021F, 0x0302_0100, // exp param1 (row 9)
        S_ENDPGM,
    ];
    NativeProgram {
        float_mode: None,
        stage: HwStage::Vs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Vs {
            clip_cntl: 0,
            inputs: vec![],
            outputs: vec![
                VsOutput { usage: Usage::Generic, row: 8, param: 0, fp16: false, pack2: false },
                VsOutput { usage: Usage::Generic, row: 9, param: 1, fp16: false, pack2: false },
            ],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn translate(program: &NativeProgram, psv: Option<Psv>) -> Vec<u8> {
    let t = crate::driver::translate_full(program, false, psv.map(Arc::new)).expect("translates");
    if let Some(error) = validate(&t.spirv) {
        panic!("module failed spirv-val:\n{error}");
    }
    t.spirv
}

fn location_of(ins: &[Instruction], location: u32, class: u32) -> u32 {
    let var = ins
        .iter()
        .find(|i| {
            i.op == Op::Decorate as u32
                && i.operands.get(1) == Some(&(Decoration::Location as u32))
                && i.operands.get(2) == Some(&location)
                && ins.iter().any(|v| {
                    v.op == Op::Variable as u32
                        && v.operands[1] == i.operands[0]
                        && v.operands[2] == class
                })
        })
        .unwrap_or_else(|| panic!("no variable at location {location}"));
    var.operands[0]
}

fn flat(ins: &[Instruction], id: u32) -> bool {
    ins.iter().any(|i| {
        i.op == Op::Decorate as u32
            && i.operands[0] == id
            && i.operands.get(1) == Some(&(Decoration::Flat as u32))
    })
}

/// `(scalar width, signed)` of the vector a variable points to.
fn element_type(ins: &[Instruction], var: u32) -> (u32, u32) {
    let find = |op: Op, id: u32, slot: usize| {
        ins.iter()
            .find(|i| i.op == op as u32 && i.operands[slot] == id)
            .unwrap_or_else(|| panic!("no {op:?} for %{id}"))
    };
    let ptr_ty = find(Op::Variable, var, 1).operands[0];
    let vec = find(Op::TypePointer, ptr_ty, 0).operands[2];
    let scalar = find(Op::TypeVector, vec, 0).operands[1];
    let int = ins.iter().find(|i| i.op == Op::TypeInt as u32 && i.operands[0] == scalar);
    match int {
        Some(i) => (i.operands[1], 1 + i.operands[2]),
        None => (32, 0), // float
    }
}

fn pixel_psv(input: PsvInterp, component: PsvComponent, target: PsvComponent) -> Psv {
    Psv {
        stage: 0,
        inputs: vec![element(1, 0, 0, component, input)],
        outputs: vec![element(0, 16, 0, target, PsvInterp::Undefined)],
        ..Psv::default()
    }
}

#[test]
fn nointerpolation_input_is_flat_and_uint_target_is_uvec4() {
    let bytes = translate(&pixel(&PIXEL), Some(pixel_psv(PsvInterp::Constant, PsvComponent::U32, PsvComponent::U32)));
    let ins = parse(&bytes).expect("parses");
    // Attribute row 1 is Location 8 + 1.
    assert!(flat(&ins, location_of(&ins, 9, 1)), "a constant input must be Flat");
    let target = location_of(&ins, 0, 3);
    assert_eq!(element_type(&ins, target), (32, 1), "SV_Target of uint is uvec4");
}

#[test]
fn sint_target_is_ivec4() {
    let bytes = translate(&pixel(&PIXEL), Some(pixel_psv(PsvInterp::Linear, PsvComponent::F32, PsvComponent::I32)));
    let ins = parse(&bytes).expect("parses");
    assert_eq!(element_type(&ins, location_of(&ins, 0, 3)), (32, 2));
    assert!(!flat(&ins, location_of(&ins, 9, 1)), "a linear input stays smooth");
}

#[test]
fn without_psv_nothing_changes() {
    let bytes = translate(&pixel(&PIXEL), None);
    let ins = parse(&bytes).expect("parses");
    assert!(!flat(&ins, location_of(&ins, 9, 1)));
    assert_eq!(element_type(&ins, location_of(&ins, 0, 3)), (32, 0), "a float vec4");
}

#[test]
fn float_target_stays_float() {
    let bytes = translate(&pixel(&PIXEL), Some(pixel_psv(PsvInterp::Linear, PsvComponent::F32, PsvComponent::F32)));
    let ins = parse(&bytes).expect("parses");
    assert_eq!(element_type(&ins, location_of(&ins, 0, 3)), (32, 0));
}

#[test]
fn constant_vertex_output_is_flat_and_linear_one_is_not() {
    let psv = Psv {
        stage: 1,
        outputs: vec![
            element(8, 0, 0, PsvComponent::U32, PsvInterp::Constant),
            element(9, 0, 1, PsvComponent::F32, PsvInterp::Linear),
        ],
        ..Psv::default()
    };
    let bytes = translate(&vertex(), Some(psv));
    let ins = parse(&bytes).expect("parses");
    // Output rows 8 and 9 are Locations 16 and 17.
    assert!(flat(&ins, location_of(&ins, 16, 3)), "the integer row is Flat");
    assert!(!flat(&ins, location_of(&ins, 17, 3)), "the float row is smooth");
}

#[test]
fn mixed_packed_row_is_not_flat() {
    // Two elements share register 8; only one is nointerpolation.
    let mut a = element(8, 0, 0, PsvComponent::U32, PsvInterp::Constant);
    a.cols = 2;
    let mut b = element(8, 0, 1, PsvComponent::F32, PsvInterp::Linear);
    b.start_col = 2;
    b.cols = 2;
    let psv = Psv { stage: 1, outputs: vec![a, b], ..Psv::default() };
    let bytes = translate(&vertex(), Some(psv));
    let ins = parse(&bytes).expect("parses");
    assert!(!flat(&ins, location_of(&ins, 16, 3)));
}
