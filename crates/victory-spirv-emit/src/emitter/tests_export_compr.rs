//! `exp mrtN, v, v, w, w compr`: two packed-f16 dwords are four colour channels
//! (`v` = R low / G high, `w` = B low / A high), not two f32 values written twice.

use victory_shader::native::{HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};
use super::tests::validate;
use super::tests_valu::vop1;

const LIT: u32 = 255;

fn compr_outputs(words: &[u32]) -> Vec<Vec<f32>> {
    let mut found = Vec::new();
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, cb_shader_mask: 0, patches: vec![] },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (module, registers) = crate::driver::translate_with_registers(&program).expect("translates");
    if let Some(error) = validate(&module) {
        panic!("module failed spirv-val:\n{error}");
    }
    let outcome = sim::run_with(&module, &[]);
    let regs: Vec<u32> = registers.iter().map(|(_, id)| *id).collect();
    for (id, val) in &outcome.vars {
        if regs.contains(id) {
            continue;
        }
        if let Val::Comp(c) = val
            && c.len() == 4
        {
            found.push(c
                .iter()
                .map(|v| match v {
                    Val::Float(f) => *f,
                    other => panic!("channel {other:?}"),
                })
                .collect());
        }
    }
    found
}

#[test]
fn compr_export_unpacks_both_halves_of_both_dwords() {
    let mut words = Vec::new();
    words.extend(vop1(0x001, 2, LIT)); // v2 = R 1.0 (low), G 2.0 (high)
    words.push(0x4000_3C00);
    words.extend(vop1(0x001, 3, LIT)); // v3 = B 3.0 (low), A 4.0 (high)
    words.push(0x4400_4200);
    words.extend([0xF800_040F, 0x0000_0302]); // exp mrt0, v2, v2, v3, v3 compr
    words.push(0xBF81_0000);
    let outs = compr_outputs(&words);
    assert!(outs.contains(&vec![1.0, 2.0, 3.0, 4.0]), "vec4 variables: {outs:?}");
}

mod integer {
    use std::sync::Arc;

    use victory_shader::native::{HwStage, NativeProgram, PsInput, StageIo, Usage};
    use victory_shader::psv::{Psv, PsvComponent, PsvElement, PsvInterp};

    use super::super::sim::{self, Val};
    use super::super::tests::validate;
    use super::super::tests_valu::vop1;
    use super::LIT;

    fn run(words: &[u32], target: PsvComponent) -> Vec<Vec<u32>> {
        let program = NativeProgram {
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
        };
        let element = PsvElement {
            name: String::new(),
            semantic_index: 0,
            rows: 1,
            start_row: 0,
            cols: 4,
            start_col: 0,
            allocated: true,
            semantic_kind: 16,
            component: target,
            interp: PsvInterp::Undefined,
            dynamic_mask: 0,
            stream: 0,
        };
        let psv = Psv { stage: 0, outputs: vec![element], ..Psv::default() };
        let t = crate::driver::translate_full(&program, false, Some(Arc::new(psv))).expect("translates");
        if let Some(error) = validate(&t.spirv) {
            panic!("module failed spirv-val:\n{error}");
        }
        let outcome = sim::run_with(&t.spirv, &[]);
        outcome
            .vars
            .values()
            .filter_map(|v| match v {
                Val::Comp(c) if c.len() == 4 && c.iter().all(|x| matches!(x, Val::Int(_))) => {
                    Some(c.iter().map(|x| if let Val::Int(i) = x { *i } else { 0 }).collect())
                }
                _ => None,
            })
            .collect()
    }

    fn program(lo_hi: [u32; 2]) -> Vec<u32> {
        let mut words = Vec::new();
        words.extend(vop1(0x001, 2, LIT));
        words.push(lo_hi[0]);
        words.extend(vop1(0x001, 3, LIT));
        words.push(lo_hi[1]);
        words.extend([0xF800_040F, 0x0000_0302]);
        words.push(0xBF81_0000);
        words
    }

    /// uint target: 16-bit halves zero-extended, low half first.
    #[test]
    fn uint_compr_splits_the_halves() {
        let outs = run(&program([0x0002_FFFF, 0x1234_0005]), PsvComponent::U32);
        assert!(outs.contains(&vec![65535, 2, 5, 0x1234]), "{outs:?}");
    }

    /// sint target: 16-bit halves sign-extended.
    #[test]
    fn sint_compr_sign_extends_the_halves() {
        let outs = run(&program([0xFFFF_FFFE, 0x8000_7FFF]), PsvComponent::I32);
        let want = vec![(-2i32) as u32, (-1i32) as u32, 32767, (-32768i32) as u32];
        assert!(outs.contains(&want), "{outs:?}");
    }
}
