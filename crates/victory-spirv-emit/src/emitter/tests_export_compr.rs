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
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, patches: vec![] },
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
