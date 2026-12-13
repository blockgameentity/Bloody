//! `v_interp_p2_f16` writes a half (omod, clamp, one f16 rounding, `op_sel[3]` picks the half)
//! instead of a full f32 (`interp.rs`, `VICTORY_INTERP_F16`). The half placement itself is the
//! shared `finish_half_field`, proved against the ISA model in `tests_half`
//! (`scalar_f16_modifiers_opsel_omod_clamp`, `op_sel_picks_the_half_each_operand_reads...`); here
//! the interpolation reaches it: translated programs validate and hold the f16 rounding.

use victory_shader::native::{HwStage, NativeProgram, PsInput, StageIo, Usage};
use victory_spirv::Op;
use victory_spirv::parse::parse;

use super::tests::validate;

const S_ENDPGM: u32 = 0xBF81_0000;
/// GLSL.std.450 `PackHalf2x16`.
const PACK_HALF_2X16: u32 = 58;

fn pixel(pack2: bool, words: &[u32]) -> NativeProgram {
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
                flat: false,
                fp16: true,
                pack2,
                row2: 2,
            }],
            input_addr: 2,
            db_shader_control: 0,
            cb_shader_mask: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `v_interp_p1ll_f16 v2, v0, attr0.x[high]; v_interp_p2_f16 v2, attr0.x[high], v1, v2` with the
/// given `op_sel` (bit 3 = destination), clamp and omod; then `exp mrt0 v2..`.
fn program(high: bool, opsel: u32, clamp: bool, omod: u32) -> Vec<u32> {
    let attr = u32::from(high) << 8;
    vec![
        0xD400_0000 | 0x342 << 16 | 2,
        attr | 256 << 9 | 128 << 18,
        0xD400_0000 | 0x35A << 16 | opsel << 11 | u32::from(clamp) << 15 | 2,
        attr | 257 << 9 | 258 << 18 | omod << 27,
        0xF800_180F,
        0x0302_0102,
        S_ENDPGM,
    ]
}

fn packs(words: &[u32]) -> usize {
    let t = crate::driver::translate_full(&pixel(true, words), false, None).expect("translates");
    if let Some(error) = validate(&t.spirv) {
        panic!("module failed spirv-val:\n{error}");
    }
    let ins = parse(&t.spirv).expect("parses");
    ins.iter()
        .filter(|i| i.op == Op::ExtInst as u32 && i.operands.get(3) == Some(&PACK_HALF_2X16))
        .count()
}

#[test]
fn p2_f16_rounds_to_a_half_for_every_op_sel_half_high_omod_and_clamp() {
    if !super::interp::on() {
        return;
    }
    for high in [false, true] {
        for (opsel, clamp, omod) in [(0, false, 0), (8, false, 0), (0, true, 1), (8, true, 3)] {
            let n = packs(&program(high, opsel, clamp, omod));
            assert!(n >= 1, "high={high} opsel={opsel} clamp={clamp} omod={omod}: no f16 rounding emitted");
        }
    }
}
