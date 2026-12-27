//! `v_interp_p2_f16` makes a half (`VICTORY_INTERP_F16`): the rasteriser's f32 interpolant is rounded to
//! 16 bits, takes the instruction's clamp / output modifier, and lands in the low half of the destination
//! (the high half with `op_sel[3]`, the other half kept). Before, the f32 bit pattern itself was stored, and
//! the consumers (`v_fma_mix_f32 sel_lo`, `v_cvt_f32_f16`) read mantissa noise as a half.
//! Semantics after vodka (GPL-3.0) `larp-shader/src/emit/interphigh.rs`.

use victory_shader::ir::Reg;
use victory_shader::native::{HwStage, NativeProgram, PsInput, StageIo, Usage};

use super::sim::{self, Val};
use super::tests::validate;
use super::tests_valu::{Mods, V0, V1, mov, vop1, vop3m};

const S_ENDPGM: u32 = 0xBF81_0000;
const ROW: u8 = 1;
/// `PARAM_BASE` (8) + row.
const LOCATION: u32 = 8 + ROW as u32;

fn run(words: &[u32], attr: f32, regs: &[Reg]) -> Vec<u32> {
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
                row: ROW,
                mask: 3,
                attr: 0,
                flat: false,
                fp16: true,
                pack2: false,
                row2: 2,
            }],
            input_addr: 2,
            db_shader_control: 0,
            cb_shader_mask: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (module, registers) = crate::driver::translate_with_registers(&program).expect("pixel shader translates");
    if let Some(error) = validate(&module) {
        panic!("module failed spirv-val:\n{error}");
    }
    let seed = Val::Comp(vec![Val::Float(attr), Val::Float(0.0), Val::Float(0.0), Val::Float(0.0)]);
    let outcome = sim::run_with(&module, &[(0x1_0000 + LOCATION, seed)]);
    regs.iter()
        .map(|&reg| {
            let Some(id) = registers.iter().find(|(r, _)| *r == reg).map(|(_, id)| *id) else { return 0 };
            match outcome.vars.get(&id) {
                Some(Val::Int(v)) => *v,
                Some(Val::Float(v)) => v.to_bits(),
                other => panic!("{reg:?} holds {other:?}"),
            }
        })
        .collect()
}

/// `v_interp_p1ll_f16 v4, v0, attr0.x`, `v_interp_p2_f16 v5, v1, attr0.x, v4` (with `m`), `v_cvt_f32_f16 v6, v5`.
fn program(preset_v5: Option<u32>, m: Mods) -> Vec<u32> {
    let mut w = Vec::new();
    if let Some(p) = preset_v5 {
        w.extend(mov(5, p));
    }
    w.extend(vop3m(0x342, 4, [0, V0, 0], Mods::default()));
    w.extend(vop3m(0x35a, 5, [0, V1, 256 + 4], m));
    w.extend(vop1(0x00b, 6, 256 + 5));
    w.push(S_ENDPGM);
    w
}

#[test]
fn p2_f16_makes_a_half_in_the_low_dword_half() {
    let got = run(&program(Some(0xFFFF_FFFF), Mods::default()), 1.5, &[Reg::V(5), Reg::V(6)]);
    // The low half is f16(1.5) = 0x3e00 and the high half is kept when VICTORY_INTERP_F16_KEEP
    // is on (RDNA2 §12.12), cleared with =0; the consumer reads 1.5 back.
    let expected = if super::interp::keep_high() { 0xFFFF_3E00 } else { 0x0000_3E00 };
    assert_eq!(got, [expected, 1.5f32.to_bits()]);
}

#[test]
fn p2_f16_rounds_to_nearest_even_in_sixteen_bits() {
    // 1 + 2^-11 is the tie between 1.0 (0x3c00) and 1 + 2^-10 (0x3c01): even wins.
    let got = run(&program(None, Mods::default()), 1.0 + 2f32.powi(-11), &[Reg::V(5)]);
    assert_eq!(got, [0x3C00]);
}

#[test]
fn p2_f16_applies_clamp_and_output_modifier() {
    let clamp = Mods { clamp: true, ..Mods::default() };
    assert_eq!(run(&program(None, clamp), 1.5, &[Reg::V(5)]), [0x3C00]);
    // omod 1 = x2: 0.75 * 2 = 1.5.
    let times_two = Mods { omod: 1, ..Mods::default() };
    assert_eq!(run(&program(None, times_two), 0.75, &[Reg::V(5)]), [0x3E00]);
}

#[test]
fn p2_f16_with_op_sel_3_writes_the_high_half_and_keeps_the_low() {
    let high = Mods { opsel: 8, ..Mods::default() };
    let got = run(&program(Some(0x0000_ABCD), high), 1.5, &[Reg::V(5)]);
    assert_eq!(got, [0x3E00_ABCD]);
}

#[test]
fn mov_f32_on_fp16_row_writes_half() {
    // VINTRP: (0b110010 << 26) | (v5 << 18) | (v_interp_mov_f32=2 << 16) | (attr0.x=0 << 8) | p0=2.
    let v_interp_mov_f32 = (0b110010u32 << 26) | (5 << 18) | (2 << 16) | 2;
    let got = run(&[v_interp_mov_f32, S_ENDPGM], 1.5, &[Reg::V(5)]);
    let expected = if super::interp::mov_f16() { 0x0000_3E00 } else { 1.5f32.to_bits() };
    assert_eq!(got, [expected]);
}
