//! Pixel shader hardware system inputs (`pixel_inputs`): `gl_FragCoord`,
//! `gl_FrontFacing`, `POS_FIXED_PT`, `SampleCoverage`, and `Ancillary`.

use victory_shader::ir::Reg;
use victory_shader::native::{HwStage, NativeProgram, StageIo};
use victory_spirv::enums::BuiltIn;

use super::sim::{self, Val};
use super::tests::validate;
use super::tests_valu::{V0, V1, V2, V3, vop1};

const S_ENDPGM: u32 = 0xBF81_0000;

fn run_pixel(
    words: &[u32],
    input_addr: u32,
    frag_coord: [f32; 4],
    front_facing: bool,
    regs: &[Reg],
) -> Vec<u32> {
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr,
            db_shader_control: 0,
            cb_shader_mask: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (module, registers) =
        crate::driver::translate_with_registers(&program).expect("pixel shader translates");
    if let Some(error) = validate(&module) {
        panic!("pixel shader module failed spirv-val:\n{error}");
    }
    let fc = Val::Comp(frag_coord.iter().map(|&c| Val::Float(c)).collect());
    let outcome = sim::run_with(
        &module,
        &[
            (BuiltIn::FragCoord as u32, fc),
            (BuiltIn::FrontFacing as u32, Val::Bool(front_facing)),
        ],
    );
    regs.iter()
        .map(|&reg| {
            let Some(id) = registers.iter().find(|(r, _)| *r == reg).map(|(_, id)| *id) else {
                return 0;
            };
            match outcome.vars.get(&id) {
                Some(Val::Int(v)) => *v,
                Some(Val::Float(v)) => v.to_bits(),
                other => panic!("{reg:?} holds {other:?}"),
            }
        })
        .collect()
}

/// `SPI_PS_INPUT_ADDR` bits 8..=11 seed the position into `v0..=v3`; w is the clip w (8.0) of a `gl_FragCoord.w` of 0.125.
#[test]
fn pixel_shader_position_w_is_clip_w() {
    unsafe { std::env::set_var("VICTORY_POS_W", "1") };
    let [x, y, z, _] = POSITION;
    assert_eq!(position_registers(), [x, y, z, 8.0].map(f32::to_bits));
}

/// Without the switch the four are `gl_FragCoord` as it is.
#[test]
fn pixel_shader_loads_frag_coord_xyzw() {
    unsafe { std::env::set_var("VICTORY_POS_W", "0") };
    assert_eq!(position_registers(), POSITION.map(f32::to_bits));
}

const POSITION: [f32; 4] = [123.5, 456.5, 0.25, 0.125];

fn position_registers() -> Vec<u32> {
    let mut words = Vec::new();
    words.extend(vop1(0x001, 4, V0)); // v_mov_b32 v4, v0 (x)
    words.extend(vop1(0x001, 5, V1)); // v_mov_b32 v5, v1 (y)
    words.extend(vop1(0x001, 6, V2)); // v_mov_b32 v6, v2 (z)
    words.extend(vop1(0x001, 7, V3)); // v_mov_b32 v7, v3 (w)
    words.push(S_ENDPGM);
    let input_addr = (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11);
    run_pixel(&words, input_addr, POSITION, true, &[Reg::V(4), Reg::V(5), Reg::V(6), Reg::V(7)])
}

/// `SPI_PS_INPUT_ADDR` bit 12 (`FrontFace`) seeds `1` for front-facing and `0`
/// for back-facing from `BuiltIn::FrontFacing`.
#[test]
fn pixel_shader_loads_front_facing() {
    let mut words = Vec::new();
    words.extend(vop1(0x001, 4, V0)); // v_mov_b32 v4, v0 (front_face)
    words.push(S_ENDPGM);
    let input_addr = 1 << 12;
    let front = run_pixel(&words, input_addr, [0.5, 0.5, 0.0, 1.0], true, &[Reg::V(4)]);
    let back = run_pixel(&words, input_addr, [0.5, 0.5, 0.0, 1.0], false, &[Reg::V(4)]);
    assert_eq!(front, [1]);
    assert_eq!(back, [0]);
}

/// `SPI_PS_INPUT_ADDR` bit 15 (`FixedPosition`) packs `(u32(y) << 16) | u32(x)`,
/// and bits 13..=14 (`Ancillary`, `SampleCoverage`) seed `0` and `1`.
#[test]
fn pixel_shader_loads_fixed_position_ancillary_and_coverage() {
    let mut words = Vec::new();
    // With bits 8, 9 (pos x,y -> v0,v1), 13 (ancillary -> v2),
    // 14 (coverage -> v3), 15 (fixed_pos -> v4):
    words.extend(vop1(0x001, 5, V0)); // v5 = pos.x
    words.extend(vop1(0x001, 6, V1)); // v6 = pos.y
    words.extend(vop1(0x001, 7, V2)); // v7 = ancillary
    words.extend(vop1(0x001, 8, V3)); // v8 = sample_coverage
    words.extend(vop1(0x001, 9, 256 + 4)); // v9 = fixed_position (v4)
    words.push(S_ENDPGM);
    let input_addr = (1 << 8) | (1 << 9) | (1 << 13) | (1 << 14) | (1 << 15);
    let fc = [1919.5f32, 1079.5, 0.5, 1.0];
    let got = run_pixel(
        &words,
        input_addr,
        fc,
        true,
        &[Reg::V(5), Reg::V(6), Reg::V(7), Reg::V(8), Reg::V(9)],
    );
    let expected_fixed = (1079u32 << 16) | 1919u32;
    assert_eq!(
        got,
        [fc[0].to_bits(), fc[1].to_bits(), 0, 1, expected_fixed]
    );
}
