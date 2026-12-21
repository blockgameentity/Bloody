//! Conservative depth: `DB_SHADER_CONTROL.CONSERVATIVE_Z_EXPORT` (bits 13-14) becomes `DepthLess` /
//! `DepthGreater` beside `DepthReplacing` (`victory_shader::depth_mode`). "Any" and a program that does
//! not write depth get no mode; `VICTORY_CONSERVATIVE_DEPTH=0` is the old module.

use victory_shader::native::{HwStage, NativeProgram, StageIo};

use super::tests::validate;
use super::tests_valu::{V2, mov_f};

const EXP_MRTZ_V2: [u32; 2] = [0xF800_1881, 0x0000_0002];
/// `exp mrt0, v2 x4 done vm`: a colour export, no depth.
const EXP_MRT0_V2: [u32; 2] = [0xF800_180F, 0x0202_0202];
/// `DB_SHADER_CONTROL` with `Z_EXPORT_ENABLE` and `CONSERVATIVE_Z_EXPORT = c`.
const fn db(c: u32) -> u32 {
    1 | (c << 13)
}

fn program(words: &[u32], db_shader_control: u32) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control, cb_shader_mask: 0, patches: vec![] },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn code(export: [u32; 2]) -> Vec<u32> {
    let mut words = mov_f(V2 - 256, 0.25);
    words.extend(export);
    words.push(0xBF81_0000);
    words
}

fn translate(export: [u32; 2], db_shader_control: u32) -> Vec<u8> {
    let (module, _) = crate::driver::translate_with_registers(&program(&code(export), db_shader_control)).expect("translates");
    if let Some(error) = validate(&module) {
        panic!("module failed spirv-val:\n{error}");
    }
    module
}

/// The execution modes the entry point declares (`OpExecutionMode` operands after the id).
fn modes(module: &[u8]) -> Vec<u32> {
    let insts = victory_spirv::parse::parse(module).expect("parses");
    insts.iter().filter(|i| i.op == 16).map(|i| i.operands[1]).collect()
}

const DEPTH_REPLACING: u32 = 12;
const DEPTH_GREATER: u32 = 14;
const DEPTH_LESS: u32 = 15;
const DEPTH_UNCHANGED: u32 = 16;

fn conservative(module: &[u8]) -> Vec<u32> {
    modes(module).into_iter().filter(|m| matches!(*m, DEPTH_GREATER | DEPTH_LESS | DEPTH_UNCHANGED)).collect()
}

#[test]
fn less_than_source_z_is_depth_less() {
    let module = translate(EXP_MRTZ_V2, db(1));
    assert!(modes(&module).contains(&DEPTH_REPLACING));
    assert_eq!(conservative(&module), [DEPTH_LESS]);
}

#[test]
fn greater_than_source_z_is_depth_greater() {
    let module = translate(EXP_MRTZ_V2, db(2));
    assert!(modes(&module).contains(&DEPTH_REPLACING));
    assert_eq!(conservative(&module), [DEPTH_GREATER]);
}

#[test]
fn any_z_and_the_reserved_value_get_no_mode() {
    for c in [0, 3] {
        let module = translate(EXP_MRTZ_V2, db(c));
        assert!(modes(&module).contains(&DEPTH_REPLACING), "c={c}");
        assert!(conservative(&module).is_empty(), "c={c}: {:?}", modes(&module));
    }
}

#[test]
fn a_program_that_exports_no_depth_gets_no_mode() {
    // The bits are only the statement of a depth export: no Z_EXPORT_ENABLE, no mode; a colour-only
    // module has no DepthReplacing for the mode to sit beside.
    let module = translate(EXP_MRT0_V2, 2 << 13);
    assert!(!modes(&module).contains(&DEPTH_REPLACING));
    assert!(conservative(&module).is_empty());
    let module = translate(EXP_MRT0_V2, db(2));
    assert!(conservative(&module).is_empty(), "no gl_FragDepth, no DepthReplacing, no mode");
}

#[test]
fn the_switch_off_is_the_old_module() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_CONSERVATIVE_DEPTH", "0") };
    let off = translate(EXP_MRTZ_V2, db(1));
    unsafe { std::env::remove_var("VICTORY_CONSERVATIVE_DEPTH") };
    assert!(conservative(&off).is_empty());
    let plain = translate(EXP_MRTZ_V2, db(0));
    assert_eq!(off, plain, "same module as an 'any' export");
}
