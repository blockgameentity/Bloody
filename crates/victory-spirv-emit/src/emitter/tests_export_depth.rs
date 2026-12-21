//! `exp mrtz`: the depth export reaches `gl_FragDepth`. It once found no output row (the depth
//! variable lived in `Interface::frag_depth`, outside the numbered outputs) and was dropped as a
//! discard, so every depth-writing pixel program declared `DepthReplacing` and never stored a depth
//! (`PS_LinearDepthOpaque`, `docs/status/pixel-kill-2026-12-21.md`). `VICTORY_FRAG_DEPTH_EXPORT=0` is
//! the old behaviour.

use victory_shader::native::{HwStage, NativeProgram, StageIo};

use super::sim::{self, Val};
use super::tests::validate;
use super::tests_valu::{V2, mov_f};

/// `exp mrtz, v2, off, off, off done vm`.
const EXP_MRTZ_V2: [u32; 2] = [0xF800_1881, 0x0000_0002];
/// `exp mrtz, off, v2, off, off done vm`: stencil only, no depth channel.
const EXP_MRTZ_STENCIL: [u32; 2] = [0xF800_1882, 0x0000_0200];

fn program(words: &[u32]) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, cb_shader_mask: 0, patches: vec![] },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The `gl_FragDepth` variable's id and the stores to it.
fn depth_stores(module: &[u8]) -> (u32, usize) {
    let insts = victory_spirv::parse::parse(module).expect("parses");
    // OpDecorate <id> BuiltIn(11) FragDepth(22)
    let depth = insts
        .iter()
        .find(|i| i.op == 71 && i.operands.get(1) == Some(&11) && i.operands.get(2) == Some(&22))
        .map(|i| i.operands[0])
        .expect("a FragDepth variable is declared");
    let stores = insts.iter().filter(|i| i.op == 62 && i.operands.first() == Some(&depth)).count();
    (depth, stores)
}

fn translate(words: &[u32]) -> Vec<u8> {
    let (module, _) = crate::driver::translate_with_registers(&program(words)).expect("translates");
    if let Some(error) = validate(&module) {
        panic!("module failed spirv-val:\n{error}");
    }
    module
}

fn depth_program(export: [u32; 2]) -> Vec<u32> {
    let mut words = mov_f(V2 - 256, 0.25);
    words.extend(export);
    words.push(0xBF81_0000);
    words
}

#[test]
fn a_depth_export_is_stored_to_frag_depth() {
    let module = translate(&depth_program(EXP_MRTZ_V2));
    let (depth, stores) = depth_stores(&module);
    assert_eq!(stores, 1, "one store to gl_FragDepth");
    let outcome = sim::run_with(&module, &[]);
    match outcome.vars.get(&depth) {
        Some(Val::Float(f)) => assert_eq!(*f, 0.25),
        other => panic!("gl_FragDepth holds {other:?}"),
    }
}

#[test]
fn a_stencil_only_mrtz_stores_no_depth() {
    let module = translate(&depth_program(EXP_MRTZ_STENCIL));
    assert_eq!(depth_stores(&module).1, 0);
}

#[test]
fn the_switch_off_drops_the_depth_export_as_before() {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("VICTORY_FRAG_DEPTH_EXPORT", "0") };
    let module = translate(&depth_program(EXP_MRTZ_V2));
    unsafe { std::env::remove_var("VICTORY_FRAG_DEPTH_EXPORT") };
    assert_eq!(depth_stores(&module).1, 0);
}

/// The console's discard is not a separate instruction: `v_cmpx` shrinks EXEC and the final
/// `exp ... vm` leaves the lanes with a clear bit unwritten. That is `Shape::Kill` (`guard.rs`),
/// one `OpKill` per such export; an export without `vm` kills nothing.
fn cmpx_then_export(export: [u32; 2]) -> Vec<u32> {
    let mut words = mov_f(V2 - 256, 0.25);
    words.extend([0x7C28_04FF, 0.5f32.to_bits()]); // v_cmpx_gt_f32 exec, 0.5, v2
    words.extend(export);
    words.push(0xBF81_0000);
    words
}

fn kills(module: &[u8]) -> usize {
    victory_spirv::parse::parse(module).expect("parses").iter().filter(|i| i.op == 252).count()
}

#[test]
fn a_vm_export_after_v_cmpx_kills_the_lanes_outside_exec() {
    let module = translate(&cmpx_then_export([0xF800_180F, 0x0202_0202])); // exp mrt0, v2 x4 done vm
    assert_eq!(kills(&module), 1);
}

#[test]
fn an_export_without_vm_kills_nothing() {
    let module = translate(&cmpx_then_export([0xF800_080F, 0x0202_0202])); // exp mrt0, v2 x4 done
    assert_eq!(kills(&module), 0);
}

#[test]
fn a_depth_export_after_v_cmpx_is_killed_and_stored() {
    let module = translate(&cmpx_then_export(EXP_MRTZ_V2));
    assert_eq!(kills(&module), 1);
    assert_eq!(depth_stores(&module).1, 1);
}
