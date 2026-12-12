//! `VICTORY_SPIRV_OPT` (`opt.rs`): the switch's parsing, and what the optimizer
//! must keep in a module the emitter wrote. Equivalence against the console's
//! semantics is the archdiff run with `VICTORY_SPIRV_OPT=all` (memory effects of
//! native vs optimized SPIR-V, `emitter/archdiff`).

use victory_shader::HwStage;
use victory_shader::native::{ComputeIo, NativeProgram, StageIo};

use super::*;
const V0: u32 = 256;
const V1: u32 = 257;

/// A VOP1 instruction word (as `emitter::tests_valu::vop1`).
fn vop1(op: u32, dst: u32, src0: u32) -> Vec<u32> {
    vec![0x7E00_0000 | dst << 17 | op << 9 | src0]
}

#[test]
fn the_switch_is_off_unless_set_and_giant_means_compute_over_the_floor() {
    assert_eq!(mode_of(None, None), Mode::Off);
    assert_eq!(mode_of(Some("0"), None), Mode::Off);
    assert_eq!(mode_of(Some("1"), None), Mode::Giant(1 << 20));
    assert_eq!(mode_of(Some("1"), Some("256")), Mode::Giant(256 << 10));
    assert_eq!(mode_of(Some("1"), Some("junk")), Mode::Giant(1 << 20));
    assert_eq!(mode_of(Some("all"), Some("1")), Mode::All);
    let giant = Mode::Giant(1 << 20);
    assert!(!wanted(Mode::Off, HwStage::Cs, 4 << 20));
    assert!(wanted(giant, HwStage::Cs, 1 << 20));
    assert!(!wanted(giant, HwStage::Cs, (1 << 20) - 4));
    assert!(!wanted(giant, HwStage::Ps, 4 << 20), "only compute modules");
    assert!(!wanted(giant, HwStage::Ms, 4 << 20), "mesh keeps its emitted form");
    assert!(wanted(Mode::All, HwStage::Ps, 4));
}

/// A wave64 compute program of `words` (8x8 threads, ids in v0/v1, s6/s7).
fn program(words: &[u32]) -> NativeProgram {
    NativeProgram {
        float_mode: None,
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1 | 1 << 7 | 1 << 8 | 1 << 11, threads: [8, 8, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn count(spirv: &[u8], opcode: u16) -> usize {
    let words: Vec<u32> = spirv.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    let mut i = 5;
    let mut n = 0;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        if words[i] as u16 == opcode {
            n += 1;
        }
        i += len.max(1);
    }
    n
}

#[test]
fn an_optimized_module_validates_keeps_its_entry_point_and_is_not_larger() {
    let mut words = Vec::new();
    words.extend(vop1(0x001, 3, V0)); // v_mov_b32 v3, v0
    words.extend(vop1(0x001, 4, V1)); // v_mov_b32 v4, v1
    words.extend(vop1(0x001, 5, 6)); // v_mov_b32 v5, s6
    words.push(0xBF81_0000); // s_endpgm
    let t = crate::driver::translate_program(&program(&words)).expect("it translates");
    let Some(o) = optimize(&t.spirv) else {
        // No SPIRV-Tools on this machine (neither the library nor `spirv-opt`): nothing to check.
        return;
    };
    assert_eq!(crate::validate::validate(&o).reason(), None);
    assert!(o.len() <= t.spirv.len(), "{} -> {}", t.spirv.len(), o.len());
    // OpEntryPoint (15) and OpExecutionMode (16) stay.
    assert_eq!(count(&o, 15), count(&t.spirv, 15));
    assert_eq!(count(&o, 16), count(&t.spirv, 16));
    // The register variables (OpVariable in Function storage) are what -O removes.
    assert!(count(&o, 59) < count(&t.spirv, 59));
}

#[test]
fn dont_inline_helpers_and_no_contraction_survive() {
    // A hand-written module: a DontInline helper called twice, and a NoContraction multiply-add.
    let text = r#"
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %out
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %blk Block
               OpMemberDecorate %blk 0 Offset 0
               OpDecorate %out DescriptorSet 0
               OpDecorate %out Binding 0
               OpDecorate %mul NoContraction
       %void = OpTypeVoid
          %f = OpTypeFloat 32
        %blk = OpTypeStruct %f
        %pbl = OpTypePointer StorageBuffer %blk
        %pf = OpTypePointer StorageBuffer %f
       %uint = OpTypeInt 32 0
         %u0 = OpConstant %uint 0
        %out = OpVariable %pbl StorageBuffer
         %fv = OpTypeFunction %void
         %ff = OpTypeFunction %f %f
        %two = OpConstant %f 2
     %helper = OpFunction %f DontInline %ff
          %x = OpFunctionParameter %f
         %hl = OpLabel
         %hx = OpFMul %f %x %two
               OpReturnValue %hx
               OpFunctionEnd
       %main = OpFunction %void None %fv
          %l = OpLabel
          %p = OpAccessChain %pf %out %u0
          %v = OpLoad %f %p
          %a = OpFunctionCall %f %helper %v
          %b = OpFunctionCall %f %helper %a
        %mul = OpFMul %f %a %b
        %sum = OpFAdd %f %mul %v
               OpStore %p %sum
               OpReturn
               OpFunctionEnd
"#;
    let Some(spirv) = assemble(text) else { return };
    let Some(o) = optimize(&spirv) else { return };
    assert_eq!(crate::validate::validate(&o).reason(), None);
    assert_eq!(count(&o, 57), 2, "both OpFunctionCall of the DontInline helper stay");
    assert_eq!(count(&o, 54), 2, "the helper stays a function");
    // OpDecorate ... NoContraction (decoration 42) on the multiply survives.
    let words: Vec<u32> = o.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    let mut i = 5;
    let mut no_contraction = 0;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        if words[i] as u16 == 71 && len >= 3 && words[i + 2] == 42 {
            no_contraction += 1;
        }
        i += len.max(1);
    }
    assert_eq!(no_contraction, 1);
}

/// `spirv-as` of `text`, `None` without the tool.
fn assemble(text: &str) -> Option<Vec<u8>> {
    use std::io::Write;
    let mut child = std::process::Command::new("spirv-as")
        .args(["--target-env", "vulkan1.2", "-", "-o", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .ok()?;
    child.stdin.take()?.write_all(text.as_bytes()).ok()?;
    let out = child.wait_with_output().ok()?;
    assert!(out.status.success(), "spirv-as refused the test module");
    Some(out.stdout)
}
