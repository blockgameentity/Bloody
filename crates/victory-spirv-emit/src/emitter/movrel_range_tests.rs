//! `movrel_range` on small modules written by hand: what the emitter's output looks like where the pass runs.

use std::fmt::Write;

fn assemble(text: &str) -> Vec<u8> {
    use std::io::Write;
    let mut child = std::process::Command::new("spirv-as")
        .args(["--target-env", "vulkan1.2", "-", "-o", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("spirv-as runs (scripts/shell)");
    child.stdin.take().expect("piped").write_all(text.as_bytes()).expect("writes");
    let out = child.wait_with_output().expect("ends");
    assert!(out.status.success(), "spirv-as refused the test module");
    out.stdout
}

fn selects(m: &[u8]) -> usize {
    victory_spirv::parse::parse(m).expect("parses").iter().filter(|i| i.op as u16 == 169).count()
}

/// Sixteen registers to choose from by `index`; the choice is `%c15` of `tag`.
fn chain(tag: &str, index: &str) -> String {
    let mut s = String::new();
    for k in 0..16 {
        let old = if k == 0 { "%u0".into() } else { format!("%{tag}c{}", k - 1) };
        writeln!(s, "%{tag}q{k} = OpIEqual %bool {index} %u{k}\n%{tag}c{k} = OpSelect %u32 %{tag}q{k} %u{} {old}", 15 - k).expect("a string");
    }
    s
}

/// `main` with `body` between its label and its return, and a helper that chooses by its own parameter.
fn module(body: &str) -> Vec<u8> {
    let consts: String = (0..16).map(|k| format!("%u{k} = OpConstant %u32 {k}\n")).collect();
    let helper = chain("h", "%p");
    let text = format!(
        "OpCapability Shader\nOpMemoryModel Logical GLSL450\nOpEntryPoint GLCompute %main \"main\" %out\nOpExecutionMode %main LocalSize 1 1 1\n\
         OpDecorate %out DescriptorSet 0\nOpDecorate %out Binding 0\nOpDecorate %block Block\nOpMemberDecorate %block 0 Offset 0\n\
         %void = OpTypeVoid\n%bool = OpTypeBool\n%u32 = OpTypeInt 32 0\n%i32 = OpTypeInt 32 1\n%fnv = OpTypeFunction %void\n%fnu = OpTypeFunction %u32 %u32\n\
         {consts}%i0 = OpConstant %i32 0\n%i1 = OpConstant %i32 1\n%block = OpTypeStruct %u32\n%pblock = OpTypePointer StorageBuffer %block\n\
         %pu32 = OpTypePointer StorageBuffer %u32\n%out = OpVariable %pblock StorageBuffer\n\
         %main = OpFunction %void None %fnv\n%entry = OpLabel\n%at = OpAccessChain %pu32 %out %i0\n%word = OpLoad %u32 %at\n%said = OpFunctionCall %u32 %helper %word\n\
         {body}OpReturn\nOpFunctionEnd\n\
         %helper = OpFunction %u32 None %fnu\n%p = OpFunctionParameter %u32\n%hl = OpLabel\n{helper}OpReturnValue %hc15\nOpFunctionEnd\n"
    );
    assemble(&text)
}

/// `for (i = 0; go_on; i++) out = chain(u32(i))`, `i` an `i32`.
fn counted(go_on: &str) -> Vec<u8> {
    let c = chain("m", "%index");
    module(&format!(
        "OpBranch %head\n%head = OpLabel\n%i = OpPhi %i32 %i0 %entry %next %more\nOpLoopMerge %done %more None\nOpBranch %work\n%work = OpLabel\n\
         %index = OpBitcast %u32 %i\n{c}OpStore %at %mc15\nOpBranch %more\n%more = OpLabel\n%next = OpIAdd %i32 %i %i1\n%name = OpBitcast %u32 %next\n\
         {go_on}OpBranchConditional %go %head %done\n%done = OpLabel\n"
    ))
}

fn left(m: &[u8]) -> usize {
    let out = super::movrel_range::run(m).map_or_else(|| selects(m), |out| {
        assert!(crate::validate::validate(&out).reason().is_none(), "invalid");
        selects(&out)
    });
    out - 16 // the helper's: its parameter may be anything
}

/// The bound is on the `u32` name of the counter, the loop hands on its `i32` one.
#[test]
fn a_bound_on_a_bitcast_holds_the_counter() {
    assert_eq!(left(&counted("%go = OpULessThan %bool %name %u4\n")), 4);
    assert_eq!(left(&counted("%in = OpULessThan %bool %name %u4\n%b = OpINotEqual %bool %word %u9\n%go = OpLogicalAnd %bool %in %b\n")), 4);
    assert_eq!(left(&counted("%past = OpUGreaterThanEqual %bool %name %u4\n%go = OpLogicalNot %bool %past\n")), 4);
}

/// Either half of an OR lets the loop go on, so neither bounds it.
#[test]
fn a_condition_that_decides_nothing_keeps_every_register() {
    assert_eq!(left(&counted("%in = OpULessThan %bool %name %u4\n%b = OpINotEqual %bool %word %u9\n%go = OpLogicalOr %bool %in %b\n")), 16);
    assert_eq!(left(&counted("%go = OpULessThan %bool %word %u4\n")), 16);
}

/// The index is a constant or a parameter: no instruction of the function makes it.
#[test]
fn an_index_made_outside_the_function_is_no_fault() {
    let c = chain("m", "%index");
    assert_eq!(left(&module(&format!("%index = OpBitcast %u32 %i1\n{c}OpStore %at %mc15\n"))), 16);
}
