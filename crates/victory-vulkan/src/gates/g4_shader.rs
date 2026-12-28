//! G4's compute shader, as SPIR-V assembly (`spirv-as`): glslang 16.6 has no
//! `GL_EXT_descriptor_heap`, so the heap access is written by hand, which is
//! also the form the translator must emit (`SPV_EXT_descriptor_heap`).
//!
//! Push data (6 x u32): heap index of image A, image B, the sampler, the input
//! buffer, the output buffer, and a spare. The shader writes eight words into
//! the output buffer.

use std::io::Write;
use std::process::{Command, Stdio};

/// How the heap arrays get their stride.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stride {
    /// `OpConstantSizeOfEXT` of the descriptor type: the driver's own size.
    SizeOf,
    /// A plain constant: the title's 32 bytes for every descriptor kind.
    Const32,
}

/// Words the shader writes into the output buffer, and what they must be.
pub const OUT_WORDS: usize = 8;

/// The module text for `stride`.
pub fn source(stride: Stride) -> String {
    source_as(stride, false)
}

/// [`source`], with the six indices read from a parameter block instead of push
/// constants when `block`: a legacy `set 0 binding 0` storage buffer, the form the
/// translator declares, which a heap pipeline maps with `PUSH_ADDRESS`.
pub fn source_as(stride: Stride, block: bool) -> String {
    let text = source_text(stride);
    if !block {
        return text;
    }
    let mut t = text
        .replace("%res_heap %smp_heap %pc\n", "%res_heap %smp_heap %blk\n")
        .replace("OpDecorate %pc_t Block", "OpDecorate %blk_t Block\n               OpDecorate %blk DescriptorSet 0\n               OpDecorate %blk Binding 0\n               OpDecorate %blk_arr ArrayStride 4\n               OpMemberDecorate %blk_t 0 Offset 0\n               OpDecorate %pc_t Block")
        .replace("         %pc = OpVariable %ptr_pc PushConstant\n", "    %blk_arr = OpTypeRuntimeArray %u32\n      %blk_t = OpTypeStruct %blk_arr\n    %ptr_blk = OpTypePointer StorageBuffer %blk_t\n%ptr_blk_u32 = OpTypePointer StorageBuffer %u32\n        %blk = OpVariable %ptr_blk StorageBuffer\n");
    for n in 0..5 {
        t = t.replace(
            &format!("OpAccessChain %ptr_pc_u32 %pc %c{n}"),
            &format!("OpAccessChain %ptr_blk_u32 %blk %c0 %c{n}"),
        );
    }
    t
}

fn source_text(stride: Stride) -> String {
    let (img, smp, buf) = match stride {
        Stride::SizeOf => (
            "%img_stride = OpConstantSizeOfEXT %u32 %img_t",
            "%smp_stride = OpConstantSizeOfEXT %u32 %smp_t",
            "%buf_stride = OpConstantSizeOfEXT %u32 %buf_t",
        ),
        Stride::Const32 => (
            "%img_stride = OpConstant %u32 32",
            "%smp_stride = OpConstant %u32 32",
            "%buf_stride = OpConstant %u32 32",
        ),
    };
    // One store of `value` into word `slot` of the output buffer.
    let store = |slot: u32, value: &str| {
        format!(
            "%w{slot} = OpUntypedAccessChainKHR %ptr_sb %data_t %out %c0 %c{slot}\n  OpStore %w{slot} {value}\n  "
        )
    };
    let stores = [
        store(0, "%a_fetch"),
        store(1, "%a_sample"),
        store(2, "%b_fetch"),
        store(3, "%in5"),
        store(4, "%in_sum"),
        store(5, "%idx_a"),
        store(6, "%idx_b"),
        store(7, "%magic"),
    ]
    .concat();
    format!(
        r#"               OpCapability Shader
               OpCapability UntypedPointersKHR
               OpCapability DescriptorHeapEXT
               OpExtension "SPV_KHR_untyped_pointers"
               OpExtension "SPV_EXT_descriptor_heap"
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %res_heap %smp_heap %pc
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %res_heap BuiltIn ResourceHeapEXT
               OpDecorate %smp_heap BuiltIn SamplerHeapEXT
               OpDecorateId %img_arr ArrayStrideIdEXT %img_stride
               OpDecorateId %smp_arr ArrayStrideIdEXT %smp_stride
               OpDecorateId %buf_arr ArrayStrideIdEXT %buf_stride
               OpDecorate %pc_t Block
               OpMemberDecorate %pc_t 0 Offset 0
               OpMemberDecorate %pc_t 1 Offset 4
               OpMemberDecorate %pc_t 2 Offset 8
               OpMemberDecorate %pc_t 3 Offset 12
               OpMemberDecorate %pc_t 4 Offset 16
               OpMemberDecorate %pc_t 5 Offset 20
               OpDecorate %words ArrayStride 4
               OpDecorate %data_t Block
               OpMemberDecorate %data_t 0 Offset 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
        %u32 = OpTypeInt 32 0
        %i32 = OpTypeInt 32 1
        %f32 = OpTypeFloat 32
        %v2i = OpTypeVector %i32 2
        %v2f = OpTypeVector %f32 2
        %v4u = OpTypeVector %u32 4
      %img_t = OpTypeImage %u32 2D 0 0 0 1 Unknown
     %simg_t = OpTypeSampledImage %img_t
      %smp_t = OpTypeSampler
      %buf_t = OpTypeBufferEXT StorageBuffer
         {img}
         {smp}
         {buf}
    %img_arr = OpTypeRuntimeArray %img_t
    %smp_arr = OpTypeRuntimeArray %smp_t
    %buf_arr = OpTypeRuntimeArray %buf_t
      %pc_t = OpTypeStruct %u32 %u32 %u32 %u32 %u32 %u32
     %ptr_pc = OpTypePointer PushConstant %pc_t
 %ptr_pc_u32 = OpTypePointer PushConstant %u32
         %pc = OpVariable %ptr_pc PushConstant
     %ptr_uc = OpTypeUntypedPointerKHR UniformConstant
     %ptr_sb = OpTypeUntypedPointerKHR StorageBuffer
   %res_heap = OpUntypedVariableKHR %ptr_uc UniformConstant
   %smp_heap = OpUntypedVariableKHR %ptr_uc UniformConstant
      %words = OpTypeRuntimeArray %u32
     %data_t = OpTypeStruct %words
         %c0 = OpConstant %u32 0
         %c1 = OpConstant %u32 1
         %c2 = OpConstant %u32 2
         %c3 = OpConstant %u32 3
         %c4 = OpConstant %u32 4
         %c5 = OpConstant %u32 5
         %c6 = OpConstant %u32 6
         %c7 = OpConstant %u32 7
      %magic = OpConstant %u32 3405705229
        %i0 = OpConstant %i32 0
        %i1 = OpConstant %i32 1
        %i2 = OpConstant %i32 2
        %i3 = OpConstant %i32 3
        %f0 = OpConstant %f32 0
    %uv_x = OpConstant %f32 0.375
    %uv_y = OpConstant %f32 0.625
       %uv = OpConstantComposite %v2f %uv_x %uv_y
    %ca = OpConstantComposite %v2i %i1 %i2
    %cb = OpConstantComposite %v2i %i3 %i1
       %main = OpFunction %void None %fn
      %entry = OpLabel
         %p0 = OpAccessChain %ptr_pc_u32 %pc %c0
     %idx_a = OpLoad %u32 %p0
         %p1 = OpAccessChain %ptr_pc_u32 %pc %c1
     %idx_b = OpLoad %u32 %p1
         %p2 = OpAccessChain %ptr_pc_u32 %pc %c2
     %idx_s = OpLoad %u32 %p2
         %p3 = OpAccessChain %ptr_pc_u32 %pc %c3
    %idx_in = OpLoad %u32 %p3
         %p4 = OpAccessChain %ptr_pc_u32 %pc %c4
   %idx_out = OpLoad %u32 %p4
       %ac_a = OpUntypedAccessChainKHR %ptr_uc %img_arr %res_heap %idx_a
      %img_a = OpLoad %img_t %ac_a
       %ac_b = OpUntypedAccessChainKHR %ptr_uc %img_arr %res_heap %idx_b
      %img_b = OpLoad %img_t %ac_b
       %ac_s = OpUntypedAccessChainKHR %ptr_uc %smp_arr %smp_heap %idx_s
        %smp = OpLoad %smp_t %ac_s
      %ac_in = OpUntypedAccessChainKHR %ptr_uc %buf_arr %res_heap %idx_in
         %in = OpBufferPointerEXT %ptr_sb %ac_in
     %ac_out = OpUntypedAccessChainKHR %ptr_uc %buf_arr %res_heap %idx_out
        %out = OpBufferPointerEXT %ptr_sb %ac_out
     %a_texel = OpImageFetch %v4u %img_a %ca Lod %i0
    %a_fetch = OpCompositeExtract %u32 %a_texel 0
        %si = OpSampledImage %simg_t %img_a %smp
   %a_sampled = OpImageSampleExplicitLod %v4u %si %uv Lod %f0
   %a_sample = OpCompositeExtract %u32 %a_sampled 0
     %b_texel = OpImageFetch %v4u %img_b %cb Lod %i0
    %b_fetch = OpCompositeExtract %u32 %b_texel 0
       %in5p = OpUntypedAccessChainKHR %ptr_sb %data_t %in %c0 %c5
        %in5 = OpLoad %u32 %in5p
       %in0p = OpUntypedAccessChainKHR %ptr_sb %data_t %in %c0 %c0
        %in0 = OpLoad %u32 %in0p
       %in1p = OpUntypedAccessChainKHR %ptr_sb %data_t %in %c0 %c1
        %in1 = OpLoad %u32 %in1p
     %in_sum = OpIAdd %u32 %in0 %in1
  {stores}OpReturn
               OpFunctionEnd
"#
    )
}

/// Assembles `text` (and validates it with `spirv-val` when that is on `PATH`);
/// `None` when `spirv-as` is missing.
pub fn assemble(text: &str) -> Option<Vec<u32>> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let out = std::env::temp_dir().join(format!("victory-g4-{}-{seq}.spv", std::process::id()));
    let mut child = Command::new("spirv-as")
        .args(["--target-env", "spv1.6", "-o"])
        .arg(&out)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    child.stdin.take()?.write_all(text.as_bytes()).ok()?;
    let done = child.wait_with_output().ok()?;
    assert!(
        done.status.success(),
        "spirv-as refused the module:\n{}\n{text}",
        String::from_utf8_lossy(&done.stderr)
    );
    if let Ok(val) = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.4"])
        .arg(&out)
        .output()
    {
        assert!(
            val.status.success(),
            "spirv-val refused the module:\n{}",
            String::from_utf8_lossy(&val.stderr)
        );
    }
    let bytes = std::fs::read(&out).ok()?;
    let _ = std::fs::remove_file(&out);
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect(),
    )
}

/// Assembles both variants without a device: the CPU side of the gate
/// (`cargo nextest run -p victory-vulkan g4_shader`).
#[test]
fn g4_shader_assembles_and_validates() {
    for stride in [Stride::SizeOf, Stride::Const32] {
        if let Some(words) = assemble(&source(stride)) {
            assert_eq!(words[0], 0x0723_0203, "SPIR-V magic");
        }
    }
}

#[cfg(test)]
mod block_tests {
    use super::*;

    /// The block form is valid SPIR-V (spirv-val, when on `PATH`) and has no
    /// push-constant variable left.
    #[test]
    fn the_block_form_assembles_and_has_no_push_constants() {
        let text = source_as(Stride::Const32, true);
        assert!(!text.contains("OpVariable %ptr_pc PushConstant"));
        assert!(text.contains("OpDecorate %blk DescriptorSet 0"));
        if Command::new("spirv-as").arg("--version").output().is_ok() {
            assert!(assemble(&text).is_some());
        }
    }
}
