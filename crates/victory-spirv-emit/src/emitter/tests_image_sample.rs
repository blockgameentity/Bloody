//! Unit tests for MIMG `image_sample*` modifier handling (`_b`, `_l`, `_lz`,
//! `_d`, `_c`, `_o`, `a16`, `d16`) and non-pixel stage LOD rules.

use victory_shader::ir::Reg;
use victory_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};
use victory_spirv::ops::Op;
use victory_spirv::parse::{Instruction, parse};

use super::tests::validate;

const S_ENDPGM: u32 = 0xBF81_0000;

/// Encodes a contiguous-address GFX10 MIMG `image_sample*` instruction for `dim`
/// (`0 = 1D`, `1 = 2D`, `2 = 3D`). `srsrc = s[8:15]`, `ssamp = s[16:19]`.
pub(super) fn mimg_dim(dim: u8, op: u8, vdata: u8, vaddr: u8, dmask: u8, a16: bool, d16: bool) -> [u32; 2] {
    let w0 = 0xF000_0000
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 7) << 3);
    let w1 = u32::from(vaddr)
        | (u32::from(vdata) << 8)
        | (2u32 << 16) // s[8:15]
        | (4u32 << 21) // s[16:19]
        | (u32::from(a16) << 30)
        | (u32::from(d16) << 31);
    [w0, w1]
}

fn mimg_2d(op: u8, vdata: u8, vaddr: u8, dmask: u8, a16: bool, d16: bool) -> [u32; 2] {
    mimg_dim(1, op, vdata, vaddr, dmask, a16, d16)
}

/// Preamble loading a descriptor table slot into `s[8:15]` and seeding
/// `v0..=v6` with distinct constants `0..=6` so each register has a distinct
/// `OpVariable` id.
fn preamble() -> Vec<u32> {
    vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0202, // s_load_dwordx8 s[8:15], s[4:5], 0x0
        0xFA00_0000,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0281, // v_mov_b32 v1, 1
        0x7E04_0282, // v_mov_b32 v2, 2
        0x7E06_0283, // v_mov_b32 v3, 3
        0x7E08_0284, // v_mov_b32 v4, 4
        0x7E0A_0285, // v_mov_b32 v5, 5
        0x7E0C_0286, // v_mov_b32 v6, 6
    ]
}

pub(super) fn translate_stage(stage: HwStage, body: &[u32]) -> (Vec<u8>, Vec<(Reg, u32)>) {
    translate_stage_fold(stage, body, false)
}

/// [`translate_stage`] with the builder's constant folding forced `fold` (the title's modules fold).
pub(super) fn translate_stage_fold(stage: HwStage, body: &[u32], fold: bool) -> (Vec<u8>, Vec<(Reg, u32)>) {
    let mut words = preamble();
    let _fold = victory_spirv::builder::FoldGuard::force(fold);
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    let layout = vec![RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    let io = match stage {
        HwStage::Ps => StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            cb_shader_mask: 0,
            patches: vec![],
        },
        _ => StageIo::Cs(ComputeIo {
            threads: [64, 1, 1],
            rsrc2: 0,
        }),
    };
    let program = NativeProgram {
        float_mode: None,
        stage,
        wave64: false,
        vgprs: 24,
        layout,
        used: vec![],
        io,
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    // These tests read one sample's operands; the second arm a 2D sample gains for a
    // 2D-array view (`with_sample_alias`) is `tests_image_dims`' business.
    // SAFETY: the emitter only reads it; nextest runs one test per process.
    if std::env::var_os("VICTORY_ARRAY_AS_2D").is_none() {
        unsafe { std::env::set_var("VICTORY_ARRAY_AS_2D", "0") };
    }
    let (module, regs) =
        crate::driver::translate_with_registers(&program).expect("shader translates");
    if let Some(error) = validate(&module) {
        panic!("shader failed spirv-val:\n{error}");
    }
    (module, regs)
}

fn reg_id(regs: &[(Reg, u32)], r: Reg) -> u32 {
    regs.iter()
        .find(|(reg, _)| *reg == r)
        .map(|(_, id)| *id)
        .unwrap_or_else(|| panic!("missing register {r:?}"))
}

/// Traces an SSA `f32` value back through `OpBitcast` to the VGPR it came
/// from: either via `OpLoad` of its `OpVariable`, or directly from the
/// forwarded `OpConstant(k)` seeded into `v{k}` by [`preamble`].
fn trace_loaded_var(insts: &[Instruction<'_>], regs: &[(Reg, u32)], mut id: u32) -> Option<u32> {
    for _ in 0..4 {
        let inst = insts
            .iter()
            .find(|i| i.operands.get(1) == Some(&id) && i.op != Op::Variable as u32)?;
        if inst.op == Op::Bitcast as u32 {
            id = inst.operands[2];
        } else if inst.op == Op::Load as u32 {
            return Some(inst.operands[2]);
        } else if inst.op == Op::Constant as u32 {
            let k = u8::try_from(*inst.operands.get(2)?).ok()?;
            return regs
                .iter()
                .find(|(reg, _)| *reg == Reg::V(k))
                .map(|(_, var)| *var);
        } else {
            return None;
        }
    }
    None
}

/// Extracts the two component SSA ids of an `OpCompositeConstruct` vec2.
fn vec2_components(insts: &[Instruction<'_>], id: u32) -> (u32, u32) {
    let inst = insts
        .iter()
        .find(|i| i.op == Op::CompositeConstruct as u32 && i.operands.get(1) == Some(&id))
        .expect("expected OpCompositeConstruct for vec2");
    (inst.operands[2], inst.operands[3])
}

/// `image_sample_b`: `addr = [bias(v0), u(v1), v(v2)]` ->
/// `OpImageSampleImplicitLod` with `Bias(v0)` and coords `(v1, v2)`.
#[test]
fn image_sample_b_reads_bias_and_coords_after_bias() {
    let body = mimg_2d(0x25, 10, 0, 0xF, false, false);
    let (module, regs) = translate_stage(HwStage::Ps, &body);
    let insts = parse(&module).expect("valid module");
    let sample = insts
        .iter()
        .find(|i| i.op == Op::ImageSampleImplicitLod as u32)
        .expect("expected OpImageSampleImplicitLod");
    // operands: [ty, res, sampled_img, coord, image_operands_mask, bias]
    assert_eq!(sample.operands.len(), 6);
    assert_eq!(sample.operands[4], 0x1, "expected ImageOperands::Bias");
    assert_eq!(
        trace_loaded_var(&insts, &regs, sample.operands[5]),
        Some(reg_id(&regs, Reg::V(0))),
        "bias must come from v0"
    );
    let (u, v) = vec2_components(&insts, sample.operands[3]);
    assert_eq!(
        trace_loaded_var(&insts, &regs, u),
        Some(reg_id(&regs, Reg::V(1))),
        "u must come from v1 (after bias)"
    );
    assert_eq!(
        trace_loaded_var(&insts, &regs, v),
        Some(reg_id(&regs, Reg::V(2))),
        "v must come from v2 (after bias)"
    );
}

/// `image_sample_l`: `addr = [u(v0), v(v1), lod(v2)]` ->
/// `OpImageSampleExplicitLod` with `Lod(v2)` and coords `(v0, v1)`.
#[test]
fn image_sample_l_emits_explicit_lod_from_trailing_vgpr() {
    let body = mimg_2d(0x24, 10, 0, 0xF, false, false);
    let (module, regs) = translate_stage(HwStage::Ps, &body);
    let insts = parse(&module).expect("valid module");
    let sample = insts
        .iter()
        .find(|i| i.op == Op::ImageSampleExplicitLod as u32)
        .expect("expected OpImageSampleExplicitLod");
    assert_eq!(sample.operands[4], 0x2, "expected ImageOperands::Lod");
    assert_eq!(
        trace_loaded_var(&insts, &regs, sample.operands[5]),
        Some(reg_id(&regs, Reg::V(2))),
        "lod must come from v2"
    );
    let (u, v) = vec2_components(&insts, sample.operands[3]);
    assert_eq!(trace_loaded_var(&insts, &regs, u), Some(reg_id(&regs, Reg::V(0))));
    assert_eq!(trace_loaded_var(&insts, &regs, v), Some(reg_id(&regs, Reg::V(1))));
}

/// `image_sample_lz` in a pixel shader must emit `OpImageSampleExplicitLod`
/// with `Lod(0.0)`, not `OpImageSampleImplicitLod`.
#[test]
fn image_sample_lz_emits_explicit_lod_zero_in_pixel_stage() {
    let body = mimg_2d(0x27, 10, 0, 0xF, false, false);
    let (module, _) = translate_stage(HwStage::Ps, &body);
    let insts = parse(&module).expect("valid module");
    assert!(
        !insts
            .iter()
            .any(|i| i.op == Op::ImageSampleImplicitLod as u32),
        "image_sample_lz must not emit OpImageSampleImplicitLod"
    );
    let sample = insts
        .iter()
        .find(|i| i.op == Op::ImageSampleExplicitLod as u32)
        .expect("expected OpImageSampleExplicitLod");
    assert_eq!(sample.operands[4], 0x2, "expected ImageOperands::Lod");
}

/// `image_sample_d`: `addr = [ddx_x(v0), ddx_y(v1), ddy_x(v2), ddy_y(v3), u(v4), v(v5)]`
/// -> `OpImageSampleExplicitLod` with `Grad(ddx, ddy)` and coords `(v4, v5)`.
#[test]
fn image_sample_d_emits_grad_and_reads_coords_after_derivatives() {
    let body = mimg_2d(0x22, 10, 0, 0xF, false, false);
    let (module, regs) = translate_stage(HwStage::Ps, &body);
    let insts = parse(&module).expect("valid module");
    let sample = insts
        .iter()
        .find(|i| i.op == Op::ImageSampleExplicitLod as u32)
        .expect("expected OpImageSampleExplicitLod");
    // operands: [ty, res, sampled_img, coord, mask=Grad(0x4), ddx, ddy]
    assert_eq!(sample.operands.len(), 7);
    assert_eq!(sample.operands[4], 0x4, "expected ImageOperands::Grad");
    let (ddx_x, ddx_y) = vec2_components(&insts, sample.operands[5]);
    let (ddy_x, ddy_y) = vec2_components(&insts, sample.operands[6]);
    let (u, v) = vec2_components(&insts, sample.operands[3]);
    assert_eq!(
        trace_loaded_var(&insts, &regs, ddx_x),
        Some(reg_id(&regs, Reg::V(0)))
    );
    assert_eq!(
        trace_loaded_var(&insts, &regs, ddx_y),
        Some(reg_id(&regs, Reg::V(1)))
    );
    assert_eq!(
        trace_loaded_var(&insts, &regs, ddy_x),
        Some(reg_id(&regs, Reg::V(2)))
    );
    assert_eq!(
        trace_loaded_var(&insts, &regs, ddy_y),
        Some(reg_id(&regs, Reg::V(3)))
    );
    assert_eq!(trace_loaded_var(&insts, &regs, u), Some(reg_id(&regs, Reg::V(4))));
    assert_eq!(trace_loaded_var(&insts, &regs, v), Some(reg_id(&regs, Reg::V(5))));
}

/// `image_sample_c_lz` and `image_sample_o`: advance past `z_compare` / `offset`
/// in `v0` so `(u, v)` are read from `(v1, v2)`.
#[test]
fn image_sample_c_lz_and_o_advance_past_leading_dword() {
    for (op, expected_op) in [
        (0x2f, Op::ImageGather), // image_sample_c_lz: no comparison sampler, so the footprint is gathered (`pcf`)
        (0x30, Op::ImageSampleImplicitLod), // image_sample_o
    ] {
        let body = mimg_2d(op, 10, 0, 0xF, false, false);
        let (module, regs) = translate_stage(HwStage::Ps, &body);
        let insts = parse(&module).expect("valid module");
        let sample = insts
            .iter()
            .find(|i| i.op == expected_op as u32)
            .expect("expected sample op");
        let (u, v) = vec2_components(&insts, sample.operands[3]);
        assert_eq!(trace_loaded_var(&insts, &regs, u), Some(reg_id(&regs, Reg::V(1))));
        assert_eq!(trace_loaded_var(&insts, &regs, v), Some(reg_id(&regs, Reg::V(2))));
    }
}

/// `a16` unpacks 2D `(u, v)` from a single VGPR via `UnpackHalf2x16`, and `d16`
/// packs output channels via `PackHalf2x16`.
#[test]
fn image_sample_a16_and_d16_unpack_coords_and_pack_outputs() {
    // image_sample_lz v[10:11], v0, s[8:15], s[16:19] dmask:0x7 dim:2D a16 d16
    let body = mimg_2d(0x27, 10, 0, 0x7, true, true);
    let (module, _) = translate_stage(HwStage::Ps, &body);
    let insts = parse(&module).expect("valid module");
    // OpExtInst operands: [ty, res, set, opcode, ...]
    let unpacks = insts
        .iter()
        .filter(|i| i.op == Op::ExtInst as u32 && i.operands.get(3) == Some(&62)) // UnpackHalf2x16
        .count();
    let packs = insts
        .iter()
        .filter(|i| i.op == Op::ExtInst as u32 && i.operands.get(3) == Some(&58)) // PackHalf2x16
        .count();
    assert_eq!(
        unpacks, 1,
        "a16 2D coords should unpack via 1 UnpackHalf2x16"
    );
    assert_eq!(
        packs, 2,
        "d16 dmask:0x7 (3 channels) should pack via 2 PackHalf2x16"
    );
}

/// Non-pixel stages must never emit `OpImageSampleImplicitLod`, even for
/// `image_sample` or `image_sample_b`.
#[test]
fn compute_stage_never_emits_implicit_lod() {
    for op in [0x20u8, 0x25, 0x22] {
        let body = mimg_2d(op, 10, 0, 0xF, false, false);
        let (module, _) = translate_stage(HwStage::Cs, &body);
        let insts = parse(&module).expect("valid module");
        assert!(
            !insts
                .iter()
                .any(|i| i.op == Op::ImageSampleImplicitLod as u32),
            "compute stage op {op:#x} must not emit OpImageSampleImplicitLod"
        );
        assert!(
            insts
                .iter()
                .any(|i| i.op == Op::ImageSampleExplicitLod as u32),
            "compute stage op {op:#x} must emit OpImageSampleExplicitLod"
        );
    }
}

/// Extracts the three component SSA ids of an `OpCompositeConstruct` vec3.
fn vec3_components(insts: &[Instruction<'_>], id: u32) -> (u32, u32, u32) {
    let inst = insts
        .iter()
        .find(|i| i.op == Op::CompositeConstruct as u32 && i.operands.get(1) == Some(&id))
        .expect("expected OpCompositeConstruct for vec3");
    assert_eq!(inst.operands.len(), 5, "expected 3 components in vec3");
    (inst.operands[2], inst.operands[3], inst.operands[4])
}

/// 3D `image_sample_lz` (`dim:SQ_RSRC_IMG_3D`) declares a `Dim::ThreeD`
/// sampled image array on Set 1, Binding 0, reads `(u, v, w)` as `vec3`, and
/// passes `spirv-val`.
#[test]
fn image_sample_3d_lz_and_a16_emit_dim3d_vec3_coords() {
    let body = mimg_dim(2, 0x27, 10, 0, 0xF, false, false);
    let (module, regs) = translate_stage(HwStage::Ps, &body);
    let insts = parse(&module).expect("valid module");
    // OpTypeImage operands: [res_id, sampled_ty, dim, depth, arrayed, ms, sampled, format]
    assert!(
        insts
            .iter()
            .any(|i| i.op == Op::TypeImage as u32 && i.operands.get(2) == Some(&2)),
        "expected Dim::ThreeD (2) OpTypeImage"
    );
    let sample = insts
        .iter()
        .find(|i| i.op == Op::ImageSampleExplicitLod as u32)
        .expect("expected OpImageSampleExplicitLod");
    let (u, v, w) = vec3_components(&insts, sample.operands[3]);
    assert_eq!(trace_loaded_var(&insts, &regs, u), Some(reg_id(&regs, Reg::V(0))));
    assert_eq!(trace_loaded_var(&insts, &regs, v), Some(reg_id(&regs, Reg::V(1))));
    assert_eq!(trace_loaded_var(&insts, &regs, w), Some(reg_id(&regs, Reg::V(2))));

    // `a16` packs (u, v) in v0 and w in v1 -> 2 UnpackHalf2x16 ops + vec3 coord.
    let body_a16 = mimg_dim(2, 0x27, 10, 0, 0x7, true, false);
    let (module_a16, _) = translate_stage(HwStage::Ps, &body_a16);
    let insts_a16 = parse(&module_a16).expect("valid module");
    let unpacks = insts_a16
        .iter()
        .filter(|i| i.op == Op::ExtInst as u32 && i.operands.get(3) == Some(&62))
        .count();
    assert_eq!(unpacks, 2, "a16 3D coords should unpack via 2 UnpackHalf2x16");
}

/// 3D `image_sample_d` emits `Grad(vec3, vec3)` and reads `(u, v, w)` after
/// the 6 gradient dwords (`ddx.xyz`, `ddy.xyz`).
#[test]
fn image_sample_3d_d_emits_vec3_grads_and_coords() {
    let mut body = vec![
        0x7E0C_0286, // v_mov_b32 v6, 6
        0x7E0E_0287, // v_mov_b32 v7, 7
        0x7E10_0288, // v_mov_b32 v8, 8
    ];
    body.extend_from_slice(&mimg_dim(2, 0x22, 10, 0, 0xF, false, false));
    let (module, regs) = translate_stage(HwStage::Ps, &body);
    let insts = parse(&module).expect("valid module");
    let sample = insts
        .iter()
        .find(|i| i.op == Op::ImageSampleExplicitLod as u32)
        .expect("expected OpImageSampleExplicitLod");
    assert_eq!(sample.operands[4], 0x4, "expected ImageOperands::Grad");
    let (dx, dy, dz) = vec3_components(&insts, sample.operands[5]);
    let (ex, ey, ez) = vec3_components(&insts, sample.operands[6]);
    let (u, v, w) = vec3_components(&insts, sample.operands[3]);
    assert_eq!(trace_loaded_var(&insts, &regs, dx), Some(reg_id(&regs, Reg::V(0))));
    assert_eq!(trace_loaded_var(&insts, &regs, dy), Some(reg_id(&regs, Reg::V(1))));
    assert_eq!(trace_loaded_var(&insts, &regs, dz), Some(reg_id(&regs, Reg::V(2))));
    assert_eq!(trace_loaded_var(&insts, &regs, ex), Some(reg_id(&regs, Reg::V(3))));
    assert_eq!(trace_loaded_var(&insts, &regs, ey), Some(reg_id(&regs, Reg::V(4))));
    assert_eq!(trace_loaded_var(&insts, &regs, ez), Some(reg_id(&regs, Reg::V(5))));
    assert_eq!(trace_loaded_var(&insts, &regs, u), Some(reg_id(&regs, Reg::V(6))));
    assert_eq!(trace_loaded_var(&insts, &regs, v), Some(reg_id(&regs, Reg::V(7))));
    assert_eq!(trace_loaded_var(&insts, &regs, w), Some(reg_id(&regs, Reg::V(8))));
}

/// 1D `image_sample_lz` and `image_sample_d` (`dim:SQ_RSRC_IMG_1D`) emit
/// `OpCapability Sampled1D`, `Dim::OneD`, and scalar `f32` coord/gradients;
/// 2D-only shaders emit none of `Dim::OneD`, `Dim::ThreeD`, or `Sampled1D`.
#[test]
fn image_sample_1d_emits_dim1d_scalar_coord_and_2d_has_no_extra_dims() {
    let body_1d = mimg_dim(0, 0x22, 10, 0, 0xF, false, false); // image_sample_d 1D
    let (module_1d, regs_1d) = translate_stage(HwStage::Ps, &body_1d);
    let insts_1d = parse(&module_1d).expect("valid module");
    assert!(
        insts_1d
            .iter()
            .any(|i| i.op == Op::Capability as u32 && i.operands.first() == Some(&43)),
        "expected OpCapability Sampled1D (43)"
    );
    assert!(
        insts_1d
            .iter()
            .any(|i| i.op == Op::TypeImage as u32 && i.operands.get(2) == Some(&0)),
        "expected Dim::OneD (0) OpTypeImage"
    );
    let sample = insts_1d
        .iter()
        .find(|i| i.op == Op::ImageSampleExplicitLod as u32)
        .expect("expected OpImageSampleExplicitLod");
    assert_eq!(sample.operands[4], 0x4, "expected Grad");
    assert_eq!(
        trace_loaded_var(&insts_1d, &regs_1d, sample.operands[5]),
        Some(reg_id(&regs_1d, Reg::V(0))),
        "1D ddx from v0"
    );
    assert_eq!(
        trace_loaded_var(&insts_1d, &regs_1d, sample.operands[6]),
        Some(reg_id(&regs_1d, Reg::V(1))),
        "1D ddy from v1"
    );
    assert_eq!(
        trace_loaded_var(&insts_1d, &regs_1d, sample.operands[3]),
        Some(reg_id(&regs_1d, Reg::V(2))),
        "1D coord u from v2"
    );

    // 2D-only shader must NOT declare Dim::OneD, Dim::ThreeD, or Sampled1D/Image1D.
    let body_2d = mimg_2d(0x27, 10, 0, 0xF, false, false);
    let (module_2d, _) = translate_stage(HwStage::Ps, &body_2d);
    let insts_2d = parse(&module_2d).expect("valid module");
    assert!(
        !insts_2d
            .iter()
            .any(|i| i.op == Op::TypeImage as u32 && matches!(i.operands.get(2), Some(0 | 2))),
        "2D-only shader must not declare 1D or 3D OpTypeImage"
    );
    assert!(
        !insts_2d
            .iter()
            .any(|i| i.op == Op::Capability as u32 && matches!(i.operands.first(), Some(43 | 44))),
        "2D-only shader must not declare Sampled1D or Image1D"
    );
}

/// `VICTORY_TEX_FEEDBACK=1` (with the guard on): a pixel-shader `image_sample` marks its Set 1 slot with an
/// `OpAtomicLoad` test and one `OpAtomicOr`; the module validates; off, there are none.
#[test]
fn the_texture_feedback_marks_a_sampled_slot_with_one_test_and_one_atomic_or() {
    let count = |module: &[u8], op: Op| parse(module).expect("valid").iter().filter(|i| i.op == op as u32).count();
    let body = mimg_2d(0x20, 10, 0, 0xF, false, false);
    let off = super::tests_ptr::with_ptr_check(true, || translate_stage(HwStage::Ps, &body).0);
    // SAFETY: the emitter only reads the variable; this test emits in its own nextest process.
    unsafe { std::env::set_var("VICTORY_TEX_FEEDBACK", "1") };
    let on = super::tests_ptr::with_ptr_check(true, || translate_stage(HwStage::Ps, &body).0);
    unsafe { std::env::remove_var("VICTORY_TEX_FEEDBACK") };
    assert_eq!(count(&off, Op::AtomicOr), 0);
    assert_eq!(count(&on, Op::AtomicOr), 1, "one mark per sample");
    assert_eq!(count(&on, Op::AtomicLoad), 1, "tested before the atomic");
}

#[test]
fn sample_clamp_follows_the_coordinates_and_preserves_bias_or_grad() {
    use victory_shader::spv_features::{support, with_features};
    for (op, mask, reg, stage) in [
        (0x21, 0x80, 2, HwStage::Ps), // cl
        (0x26, 0x81, 3, HwStage::Ps), // b_cl
        (0x23, 0x84, 6, HwStage::Cs), // d_cl
    ] {
        let body = mimg_2d(op, 10, 0, 0xf, false, false);
        let (module, regs) = with_features(support::STATED | support::MIN_LOD, || {
            translate_stage(stage, &body)
        });
        let insts = parse(&module).unwrap();
        let kind = if op == 0x23 { Op::ImageSampleExplicitLod } else { Op::ImageSampleImplicitLod };
        let sample = insts.iter().find(|i| i.op == kind as u32).unwrap();
        assert_eq!(sample.operands[4], mask);
        assert_eq!(
            trace_loaded_var(&insts, &regs, *sample.operands.last().unwrap()),
            Some(reg_id(&regs, Reg::V(reg)))
        );
    }
}

#[test]
fn sample_clamp_requires_device_support() {
    use victory_shader::spv_features::{support, with_features};
    let body = mimg_2d(0x21, 10, 0, 0xf, false, false);
    let (module, _) = with_features(support::STATED, || translate_stage(HwStage::Ps, &body));
    let insts = parse(&module).unwrap();
    let sample = insts.iter().find(|i| i.op == Op::ImageSampleImplicitLod as u32).unwrap();
    assert_eq!(sample.operands.len(), 4);
    assert!(!insts.iter().any(|i| i.op == Op::Capability as u32 && i.operands.first() == Some(&42)));
}

#[test]
fn signed_sample_offsets_follow_lod_operands() {
    // v0 = (-2, 3). The upper two bits of each byte are not part of the displacement.
    for (op, mask, args) in [(0x30, 8, 0), (0x34, 10, 1), (0x32, 12, 2), (0x35, 9, 1)] {
        let mut body = vec![0x7e00_02ff, 0x0000_c3fe];
        body.extend(mimg_2d(op, 10, 0, 0xf, false, false));
        let (module, _) = translate_stage(HwStage::Ps, &body);
        let ins = parse(&module).unwrap();
        let sample = ins.iter().find(|i| i.op == Op::ImageSampleImplicitLod as u32
            || i.op == Op::ImageSampleExplicitLod as u32).unwrap();
        assert_eq!(sample.operands[4], mask, "op {op:#x}");
        let offset = sample.operands[5 + args];
        let parts = ins.iter().find(|i| i.op == Op::ConstantComposite as u32 && i.operands[1] == offset).unwrap();
        let words: Vec<i32> = parts.operands[2..].iter().map(|id| {
            ins.iter().find(|i| i.op == Op::Constant as u32 && i.operands[1] == *id).unwrap().operands[2] as i32
        }).collect();
        assert_eq!(words, [-2, 3]);
    }
}

#[test]
fn compute_offset_clamp_folds_minimum_into_explicit_lod() {
    // SAFETY: nextest isolates this fallback from the default quad-gradient tests.
    unsafe { std::env::set_var("VICTORY_CS_SAMPLE_GRAD", "0") };
    use victory_shader::spv_features::{support, with_features};
    let mut body = vec![0x7e00_02ff, 0x0000_c3fe];
    body.extend(mimg_2d(0x31, 10, 0, 0xf, false, false));
    let (module, _) = with_features(support::STATED | support::MIN_LOD, || {
        translate_stage(HwStage::Cs, &body)
    });
    let insts = parse(&module).unwrap();
    let sample = insts.iter().find(|i| i.op == Op::ImageSampleExplicitLod as u32).unwrap();
    assert_eq!(sample.operands[4], 0x0a, "Lod | ConstOffset, no separate MinLod");
}

#[test]
fn array_and_plain_aliases_join_each_sample_word_in_ssa() {
    // SAFETY: nextest runs each case in a fresh process.
    unsafe { std::env::set_var("VICTORY_ARRAY_AS_2D", "1") };
    for (d16, words) in [(false, 4), (true, 2)] {
        let body = mimg_2d(0x27, 10, 0, 0xf, false, d16);
        let (module, _) = translate_stage(HwStage::Ps, &body);
        let ins = parse(&module).unwrap();
        assert_eq!(ins.iter().filter(|i| i.op == Op::ImageSampleExplicitLod as u32).count(), 2);
        assert!(ins.iter().filter(|i| i.op == Op::Phi as u32).count() >= words);
    }
}
