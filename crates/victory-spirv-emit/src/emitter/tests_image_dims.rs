//! Image ops per MIMG `dim`: the `OpTypeImage` an access goes through, its
//! coordinate width and operands. Every module is `spirv-val`-clean
//! (`translate_stage` validates).

use victory_shader::native::HwStage;
use victory_spirv::ops::Op;
use victory_spirv::parse::{Instruction, parse};

use super::tests_image_sample::{mimg_dim, translate_stage};

const OP_LOAD: u8 = 0x00;
const OP_STORE: u8 = 0x08;
const OP_RESINFO: u8 = 0x0e;
const OP_SAMPLE: u8 = 0x20;
const OP_SAMPLE_L: u8 = 0x24;

const ONE_D: u8 = 0;
const TWO_D: u8 = 1;
const CUBE: u8 = 3;
const ONE_D_ARRAY: u8 = 4;
const TWO_D_ARRAY: u8 = 5;
const MSAA: u8 = 6;
const MSAA_ARRAY: u8 = 7;

fn insts_of(stage: HwStage, dim: u8, op: u8) -> Vec<(u32, Vec<u32>)> {
    let body = mimg_dim(dim, op, 10, 0, 0xF, false, false);
    let (module, _) = translate_stage(stage, &body);
    parse(&module)
        .expect("valid module")
        .iter()
        .map(|i: &Instruction<'_>| (i.op, i.operands.to_vec()))
        .collect()
}

/// `(dim, arrayed, ms, sampled_kind)` of every `OpTypeImage`.
fn image_types(insts: &[(u32, Vec<u32>)]) -> Vec<(u32, u32, u32, u32)> {
    insts
        .iter()
        .filter(|(op, _)| *op == Op::TypeImage as u32)
        .map(|(_, o)| (o[2], o[4], o[5], o[6]))
        .collect()
}

/// Component count of the vector type of value `id`.
fn width_of(insts: &[(u32, Vec<u32>)], id: u32) -> u32 {
    let ty = insts
        .iter()
        .find(|(op, o)| *op != Op::Variable as u32 && o.get(1) == Some(&id) && o.len() > 2)
        .map(|(_, o)| o[0])
        .expect("value defined");
    insts
        .iter()
        .find(|(op, o)| *op == Op::TypeVector as u32 && o[0] == ty)
        .map_or(1, |(_, o)| o[2])
}

const DIM_1D: u32 = 0;
const DIM_2D: u32 = 1;

#[test]
fn sampled_arrays_and_cubes_declare_arrayed_2d_and_1d() {
    for dim in [TWO_D_ARRAY, CUBE] {
        let i = insts_of(HwStage::Ps, dim, OP_SAMPLE);
        assert!(image_types(&i).contains(&(DIM_2D, 1, 0, 1)), "dim {dim}");
        // No cube type: a cube is a layered 2D image here.
        assert!(!image_types(&i).iter().any(|t| t.0 == 3), "dim {dim}");
        // The exact arm samples a vec3 (s, t, layer); the fallback a vec2.
        let widths: Vec<u32> = i
            .iter()
            .filter(|(op, _)| *op == Op::ImageSampleImplicitLod as u32)
            .map(|(_, o)| width_of(&i, o[3]))
            .collect();
        assert!(widths.contains(&3) && widths.contains(&2), "dim {dim}: {widths:?}");
    }
    let i = insts_of(HwStage::Ps, ONE_D_ARRAY, OP_SAMPLE);
    assert!(image_types(&i).contains(&(DIM_1D, 1, 0, 1)));
    let widths: Vec<u32> = i
        .iter()
        .filter(|(op, _)| *op == Op::ImageSampleImplicitLod as u32)
        .map(|(_, o)| width_of(&i, o[3]))
        .collect();
    assert!(widths.contains(&2), "{widths:?}");
}

#[test]
fn cube_sampling_converts_the_hardware_layer() {
    let cube = insts_of(HwStage::Ps, CUBE, OP_SAMPLE);
    let array = insts_of(HwStage::Ps, TWO_D_ARRAY, OP_SAMPLE);
    let floors = |i: &[(u32, Vec<u32>)]| i.iter().filter(|(op, _)| *op == Op::ExtInst as u32).count();
    assert!(floors(&cube) > floors(&array), "cube must floor z / 8");
}

#[test]
fn explicit_lod_array_sample_validates() {
    let i = insts_of(HwStage::Ps, TWO_D_ARRAY, OP_SAMPLE_L);
    assert!(i.iter().any(|(op, _)| *op == Op::ImageSampleExplicitLod as u32));
}

#[test]
fn loads_fetch_array_and_multisampled_images() {
    for (dim, arrayed, ms, width) in [
        (TWO_D_ARRAY, 1, 0, 3),
        (CUBE, 1, 0, 3),
        (ONE_D_ARRAY, 1, 0, 2),
        (MSAA, 0, 1, 2),
        (MSAA_ARRAY, 1, 1, 3),
    ] {
        let i = insts_of(HwStage::Cs, dim, OP_LOAD);
        let want = if dim == ONE_D_ARRAY { DIM_1D } else { DIM_2D };
        assert!(image_types(&i).contains(&(want, arrayed, ms, 1)), "dim {dim}");
        let fetches: Vec<_> = i
            .iter()
            .filter(|(op, _)| *op == Op::ImageFetch as u32)
            .collect();
        assert!(
            fetches.iter().any(|(_, o)| width_of(&i, o[3]) == width),
            "dim {dim}: coordinate width {width}"
        );
        // A multisampled fetch carries the Sample operand (0x40), not Lod.
        let ms_ops = fetches.iter().filter(|(_, o)| o[4] == 0x40).count();
        assert_eq!(ms_ops > 0, ms == 1, "dim {dim}");
    }
}

#[test]
fn stores_write_arrayed_storage_images_and_multisampled_stays_plain() {
    for (dim, width) in [(TWO_D_ARRAY, 3), (CUBE, 3), (ONE_D_ARRAY, 2)] {
        let i = insts_of(HwStage::Cs, dim, OP_STORE);
        let want = if dim == ONE_D_ARRAY { DIM_1D } else { DIM_2D };
        assert!(image_types(&i).contains(&(want, 1, 0, 2)), "dim {dim}");
        assert!(
            i.iter()
                .filter(|(op, _)| *op == Op::ImageWrite as u32)
                .any(|(_, o)| width_of(&i, o[1]) == width),
            "dim {dim}"
        );
    }
    let i = insts_of(HwStage::Cs, MSAA, OP_STORE);
    assert!(!image_types(&i).iter().any(|t| t.2 == 1 && t.3 == 2));
}

#[test]
fn resinfo_asks_the_right_size() {
    for dim in [TWO_D_ARRAY, CUBE, ONE_D_ARRAY, MSAA, MSAA_ARRAY] {
        let i = insts_of(HwStage::Cs, dim, OP_RESINFO);
        let has = |op: Op| i.iter().any(|(o, _)| *o == op as u32);
        if matches!(dim, MSAA | MSAA_ARRAY) {
            assert!(has(Op::ImageQuerySize), "dim {dim}");
        } else {
            assert!(has(Op::ImageQuerySizeLod), "dim {dim}");
        }
    }
}

#[test]
fn plain_dims_declare_no_extended_alias_and_no_dispatch() {
    // A 2D *sample* declares the 2D-array alias (`with_sample_alias`): see below.
    for (stage, dim, op) in [
        (HwStage::Cs, TWO_D, OP_LOAD),
        (HwStage::Cs, TWO_D, OP_STORE),
        (HwStage::Cs, ONE_D, OP_LOAD),
    ] {
        let i = insts_of(stage, dim, op);
        assert!(
            !image_types(&i).iter().any(|t| t.1 == 1 || t.2 == 1),
            "dim {dim} op {op}"
        );
    }
}

#[test]
fn multisampled_sampling_has_no_form_and_falls_back_to_plain_2d() {
    let i = insts_of(HwStage::Ps, MSAA, OP_SAMPLE);
    assert!(!image_types(&i).iter().any(|t| t.2 == 1));
}

/// A plain 2D sample declares the 2D-array float alias too and dispatches on
/// the descriptor's tag (`image_ext::with_sample_alias`): the hardware samples a
/// 2D-array view through a 2D instruction at its first layer.
#[test]
fn a_plain_2d_sample_declares_the_2d_array_alias() {
    // SAFETY: the emitter only reads it; nextest runs one test per process.
    unsafe { std::env::set_var("VICTORY_ARRAY_AS_2D", "1") };
    let i = insts_of(HwStage::Ps, TWO_D, OP_SAMPLE);
    assert!(image_types(&i).iter().any(|t| t.1 == 1 && t.2 == 0), "2D-array alias");
}
