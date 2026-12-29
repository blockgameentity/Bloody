//! `outputs` on modules the emitter translates from a tiled-lighting-shaped pixel
//! program (`SV_Target0` float, `SV_Target1` uint), with and without its `PSV0` part.

use std::sync::Arc;

use ash::vk::Format;
use victory_shader::native::{HwStage, NativeProgram, StageIo};
use victory_shader::psv::{Psv, PsvComponent, PsvElement, PsvInterp};

use super::*;

/// `v_mov_b32 v6, 7`, `v_mov_b32 v14, 1.0`, then the tiled-lighting program's own
/// export words: `exp mrt0 v14, v11, v16, v9` and `exp mrt1 v6`.
const PROGRAM: [u32; 8] = [0x7E0C_02FF, 7, 0x7E1C_02F2, 0xF800_000F, 0x0910_0B0E, 0xF800_1811, 0x0000_0006, 0xBF81_0000];

fn target(index: u32, component: PsvComponent) -> PsvElement {
    PsvElement {
        name: String::new(),
        semantic_index: index,
        rows: 1,
        start_row: index as u8,
        cols: 4,
        start_col: 0,
        allocated: true,
        semantic_kind: 16,
        component,
        interp: PsvInterp::Undefined,
        dynamic_mask: 0,
        stream: 0,
    }
}

fn module(psv: Option<Psv>) -> Vec<u8> {
    let program = NativeProgram {
        float_mode: None,
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 24,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, cb_shader_mask: 0xff, patches: vec![] },
        code: PROGRAM.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    victory_spirv_emit::driver::translate_full(&program, false, psv.map(Arc::new)).expect("translates").spirv
}

fn tl_psv() -> Psv {
    Psv { stage: 0, outputs: vec![target(0, PsvComponent::F32), target(1, PsvComponent::U32)], ..Psv::default() }
}

const HDR: i32 = Format::R16G16B16A16_SFLOAT.as_raw();
const TILE_BITS: i32 = Format::R32_UINT.as_raw();

#[test]
fn format_classes() {
    for (f, k) in [
        (Format::R32_UINT, Kind::Uint),
        (Format::R32_SINT, Kind::Sint),
        (Format::R8_UINT, Kind::Uint),
        (Format::R8G8_SINT, Kind::Sint),
        (Format::B8G8R8A8_UINT, Kind::Uint),
        (Format::A2B10G10R10_UINT_PACK32, Kind::Uint),
        (Format::A2R10G10B10_SINT_PACK32, Kind::Sint),
        (Format::R16G16B16A16_UINT, Kind::Uint),
        (Format::R32G32B32A32_SINT, Kind::Sint),
        (Format::R64G64B64A64_SINT, Kind::Sint),
        (Format::R16G16B16A16_SFLOAT, Kind::Float),
        (Format::R8G8B8A8_UNORM, Kind::Float),
        (Format::R8G8B8A8_SRGB, Kind::Float),
        (Format::R16_SNORM, Kind::Float),
        (Format::B10G11R11_UFLOAT_PACK32, Kind::Float),
        (Format::R32_SFLOAT, Kind::Float),
    ] {
        assert_eq!(class(f.as_raw()), k, "{f:?}");
    }
}

/// With its `PSV0` part the program's outputs are what its attachments (lit HDR
/// `R16G16B16A16_SFLOAT`, tile bits `R32_UINT`) need.
#[test]
fn tiled_lighting_outputs_match_their_attachments() {
    let kinds = outputs(&module(Some(tl_psv())));
    assert_eq!(kinds, [(0, Kind::Float), (1, Kind::Uint)]);
    assert!(mismatches(&kinds, &[HDR, TILE_BITS]).is_empty());
    // Another pass's float second target would be the mismatch.
    assert_eq!(mismatches(&kinds, &[HDR, HDR]), [(1, Kind::Uint, HDR)]);
    // A location with no attachment writes nothing.
    assert!(mismatches(&kinds, &[HDR]).is_empty());
}

/// Without the part every output is a float, and the check names the `R32_UINT` one.
#[test]
fn without_psv_the_uint_attachment_is_named() {
    let kinds = outputs(&module(None));
    assert_eq!(kinds, [(0, Kind::Float), (1, Kind::Float)]);
    assert_eq!(mismatches(&kinds, &[HDR, TILE_BITS]), [(1, Kind::Float, TILE_BITS)]);
}

#[test]
fn not_a_fragment_module_has_no_outputs() {
    assert!(outputs(b"not a module").is_empty());
    let compute = victory_spirv_emit::module::Module::new(victory_spirv_emit::module::Stage::Compute)
        .finish("main", |b, function| {
            b.return_void();
            b.end_function(function);
        });
    assert!(outputs(&compute).is_empty());
}

#[test]
fn all_integer_vk_formats_classify_correctly() {
    let pairs = [
        (Format::R8_UINT, Format::R8_SINT),
        (Format::R8G8_UINT, Format::R8G8_SINT),
        (Format::R8G8B8_UINT, Format::R8G8B8_SINT),
        (Format::B8G8R8_UINT, Format::B8G8R8_SINT),
        (Format::R8G8B8A8_UINT, Format::R8G8B8A8_SINT),
        (Format::B8G8R8A8_UINT, Format::B8G8R8A8_SINT),
        (Format::A8B8G8R8_UINT_PACK32, Format::A8B8G8R8_SINT_PACK32),
        (Format::A2R10G10B10_UINT_PACK32, Format::A2R10G10B10_SINT_PACK32),
        (Format::A2B10G10R10_UINT_PACK32, Format::A2B10G10R10_SINT_PACK32),
        (Format::R16_UINT, Format::R16_SINT),
        (Format::R16G16_UINT, Format::R16G16_SINT),
        (Format::R16G16B16_UINT, Format::R16G16B16_SINT),
        (Format::R16G16B16A16_UINT, Format::R16G16B16A16_SINT),
        (Format::R32_UINT, Format::R32_SINT),
        (Format::R32G32_UINT, Format::R32G32_SINT),
        (Format::R32G32B32_UINT, Format::R32G32B32_SINT),
        (Format::R32G32B32A32_UINT, Format::R32G32B32A32_SINT),
        (Format::R64_UINT, Format::R64_SINT),
        (Format::R64G64_UINT, Format::R64G64_SINT),
        (Format::R64G64B64_UINT, Format::R64G64B64_SINT),
        (Format::R64G64B64A64_UINT, Format::R64G64B64A64_SINT),
    ];
    for (u, s) in pairs {
        assert_eq!(class(u.as_raw()), Kind::Uint, "{u:?}");
        assert_eq!(class(s.as_raw()), Kind::Sint, "{s:?}");
    }
    assert_eq!(Format::R32G32B32A32_UINT.as_raw(), 107);
    assert_eq!(class(Format::R32G32B32A32_SFLOAT.as_raw()), Kind::Float);
}

#[test]
fn six_float_mrt_flags_single_rgba32_uint_attachment() {
    let gbuf = [
        Format::B8G8R8A8_UNORM.as_raw(),
        Format::R8G8B8A8_UNORM.as_raw(),
        Format::R8G8B8A8_UNORM.as_raw(),
        Format::R8G8B8A8_UNORM.as_raw(),
        Format::R8G8B8A8_UNORM.as_raw(),
        Format::R8G8B8A8_UNORM.as_raw(),
    ];
    let float6: Vec<(u32, Kind)> = (0..6).map(|loc| (loc, Kind::Float)).collect();
    assert!(mismatches(&float6, &gbuf).is_empty());
    assert_eq!(
        mismatches(&float6, &[Format::R32G32B32A32_UINT.as_raw()]),
        [(0, Kind::Float, 107)]
    );
}

/// [`check`] counts a pipeline and a mismatch, and only for a shader it has read.
#[test]
fn check_counts() {
    let (checked, mismatch) = (CHECKED.load(Ordering::Relaxed), MISMATCH.load(Ordering::Relaxed));
    check("output-kinds-test-unread", &[HDR, TILE_BITS]);
    assert_eq!(CHECKED.load(Ordering::Relaxed), checked);
    note("output-kinds-test-none", &module(None));
    check("output-kinds-test-none", &[HDR, TILE_BITS]);
    assert_eq!(CHECKED.load(Ordering::Relaxed), checked + 1);
    assert_eq!(MISMATCH.load(Ordering::Relaxed), mismatch + 1);
}
