
use victory_formats::block_view::BlockView;
use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

use super::*;

#[test]
fn detile_spirv_all_widths_and_retile_pass_spirv_val() {
    let _serial = crate::test_serial::lock();
    assert_eq!(
        std::mem::size_of::<PushParams>(),
        victory_vulkan::detile::PUSH_BYTES
    );
    for elem_bytes in [1u32, 2, 4, 8, 16] {
        let spv = shader::detile_spirv_bytes(elem_bytes);
        assert_eq!(spv.len() % 4, 0);
        match victory_spirv_emit::validate::validate(&spv) {
            victory_spirv_emit::validate::Validity::Valid
            | victory_spirv_emit::validate::Validity::Unavailable => {}
            victory_spirv_emit::validate::Validity::Invalid(why) => {
                panic!("P5(b) detile SPIR-V ({elem_bytes}B) failed spirv-val: {why}");
            }
        }
    }
    for view in [BlockView::R32G32, BlockView::R32G32B32A32] {
        for (kind, spv) in [("detile", detile_spirv(view)), ("retile", retile_spirv(view))] {
            assert_eq!(spv.len() % 4, 0);
            match victory_spirv_emit::validate::validate(&spv) {
                victory_spirv_emit::validate::Validity::Valid
                | victory_spirv_emit::validate::Validity::Unavailable => {}
                victory_spirv_emit::validate::Validity::Invalid(why) => {
                    panic!("P5(b)/P9 {kind} SPIR-V ({view:?}) failed spirv-val: {why}");
                }
            }
        }
    }
}

#[test]
fn expanded_uncompressed_and_scattered_push_params_match_layout() {
    let _serial = crate::test_serial::lock();
    // RGBA8 (4B), R16F (2B), R8 (1B), RGBA16F (8B), RGBA32F (16B) all have
    // matching `detile_view_format` <-> `layout.desc.element_bytes`.
    let cases = [
        (61u32, 1u32, Swizzle::SW_4KB_S),  // R8_UNORM
        (54, 2, Swizzle::SW_4KB_S),        // R16_FLOAT
        (28, 4, Swizzle::SW_4KB_S),        // R8G8B8A8_UNORM
        (28, 4, Swizzle::LINEAR),          // linear RGBA8
        (10, 8, Swizzle::SW_64KB_S),       // R16G16B16A16_FLOAT
        (2, 16, Swizzle::SW_64KB_S),       // R32G32B32A32_FLOAT
        (98, 16, Swizzle::SW_4KB_S),       // BC7_UNORM
    ];
    for (dxgi, expected_bytes, swizzle) in cases {
        let vk_fmt = victory_vulkan::format::from_console(dxgi).expect("vk fmt");
        let vf = victory_vulkan::image::detile_view_format(vk_fmt).expect("detile view");
        assert_eq!(
            victory_vulkan::image::detile_view_bytes(vf),
            Some(expected_bytes),
            "dxgi={dxgi}"
        );
        let tex = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 128,
            depth_or_array: 2,
            mips: 5,
            format: dxgi,
            samples: 1,
            swizzle,
        })
        .expect("texture layout");
        let layout = &tex.planes[0].layout;
        assert_eq!(layout.desc.element_bytes, expected_bytes);
        let tables = layout.pattern_tables();
        let p = layout.detile_params(2, 1).expect("detile params");
        let contig = PushParams::from_detile(0x1000, 0x2000, &p, tables, false, 0x400);
        assert_eq!(contig.flags & FLAG_SCATTERED, 0);
        assert_eq!(contig.first_offset, 0);
        assert_eq!(contig.elem_bytes, expected_bytes);
        let scat = PushParams::from_detile(0x3000, 0x2000, &p, tables, true, 0x400);
        assert_eq!(scat.flags & FLAG_SCATTERED, FLAG_SCATTERED);
        assert_eq!(scat.first_offset, 0x400);
        assert_eq!(scat.flags & FLAG_LINEAR, u32::from(swizzle == Swizzle::LINEAR));
    }
}
