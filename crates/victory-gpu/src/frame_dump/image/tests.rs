//! The image rules' tests: one row per kind of target, from a format number to
//! the picture it is made into, and a refusal by name for the ones that are not.

use super::*;
use victory_vulkan::format::numbers;

#[test]
fn a_colour_target_is_the_picture_its_texels_are() {
    let _serial = crate::test_serial::lock();
    let color = numbers::r8g8b8a8_unorm();
    assert_eq!(images(color, Effect::Other), Ok(vec![Kind::Color]));
    // The same for an sRGB view: the texels are display colour, and the
    // channel order they are in is the readback's business.
    assert_eq!(
        images(numbers::r8g8b8a8_srgb(), Effect::Other),
        Ok(vec![Kind::Color])
    );
    // A name that says "shadow" does not make a lit surface a shadow map: the
    // format decides, and a colour target stays the picture.
    assert_eq!(
        images(color, Effect::Shadow),
        Ok(vec![Kind::Color]),
        "PS_ShadowedFoliage draws lit leaves into an R8G8B8A8 target"
    );
    assert_eq!(Kind::Color.label(), "color");
    assert!(!Kind::Color.keeps_raw());
    assert_eq!(Kind::Color.picture(), super::super::plan::Picture::Color);
}

#[test]
fn an_hdr_target_is_tonemapped_and_keeps_its_values() {
    let _serial = crate::test_serial::lock();
    for format in [
        numbers::r16g16b16a16_sfloat(),
        numbers::r32g32b32a32_sfloat(),
        // The packed shared-exponent form a bloom chain is written in.
        numbers::b10g11r11_ufloat(),
    ] {
        assert_eq!(images(format, Effect::Other), Ok(vec![Kind::Hdr]), "{format}");
        assert!(Kind::Hdr.keeps_raw(), "a tonemapped PNG loses the sun");
        assert_eq!(Kind::Hdr.picture(), super::super::plan::Picture::Hdr);
    }
    assert_eq!(Kind::Hdr.label(), "hdr");
}

#[test]
fn a_depth_is_linearised_either_way_round_and_a_shadow_is_named_as_one() {
    let _serial = crate::test_serial::lock();
    let depth = numbers::d32_sfloat();
    // The console's viewports are reversed-Z, so that is the default: near is
    // 1.0 and far is 0.0, and the picture is linearised against that.
    assert_eq!(
        images(depth, Effect::Other),
        Ok(vec![Kind::Depth(Axis::Reversed)])
    );
    assert_eq!(Kind::Depth(Axis::Reversed).axis(), Axis::Reversed);
    // A pass that states an ordinary range is linearised the other way; the
    // kind is the same and the axis is what says which.
    assert_eq!(
        images_along(depth, Effect::Other, Axis::Ordinary),
        Ok(vec![Kind::Depth(Axis::Ordinary)])
    );
    assert_eq!(Kind::Depth(Axis::Ordinary).axis(), Axis::Ordinary);
    // A depth-stencil attachment is the same picture: the stencil is the
    // aspect a picture of the pass is not.
    assert_eq!(
        depth_image(numbers::d32_sfloat_s8_uint(), Effect::Other),
        Ok(Kind::Depth(Axis::Reversed))
    );
    // A shadow atlas is a depth of the same format, and the name is the only
    // thing that tells the two apart: it is the picture a bias is judged on.
    assert_eq!(
        depth_image(depth, Effect::Shadow),
        Ok(Kind::Shadow(Axis::Reversed))
    );
    assert_eq!(Kind::Shadow(Axis::Reversed).label(), "shadow");
    assert_eq!(Kind::Depth(Axis::Reversed).label(), "depth");
    // Both are linearised; what differs is which file a reader opens.
    assert_eq!(
        Kind::Shadow(Axis::Reversed).picture(),
        super::super::plan::Picture::Depth
    );
    // And a colour attachment has no depth picture to make.
    assert_eq!(
        depth_image(numbers::r8g8b8a8_unorm(), Effect::Other),
        Err(Refused::NoPicture(numbers::r8g8b8a8_unorm()))
    );
}

#[test]
fn a_normal_is_remapped_and_a_g_buffer_is_one_file_a_channel() {
    let _serial = crate::test_serial::lock();
    // A signed-normalised target is a normal whatever it is called.
    for format in [
        numbers::r8g8b8a8_snorm(),
        numbers::r16g16b16a16_snorm(),
    ] {
        assert_eq!(
            images(format, Effect::Other),
            Ok(vec![Kind::Normal]),
            "{format}"
        );
    }
    assert_eq!(Kind::Normal.label(), "normals");
    // A G-buffer splits: one file a channel, labelled by the component each one
    // is, so a normal's blue is a picture and not a component of one.
    // (A 16-bit UNORM target is not one of them: `texel_kind` names no texel
    // for it, so [`images`] refuses it rather than guessing a colour.)
    for format in [numbers::r8g8b8a8_unorm(), numbers::r16g16b16a16_sfloat()] {
        let kinds = images(format, Effect::Gbuffer).expect("a colour target");
        assert_eq!(
            kinds,
            vec![Kind::Gbuffer(0), Kind::Gbuffer(1), Kind::Gbuffer(2)],
            "{format}"
        );
        let labels: Vec<String> = kinds.iter().map(|k| k.label()).collect();
        assert_eq!(labels, ["gb_r", "gb_g", "gb_b"], "{format}");
    }
    // Alpha is not a channel of a G-buffer a reader looks at: three files, not
    // four, and the alpha of a colour target is not one of them.
    assert_eq!(Kind::Gbuffer(3).label(), "gb_a");
}

#[test]
fn an_integer_is_a_false_colour_and_an_occlusion_buffer_its_own_kind() {
    let _serial = crate::test_serial::lock();
    // Ids and counters: never a clamped 0..1, which would show every id as
    // white, and the raw fields are kept beside the picture.
    assert_eq!(
        images(numbers::r32_uint(), Effect::Other),
        Ok(vec![Kind::Integer])
    );
    assert_eq!(Kind::Integer.label(), "int");
    assert!(Kind::Integer.keeps_raw());
    assert_eq!(Kind::Integer.picture(), super::super::plan::Picture::Integer);
    // An occlusion mask is a value in red and a glyph atlas its coverage in
    // alpha: the channel is the format's, the meaning is the name's.
    assert_eq!(
        images(numbers::r8_unorm(), Effect::AmbientOcclusion),
        Ok(vec![Kind::AmbientOcclusion])
    );
    assert_eq!(
        images(numbers::r8_unorm(), Effect::Other),
        Ok(vec![Kind::Channel(0)])
    );
    assert_eq!(
        images(numbers::a8_unorm(), Effect::Other),
        Ok(vec![Kind::Channel(3)])
    );
    // A single-channel float is the same value, shown linear.
    assert_eq!(
        images(numbers::r16_sfloat(), Effect::AmbientOcclusion),
        Ok(vec![Kind::AmbientOcclusion])
    );
    assert_eq!(
        images(numbers::r32_sfloat(), Effect::AmbientOcclusion),
        Ok(vec![Kind::AmbientOcclusion])
    );
    assert_eq!(Kind::AmbientOcclusion.label(), "ao");
    assert_eq!(
        Kind::AmbientOcclusion.picture(),
        super::super::plan::Picture::Raw,
        "a value, not sRGB colour"
    );
}

#[test]
fn a_format_with_no_picture_is_refused_by_name_not_filled_with_zeros() {
    let _serial = crate::test_serial::lock();
    // 0 is VK_FORMAT_UNDEFINED and a block-compressed target has no texel a
    // readback can decode: both are refused, and the answer says which.
    for bits in [0, numbers::bc7_unorm()] {
        match images(bits, Effect::Other) {
            Err(Refused::NoPicture(answered)) => {
                assert_eq!(answered, bits, "the refusal names the format it read");
                let note = Refused::NoPicture(bits).by_name();
                assert!(note.starts_with("refused: "), "{note}");
                assert!(
                    note.contains(&victory_vulkan::format::name(bits)),
                    "{note}"
                );
                // The note is the pass's index text in place of a file, so it
                // says why rather than only which number.
                assert!(note.contains("no picture"), "{note}");
            }
            other => panic!("{bits:#x} was not refused: {other:?}"),
        }
    }
    // The refusal is a value, not a panic: a caller matches on it.
    assert_eq!(
        Refused::NoPicture(numbers::d32_sfloat()),
        Refused::NoPicture(numbers::d32_sfloat())
    );
}

#[test]
fn every_format_these_rules_name_is_the_kind_its_name_says() {
    let _serial = crate::test_serial::lock();
    // The numbers are `victory_vulkan::format::numbers`, which this crate's gate
    // cannot run: the rows are checked here against the rules that read them, so
    // a number that named the wrong format would fail at the reader, not at the
    // table.
    let rows: [(i32, TexelKind); 11] = [
        (numbers::r8g8b8a8_unorm(), TexelKind::Color),
        (numbers::r8g8b8a8_srgb(), TexelKind::Color),
        (numbers::r8g8b8a8_snorm(), TexelKind::SignedNormalizedColor),
        (numbers::r16g16b16a16_snorm(), TexelKind::SignedNormalizedColor),
        (numbers::r16g16b16a16_sfloat(), TexelKind::ColorFloat),
        (numbers::r32g32b32a32_sfloat(), TexelKind::ColorFloat),
        (numbers::b10g11r11_ufloat(), TexelKind::ColorFloat),
        (numbers::r32_uint(), TexelKind::Integer),
        (numbers::d32_sfloat(), TexelKind::Depth),
        (numbers::d32_sfloat_s8_uint(), TexelKind::Depth),
        (numbers::a8_unorm(), TexelKind::SingleChannel),
    ];
    for (bits, kind) in rows {
        assert_eq!(
            texel_kind(bits),
            kind,
            "{} is {:?}",
            victory_vulkan::format::name(bits),
            texel_kind(bits)
        );
    }
    // And the single-channel float pair is the one an occlusion buffer is in.
    for bits in [numbers::r16_sfloat(), numbers::r32_sfloat()] {
        assert_eq!(texel_kind(bits), TexelKind::SingleChannel, "{bits}");
        assert_eq!(
            images(bits, Effect::AmbientOcclusion),
            Ok(vec![Kind::AmbientOcclusion])
        );
    }
    // Two formats of different families are different numbers, which is what
    // stops a dump reading a depth as a colour.
    assert_ne!(numbers::d32_sfloat(), numbers::r8g8b8a8_unorm());
    assert_ne!(numbers::b10g11r11_ufloat(), numbers::r16g16b16a16_sfloat());
}

#[test]
fn a_shader_name_says_an_effect_only_where_the_format_cannot() {
    let _serial = crate::test_serial::lock();
    let table = [
        ("PS_ShadowAtlas", Effect::Shadow),
        ("ps_shadow_cascades", Effect::Shadow),
        ("CS_AmbientOcclusionApply", Effect::AmbientOcclusion),
        ("CS_SSAO_Kernel", Effect::AmbientOcclusion),
        ("GBuffer_Normals", Effect::Gbuffer),
        ("CS_BloomDown", Effect::Post),
        ("PS_IntegrateEnvBRDF", Effect::Other),
        // An `ao` inside a word is not the effect: the words are split first.
        ("PS_ChaosDebris", Effect::Other),
        ("", Effect::Other),
        ("___", Effect::Other),
    ];
    for (name, want) in table {
        assert_eq!(effect(name), want, "{name}");
    }
}
