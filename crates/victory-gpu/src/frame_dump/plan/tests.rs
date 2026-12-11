//! The plan's own tests: a pass list in, a file list out, no device.

use super::*;
use victory_vulkan::format::numbers;

fn paths(dump: &DumpPlan) -> Vec<&str> {
    dump.files.iter().map(|f| f.path.as_str()).collect()
}

#[test]
fn each_kind_of_target_gets_the_file_its_values_need() {
    let _serial = crate::test_serial::lock();
    let passes = [
        PassInput::color(0, "PS_DepthPass", 1920, 1080),
        PassInput::color(1, "PS_Tonemap", 1920, 1080).with_format(numbers::r16g16b16a16_sfloat()),
        PassInput::color(2, "PS_Normals", 1920, 1080).with_format(numbers::r8g8b8a8_snorm()),
        PassInput::color(3, "PS_Ids", 1920, 1080).with_format(numbers::r32_uint()),
        PassInput::color(4, "PS_Shadow", 2048, 2048).with_format(numbers::r8_unorm()),
        PassInput::color(5, "PS_Glyphs", 2048, 2048).with_format(numbers::a8_unorm()),
    ];
    let dump = plan(&passes);
    assert_eq!(
        paths(&dump),
        [
            "passes/000-ps_depthpass-color.png",
            "passes/001-ps_tonemap-hdr.png",
            "passes/002-ps_normals-normals.png",
            "passes/003-ps_ids-int.png",
            "passes/004-ps_shadow-r.png",
            "passes/005-ps_glyphs-a.png",
        ]
    );
    assert_eq!(dump.files[0].picture, Picture::Color);
    assert_eq!(dump.files[1].picture, Picture::Hdr);
    assert_eq!(dump.files[2].picture, Picture::Normal);
    assert_eq!(dump.files[3].picture, Picture::Integer);
    assert_eq!(dump.files[4].picture, Picture::Channel(0));
    assert_eq!(dump.files[5].picture, Picture::Channel(3));
    // The HDR pass keeps its values: a .f32 image of four floats a texel, as
    // wide as the target, beside the tonemapped PNG.
    let hdr = &dump.files[1];
    assert_eq!(hdr.raw.as_deref(), Some("passes/001-ps_tonemap-hdr.f32"));
    assert_eq!(hdr.raw_bytes, 1920 * 1080 * 16);
    assert_eq!(dump.files[0].raw_bytes, 0);
    assert!(dump.files[0].raw.is_none());
    // The page keeps the frame's order too.
    let indexes: Vec<usize> = dump.passes.iter().map(|p| p.index).collect();
    assert_eq!(indexes, [0, 1, 2, 3, 4, 5]);
    assert!(dump.passes.iter().all(|p| p.note.is_none()));
}

#[test]
fn a_depth_attachment_is_linearised_into_its_own_file() {
    let _serial = crate::test_serial::lock();
    let passes = [
        PassInput::color(0, "PS_Main", 1920, 1080).with_depth(numbers::d32_sfloat()),
        // A depth-only pass: its colour format is the depth format.
        PassInput::color(1, "PS_Shadow", 4096, 4096).with_format(numbers::d32_sfloat()),
        // A pass whose depth is named twice must still give one file.
        PassInput::color(2, "PS_Prepass", 1920, 1080)
            .with_format(numbers::d32_sfloat())
            .with_depth(numbers::d32_sfloat()),
    ];
    let dump = plan(&passes);
    assert_eq!(
        paths(&dump),
        [
            "passes/000-ps_main-color.png",
            "passes/000-ps_main-depth.png",
            "passes/001-ps_shadow-depth.png",
            "passes/002-ps_prepass-depth.png",
        ]
    );
    assert_eq!(
        dump.files
            .iter()
            .filter(|f| f.picture == Picture::Depth)
            .count(),
        3
    );
}

#[test]
fn a_pass_that_drew_nothing_gets_a_note_and_no_file() {
    let _serial = crate::test_serial::lock();
    let passes = [
        PassInput::color(0, "PS_Sky", 1920, 1080).unwritten(),
        PassInput::color(1, "PS_Main", 0, 1080),
        PassInput::color(2, "PS_Hud", 1920, 1080).nameless(),
    ];
    let dump = plan(&passes);
    // The nameless pass still writes, under the stand-in name.
    assert_eq!(paths(&dump), ["passes/002-pass-color.png"]);
    // The page names a pass by its shader, and a pass with none by nothing.
    assert!(dump.index_html.contains("002 none"));
    assert!(dump.passes[0].note.as_deref().unwrap().contains("no draw"));
    assert!(dump.passes[0].files.is_empty());
    assert!(
        dump.passes[1]
            .note
            .as_deref()
            .unwrap()
            .contains("no pixels")
    );
    assert!(dump.passes[2].note.is_none());
    // Nothing was read, so no statistics are invented for it.
    assert!(dump.passes[0].stats.is_none());
    // And the page says so rather than showing an empty frame.
    assert!(dump.index_html.contains("no draw"));
}

#[test]
fn a_pass_with_no_attachment_is_not_a_panic() {
    let _serial = crate::test_serial::lock();
    let mut pass = PassInput::color(0, "PS_Dispatch", 160, 160);
    pass.format = None;
    let dump = plan(&[pass]);
    assert!(dump.files.is_empty());
    assert_eq!(dump.passes.len(), 1);
    assert!(
        dump.passes[0]
            .note
            .as_deref()
            .unwrap()
            .contains("no attachment")
    );
    // An empty frame is a valid plan with a valid page.
    let empty = plan(&[]);
    assert!(empty.passes.is_empty() && empty.files.is_empty());
    assert!(empty.index_html.starts_with("<!doctype html>"));
    assert!(empty.index_html.ends_with("</html>\n"));
}

#[test]
fn two_passes_into_the_same_target_do_not_overwrite_each_other() {
    let _serial = crate::test_serial::lock();
    let passes = [
        PassInput::color(0, "PS_Main", 64, 64),
        PassInput::color(0, "PS_Main", 64, 64),
        PassInput::color(0, "PS_Main", 64, 64).with_format(numbers::r16g16b16a16_sfloat()),
    ];
    let dump = plan(&passes);
    assert_eq!(
        paths(&dump),
        [
            "passes/000-ps_main-color.png",
            "passes/000-ps_main-color-2.png",
            "passes/000-ps_main-hdr.png",
        ]
    );
    assert_eq!(
        dump.files[2].raw.as_deref(),
        Some("passes/000-ps_main-hdr.f32")
    );
    let mut seen = std::collections::BTreeSet::new();
    for file in &dump.files {
        assert!(seen.insert(file.path.clone()), "{} twice", file.path);
        if let Some(raw) = &file.raw {
            assert!(seen.insert(raw.clone()), "{raw} twice");
        }
    }
}

#[test]
fn the_index_lists_every_pass_with_its_name_format_size_and_stats() {
    let _serial = crate::test_serial::lock();
    let stats = Stats {
        nan: 3,
        infinite: 1,
        min: 0.25,
        max: 4096.0,
        mean: 12.5,
        nonzero: 2_000_000,
        total: 2_073_600,
    };
    let passes = [
        PassInput::color(0, "PS_Main", 1920, 1080)
            .with_format(numbers::r16g16b16a16_sfloat())
            .with_stats(stats),
        PassInput::color(1, "PS_Shadow", 2048, 2048).with_format(numbers::r8_unorm()),
    ];
    let dump = plan(&passes);
    let html = &dump.index_html;
    // Every pass, in frame order, thumbnailed by its first picture.
    let first = html.find("000 PS_Main").expect("pass 0 named");
    let second = html.find("001 PS_Shadow").expect("pass 1 named");
    assert!(first < second);
    assert!(html.contains("<img src=\"passes/000-ps_main-hdr.png\""));
    assert!(html.contains("<img src=\"passes/001-ps_shadow-r.png\""));
    // What the pass's bytes were, how big it is, and what it measured.
    assert!(html.contains("R16G16B16A16_SFLOAT"));
    assert!(html.contains("R8_UNORM"));
    assert!(html.contains("1920x1080"));
    assert!(html.contains("2048x2048"));
    assert!(html.contains("min 0.2500 max 4096.0000 mean 12.5000"));
    assert!(html.contains("2000000 of 2073600 texels not zero"));
    assert!(html.contains("3 NaN, 1 Inf"));
    // The raw image is named beside the tonemapped one, so a value past the
    // white point is still findable.
    assert!(html.contains("passes/000-ps_main-hdr.f32"));
    // The curve and the projection the pictures were made with are stated, so a
    // picture cannot be read as if it were linear or as if far were the middle.
    assert!(html.contains("tonemap white 8"));
    assert!(html.contains("near 0.1"));
    assert!(html.contains("far 1000"));
}

#[test]
fn a_name_cannot_break_the_page_or_the_file_name() {
    let _serial = crate::test_serial::lock();
    let pass = PassInput::color(0, "PS_<script>alert(\"x\")</script>", 8, 8);
    let dump = plan(&[pass]);
    assert!(!dump.index_html.contains("<script>"));
    assert!(dump.index_html.contains("&lt;script&gt;"));
    // The file name keeps ASCII alphanumerics and one separator, so nothing a
    // shader is called can walk out of the dump's directory.
    let path = &dump.files[0].path;
    assert!(path.starts_with("passes/000-ps_"));
    assert!(path.ends_with("-color.png"));
    assert_eq!(path.matches('/').count(), 1);
    assert!(!path.contains(".."));
    assert!(!path.contains('<') && !path.contains('"'));
}
