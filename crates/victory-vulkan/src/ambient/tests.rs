//! Unit tests for `VICTORY_AMBIENT` switch parsing, math bounds, and SPIR-V validation.

use super::math::*;
use super::{spv_a, spv_b, spv_raise};

#[test]
fn parse_mode_covers_all_forms() {
    for off in ["", "   ", "0", "off", "OFF", "false", "FALSE", "-1", "-0.5", "nan", "inf", "abc"] {
        assert_eq!(parse_mode(off), Mode::Off, "expected Off for {off:?}");
    }
    assert_eq!(parse_mode("1"), Mode::Estimate(1.0));
    assert_eq!(parse_mode("on"), Mode::Estimate(1.0));
    assert_eq!(parse_mode("TRUE"), Mode::Estimate(1.0));
    assert_eq!(parse_mode("0.35"), Mode::Estimate(0.35));
    assert_eq!(parse_mode(" 1.5 "), Mode::Estimate(1.5));
    assert_eq!(parse_mode("5.0"), Mode::Estimate(MAX_LEVEL));

    assert_eq!(parse_mode("constant:0.2"), Mode::Constant(0.2));
    assert_eq!(parse_mode("CONSTANT: 0.75"), Mode::Constant(0.75));
    assert_eq!(parse_mode("constant:10.0"), Mode::Constant(MAX_LEVEL));
    for bad in ["constant:", "constant:0", "constant:-1", "constant:nan", "constant:inf"] {
        assert_eq!(parse_mode(bad), Mode::Off, "expected Off for {bad:?}");
    }
}

#[test]
fn parse_shade_and_air_bounds() {
    assert_eq!(parse_shade(""), DEFAULT_SHADE);
    assert_eq!(parse_shade("off"), [0.0, DEFAULT_SHADE[1]]);
    assert_eq!(parse_shade("0.5,1.2"), [0.5, 1.2]);
    assert_eq!(parse_shade("1.5"), [1.5, DEFAULT_SHADE[1]]);
    assert_eq!(parse_shade("99.0, 50.0"), [MAX_SHADE_STRENGTH, MAX_SHADE_RADIUS]);
    assert_eq!(parse_shade("nan,-1"), DEFAULT_SHADE);

    assert_eq!(parse_air(""), 0.0);
    assert_eq!(parse_air("0"), 0.0);
    assert_eq!(parse_air("off"), 0.0);
    assert_eq!(parse_air("-2.0"), 0.0);
    assert_eq!(parse_air("nan"), 0.0);
    assert_eq!(parse_air("1.5"), 1.5);
    assert_eq!(parse_air("1000"), MAX_AIR_MULTIPLE);

    let cfg = parse_config("0.8", "0.7,0.9", "1.5", "1");
    assert_eq!(cfg.mode, Mode::Estimate(0.8));
    assert_eq!(cfg.shade, [0.7, 0.9]);
    assert_eq!(cfg.air, 1.5);
    assert!(cfg.chroma_scrub);
    assert!(cfg.is_enabled());
    assert!(!Config::default().is_enabled());
}

#[test]
fn params_bytes_layout_matches_glsl_push_constants() {
    let cfg = parse_config("0.75", "1.2,0.5", "2.0", "1");
    let p = cfg.params(1280, 720);
    assert_eq!(size_of::<AmbientParams>(), 52);
    let b = p.as_bytes();
    let word = |i: usize| u32::from_le_bytes(b[i * 4..(i + 1) * 4].try_into().unwrap());
    assert_eq!(f32::from_bits(word(0)), 0.75);
    assert_eq!(f32::from_bits(word(1)), 0.0);
    assert_eq!(f32::from_bits(word(2)), 1.2);
    assert_eq!(f32::from_bits(word(3)), 0.5);
    assert_eq!(word(6), 1280);
    assert_eq!(word(7), 720);
    assert_eq!(f32::from_bits(word(10)), 2.0);
    assert_eq!(word(11), 1);
    assert_eq!(word(12), FLAG_SKY_PRESERVE);
}

#[test]
fn rgb9e5_roundtrip_and_non_finite_safety() {
    assert_eq!(unpack_rgb9e5(pack_rgb9e5([0.0, 0.0, 0.0])), [0.0, 0.0, 0.0]);
    assert_eq!(unpack_rgb9e5(pack_rgb9e5([f32::NAN, 1.0, 1.0])), [0.0, 0.0, 0.0]);
    assert_eq!(unpack_rgb9e5(pack_rgb9e5([f32::INFINITY, 0.0, 0.0])), [0.0, 0.0, 0.0]);
    assert_eq!(unpack_rgb9e5(pack_rgb9e5([-1.0, -0.5, 0.25]))[0], 0.0);

    for rgb in [
        [0.01, 0.02, 0.03],
        [0.2, 0.19, 0.18],
        [1.0, 0.98, 0.94],
        [12.5, 6.25, 3.125],
    ] {
        let got = unpack_rgb9e5(pack_rgb9e5(rgb));
        for c in 0..3 {
            assert!((got[c] - rgb[c]).abs() < rgb[c].max(0.01) * 0.02, "rgb={rgb:?} got={got:?}");
        }
    }
}

#[test]
fn raise_preserves_sky_lifts_black_interiors_and_shades_creases() {
    let est_cfg = parse_config("1.0", "1.0,0.6", "0", "0");
    // Sky pixel (reversed-Z infinity): preserved untouched.
    assert_eq!(eval_raise_pixel([0.0; 3], [0.5; 3], [0.5; 3], 0.0, 1.0, est_cfg), None);
    assert_eq!(eval_raise_pixel([0.0; 3], [0.5; 3], [0.5; 3], f32::NAN, 1.0, est_cfg), None);

    // Pitch-black interior surface (#000000) lifted proportionally with crease AO.
    let open_px = eval_raise_pixel([0.0; 3], [0.25, 0.20, 0.15], [0.10; 3], 0.05, 1.0, est_cfg).unwrap();
    let crease_px = eval_raise_pixel([0.0; 3], [0.25, 0.20, 0.15], [0.10; 3], 0.05, 0.35, est_cfg).unwrap();
    assert!(luma(open_px) > 0.15, "black interior should lift: {open_px:?}");
    assert!(luma(crease_px) < luma(open_px) * 0.5, "crease should darken: {crease_px:?} vs {open_px:?}");

    // Dark night street stays dark (tiny estimate produces tiny floor, no washout).
    let night = eval_raise_pixel([0.001; 3], [0.002; 3], [0.001; 3], 0.02, 1.0, est_cfg).unwrap();
    assert!(luma(night) < 0.005, "dark night should not wash out: {night:?}");

    // Constant mode applies warm neutral floor shaded by creases.
    let const_cfg = parse_config("constant:0.3", "1.0,0.6", "0", "0");
    let c_open = eval_raise_pixel([0.0; 3], [0.0; 3], [0.0; 3], 0.05, 1.0, const_cfg).unwrap();
    let c_crease = eval_raise_pixel([0.0; 3], [0.0; 3], [0.0; 3], 0.05, 0.5, const_cfg).unwrap();
    assert!((c_open[0] - 0.3).abs() < 1e-5);
    assert!((c_crease[0] - 0.15).abs() < 1e-5);

    // Non-finite inputs never produce NaN/Inf.
    let bad = eval_raise_pixel([f32::NAN, f32::INFINITY, -1.0], [f32::NAN; 3], [f32::INFINITY; 3], 0.1, 1.0, est_cfg).unwrap();
    assert!(bad.iter().all(|c| c.is_finite() && *c >= 0.0));
}

#[test]
fn chroma_scrub_and_air_scatter_cap() {
    // Magenta and electric blue are always dropped.
    assert_eq!(scrub_probe_color([0.5, 0.02, 0.5], false), [0.0; 3]);
    assert_eq!(scrub_probe_color([0.1, 0.05, 0.8], false), [0.0; 3]);
    // Acid green / cyan only dropped when opt-in chroma_scrub is enabled.
    let acid = [0.05, 0.9, 0.05];
    assert_eq!(scrub_probe_color(acid, false), acid);
    assert_eq!(scrub_probe_color(acid, true), [0.0; 3]);
    let cyan = [0.02, 0.6, 0.6];
    assert_eq!(scrub_probe_color(cyan, false), cyan);
    assert_eq!(scrub_probe_color(cyan, true), [0.0; 3]);

    // Volumetric air cap bounds bright milky haze indoors while keeping normal fog intact.
    let veil = eval_air_cap([2.0, 1.5, 1.0], [0.1; 3], [0.1; 3], 0.0, 1.5);
    assert!((luma(veil) - 0.15).abs() < 1e-4, "air veil should cap at 1.5 * 0.1: {veil:?}");
    let unchanged = eval_air_cap([0.05; 3], [0.1; 3], [0.1; 3], 0.5, 1.5);
    assert_eq!(unchanged, [0.05; 3]);
    assert_eq!(eval_air_cap([2.0; 3], [0.1; 3], [0.1; 3], 0.0, 0.0), [2.0; 3]);
}

#[test]
fn embedded_spirv_modules_validate_for_vulkan_1_4() {
    let all: [(&str, &[u32]); 6] = [
        ("keep", spv_a::KEEP_SPV),
        ("mean", spv_a::MEAN_SPV),
        ("place", spv_a::PLACE_SPV),
        ("gather", spv_b::GATHER_SPV),
        ("raise", spv_raise::RAISE_SPV),
        ("air", spv_b::AIR_SPV),
    ];
    for (name, words) in all {
        assert!(words.len() >= 5, "{name} too short");
        assert_eq!(words[0], 0x0723_0203, "{name} bad SPIR-V magic");
    }
    if std::process::Command::new("spirv-val").arg("--version").output().is_err() {
        return;
    }
    for (name, words) in all {
        let path = std::env::temp_dir().join(format!("victory_ambient_{name}_{}.spv", std::process::id()));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        let status = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
            .arg(&path)
            .status()
            .unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(status.success(), "spirv-val failed for ambient {name}");
    }
}
