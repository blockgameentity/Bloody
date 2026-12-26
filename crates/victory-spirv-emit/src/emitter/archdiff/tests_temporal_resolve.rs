//! `CS_TemporalResolve2_Opaque_FrameStatistics` (3971f541ddae2d81) under `VICTORY_LDS_NO_SKIP`: a
//! live load read it three times faster with the switch on, which could also mean that it skipped
//! work. Here every texel it writes is compared with the console reference, over images whose texels
//! differ, for tiles in the frame and on its edge, on 32- and 64-lane hosts.
//!
//! Known of the bindings: the tile list, the frame's size and its reciprocal. The other constants are
//! plausible floats of each seed, not the title's; the two words that choose a branch are both 0 and
//! not. Skips without the archive.

use std::collections::BTreeSet;

use super::archive;
use super::pictures::COLOURS;
use super::run::silence_panics;
use super::tests_code_patch::{check, set};
use super::wg::{self, WgVerdict};
use super::wg_images;

/// The frame is 128 x 128: a tile inside it, its first, its last.
const TILES: [[u32; 2]; 3] = [[16, 8], [0, 0], [120, 120]];

/// 0..1, a value of its own for each `at`.
fn noise(at: u64) -> f32 {
    let mut h = at ^ 0x9e37_79b9_7f4a_7c15;
    for m in [0xff51_afd7_ed55_8ccd, 0xc4ce_b9fe_1a85_ec53u64] {
        h = (h ^ h >> 33).wrapping_mul(m);
    }
    (h >> 40) as f32 / 16_777_216.0
}

/// One texel in eight is 0: no motion, no history, no surface.
fn colour(x: u32, y: u32, channel: u32) -> f32 {
    let at = u64::from(x) << 34 | u64::from(y) << 2 | u64::from(channel);
    if noise(at ^ 1 << 63) < 0.125 { 0.0 } else { noise(at) }
}

/// The tile list and the constant buffers (`ARCHDIFF_CB`: slot, table offset, byte, words).
fn constants([x, y]: [u32; 2], seed: u64, flags: bool) -> String {
    let words = |n: u64, salt: u64| (0..n).map(|k| 0.1 + noise(1 << 62 | seed << 40 | salt << 32 | k)).collect::<Vec<f32>>();
    let list = |w: Vec<f32>| w.iter().map(|w| format!("{:#x}", w.to_bits())).collect::<Vec<_>>().join(",");
    let mut view = words(0x320 / 4, 0);
    view[..2].fill(128.0);
    view[0x30 / 4..0x40 / 4].copy_from_slice(&[128.0, 128.0, 1.0 / 128.0, 1.0 / 128.0]);
    for at in [0x274, 0x2a0] {
        view[at / 4] = f32::from(u8::from(flags));
    }
    let tile = y << 16 | x;
    format!(
        "4:1020:0:{};4:2c0:0:{};4:440:0:{};5:20:0:{};5:260:0:{};5:0:0:{tile:#x}*64",
        list(view), list(words(4, 1)), list(words(4, 2)), list(words(32, 3)), list(words(128, 4)),
    )
}

/// Every tile and seed with the switch at `switch`.
fn runs(switch: &str) {
    let Some(data) = archive::open() else { return };
    silence_panics();
    for (name, v) in [("HASH", "3971f541ddae2d81"), ("IMAGES", "1"), ("STEPS", "3000000"), ("NO_UB", "1"), ("NEAR", "1"), ("BOOLMASK", "1"), ("FLOATS", "1"), ("GROUP", "0,0,0")] {
        set(&format!("ARCHDIFF_{name}"), v);
    }
    set("VICTORY_LDS_NO_SKIP", switch);
    let program = archive::compute(&data, "", 1).pop().expect("in the archive").program;
    COLOURS.set(Some(colour));
    for (tile, seed) in TILES.iter().flat_map(|t| (0..4).map(move |s| (*t, s))) {
        set("ARCHDIFF_CB", &constants(tile, seed, seed & 1 != 0));
        for host in [32, 64] {
            let what = format!("tile {tile:?} host {host} seed {seed}");
            let verdict = wg::compare(&program, seed, host, Some(&BTreeSet::new()));
            check(matches!(verdict, WgVerdict::Match { .. }), || format!("{what}: {verdict:?}"));
            let stored = wg_images::LAST.with(|l| l.borrow().clone());
            let distinct = stored.values().flatten().collect::<BTreeSet<_>>().len();
            check(stored.len() > 16 && distinct > 16, || format!("{what}: {} texels, {distinct} values prove little", stored.len()));
        }
    }
}

#[test]
fn the_temporal_resolve_writes_the_console_s_texels() {
    runs("0");
}

#[test]
fn the_temporal_resolve_with_no_skip_writes_the_console_s_texels() {
    runs("1");
}
