//! The code rules of an ultrawide output (`victory_shader::code_patch::{taa_width, pyramid_4x3}`):
//! the patched programs on the console reference against their translation (whole workgroups, 32-
//! and 64-lane hosts), and what the depth pyramid's first level holds, against the farthest of the
//! tile's twelve texels worked out here. Skips without the archive.

use super::archive;
use super::run::silence_panics;
use super::wg::{self, WgVerdict};
use super::wg_ab::{run_side_at, texel_value};
use victory_shader::code_patch;
use victory_shader::native::NativeProgram;

fn set(name: &str, value: &str) {
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var(name, value) };
}

/// An assertion that prints its reason (the harness silences panics).
fn check(ok: bool, why: impl FnOnce() -> String) {
    if !ok {
        println!("{}", why());
        panic!("see above");
    }
}

/// The program `hash` as stored, and with its rule applied (the caller has set the switch). The
/// patched code is the program's own here, so that the reference runs it too.
fn both(hash: &str, name: &str) -> Option<[NativeProgram; 2]> {
    let data = archive::open()?;
    silence_panics();
    set("ARCHDIFF_HASH", hash);
    let stock = archive::compute(&data, name, 1).pop().expect("in the archive").program;
    let mut patched = stock.clone();
    code_patch::apply(&mut patched.code);
    check(patched.code != stock.code, || format!("{hash}: no rule applied, key {:#x}", code_patch::code_key(&stock.code)));
    Some([stock, patched])
}

/// The reference and the translation of `program` agree on what they leave behind.
fn agrees(program: &NativeProgram, what: &str) {
    for host in [32, 64] {
        for seed in 0..3 {
            let verdict = wg::compare(program, seed, host, None);
            check(matches!(verdict, WgVerdict::Match { .. }), || format!("{what} host {host} seed {seed}: {verdict:?}"));
        }
    }
}

#[test]
fn the_taa_resolve_with_a_wide_reference_frame_matches_the_console() {
    set("VICTORY_OUTPUT", "3440x1440");
    set("ARCHDIFF_IMAGES", "1");
    set("ARCHDIFF_TEXEL", "0.5,0.25,0.125,1");
    let Some([stock, patched]) = both("225f7456a170b50e", "CS_TAA2_Resolve") else { return };
    agrees(&stock, "stock");
    agrees(&patched, "patched");
}

#[test]
#[ignore = "unfinished: the test's own set-up fails for the stock program too, so VICTORY_PYRAMID_4X3 (off) is unproved"]
fn the_pyramid_with_all_twelve_texels_matches_the_console() {
    set("VICTORY_PYRAMID_4X3", "1");
    set("ARCHDIFF_IMAGES", "1");
    set("ARCHDIFF_TEXEL", "0.5,0.25,0.125,1");
    for hash in ["3935a8f814c8dd55", "3a614259d280901e"] {
        let Some([stock, patched]) = both(hash, "CS_InitDepthPyramid") else { return };
        agrees(&stock, "stock");
        agrees(&patched, "patched");
    }
}

/// The depth texture is `SIZE` x `SIZE`, sampled nearest.
const SIZE: u32 = 64;

/// The first level each side writes, against `want(seed, x, y, stock)`.
fn first_level(programs: &[NativeProgram; 2], want: impl Fn(u64, u32, u32, bool) -> f32) {
    let mut moved = 0;
    for (program, stock) in programs.iter().zip([true, false]) {
        for host in [32, 64] {
            for seed in 0..4 {
                let side = run_side_at(program, seed, host, Some([0; 3]), &|| {}).expect("runs on the simulator");
                for (x, y) in (0..8).flat_map(|y| (0..8).map(move |x| (x, y))) {
                    // The levels share the hook's coordinates, and a subgroup may be ahead of the other: 4 x 4 of
                    // the 64 pixels hold smaller levels too, the rest the first level alone.
                    let got: Vec<f32> = side.images[&[x, y]].iter().map(|t| f32::from_bits(t[0])).collect();
                    let want_here = want(seed, x, y, stock);
                    let ok = got.iter().any(|g| (g - want_here).abs() < 1e-5) && (got.len() == 1 || x < 4 && y < 4);
                    check(ok, || format!("stock {stock} host {host} seed {seed} ({x}, {y}): {got:?}, not {want_here}"));
                    moved += u32::from(stock && want_here != want(seed, x, y, false));
                }
            }
        }
    }
    check(moved > 50, || format!("texels (3, 0) and (3, 1) decide some tiles: {moved}"));
}

fn depth(seed: u64, x: u32, y: u32) -> f32 {
    texel_value(seed, 88, 0, [u64::from(x), u64::from(y)].into_iter())
}

/// The twelve texels of a tile. In the title's code (3, 0) is read as (0, 1) and (3, 1) as (0, 2).
fn tile(stock: bool) -> impl Iterator<Item = ([u32; 2], [u32; 2])> {
    (0..3).flat_map(|j| (0..4).map(move |i| [i, j])).map(move |t| match t {
        [3, j @ (0 | 1)] if stock => (t, [0, j + 1]),
        _ => (t, t),
    })
}

fn common(cpu_slots: &str) {
    set("VICTORY_PYRAMID_4X3", "1");
    set("ARCHDIFF_NEAREST", "64");
    // One pixel is 4 x 3 texels of 1/64: the root constants s[6:9].
    set("ARCHDIFF_SGPR", "6:0.0625,7:0.046875,8:0.015625,9:0.015625");
    set("ARCHDIFF_CB", cpu_slots);
}

#[test]
#[ignore = "unfinished: the test's own set-up fails for the stock program too, so VICTORY_PYRAMID_4X3 (off) is unproved"]
fn the_first_level_is_the_farthest_of_all_twelve() {
    common("");
    let Some(programs) = both("3935a8f814c8dd55", "CS_InitDepthPyramid") else { return };
    first_level(&programs, |seed, x, y, stock| {
        tile(stock).map(|(_, d)| depth(seed, 4 * x % SIZE + d[0], 3 * y + d[1])).fold(1.0, f32::min)
    });
}

/// With the CPU's occlusion: each texel's depth against the CPU's over the same texel, the nearer
/// of the two, then the farthest of the tile. The CPU buffer is 32 x 24 for 8 x 8 pixels here, so
/// a depth texel covers its own cell and (the title's inclusive end) the next.
#[test]
#[ignore = "unfinished: the test's own set-up fails for the stock program too, so VICTORY_PYRAMID_4X3 (off) is unproved"]
fn the_first_level_with_cpu_occlusion_pairs_each_texel_with_its_own() {
    // Slot 0's buffer: the CPU buffer's size, then depth = (c - 0 * z) / (.. - 1): v / (v + 1) of
    // what is read. Slot 1's: the pixels, then the depth texels.
    common("4:0:0:0x20,0x18,0,1,1,0;5:0:0:0x8,0x8,0x20,0x18");
    let Some(programs) = both("3a614259d280901e", "CS_InitDepthPyramidWithCpuOcclusion4x3") else { return };
    let cpu = |seed, x: u32, y: u32| {
        let cells = [[0, 0], [1, 0], [0, 1], [1, 1]];
        cells.iter().map(|c| texel_value(seed, 95, 0, [u64::from(x + c[0]), u64::from(y + c[1])].into_iter())).map(|v| v / (v + 1.0)).fold(1.0, f32::min)
    };
    first_level(&programs, |seed, x, y, stock| {
        tile(stock)
            .map(|(t, d)| depth(seed, 4 * x + d[0], 3 * y + d[1]).max(cpu(seed, 4 * x + t[0], 3 * y + t[1])))
            .fold(1.0, f32::min)
    });
}
