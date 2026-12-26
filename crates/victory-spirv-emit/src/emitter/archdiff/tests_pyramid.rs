//! `victory_shader::code_patch::pyramid_4x3`: the 4x3 start of the depth pyramid at the real
//! geometry of a 3440x1440 output (first level 1024x512, read from w328's log; CPU occlusion image
//! 128x72), over a picture in which every texel has a depth of its own (`pictures.rs`).
//!
//! 1. The console reference and the translation agree, for the title's program and the patched one.
//! 2. What the levels hold is worked out here in two ways: from the texels the program samples, and
//!    from the geometry alone: a level's texel must not be nearer than any depth texel whose centre
//!    lies in it (reverse Z: larger is nearer), or the culls can drop something that is seen there.
//!
//! The root constants (1 / level size, 1 / depth size) are inferred from the program's arithmetic;
//! no run recorded them. The archive tests skip without the archive.

use super::pictures::{PICTURES, Pictures, point_texel};
use super::tests_code_patch::{agrees, both, check, set};
use super::wg_images;

const DEPTH: [u32; 2] = [3440, 1440];
const LEVEL: [u32; 2] = [1024, 512];
const CPU: [u32; 2] = [128, 72];
/// Workgroups of 8 x 8 texels: the first ones, one whose left column samples exactly between two
/// depth texels (level column 32), the middle, the far corner.
const GROUPS: [[u32; 2]; 6] = [[1, 1], [4, 2], [12, 63], [64, 31], [85, 40], [127, 63]];

/// A value of its own for each texel, 0..1.
fn noise(x: u32, y: u32, salt: u32) -> f32 {
    let mut h = (u64::from(x) << 32 | u64::from(y)) ^ u64::from(salt) << 60;
    for m in [0xff51_afd7_ed55_8ccd, 0xc4ce_b9fe_1a85_ec53u64] {
        h = (h ^ h >> 33).wrapping_mul(m);
    }
    (h >> 40) as f32 / 16_777_216.0
}

fn depth(x: u32, y: u32) -> f32 {
    noise(x, y, 0)
}

/// The CPU image as stored; past its edge a load reads 0.
fn cpu_stored(x: u32, y: u32) -> f32 {
    if x < CPU[0] && y < CPU[1] { noise(x, y, 1) } else { 0.0 }
}

/// Its value as the program linearises it with the constants [`install`] gives.
fn cpu(x: u32, y: u32) -> f32 {
    let v = cpu_stored(x, y);
    v / (v + 1.0)
}

/// The depth texel that sample `k` of level texel `at` reads on `axis`: `fma(k + 0.5, 1 / depth, at / level)`.
fn sampled(axis: usize, at: u32, k: u32) -> u32 {
    let start = (1.0 / LEVEL[axis] as f32) * at as f32;
    point_texel((k as f32 + 0.5).mul_add(1.0 / DEPTH[axis] as f32, start), DEPTH[axis])
}

/// Whether the centre of depth texel `t` lies in level texel `at` (its right edge counted in: a
/// centre on an edge is the left one's, as the console's rounding has it).
fn inside(axis: usize, at: u32, t: u32) -> bool {
    let (centre, step) = (u64::from(2 * t + 1) * u64::from(LEVEL[axis]), 2 * u64::from(DEPTH[axis]));
    centre > u64::from(at) * step && centre <= u64::from(at + 1) * step
}

/// The depth texels whose centre is in level texel `at`.
fn texels(axis: usize, at: u32) -> impl Iterator<Item = u32> {
    let from = at * DEPTH[axis] / LEVEL[axis];
    (from..(from + 5).min(DEPTH[axis])).filter(move |&t| inside(axis, at, t))
}

fn install(with_cpu: bool) {
    set("VICTORY_PYRAMID_4X3", "1");
    set("ARCHDIFF_IMAGES", "1");
    set("ARCHDIFF_SGPR", &format!("6:{},7:{},8:{},9:{}", 1.0 / LEVEL[0] as f32, 1.0 / LEVEL[1] as f32, 1.0 / DEPTH[0] as f32, 1.0 / DEPTH[1] as f32));
    if with_cpu {
        // Slot 0's buffer: the CPU image's size, then a, b, c of (a - c z) / ((a - c z) - b): z / (z + 1).
        // Slot 1's: the level's size, the depth's.
        let [w, h] = CPU;
        set("ARCHDIFF_CB", &format!("4:0:0:{w:#x},{h:#x},0,1,1,0;5:0:0:{:#x},{:#x},{:#x},{:#x}", LEVEL[0], LEVEL[1], DEPTH[0], DEPTH[1]));
    }
    PICTURES.with(|p| *p.borrow_mut() = Some(Pictures { size: DEPTH, sampled: Box::new(depth), loaded: Box::new(cpu_stored) }));
}

/// What the program puts into level texel `(x, y)`. The title reads (0, 1) and (0, 2) in place of
/// (3, 0) and (3, 1), and pairs them with the CPU occlusion of those.
fn program_value(x: u32, y: u32, stock: bool, with_cpu: bool) -> f32 {
    let scale = [0, 1].map(|a| CPU[a] as f32 / LEVEL[a] as f32);
    let step = [0, 1].map(|a| CPU[a] as f32 / DEPTH[a] as f32);
    let cells = |axis: usize, at: u32, k: u32| {
        let from = scale[axis] * at as f32 + k as f32 * step[axis];
        from as u32..=(from + step[axis]) as u32
    };
    let mut far = 1.0f32;
    for (i, j) in (0..3).flat_map(|j| (0..4).map(move |i| (i, j))) {
        let (di, dj) = if stock && i == 3 && j < 2 { (0, j + 1) } else { (i, j) };
        let mut d = depth(sampled(0, x, di), sampled(1, y, dj));
        if with_cpu {
            let all = cells(1, y, j).flat_map(|v| cells(0, x, i).map(move |u| cpu(u, v)));
            d = d.max(all.fold(1.0, f32::min));
        }
        far = far.min(d);
    }
    far
}

/// The farthest of what is seen at the depth texels inside `(x, y)`, from the geometry alone.
fn seen(x: u32, y: u32, with_cpu: bool) -> f32 {
    let cell = |axis: usize, t: u32| (2 * t + 1) * CPU[axis] / (2 * DEPTH[axis]);
    let one = |u: u32, v: u32| if with_cpu { depth(u, v).max(cpu(cell(0, u), cell(1, v))) } else { depth(u, v) };
    texels(1, y).flat_map(|v| texels(0, x).map(move |u| one(u, v))).fold(1.0, f32::min)
}

fn levels(hash: &str, with_cpu: bool) {
    install(with_cpu);
    let Some(programs) = both(hash, "CS_InitDepthPyramid") else { return };
    let mut nearer = [0; 2];
    for [gx, gy] in GROUPS {
        set("ARCHDIFF_GROUP", &format!("{gx},{gy},0"));
        for (program, stock) in programs.iter().zip([true, false]) {
            let what = if stock { "stock" } else { "patched" };
            // Leaves the stores of its last run (a 64-lane host) behind; the hosts agree through the reference.
            agrees(program, what);
            let stored = wg_images::LAST.with(|l| l.borrow().clone());
            check(stored.len() == 64 + 16 + 4 + 1, || format!("{what} ({gx}, {gy}): {} texels", stored.len()));
            for level in 0..4u32 {
                let n = 8 >> level;
                for (x, y) in (0..n).flat_map(|y| (0..n).map(move |x| (gx * n + x, gy * n + y))) {
                    let under = || (y << level..(y + 1) << level).flat_map(move |v| (x << level..(x + 1) << level).map(move |u| (u, v)));
                    let got = f32::from_bits(stored[&[x, y, 0]][0][0].expect("written"));
                    let want = under().map(|(u, v)| program_value(u, v, stock, with_cpu)).fold(1.0, f32::min);
                    check((got - want).abs() < 1e-5, || format!("{what} level {level} ({x}, {y}): {got}, not {want}"));
                    let farthest = under().map(|(u, v)| seen(u, v, with_cpu)).fold(1.0, f32::min);
                    nearer[usize::from(!stock)] += u32::from(got > farthest + 1e-5);
                }
            }
        }
    }
    println!("{hash}: texels nearer than something seen in them: stock {}, patched {}", nearer[0], nearer[1]);
    check(nearer[0] > 20 && nearer[1] == 0, || format!("{nearer:?}"));
}

#[test]
fn the_pyramid_holds_nothing_nearer_than_what_is_seen() {
    levels("3935a8f814c8dd55", false);
}

#[test]
fn the_pyramid_with_cpu_occlusion_holds_nothing_nearer_than_what_is_seen() {
    levels("3a614259d280901e", true);
}

/// Every column and row of the first level, not only the groups above: 4 x 3 samples reach every
/// depth texel whose centre is inside.
#[test]
fn four_by_three_samples_reach_every_texel_of_every_tile() {
    for (axis, samples) in [(0, 4), (1, 3)] {
        for at in 0..LEVEL[axis] {
            let read: Vec<u32> = (0..samples).map(|k| sampled(axis, at, k)).collect();
            assert!(texels(axis, at).count() >= 2);
            for t in texels(axis, at) {
                assert!(read.contains(&t), "axis {axis} tile {at}: {t} not in {read:?}");
            }
        }
        // No texel lies in no tile.
        assert_eq!((0..LEVEL[axis]).map(|at| texels(axis, at).count()).sum::<usize>(), DEPTH[axis] as usize);
    }
}

/// How large a thing the title's ten samples can lose: a texel is lost when no tile samples it.
#[test]
fn the_title_loses_only_things_one_texel_wide_and_two_high() {
    let mut read = vec![false; (DEPTH[0] * DEPTH[1]) as usize];
    for (x, y) in (0..LEVEL[1]).flat_map(|y| (0..LEVEL[0]).map(move |x| (x, y))) {
        for (i, j) in (0..3).flat_map(|j| (0..4).map(move |i| (i, j))).filter(|&(i, j)| i < 3 || j == 2) {
            read[(sampled(1, y, j) * DEPTH[0] + sampled(0, x, i)) as usize] = true;
        }
    }
    let lost = |x: u32, y: u32| x < DEPTH[0] && y < DEPTH[1] && !read[(y * DEPTH[0] + x) as usize];
    let (mut n, mut wide, mut high) = (0u32, 0, 0);
    for (x, y) in (0..DEPTH[1]).flat_map(|y| (0..DEPTH[0]).map(move |x| (x, y))).filter(|&(x, y)| lost(x, y)) {
        n += 1;
        wide = wide.max((0..).take_while(|k| lost(x + k, y)).count());
        high = high.max((0..).take_while(|k| lost(x, y + k)).count());
    }
    println!("{n} of {} depth texels are never sampled; the largest run is {wide} wide, {high} high", read.len());
    assert!(n > 0);
    assert_eq!((wide, high), (1, 2));
}

#[test]
fn zz_debug() {
    install(false);
    let Some(programs) = both("3935a8f814c8dd55", "CS_InitDepthPyramid") else { return };
    set("ARCHDIFF_GROUP", "1,1,0");
    for prod in [false, true] {
        if prod { set("ARCHDIFF_PROD", "1"); }
        for host in [32, 64] {
            let v = super::wg::compare(&programs[0], 0, host, None);
            println!("DBG prod {prod} host {host} {}", format!("{v:?}").chars().take(300).collect::<String>());
            let stored = wg_images::LAST.with(|l| l.borrow().clone());
            for level in 0..4u32 {
                let n = 8 >> level;
                for (x, y) in (0..n).flat_map(|y| (0..n).map(move |x| (n + x, n + y))) {
                    let want = (y << level..(y + 1) << level).flat_map(|v| (x << level..(x + 1) << level).map(move |u| (u, v))).map(|(u, v)| program_value(u, v, true, false)).fold(1.0, f32::min);
                    let got = stored.get(&[x, y, 0]).map(|t| t.iter().map(|t| f32::from_bits(t[0].unwrap())).collect::<Vec<_>>());
                    if got.as_ref().is_none_or(|g| g.len() != 1 || (g[0] - want).abs() > 1e-6) { println!("DBG   L{level} ({x},{y}) want {want} got {got:?}"); }
                }
            }
        }
    }
}
