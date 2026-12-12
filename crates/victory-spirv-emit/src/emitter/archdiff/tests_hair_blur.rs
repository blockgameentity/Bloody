//! The hair-blur draw hang (b11): `VS_TiledHairBlur`+`PS_SingleDrawBlurLow` drew
//! `draw_indirect` args `[0xffebfc2c, 1, 0, 0]` (a vertex count of -1,311,700) and the GPU timed
//! out (Xid 109). The args are reset to `(0, 1, 0, 0)` by `hair_resolve:CS_ResetBlurArgs`
//! (31ab0ad4326784c6) and grown by `hair_resolve:CS_GenBlurArgs` (53295aef463113c1): one lane
//! per 16x16 tile, a tile whose mask texel is >= 0.5 adds 6 vertices; per wave the elected lane
//! (`s_ff1_i32_b64 exec` + `v_cmpx_eq_i32 exec, ff1, mbcnt`) sums `6 * popcount(ballot)` over
//! the wave (DPP8, `row_mirror`, `v_permlanex16_b32`, `v_readlane_b32 .., 32`) and adds it to
//! the vertex count (`buffer_atomic_add v7, off, s[0:3] glc`), then every hair lane stores its
//! tile at `(old + exclusive prefix) / 6 + rank` (a `row_shr` scan with exec halves written
//! apart: `exec_lo = exec_hi = 0xffff0000`, then `exec_lo = 0, exec_hi = -1`).
//!
//! Each test runs the producer as one whole workgroup (8x8 = one console wave64 = two host
//! subgroups at host wave 32) on both sides and compares, per atomic target, what each side
//! added, and the tile-list stores lane by lane. `HAIR_SEEDS` (default 3).
//! `cargo nextest run -p victory-spirv-emit hair_blur --run-ignored all --no-capture`.

use std::collections::BTreeSet;

use super::archive;
use super::fake::PATTERN;
use super::run::silence_panics;
use super::tests_heat_haze::both;

const PRODUCER: &str = "53295aef463113c1";


/// Screen sizes as data words with the same bits at any 2-byte offset (the stamped data bases end
/// in the magic `0x...76`, 2 mod 4, so a constant-buffer dword straddles two pattern words): the
/// bounds test reads `(w, h)` from the constant buffer (`s_buffer_load_dwordx2 .., 0x44`) and
/// takes tiles `(w + 15) / 16`. Seeded words are mostly small integers or tiny floats, which send
/// every lane out. `0x44f044f0` ~ 1922.1: 121 tiles, the whole workgroup inside the screen.
/// `0x43964396` ~ 300.5: 19 tiles, so at seed 7 (group 2, 1) only `tid.x < 3` is inside (24 lanes
/// over both host subgroups, three per row) and at seeds 8, 9 no lane is.
static WIDE: [u32; 1] = [0x44f0_44f0];
static EDGE: [u32; 1] = [0x4396_4396];
/// `0x43344334` ~ 180.3: 12 tiles; at seed 5 (group 0, 1) only `tid.y < 4` is inside: the lower
/// host subgroup holds every live lane and the upper one none; at seed 6 (group 1, 1) 16 lanes.
static HALF: [u32; 1] = [0x4334_4334];

fn with_texel(texel: &str, lanes: Option<&str>) {
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe {
        std::env::set_var("ARCHDIFF_TEXEL", texel);
        match lanes {
            Some(m) => std::env::set_var("ARCHDIFF_TEXEL_LANES", m),
            None => std::env::remove_var("ARCHDIFF_TEXEL_LANES"),
        }
    }
}

/// One case: the atomic sums and the per-lane tile stores agree. Returns the failures.
fn case(label: &str, screen: &'static [u32], seed: u64) -> Vec<String> {
    PATTERN.with(|p| p.set(Some(screen)));
    let out = both(PRODUCER, seed);
    PATTERN.with(|p| p.set(None));
    let (name, native, hooks) = match out {
        Ok(x) => x,
        Err(e) => return vec![format!("{label} seed {seed}: {e}")],
    };
    let mut bad = Vec::new();
    let atomics: BTreeSet<u64> = native.log.iter().filter(|l| l.3.contains("atomic")).map(|l| l.0).collect();
    println!("== {name} {label} seed {seed}: {} atomic target(s)", atomics.len());
    for &a in &atomics {
        let n: Vec<u64> = native.log.iter().filter(|l| l.0 == a && l.3.contains("atomic")).map(|l| l.2).collect();
        let t: Vec<(usize, u64)> = hooks.stores_at(a);
        let (last_n, last_t) = (n.last().copied().unwrap_or(0), t.last().map_or(0, |x| x.1));
        let same = last_n == last_t;
        println!("  {a:#x}: reference {n:x?}; translation {t:x?}{}", if same { "" } else { "  <-- DIFFERS" });
        if !same {
            bad.push(format!("{label} seed {seed}: atomic {a:#x} reference {last_n:#x} translation {last_t:#x}"));
        }
    }
    // Tile-list stores: `(address, value)` of every word each side wrote outside the atomics.
    let plain = |tag: &str| tag.starts_with("buffer_store");
    let want: BTreeSet<(u64, u64)> = native.log.iter().filter(|l| plain(l.3)).map(|l| (l.0, l.2)).collect();
    let got: BTreeSet<(u64, u64)> = hooks.plain_stores(&atomics);
    if want != got {
        println!("  tile stores differ: reference {want:x?}\n                      translation {got:x?}");
        bad.push(format!("{label} seed {seed}: {} reference tile stores, {} translated", want.len(), got.len()));
    } else {
        println!("  {} tile stores agree", want.len());
    }
    bad
}

/// All tiles hair, none, and lane patterns over both host subgroups (one half only, a single
/// lane in the upper half, scattered lanes), with the whole wave inside the screen and with
/// only `tid.x < 3` inside (the elected lane and the ballot over a partial EXEC).
/// `HAIR_CASE=<label>` runs one, `HAIR_SEEDS` (default 3) seeds from 7.
#[test]
#[ignore = "needs the archive"]
fn hair_blur_gen_args() {
    silence_panics();
    if archive::open().is_none() {
        return;
    }
    let seeds = std::env::var("HAIR_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3u64);
    let hair = "0.5,0.5,0.5,0.5";
    let cases: [(&str, &'static [u32], &str, Option<&str>); 13] = [
        ("half", &HALF, hair, None),
        ("half-sparse", &HALF, hair, Some("0x0102_0400_0804_0201")),
        ("all", &WIDE, hair, None),
        ("none", &WIDE, "0.25,0.25,0.25,0.25", None),
        ("odd", &WIDE, hair, Some("0xaaaaaaaaaaaaaaaa")),
        ("low-half", &WIDE, hair, Some("0x00000000ffffffff")),
        ("high-half", &WIDE, hair, Some("0xffffffff00000000")),
        ("lane-40", &WIDE, hair, Some("0x0000010000000000")),
        ("sparse", &WIDE, hair, Some("0x8001_0000_0400_0021")),
        ("edge-all", &EDGE, hair, None),
        ("edge-high", &EDGE, hair, Some("0xffffffff00000000")),
        ("edge-lane-33", &EDGE, hair, Some("0x0000000200000000")),
        ("edge-sparse", &EDGE, hair, Some("0x0102_0400_0004_0201")),
    ];
    let mut bad = Vec::new();
    let only = std::env::var("HAIR_CASE").ok();
    for (label, screen, texel, lanes) in cases.into_iter().filter(|c| only.as_deref().is_none_or(|o| o == c.0)) {
        with_texel(texel, lanes);
        let first = if label.starts_with("half") { 5 } else { 7 };
        for seed in first..first + seeds {
            bad.extend(case(label, screen, seed));
        }
    }
    assert!(bad.is_empty(), "differences: {bad:#?}");
}
