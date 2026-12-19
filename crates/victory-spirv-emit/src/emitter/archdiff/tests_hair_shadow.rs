//! `shadowmask:CS_GenerateShadowMasks_HairOnly` (0c9f3d9ebbfdbfb6): one 8 x 8-pixel tile per console
//! wave64, two host subgroups at wave 32, with whole-wave decisions (`s_bcnt1_i32_b64` of masks
//! choosing the tile's path, bounding-box reductions over all 64 lanes, first-lane atomics).
//! `docs/vodka-rules.md` ("Hair fringe") says the default archdiff never leaves the early bounds
//! exit, so nothing of it was compared. These tests lay inputs over the fake memory that carry a
//! workgroup past those exits and compare the reference with the translation, per atomic target
//! and per plain store.
//!
//! `cargo nextest run -p victory-spirv-emit hair_shadow --run-ignored all --no-capture`
//! (`HAIRSM_SEEDS`, `HAIRSM_CASE=<label>`; `ARCHDIFF_PCS=1` prints the reference's instruction trace).

use std::collections::BTreeSet;

use super::archive;
use super::fake::PATTERN;
use super::run::silence_panics;
use super::tests_heat_haze::both;

const HASH: &str = "0c9f3d9ebbfdbfb6";

/// Screen size words (see `tests_hair_blur`): `0x44f044f0` ~ 1922, the whole tile inside.
static WIDE: [u32; 1] = [0x44f0_44f0];

fn texel(bits: &str, alt: Option<(&str, &str)>) {
    // SAFETY: nextest runs each test in its own process; single-threaded.
    unsafe {
        std::env::set_var("ARCHDIFF_TEXEL", bits);
        std::env::set_var("ARCHDIFF_TEXEL3D", std::env::var("HAIRSM_3D").unwrap_or_else(|_| "0x00090009,0,0,0".into()));
        std::env::set_var("ARCHDIFF_SLOT3D", "c0");
        // Light records 32 and 48 (the 3D texel selects them): 512-byte records of 1.0, so the flags word (+0x54)
        // is not the sentinel and the per-light loop (count = word +0x3c >> 24 = 63) is bounded.
        std::env::set_var("ARCHDIFF_CB", std::env::var("HAIRSM_CB").unwrap_or_else(|_| "4:360:4000:0x3f800000*128;4:360:6000:0x3f800000*128".into()));
        std::env::set_var("ARCHDIFF_TEXEL_STRICT", "1");
        std::env::remove_var("ARCHDIFF_TEXEL_LANES");
        match alt {
            Some((v, m)) => {
                std::env::set_var("ARCHDIFF_TEXEL_ALT", v);
                std::env::set_var("ARCHDIFF_TEXEL_ALT_LANES", m);
            }
            None => std::env::remove_var("ARCHDIFF_TEXEL_ALT"),
        }
    }
}

fn case(label: &str, screen: &'static [u32], seed: u64) -> Vec<String> {
    PATTERN.with(|p| p.set(Some(screen)));
    let out = both(HASH, seed);
    PATTERN.with(|p| p.set(None));
    let (name, native, hooks) = match out {
        Ok(x) => x,
        Err(e) => return vec![format!("{label} seed {seed}: {e}")],
    };
    let mut bad = Vec::new();
    if native.log.is_empty() && std::env::var_os("HAIRSM_REQUIRE").is_some() {
        bad.push(format!("{label} seed {seed}: vacuous, the reference stored nothing (it left through an early exit)"));
    }
    let atomics: BTreeSet<u64> = native.log.iter().filter(|l| l.3.contains("atomic")).map(|l| l.0).collect();
    let plain = |tag: &str| tag.contains("store");
    let want: BTreeSet<(u64, u64)> = native.log.iter().filter(|l| plain(l.3) && !l.3.contains("atomic")).map(|l| (l.0, l.2)).collect();
    let got: BTreeSet<(u64, u64)> = hooks.plain_stores(&atomics);
    println!("== {name} {label} seed {seed}: reference {} log entries, {} atomic target(s), {} plain stores; translation {} plain", native.log.len(), atomics.len(), want.len(), got.len());
    for &a in &atomics {
        let n: Vec<u64> = native.log.iter().filter(|l| l.0 == a && l.3.contains("atomic")).map(|l| l.2).collect();
        let t = hooks.stores_at(a);
        let (last_n, last_t) = (n.last().copied().unwrap_or(0), t.last().map_or(0, |x| x.1));
        let same = last_n == last_t;
        println!("  {a:#x}: reference {} event(s) ending {last_n:#x}; translation {} store(s) ending {last_t:#x}{}", n.len(), t.len(), if same { "" } else { "  <-- DIFFERS" });
        if !same {
            bad.push(format!("{label} seed {seed}: atomic {a:#x} reference {last_n:#x} translation {last_t:#x}"));
        }
    }
    if want != got {
        let only_ref: Vec<_> = want.difference(&got).take(12).collect();
        let only_tr: Vec<_> = got.difference(&want).take(12).collect();
        println!("  plain stores differ: only reference {only_ref:x?}; only translation {only_tr:x?}");
        bad.push(format!("{label} seed {seed}: {} reference plain stores, {} translated", want.len(), got.len()));
    }
    bad
}

#[test]
#[ignore = "needs the archive"]
fn hair_shadow_mask_tiles() {
    silence_panics();
    if archive::open().is_none() {
        return;
    }
    let seeds = std::env::var("HAIRSM_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3u64);
    // The flag image (bit 6 of the 16x16 tile word) set, in every lane or in some.
    // base texel: bit 6 set, ~0 as a float; alt texel: bit 6 set, ~1.0. The alt lanes disagree with the rest.
    let base = "0x40,0x40,0x40,0x40";
    let alt = "0x3f800040,0x3f800040,0x3f800040,0x3f800040";
    let cases: [(&str, Option<&str>); 6] = [
        ("uniform", None),
        ("low-half-alt", Some("0x00000000ffffffff")),
        ("high-half-alt", Some("0xffffffff00000000")),
        ("checker", Some("0xaaaaaaaaaaaaaaaa")),
        ("lane-40-alt", Some("0x0000010000000000")),
        ("left-alt", Some("0x0f0f0f0f0f0f0f0f")),
    ];
    let only = std::env::var("HAIRSM_CASE").ok();
    let mut bad = Vec::new();
    for (label, lanes) in cases.into_iter().filter(|c| only.as_deref().is_none_or(|o| o == c.0)) {
        texel(base, lanes.map(|m| (alt, m)));
        for seed in 7..7 + seeds {
            bad.extend(case(label, &WIDE, seed));
        }
    }
    for b in &bad {
        println!("DIFF {b}");
    }
    assert!(bad.is_empty(), "differences: {bad:#?}");
}

/// `hair_resolve:CS_HairTileClassify` (f8e9acf412157003): an 8 x 8 workgroup (one console wave64 =
/// two host subgroups of 4 rows) ORs the variant bits of its left (x < 4) and right 4 x 8 pixels
/// over all 64 lanes (DPP, `v_permlanex16`, `v_readlane .., 32`), elects the first lane of EXEC
/// and appends one tile per half to the variant list with `buffer_atomic_add`. Lane masks cover
/// hair in one subgroup only, in the left or right half only, and in a single lane.
#[test]
#[ignore = "needs the archive"]
fn hair_tile_classify_lane_sets() {
    silence_panics();
    let Some(data) = archive::open() else { return };
    // SAFETY: single-threaded test process.
    unsafe {
        std::env::set_var("ARCHDIFF_HASH", "f8e9acf412157003");
        std::env::set_var("ARCHDIFF_NO_UB", "1");
    }
    let _ = data;
    let masks: [(&str, &str); 8] = [
        ("all", "0xffffffffffffffff"),
        ("low-half", "0x00000000ffffffff"),
        ("high-half", "0xffffffff00000000"),
        ("left", "0x0f0f0f0f0f0f0f0f"),
        ("right", "0xf0f0f0f0f0f0f0f0"),
        ("lane-40", "0x0000010000000000"),
        ("lane-5", "0x0000000000000020"),
        ("lanes-3-and-36", "0x0000001000000008"),
    ];
    let seeds = std::env::var("HAIRSM_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3u64);
    let mut bad = Vec::new();
    for (label, mask) in masks {
        // SAFETY: as above.
        unsafe {
            std::env::set_var("ARCHDIFF_TEXEL", "0x08000000,0x00000001,0,0");
            std::env::set_var("ARCHDIFF_TEXEL_LANES", mask);
        }
        for seed in 7..7 + seeds {
            PATTERN.with(|p| p.set(Some(&WIDE)));
            let out = both("f8e9acf412157003", seed);
            PATTERN.with(|p| p.set(None));
            let (_, native, hooks) = match out {
                Ok(x) => x,
                Err(e) => {
                    bad.push(format!("{label} seed {seed}: {e}"));
                    continue;
                }
            };
            let atomics: BTreeSet<u64> = native.log.iter().filter(|l| l.3.contains("atomic")).map(|l| l.0).collect();
            let n_atom = native.log.iter().filter(|l| l.3.contains("atomic")).count();
            let t_atom: usize = atomics.iter().map(|a| hooks.stores_at(*a).len()).sum();
            let want: BTreeSet<(u64, u64)> = native.log.iter().filter(|l| l.3.starts_with("buffer_store")).map(|l| (l.0, l.2)).collect();
            let got = hooks.plain_stores(&atomics);
            let ok = want == got && n_atom == t_atom;
            println!("== classify {label} seed {seed}: reference {n_atom} atomics, {} tile stores; translation {t_atom} atomic stores, {} tile stores{}", want.len(), got.len(), if ok { "" } else { "  <-- DIFFERS" });
            if !ok {
                println!("   reference {want:x?}\n   translation {got:x?}");
                bad.push(format!("{label} seed {seed}"));
            }
        }
    }
    for b in &bad {
        println!("DIFF {b}");
    }
    assert!(bad.is_empty(), "differences: {bad:#?}");
}

/// The same program with every 2D image load answering a *float with bit 6 set* (`0x3f000040` = 0.5000038,
/// `0x3e800040`, `0x3f400040`, `0x3f7fffc0`...): the tile-flag test (`>> 6 & 1`) passes and the same word is a
/// depth in (0, 1) and a G-buffer value, which the all-bits `0x40` texel of `hair_shadow_mask_tiles` is not
/// (it is a denormal, so the first depth test sends every lane out: 0 log entries, nothing compared).
/// `HAIRSM_BASES=0x3f000040,...` overrides the list; `HAIRSM_REQUIRE=1` fails a case whose reference stores
/// nothing (the test is vacuous there).
#[test]
#[ignore = "needs the archive"]
fn hair_shadow_mask_float_texels() {
    silence_panics();
    if archive::open().is_none() {
        return;
    }
    let seeds = std::env::var("HAIRSM_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(2u64);
    let bases: Vec<u32> = std::env::var("HAIRSM_BASES")
        .map(|v| v.split(',').filter_map(|x| u32::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect())
        .unwrap_or_else(|_| vec![0x3f00_0040, 0x3e80_0040, 0x3f40_0040]);
    let mut bad = Vec::new();
    for b in bases {
        let t = format!("{b:#x},{b:#x},{b:#x},{b:#x}");
        texel(&t, None);
        for seed in 7..7 + seeds {
            let label = format!("float {b:#x}");
            let r = case(&label, &WIDE, seed);
            bad.extend(r);
        }    }
    for b in &bad {
        println!("DIFF {b}");
    }
    assert!(bad.is_empty(), "differences: {bad:#?}");
}
