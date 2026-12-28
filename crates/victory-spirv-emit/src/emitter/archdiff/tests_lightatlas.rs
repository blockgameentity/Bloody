//! `ptfx_CS_lightAtlas_Sprite` (5b5e531f) with the real data of the b22d frame: loop trip counts,
//! console reference against translation (`tests_rt_loops` machinery). The LUT (table0 slot 18,
//! +0x240), the cluster constants (slot 53, +0x6a0, `+0x510` = 45, 32, 32, 1.0), the light
//! bitmask (slot 78, +0x9c0, 13 dwords per cell, cells `[1, 6, 0..]` and `[1, 4, 0..]`) and the
//! tile depth image (slot 157, G channel = `LA_G`) are laid over the seeded memory on both sides.
//!
//! `LA_TYPED=0` restores the old plain-dword LUT for comparison.
//! `LA_HASH` (default 5b5e531f), `LA_G` (tile depth, default 5.0), `LA_SEEDS` (default 4),
//! `LA_TABLE0`/`LA_TABLE1` (user SGPR of each table, default 4 and 5), `LA_BITS` (cell word 1,
//! default 6), `ARCHDIFF_STEPS` / `RT_LOOPS_STEPS` (per wave / per invocation step limits).
//! `cargo nextest run -p victory-spirv-emit lightatlas_loops --run-ignored all --no-capture`.

use victory_shader::io;
use victory_shader::ir;

use super::archive;
use super::fake::{BACKING, Backing, Mem, Side};

// Give both machines the same aligned R16G16_UINT view. Ordinary fake
// addresses end in the VIEW tag, two bytes off a dword boundary.
struct Lut(u64, u64);
impl Backing for Lut {
    fn word(&mut self, side: Side, addr: u64) -> Option<u32> {
        match (side, addr.checked_sub(self.0)?) {
            (Side::Native, 0) | (Side::Stamped, 16) => Some(self.1 as u32),
            (Side::Native, 12) => Some((0x1002_4fac & !(127 << 12)) | (27 << 12)),
            (Side::Stamped, 24) => Some(0x5300_0004),
            _ => None,
        }
    }
}
use super::knobs::BYTES;
use super::run::{setup, silence_panics};
use super::tests_rt_loops::{native_trips, translated_trips};

pub(super) fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

pub(super) fn put(base: u64, words: impl Iterator<Item = u32>) {
    BYTES.with(|b| {
        let mut b = b.borrow_mut();
        for (k, w) in words.enumerate() {
            for j in 0..4 {
                b.insert(base + 4 * k as u64 + j, (w >> (8 * j)) as u8);
            }
        }
    });
}

/// `n` pseudo-random floats in [0.25, 2.25) from `seed` (sprite records the b22d dump did not
/// hold): `LA_REC=<seed>` lays them over table1's sprite buffer (+0xc0).
fn floats(seed: u64, n: usize) -> impl Iterator<Item = u32> {
    (0..n as u64).map(move |i| (0.25 + (super::fake::mix(seed ^ (i * 0x9e37)) % 2000) as f32 / 1000.0).to_bits())
}

#[test]
#[ignore = "needs the archive"]
fn lightatlas_loops() {
    let Some(data) = archive::open() else { return };
    silence_panics();
    let hash: String = env("LA_HASH", "5b5e531f".to_owned());
    // SAFETY: nextest runs each test in its own process; this test is single-threaded.
    unsafe {
        std::env::set_var("ARCHDIFF_HASH", &hash);
        let g: f32 = env("LA_G", 5.0);
        std::env::set_var("ARCHDIFF_TEXEL", format!("0,{g},0,0"));
        if std::env::var_os("ARCHDIFF_STEPS").is_none() {
            std::env::set_var("ARCHDIFF_STEPS", "5000000");
        }
    }
    let (t0, t1): (usize, usize) = (env("LA_TABLE0", 4), env("LA_TABLE1", 5));
    let bits: u32 = env("LA_BITS", 6);
    for e in archive::compute(&data, "", 4) {
        println!("== {} {} wave64 {}", e.hash, e.name, e.program.wave64);
        for seed in env("LA_FIRST", 7u64)..env("LA_FIRST", 7u64) + env("LA_SEEDS", 4u64) {
            let p = ir::build(&e.program.patched_code(), e.program.wave64, e.program.vgprs).unwrap();
            let io = io::raise(&p, &e.program).unwrap();
            let s = setup(&e.program, &p, &io, seed, 0).unwrap();
            let table = |sgpr: usize| s.windows.iter().find(|(a, ..)| *a as u32 == s.wave.sgpr[sgpr]).map(|w| w.2);
            let (Some(p0), Some(_p1)) = (table(t0), table(t1)) else {
                println!("  no table windows at s{t0}/s{t1}: windows {:?} sgprs {:?}", s.windows, &s.wave.sgpr[..12]);
                return;
            };
            // Descriptor granule g names D(g + 1) (`fake.rs`).
            let at = |off: u64| Mem::data_base(p0, off / 16 + 1);
            BYTES.with(|b| b.borrow_mut().clear());

            // LUT: (min, max) slice per depth bucket, 4 bytes each; word 1024 = vmax as f16 (26.4).
            let mut lut = at(0x240);
            BACKING.with(|b| {
                *b.borrow_mut() = if env("LA_TYPED", 1) == 1 {
                    lut &= !3;
                    let table = s.windows.iter().find(|w| w.2 == p0).unwrap().0;
                    Some(Box::new(Lut(table + 0x240, lut)))
                } else {
                    None
                };
            });
            println!("  table0 p={p0}: LUT {lut:#x} constants {:#x} bitmask {:#x}", at(0x6a0), at(0x9c0));
            put(lut, (0..1025).map(|i| if i < 368 { 0x0002_0000 } else if i < 1024 { 0 } else { 0x4e9f }));
            put(at(0x6a0) + 0x510, [45, 32, 32, 1.0f32.to_bits()].into_iter());
            // 80x45x32 cells x 13 dwords: word 0 gate, word 1 the light bits (every 8th cell has 2 bits).
            put(at(0x9c0), (0..115_200u32 * 13).map(|w| match w % 13 { 0 => 1, 1 => if (w / 13) % 8 == 0 { 4 } else { bits }, _ => 0 }));
            if let Some(rec) = std::env::var("LA_REC").ok().and_then(|v| v.parse::<u64>().ok()) {
                let t1 = |off: u64| Mem::data_base(_p1, off / 16 + 1);
                let half = std::env::var_os("LA_PRE").is_some();
                put(t1(0xc0), floats(rec, 4096).map(move |w| if half { (w & 0xffff_0000) | 0x3c00 } else { w }));
                put(t1(0x60), std::iter::repeat_n(0x2008_03ff, 600));
            }
            // `LA_UNTAG=0:0x240,0:0x6a0,1:0x1c0`: table:offset of slots whose stamp tag is zeroed (an untagged slot).
            for spec in std::env::var("LA_UNTAG").unwrap_or_default().split(',').filter(|s| !s.is_empty()) {
                let (t, off) = spec.split_once(':').unwrap_or(("0", spec));
                let off = u64::from_str_radix(off.trim_start_matches("0x"), 16).unwrap_or(0);
                let p = if t == "0" { p0 } else { _p1 };
                if let Some(w) = s.windows.iter().find(|w| w.2 == p) {
                    put(w.0 + off, std::iter::once(0));
                }
            }
            if std::env::var_os("LA_PRE").is_some() {
                super::tests_lightatlas_pre::prelude(_p1, seed);
            }
            if std::env::var_os("LA_WG").is_some() {
                let v = super::wg::compare(&e.program, seed, env("ARCHDIFF_HOST", 32), None);
                println!("  seed {seed} wg: {}", format!("{v:?}").chars().take(env("LA_WG_CHARS", 1500)).collect::<String>());
            }
            if let Some(stride) = std::env::var("LA_DIV").ok().and_then(|v| v.parse::<usize>().ok()) {
                let d = super::tests_wg::first_divergence(&e, seed, env("ARCHDIFF_HOST", 32), stride);
                println!("  seed {seed} first divergence: {d:#?}");
            }
            let clock = std::time::Instant::now();
            let (native, stop) = native_trips(&e.program, seed);
            println!(
                "  seed {seed} reference {:.1}s: loops {:?}{}",
                clock.elapsed().as_secs_f32(),
                native.iter().map(|(h, n)| format!("{h:#x}:{n}")).collect::<Vec<_>>(),
                stop.map(|s| format!(" stopped: {s}")).unwrap_or_default()
            );
            let limit = u64::from(victory_shader::emit::loop_limit());
            match translated_trips(&e.program, seed) {
                Ok((loops, ended)) => {
                    println!("  seed {seed} translation: {ended}");
                    for (l, f, n, inv) in loops.iter().take(8) {
                        println!("    loop %{l} in {f}: {n} entries (invocation {inv}){}", if *n >= limit { " LIMIT" } else { "" });
                    }
                    assert!(ended.starts_with("ended"), "seed {seed}: {ended}");
                    assert!(!loops.iter().any(|(_, _, n, _)| *n > limit), "seed {seed}: loop budget exceeded");
                }
                Err(err) => panic!("seed {seed} translation: {err}"),
            }
        }
    }
}
