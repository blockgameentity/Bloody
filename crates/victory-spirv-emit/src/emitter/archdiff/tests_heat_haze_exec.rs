//! The heat-haze producer (`DepthOfField:CS_TileClassificationNeighborhood3x3`, 3ae8718a13806677)
//! under split-wave exec patterns, whole workgroup, reference against the translation at host
//! wave 32 (`tests_heat_haze::both`).
//!
//! Its group count for `CS_IndirectApplyDiffusionInScattering_HeatHaze` is `u9[24]`: one elected
//! lane per wave adds the wave sum of `b8[0x80] << 2` over the lanes that pass the bounds test
//! (`b9[0x28]`, `b9[0x2c]`) and the heat-haze test (`0 < max` of nine samples). These tests vary
//! both lane sets: `ARCHDIFF_TEXEL_MASK` gives the texel only to some lanes (the others sample
//! zero and fail the heat-haze test), and the bounds words are laid over the seeded constant
//! buffer ([`super::fake::OVERLAY`]) so whole rows or columns of the 8x8 group are out of range
//! (one host half empty, lane 0 off, nothing left). Per atomic target the reference's adds and
//! final value against the translation's, and every byte either side stored.
//! `cargo nextest run -p victory-spirv-emit heat_haze_exec --run-ignored all --no-capture`.

use std::collections::{BTreeMap, BTreeSet};

use super::archive;
use super::fake::{MAGIC, OVERLAY, data_key};
use super::run::silence_panics;
use super::tests_heat_haze::both;

const PRODUCER: &str = "3ae8718a13806677";

/// The data base of descriptor granule `g` of the producer's table (root parameter 42 of its
/// layout: `u9` is `D(9)` at `0xac9 << 32`, `b8` `D(13)`, `b9` `D(15)`; `fake::Mem::data_base`).
fn data(g: u64) -> u64 {
    ((0x40 + 42 * 0x40 + g) << 32) | u64::from(MAGIC)
}

/// `value` at byte address `at` (the data bases sit 2 bytes off a word) over the seeded words;
/// the other bytes of the words it touches read zero.
fn lay(o: &mut BTreeMap<u64, u32>, at: u64, value: u32) {
    for k in 0..4u64 {
        let a = at + k;
        let shift = 8 * (a & 3) as u32;
        let word = o.entry(data_key(a & !3)).or_insert(0);
        *word = (*word & !(0xff << shift)) | ((value >> (8 * k)) & 0xff) << shift;
    }
}

/// One case: what differs between the two sides (empty: nothing), and a summary line.
fn case(mask: u64, seed: u64, bounds: Option<(u32, u32)>) -> (Vec<String>, String) {
    // SAFETY: single-threaded test process (nextest runs each test in its own).
    unsafe {
        std::env::set_var("ARCHDIFF_TEXEL", "0.5,0.5,0.5,0.5");
        std::env::set_var("ARCHDIFF_TEXEL_MASK", format!("{mask:x}"));
        if std::env::var_os("HEAT_HAZE_POISON").is_none() {
            std::env::set_var("HEAT_HAZE_POISON", "4057");
        }
    }
    let group = [(seed % 5) as u32, (seed / 5 % 3) as u32];
    OVERLAY.with(|o| {
        let mut o = o.borrow_mut();
        o.clear();
        if let Some((w, h)) = bounds {
            // Width and height in threads, relative to this group's first thread.
            lay(&mut o, data(15) + 0x28, group[0] * 8 + w);
            lay(&mut o, data(15) + 0x2c, group[1] * 8 + h);
        }
        // A count a frame could hold, a tile-list base inside the list, and counters a frame
        // could have reached (u9[0], [8], [24], reset by cc155dd9f54e09fe). Seeded words there
        // made a glc return of ~0x120000 tiles, whose index * stride passes 4 GiB: the reference
        // adds it in 64 bits, the translation's buffer offset is 32 (no buffer is that large).
        lay(&mut o, data(13) + 0x80, 3 + seed as u32);
        lay(&mut o, data(13) + 0x70, 100);
        for (k, at) in [0u64, 0x20, 0x60].into_iter().enumerate() {
            lay(&mut o, data(9) + at, (seed as u32 * 13 + k as u32 * 7) % 200);
        }
    });
    let tag = format!("mask {mask:016x} seed {seed} bounds {bounds:?}");
    let out = both(PRODUCER, seed);
    OVERLAY.with(|o| o.borrow_mut().clear());
    let (_, native, hooks) = match out {
        Ok(x) => x,
        Err(e) => return (vec![format!("{tag}: {e}")], tag),
    };
    let mut bad = Vec::new();
    let mut atomics: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for (addr, _, value, t) in &native.log {
        if t.contains("atomic") {
            atomics.entry(*addr).or_default().push(*value);
        }
    }
    let mut line = format!("{tag}:");
    for (a, n) in &atomics {
        let t = hooks.stores.get(a).cloned().unwrap_or_default();
        let (ln, lt) = (n.last().copied().unwrap_or(0), t.last().map_or(0, |x| x.1));
        line += &format!(" {:#x}: {}x->{ln:#x} vs {}x->{lt:#x}", a & 0xfff, n.len(), t.len());
        if ln != lt || n.len() != t.len() {
            bad.push(format!("{tag} atomic {a:#x}: reference {n:x?} translation {t:x?}"));
        }
    }
    // A translated atomic or store to an address the reference never touched.
    let extra: Vec<u64> = hooks.stores.keys().filter(|a| !native.log.iter().any(|l| l.0 == **a)).copied().collect();
    if let Some(a) = extra.first() {
        bad.push(format!("{tag}: {} translated stores where the reference has none, first {a:#x}", extra.len()));
    }
    let (want, got) = (native.stored(), hooks.inner.mem.stored());
    let all: BTreeSet<u64> = want.keys().chain(got.keys()).copied().collect();
    let differ: Vec<u64> = all.into_iter().filter(|a| want.get(a) != got.get(a)).collect();
    line += &format!(" | stored bytes {} vs {}, {} differ", want.len(), got.len(), differ.len());
    if std::env::var_os("HEAT_HAZE_DIFF").is_some() {
        for a in differ.iter().step_by(differ.len().div_ceil(8).max(1)) {
            line += &format!("\n    {a:#x}: {:x?} vs {:x?}", want.get(a), got.get(a));
        }
    }
    if let Some(a) = differ.first() {
        bad.push(format!("{tag}: {} bytes differ, first {a:#x}", differ.len()));
    }
    // Reads of never-stored variables (an old word a select then drops is expected): counted,
    // listed with `HEAT_HAZE_NOTES`. Whether a result *depends* on one is what the poisoned
    // run (`HEAT_HAZE_POISON`, set by these tests) turns into a difference above.
    line += &format!(" | {} ub notes", hooks.notes.len());
    if std::env::var_os("HEAT_HAZE_NOTES").is_some() {
        let kinds: BTreeSet<&String> = hooks.notes.iter().collect();
        kinds.iter().for_each(|n| line += &format!("\n    ub: {n}"));
    }
    (bad, line)
}

fn masks(default: &[u64]) -> Vec<u64> {
    match std::env::var("HEAT_HAZE_MASKS") {
        Ok(v) => v.split(',').filter_map(|m| u64::from_str_radix(m.trim_start_matches("0x"), 16).ok()).collect(),
        Err(_) => default.to_vec(),
    }
}

fn seeds() -> std::ops::Range<u64> {
    7..7 + std::env::var("ARCHDIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3u64)
}

/// Lanes off the heat-haze branch, every lane in bounds (seeded constants): the wave sum, the
/// election (`s_ff1 exec`: lane 0 off, the first active lane in the upper half, no lane at all)
/// and the glc return feeding `readfirstlane`. `HEAT_HAZE_MASKS=<hex,...>` replaces the patterns.
#[test]
#[ignore = "needs the archive"]
fn heat_haze_exec_patterns() {
    silence_panics();
    if archive::open().is_none() {
        return;
    }
    let mut bad = Vec::new();
    let all = masks(&[
        u64::MAX,
        0,
        0x0000_0000_ffff_ffff,
        0xffff_ffff_0000_0000,
        1 << 40,
        1 << 63,
        1,
        0xaaaa_aaaa_aaaa_aaaa,
        0x8000_0001_0000_0000,
        0x0123_4567_89ab_cdee,
    ]);
    for &mask in &all {
        for seed in seeds() {
            let (b, line) = case(mask, seed, None);
            println!("{line}");
            bad.extend(b);
        }
    }
    assert!(bad.is_empty(), "differences: {bad:#?}");
}

/// Lanes out of bounds as well: `(w, h)` threads of the 8x8 group inside the target, so
/// `(8, 4)` leaves the upper host half empty, `(3, 8)` cuts every row, `(0, 8)` runs no lane.
#[test]
#[ignore = "needs the archive"]
fn heat_haze_exec_bounds() {
    silence_panics();
    if archive::open().is_none() {
        return;
    }
    let mut bad = Vec::new();
    let all = masks(&[u64::MAX, 0x0123_4567_89ab_cdee, 0xffff_ffff_0000_0000, 1 << 40, 0x8000_0000_0000_0001]);
    for &mask in &all {
        for (w, h) in [(8, 8), (8, 4), (8, 5), (3, 8), (5, 3), (1, 1), (0, 8)] {
            for seed in seeds() {
                let (b, line) = case(mask, seed, Some((w, h)));
                println!("{line}");
                bad.extend(b);
            }
        }
    }
    assert!(bad.is_empty(), "differences: {bad:#?}");
}
