//! Whole-workgroup runs of archive programs (`wg.rs`).
//!
//! `ARCHDIFF_WG=<hash>[,<hash>]` (with `ARCHDIFF_STAGE=ms` for mesh programs):
//! the whole program, then the first instruction after which any invocation's
//! live registers differ (`ARCHDIFF_STRIDE`, default 8, refined to one).
//! `ARCHDIFF_HOST` is the host wave (default 32), `ARCHDIFF_SEED` the seed.

use std::collections::BTreeSet;

use super::archive::{self, Entry};
use super::wg::{self, WgVerdict};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// The first prefix (cut after instruction `k`) whose live registers differ in
/// any invocation: `(k, classes)`. Cuts are `stride` apart, then refined.
pub fn first_divergence(e: &Entry, seed: u64, host: u32, stride: usize) -> Option<(usize, Vec<(String, String)>)> {
    let list = victory_shader::gfx10::decode(&e.program.code).ok()?;
    let cut = |k: usize| {
        let program = archive::end_after(&e.program, &list, k);
        let live = archive::read_after(&e.program, list[k].offset);
        wg::compare(&program, seed, host, Some(&live))
    };
    let stride = stride.max(1);
    for k in (0..list.len()).step_by(stride) {
        if let WgVerdict::Mismatch(m) = cut(k) {
            for j in k.saturating_sub(stride - 1)..k {
                if let WgVerdict::Mismatch(m) = cut(j) {
                    return Some((j, m));
                }
            }
            return Some((k, m));
        }
    }
    None
}

#[test]
fn wg_explain() {
    let (Some(data), Ok(hashes)) = (archive::open(), std::env::var("ARCHDIFF_WG")) else { return };
    let host = env_usize("ARCHDIFF_HOST", 32) as u32;
    let seed = env_usize("ARCHDIFF_SEED", 7) as u64;
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("ARCHDIFF_HASH", &hashes) };
    for e in archive::compute(&data, "", 16) {
        let list = victory_shader::gfx10::decode(&e.program.code).unwrap();
        println!("== {} {} ({} B, wave64 {})", e.hash, e.name, e.program.code.len(), e.program.wave64);
        let none = BTreeSet::new();
        for s in seed..seed + env_usize("ARCHDIFF_SEEDS", 1) as u64 {
            match wg::compare(&e.program, s, host, Some(&none)) {
                WgVerdict::Mismatch(m) => m.iter().for_each(|c| println!("  whole seed {s}: {} {}", c.0, c.1)),
                other => println!("  whole seed {s}: {other:?}"),
            }
        }
        if std::env::var_os("ARCHDIFF_NO_SCAN").is_some() {
            continue;
        }
        match first_divergence(&e, seed, host, env_usize("ARCHDIFF_STRIDE", 8)) {
            Some((k, m)) => {
                for i in &list[k.saturating_sub(6)..=k] {
                    println!("  {:5x}  {}", i.offset, i.text(e.program.wave64));
                }
                println!("  first divergence after #{k}:");
                m.iter().for_each(|c| println!("    {} {}", c.0, c.1));
            }
            None => println!("  no prefix diverges"),
        }
    }
}
