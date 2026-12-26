//! `sr_tracing:CS_RayBudgeting_Cull_RayBinning` (ce0eee49f9f8fd49) on an input that keeps every ray: the
//! squares on car paint (`docs/status/car-squares-2026-12-26.md`).
//!
//! One 8x8 group is one tile of the half-resolution reflection target, 16x16 pixels of the frame. Lanes
//! 0..8 zero eight LDS bins, every lane that keeps a ray adds 1 to one of them, and lanes 0..8 add the
//! sums to the ray count of their screen region. Nothing orders the second host half's adds before that
//! read, so its 32 rays can be missing from the count that `CS_GenerateRayBins` allocates by.
//!
//! Seeded memory keeps no ray (the tile lies outside the target), so the plain archdiff of this kernel
//! compares nothing. Here every word is 100000.0 (tile inside, `ARCHDIFF_PATTERN` of `wg_explain`) and the
//! texel has bit 31 set and bits 30 and 29 clear: all 64 lanes add to one bin.

use std::collections::BTreeSet;

use super::archive;
use super::fake::PATTERN;
use super::wg::{self, WgVerdict};

const HASH: &str = "ce0eee49f9f8fd49";

fn verdict(host: u32, unit: &str, no_skip: &str) -> WgVerdict {
    let data = archive::open().expect("checked by the caller");
    // SAFETY: nextest runs each test in its own process.
    unsafe {
        std::env::set_var("ARCHDIFF_HASH", HASH);
        std::env::set_var("ARCHDIFF_PROD", "1");
        std::env::set_var("ARCHDIFF_TEXEL", "0x9f123456,0x3f000000,0x3f000000,0x3f000000");
        std::env::set_var("ARCHDIFF_UNIT", unit);
        std::env::set_var("VICTORY_LDS_NO_SKIP", no_skip);
        std::env::set_var("VICTORY_BARRIER_CLOSED", "0");
    }
    PATTERN.with(|p| p.set(Some(&[0x47c3_5000])));
    let entries = archive::compute(&data, "", 1);
    let program = &entries.first().expect("the kernel").program;
    let v = wg::compare(program, 7, host, Some(&BTreeSet::new()));
    PATTERN.with(|p| p.set(None));
    println!("  host {host}, unit {unit}, no_skip {no_skip}: {v:?}");
    v
}

/// The input and the simulator are right: one 64-lane subgroup counts as the console does.
#[test]
fn a_64_lane_host_counts_every_ray() {
    if archive::open().is_none() {
        return;
    }
    assert!(matches!(verdict(64, "64", "0"), WgVerdict::Match { stores: 1.., .. }));
}

/// Each host half alone up to its next workgroup barrier: 32 of the 64 rays are not counted.
#[test]
fn without_the_switch_a_half_goes_missing() {
    if archive::open().is_none() {
        return;
    }
    let WgVerdict::Mismatch(m) = verdict(32, "32", "0") else { panic!("the race is gone: make the switch's default moot") };
    assert!(m.iter().any(|(class, _)| class == "mem:value:buffer_atomic_add"), "{m:?}");
    assert!(m.iter().any(|(class, _)| class.starts_with("ub:race")), "{m:?}");
}

#[test]
fn with_the_switch_both_halves_are_counted() {
    if archive::open().is_none() {
        return;
    }
    assert!(matches!(verdict(32, "32", "1"), WgVerdict::Match { stores: 1.., .. }));
}
