//! `VICTORY_LDS_TABLES` on the programs of the archive it is for: a table each lane fills and its neighbours read, all behind
//! one mask skip. Whole workgroups against the console reference, half after half (`ARCHDIFF_UNIT=32`) and in lockstep.
//! The constants are made up so that the lanes come past the depth and sky tests, to the table. Skips without the archive.

use std::collections::BTreeSet;

use super::run::silence_panics;
use super::tests_code_patch::{check, set};
use super::wg::{self, WgVerdict};
use super::{archive, auto_views};

fn runs(hash: &str, cb: &str, switch: &str, unit: &str) -> Vec<WgVerdict> {
    let Some(data) = archive::open() else { return Vec::new() };
    silence_panics();
    for (name, v) in [("HASH", hash), ("STEPS", "3000000"), ("PROD", "1"), ("FLOATS", "1"), ("IMAGES", "1"), ("STRIDES", "1"), ("MAX_BYTES", "60000"), ("WG_MAX", "1024"), ("TEXEL", "0.5,0.5,0.5,0.5"), ("GROUP", "0,0,0"), ("CB", cb), ("UNIT", unit)] {
        set(&format!("ARCHDIFF_{name}"), v);
    }
    set("VICTORY_LDS_TABLES", switch);
    let program = archive::compute(&data, "", 1).pop().expect("in the archive").program;
    (7..9).map(|seed| {
        auto_views::lay(&program, seed);
        wg::compare(&program, seed, 32, Some(&BTreeSet::new()))
    }).collect()
}

/// On: the console's stores, all of them. Off: a half reads entries the other half has not written.
fn settled(hash: &str, cb: &str, least: usize) {
    for (unit, upper) in [("64", "0"), ("32", "0"), ("32", "1")] {
        set("ARCHDIFF_UPPER_FIRST", upper);
        for v in runs(hash, cb, "1", unit) {
            check(matches!(v, WgVerdict::Match { stores, .. } if stores >= least), || format!("{hash} unit {unit} upper first {upper}: {v:?}"));
        }
    }
    for v in runs(hash, cb, "0", "32") {
        let raced = matches!(&v, WgVerdict::Mismatch(c) if c.iter().any(|(class, _)| class.starts_with("ub:race")));
        check(raced, || format!("{hash} with the switch off: {v:?}"));
    }
}

/// Table entries of 0x20004: ray results that count. The size of the target is at `size` of the view constants.
fn resolve(hash: &str, size: &str, more: &str) {
    let cb = format!("4:1020:{size}:10000.0,10000.0,0.0001,0.0001;4:1020:90:1.0*4;4:2c0:0:1.0*8;4:320:750:1.0,0.1,1.0,0.0;5:0:0:0x20004*64;{more}");
    settled(hash, &cb, 64);
}

#[test]
fn the_alpha_resolve_reads_its_table_after_both_halves_wrote_it() {
    resolve("5c4b1f493b701c78", "40", "4:1020:10:1.0*4");
}

#[test]
fn the_second_alpha_resolve_reads_its_table_after_both_halves_wrote_it() {
    resolve("b1e32e31b21aaf40", "40", "4:1020:10:1.0*4;4:1020:60:1.0,1.0;4:380:520:1.0,0.1,1.0,0.0;5:20:8:1.0,1.0");
}

#[test]
fn the_water_resolves_read_their_table_after_both_halves_wrote_it() {
    for hash in ["794105ab82e06142", "bc372e40"] {
        resolve(hash, "50", "4:1020:20:1.0*4");
    }
}

#[test]
fn the_entity_mask_fade_reads_its_table_after_both_halves_wrote_it() {
    settled("277323754797b65b", "4:2e0:7cc:10000.0,10000.0", 64);
}
