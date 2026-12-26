//! Programs whose LDS plan loses barriers with `VICTORY_LDS_NO_SKIP`: are the lost ones missed? Whole workgroups
//! against the console reference, half against half (`ARCHDIFF_UNIT=32`: one half runs up to its next barrier before
//! the other starts, the widest race there is) and in lockstep. With the switch off the same barriers are reached by
//! some lanes only, which hangs a GPU. Constants are made up so that the lanes come as far as the LDS writes and the
//! stores behind them. Skips without the archive.

use std::collections::BTreeSet;

use super::{archive, auto_views};
use super::run::silence_panics;
use super::tests_code_patch::{check, set};
use super::wg::{self, WgVerdict};

/// `(verdict, the console's stores)` of each seed.
fn runs(hash: &str, cb: &str, sgprs: &str, switch: &str, unit: &str, seeds: std::ops::Range<u64>) -> Option<Vec<WgVerdict>> {
    let data = archive::open()?;
    silence_panics();
    for (name, v) in [("HASH", hash), ("STEPS", "3000000"), ("PROD", "1"), ("FLOATS", "1"), ("STRIDES", "1"), ("MAX_BYTES", "60000"), ("WG_MAX", "1024"), ("TEXEL", "0.5"), ("GROUP", "0,0,0"), ("CB", cb), ("SGPR", sgprs), ("UNIT", unit)] {
        set(&format!("ARCHDIFF_{name}"), v);
    }
    set("VICTORY_LDS_NO_SKIP", switch);
    let program = archive::compute(&data, "", 1).pop().expect("in the archive").program;
    Some(seeds.map(|seed| {
        // Real image views of one size on both sides: `WaterSim` places its lanes by the size of an image.
        auto_views::lay(&program, seed);
        wg::compare(&program, seed, 32, Some(&BTreeSet::new()))
    }).collect())
}

/// On: the console's stores, both ways of running the halves. Off: a barrier some lanes never reach.
fn settled(hash: &str, cb: &str, sgprs: &str, seeds: std::ops::Range<u64>, least: usize) {
    for unit in ["64", "32"] {
        for (k, v) in runs(hash, cb, sgprs, "1", unit, seeds.clone()).into_iter().flatten().enumerate() {
            let stored = matches!(v, WgVerdict::Match { stores, .. } if stores >= least);
            check(stored, || format!("{hash} unit {unit} run {k}: {v:?}"));
        }
    }
    for v in runs(hash, cb, sgprs, "0", "64", seeds.start..seeds.start + 1).into_iter().flatten() {
        let missed = matches!(&v, WgVerdict::Mismatch(c) if c.iter().any(|c| format!("{c:?}").contains("invocations wait")));
        check(missed, || format!("{hash} with the switch off: {v:?}"));
    }
}

/// `GpuParticleEmit:CS_EmitCounts_Dynamic_Edge`: 8 barriers -> 3. The append counter is read (`ds_read`, "is there room
/// for 1,024?") while the other half may add to it (`ds_add_rtn`). The read only spares work: the value the add returns
/// decides, and the counter never falls. So the race the simulator names is left out here, not the stores.
#[test]
fn the_edge_emitter_needs_no_barrier_at_its_counter() {
    set("ARCHDIFF_NO_UB", "1");
    let cb = "5:60:220:0x6;5:60:234:0.5;5:a0:0:0x4;5:20:0:0x0,0x1,0xc,0x0;5:20:30:0x40;5:20:40:0x0";
    for unit in ["64", "32"] {
        for (k, v) in runs("96253dd0a8ce4545", cb, "s6:0x0,s7:0x0,s10:0x0,s12:0x0", "1", unit, 7..12).into_iter().flatten().enumerate() {
            check(matches!(v, WgVerdict::Match { stores, .. } if stores > 0), || format!("unit {unit} seed {}: {v:?}", 7 + k));
        }
    }
}

/// `CS_DrawBatch`: 48 lanes append behind a skip.
#[test]
fn the_draw_batch_keeps_the_barriers_it_needs() {
    let records: Vec<String> = (0..80).map(|i| format!("0x3f800000*19,{:#x},0x3f000000*4", (i * 7 + i / 5) % 16)).collect();
    let cb = format!("5:60:0:0x30*64;5:a0:0:0x0*16;5:20:0:{};5:c0:0:0x0*2048", records.join(","));
    settled("88fdebeea29ef943", &cb, "s6:0x0,s8:0x0", 7..9, 1000);
}

/// `AverageTangentsTrail`: lane 0 fills the table inside its own skip; the barrier behind the skip is the one that counts.
#[test]
fn the_trail_tangents_keep_the_barriers_they_need() {
    settled("d15e83abef371ea8", "4:80:c:0x2,0x50;4:80:24:0x50", "s5:0x0", 7..9, 100);
}

/// `CS_EmitCounts_WaterSim`, 16 waves: no LDS. The barriers with the switch off are those of lane exchanges behind
/// "does any lane of the wave emit?", which a wave without one skips: here one lane in fifty does.
fn water(hash: &str) {
    let cb = "5:100:0:0.02;5:100:4:0x0*4,1.0,0x0*15;5:c0:0:0x0*64;4:6e0:354:0x0,0x0,1000000.0,1000000.0";
    settled(hash, cb, "s6:0x0", 7..8, 50);
}

#[test]
fn the_water_emitter_appends_as_the_console() {
    water("773ec9994777bb1d");
}

#[test]
fn the_other_water_emitter_appends_as_the_console() {
    water("734689e8");
}
