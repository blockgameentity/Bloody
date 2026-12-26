//! No two features write to the same bytes of the title: each checks a site's hash before it writes,
//! so the second of two that overlap would find the first one's bytes and refuse (or undo it).

use std::ops::Range;

use super::{native_1440p, pc_graphics as pc};
use victory_loader::{boot_patches, frame_rate, table_fill, turn_limit, ultrawide};

type Named = (String, Range<usize>);

/// Every place written to in one run, by feature.
fn ranges() -> Vec<Named> {
    let mut all: Vec<Named> = Vec::new();
    let mut add =
        |name: &str, at: usize, len: usize| all.push((format!("{name} +{at:#x}"), at..at + len));
    for site in &boot_patches::SITES {
        add("boot patch", site.at, site.len);
    }
    add("turn limit", turn_limit::SITE.at, turn_limit::SITE.len);
    for site in &frame_rate::SITES {
        add("frame rate", site.at, site.len);
    }
    // Data of the title that the frame-rate code looks at while it runs.
    add("frame rate data", frame_rate::FRAME_US, 4);
    add("frame rate data", frame_rate::LIMITER_ON, 1);
    for at in frame_rate::TIMERS {
        add("frame rate data", at, 0x14);
    }
    for fill in &table_fill::FILLS {
        add("table fill", fill.at, table_fill::MOVED);
    }
    for build in victory_game::KNOWN_BUILDS {
        for patch in build.patches {
            add("code patch", patch.rva as usize, patch.write.len());
        }
    }
    for (at, len) in [
        (pc::RT_BRANCH_RVA, pc::RT_BRANCH_LEN),
        (pc::SHADOW_BLOCK_RVA, pc::SHADOW_BLOCK_LEN),
        (pc::LOD_BLOCK_RVA, pc::LOD_BLOCK_LEN),
        (pc::TARGET4K_JE_RVA, pc::TARGET4K_JE_LEN),
    ] {
        add("graphics setting", at as usize, len);
    }
    for site in ultrawide::sites::all() {
        add("ultrawide", site.at, site.len);
    }
    all
}

fn overlaps(all: &[Named]) -> Vec<String> {
    let mut found = Vec::new();
    for (i, (a, x)) in all.iter().enumerate() {
        for (b, y) in &all[i + 1..] {
            if x.start < y.end && y.start < x.end {
                found.push(format!("{a} and {b}"));
            }
        }
    }
    found
}

#[test]
fn no_two_features_write_to_the_same_bytes() {
    let all = ranges();
    assert!(all.len() > 120, "only {} ranges", all.len());
    assert_eq!(overlaps(&all), Vec::<String>::new());
}

/// The one feature that does share bytes with the ultrawide output is refused beside it.
#[test]
fn native_1440p_shares_bytes_with_the_ultrawide_output_and_is_refused_beside_it() {
    let mut all = ranges();
    all.push((
        "native 1440p mode".into(),
        native_1440p::SDR_MODE as usize..native_1440p::SDR_MODE as usize + 16,
    ));
    let scale = native_1440p::TEMPORAL_SCALE as usize;
    all.push(("native 1440p scale".into(), scale..scale + 4));
    assert_eq!(overlaps(&all).len(), 2);
    let var = |name: &str| match name {
        "VICTORY_OUTPUT" => Some("3440x1440".to_owned()),
        "VICTORY_NATIVE_1440P" => Some("1".to_owned()),
        _ => None,
    };
    assert!(ultrawide::asked(var, true).is_err());
}
