//! What a side of `--ab-switches` needs of the run it is flipped in: over another base its two arms would be equal, or
//! the run would not measure what it says. Refused before the launch.

use anyhow::{Result, bail};
use victory_core::ab::{Arm, live};

/// `env` = the run's own environment, `variants` = `--ab-variants` is given too.
pub fn check(sides: &[Arm], variants: bool, env: impl Fn(&str) -> Option<String>) -> Result<()> {
    let base = |name: &str| env(name).map(|v| v.trim().to_owned()).filter(|v| !v.is_empty());
    let on = |name: &str| base(name).is_some_and(|v| v != "0");
    let named = |name: &str| sides.iter().flatten().filter(|v| v.0 == name).map(|v| v.1.as_str()).collect::<Vec<_>>();

    let marks = named("VICTORY_GPU_TIMESTAMPS");
    if !marks.is_empty() {
        if !matches!(base("VICTORY_GPU_TIMESTAMPS").as_deref(), Some("1" | "submit")) {
            bail!("--ab-switches: VICTORY_GPU_TIMESTAMPS needs a run with it at 1 or submit (it cannot be turned on or off in a run)");
        }
        if variants {
            bail!("--ab-switches: VICTORY_GPU_TIMESTAMPS not with --ab-variants, which read the mark of every bind");
        }
        if let Some(name) = ["VICTORY_DRAW_STATS", "VICTORY_REPEAT_PROBE", "VICTORY_GPU_MARKS", "VICTORY_GPU_TS_HOT"].into_iter().find(|n| on(n)) {
            bail!("--ab-switches: VICTORY_GPU_TIMESTAMPS not in a run with {name}, which reads the mark of every bind");
        }
    }

    // `victory_core::thp`: under `=world` the world asks for no huge pages, as under `=1`.
    let asks = !matches!(base("VICTORY_NO_THP").as_deref().map(str::trim), Some("1" | "world"));
    if let Some(v) = named("VICTORY_NO_THP").into_iter().find(|v| (*v == "0") == asks) {
        bail!("--ab-switches: VICTORY_NO_THP={v} is what the run does anyway: flip =1, or =0 over a run with =1 or =world");
    }

    if named("VICTORY_ISSUE_AHEAD").iter().any(|v| !matches!(*v, "0" | "1")) {
        // `victory_gpu::ahead::possible`: under these nothing is recorded ahead, in either arm.
        const NEVER: [&str; 6] = [
            "VICTORY_BREADCRUMBS", "VICTORY_ASYNC_COMPUTE", "VICTORY_DRAW_STATS", "VICTORY_REPEAT_PROBE", "VICTORY_GPU_TS_HOT", "VICTORY_FENCE_SERIALIZE",
        ];
        if let Some(name) = NEVER.into_iter().find(|n| on(n)) {
            bail!("--ab-switches: VICTORY_ISSUE_AHEAD does nothing in a run with {name}");
        }
    }

    if !named("VICTORY_LOW_STAMP").is_empty() {
        // `victory_gpu::list::table_cache::stamp_table_with_fill` and `stamp_cbv::low`: the low pass is never asked, in either arm.
        let is = |name: &str, value: &str| base(name).as_deref() == Some(value);
        let off = ["VICTORY_STAMP_MEMO", "VICTORY_BLOOD_STAMP_MEMO"].into_iter().find(|n| is(n, "0"));
        let taken = ["VICTORY_TITLE_ADDR_FAST", "VICTORY_HOST_RT"].into_iter().find(|n| is(n, "1"));
        let watched = ["VICTORY_DUMP_VIEWS", "VICTORY_DESC_TRACE"].into_iter().find(|n| on(n));
        if let Some(name) = off.or(taken).or(watched) {
            bail!("--ab-switches: VICTORY_LOW_STAMP does nothing in a run with {name}={}", base(name).unwrap_or_default());
        }
        if ["VICTORY_CBV_FAST", "VICTORY_PLACED_FAST"].into_iter().all(|n| is(n, "0") || is(n, "memo")) {
            bail!("--ab-switches: VICTORY_LOW_STAMP does nothing with both VICTORY_CBV_FAST and VICTORY_PLACED_FAST at 0 or memo");
        }
    }

    if !named("VICTORY_STAMP_LATE").is_empty() {
        // `victory_gpu::list::stamp_late::possible`: under these tables are stamped as they are set, in either arm.
        const NEVER: [&str; 8] = [
            "VICTORY_DEFER_RECORD", "VICTORY_STAMP_DEFER", "VICTORY_TABLE_MIRROR", "VICTORY_FRAME_DUMP", "VICTORY_CAPTURE", "VICTORY_STAMP_VERIFY", "VICTORY_DESC_TRACE", "VICTORY_DUMP_VIEWS",
        ];
        if let Some(name) = NEVER.into_iter().find(|n| on(n)) {
            bail!("--ab-switches: VICTORY_STAMP_LATE does nothing in a run with {name}");
        }
        if base("VICTORY_TABLE_SHARED").as_deref() == Some("0") {
            bail!("--ab-switches: VICTORY_STAMP_LATE does nothing in a run with VICTORY_TABLE_SHARED=0");
        }
    }

    let rings = named("VICTORY_QUEUE_OVERLAP");
    if !rings.is_empty() {
        let own = base("VICTORY_QUEUE_OVERLAP");
        if own.as_deref() == Some("auto") {
            bail!("--ab-switches: VICTORY_QUEUE_OVERLAP not over a run with =auto, whose own depth moves");
        }
        // `victory_gpu::overlap::decide`: the deeper of the two variables, all banks without either.
        let set = [own, base("VICTORY_RING_DEPTH")].into_iter().flatten().filter_map(|v| v.parse::<u32>().ok()).max();
        let made = set.unwrap_or(live::RING_DEPTH.into()).min(live::RING_DEPTH.into());
        for side in rings {
            if side.trim().parse::<u32>().is_ok_and(|n| n >= made) {
                bail!("--ab-switches: VICTORY_QUEUE_OVERLAP={side} over a ring of {made}: a side can only use fewer banks than the run made");
            }
        }
    }
    Ok(())
}

/// The switches of `sides` (`VAR=v;VAR=v` each) whose numbers need a word beside them.
pub fn notes<'a>(sides: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for name in sides.into_iter().flat_map(|s| s.split(';')).filter_map(|v| v.split_once('=')).map(|v| v.0.trim()) {
        let known = live::SWITCHES.iter().find(|(n, _)| *n == name);
        if let Some(note) = known.and_then(|(_, s)| live::note(*s)).map(|n| format!("{name}: {n}"))
            && !out.contains(&note)
        {
            out.push(note);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(side: &str, variants: bool, env: &[(&str, &str)]) -> bool {
        let sides = victory_core::ab::parse_arms(side).unwrap();
        live::parse_all(&sides).unwrap();
        check(&sides, variants, |k| env.iter().find(|e| e.0 == k).map(|e| e.1.to_owned())).is_err()
    }

    #[test]
    fn marks_are_flipped_only_where_they_are_on_and_nobody_else_reads_them() {
        let side = "VICTORY_GPU_TIMESTAMPS=submit";
        assert!(!refused(side, false, &[("VICTORY_GPU_TIMESTAMPS", "1")]));
        assert!(refused(side, false, &[]));
        assert!(refused(side, false, &[("VICTORY_GPU_TIMESTAMPS", "0")]));
        assert!(refused(side, true, &[("VICTORY_GPU_TIMESTAMPS", "1")]));
        assert!(refused(side, false, &[("VICTORY_GPU_TIMESTAMPS", "1"), ("VICTORY_DRAW_STATS", "31")]));
        assert!(!refused("VICTORY_BIND_FACTS=0", true, &[]));
    }

    #[test]
    fn recording_ahead_is_refused_where_it_never_happens() {
        assert!(!refused("VICTORY_ISSUE_AHEAD=4", false, &[("VICTORY_BREADCRUMBS", "0")]));
        assert!(refused("VICTORY_ISSUE_AHEAD=4", false, &[("VICTORY_BREADCRUMBS", "1")]));
        assert!(!refused("VICTORY_ISSUE_AHEAD=0", false, &[("VICTORY_ISSUE_AHEAD", "4")]));
    }

    #[test]
    fn late_stamps_are_refused_where_tables_are_stamped_as_they_are_set() {
        let side = "VICTORY_STAMP_LATE=1";
        assert!(!refused(side, false, &[]));
        for base in [("VICTORY_DEFER_RECORD", "1"), ("VICTORY_STAMP_DEFER", "1"), ("VICTORY_TABLE_SHARED", "0")] {
            assert!(refused(side, false, &[base]), "{base:?}");
        }
    }

    #[test]
    fn low_stamps_are_refused_where_no_table_takes_them() {
        let side = "VICTORY_LOW_STAMP=1";
        assert!(!refused(side, false, &[]));
        assert!(!refused(side, false, &[("VICTORY_HOST_RT", "0"), ("VICTORY_STAMP_MEMO", "1"), ("VICTORY_CBV_FAST", "0")]));
        for base in [
            ("VICTORY_STAMP_MEMO", "0"),
            ("VICTORY_BLOOD_STAMP_MEMO", "0"),
            ("VICTORY_TITLE_ADDR_FAST", "1"),
            ("VICTORY_HOST_RT", "1"),
            ("VICTORY_DUMP_VIEWS", "top:20"),
        ] {
            assert!(refused(side, false, &[base]), "{base:?}");
            assert!(refused("VICTORY_LOW_STAMP=0", false, &[("VICTORY_LOW_STAMP", "1"), base]), "{base:?}");
            assert!(!refused("VICTORY_BIND_FACTS=0", false, &[base]), "{base:?}");
        }
        assert!(refused(side, false, &[("VICTORY_CBV_FAST", "0"), ("VICTORY_PLACED_FAST", "memo")]));
    }

    #[test]
    fn a_side_uses_fewer_banks_than_the_run_made() {
        assert!(!refused("VICTORY_QUEUE_OVERLAP=8|VICTORY_QUEUE_OVERLAP=4", false, &[]));
        assert!(refused("VICTORY_QUEUE_OVERLAP=16", false, &[]), "the base's own depth");
        assert!(!refused("VICTORY_QUEUE_OVERLAP=4", false, &[("VICTORY_QUEUE_OVERLAP", "8")]));
        assert!(refused("VICTORY_QUEUE_OVERLAP=8", false, &[("VICTORY_QUEUE_OVERLAP", "4")]));
        assert!(!refused("VICTORY_QUEUE_OVERLAP=8", false, &[("VICTORY_QUEUE_OVERLAP", "4"), ("VICTORY_RING_DEPTH", "12")]));
        assert!(refused("VICTORY_QUEUE_OVERLAP=4", false, &[("VICTORY_QUEUE_OVERLAP", "1")]));
        assert!(refused("VICTORY_QUEUE_OVERLAP=4", false, &[("VICTORY_QUEUE_OVERLAP", "auto")]));
    }

    #[test]
    fn huge_pages_are_flipped_only_against_what_the_world_does() {
        assert!(!refused("VICTORY_NO_THP=1", false, &[]));
        assert!(refused("VICTORY_NO_THP=0", false, &[]));
        for base in ["1", "world"] {
            assert!(!refused("VICTORY_NO_THP=0", false, &[("VICTORY_NO_THP", base)]));
            assert!(refused("VICTORY_NO_THP=1", false, &[("VICTORY_NO_THP", base)]), "{base}");
        }
    }

    #[test]
    fn a_biased_switch_says_so_once() {
        let got = notes(["VICTORY_SLICE_LINES=1;VICTORY_BIND_FACTS=0", "VICTORY_SLICE_LINES=1"]);
        assert_eq!(got.len(), 1);
        assert!(got[0].starts_with("VICTORY_SLICE_LINES: biased against =1"));
    }
}
