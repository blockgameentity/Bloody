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

    if named("VICTORY_ISSUE_AHEAD").iter().any(|v| !matches!(*v, "0" | "1")) {
        // `victory_gpu::ahead::possible`: under these nothing is recorded ahead, in either arm.
        const NEVER: [&str; 6] = [
            "VICTORY_BREADCRUMBS", "VICTORY_ASYNC_COMPUTE", "VICTORY_DRAW_STATS", "VICTORY_REPEAT_PROBE", "VICTORY_GPU_TS_HOT", "VICTORY_FENCE_SERIALIZE",
        ];
        if let Some(name) = NEVER.into_iter().find(|n| on(n)) {
            bail!("--ab-switches: VICTORY_ISSUE_AHEAD does nothing in a run with {name}");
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
    fn a_biased_switch_says_so_once() {
        let got = notes(["VICTORY_SLICE_LINES=1;VICTORY_BIND_FACTS=0", "VICTORY_SLICE_LINES=1"]);
        assert_eq!(got.len(), 1);
        assert!(got[0].starts_with("VICTORY_SLICE_LINES: biased against =1"));
    }
}
