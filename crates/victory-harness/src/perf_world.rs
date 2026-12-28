//! Where a run's *world* starts, so the steady window does not average the loading screen in.
//!
//! `perf` measures the second half of a run. A run that loads for 60 s of 95 has loading-screen
//! presents (hundreds per second) in that half, and the steady fps reads 33 where the world runs
//! at ~1.5 (`w93-cpuopt-dump`: 2152..1157 presents per 10 s until ~60 s, then 17, 11, 9, 8).
//! Two signals, the first that is found wins:
//!
//! 1. the frame-rate collapse: the last stretch of 2 s bins whose present rate is at least
//!    [`COLLAPSE_RATIO`] times the final rate (and [`MIN_HIGH_FPS`]), when the final rate holds for
//!    at least [`MIN_WORLD_S`] after it;
//! 2. the `indirect_nonzero` / `lit` load milestone of the log (`milestones`).
//!
//! No signal = the old second-half window. All times here are Unix seconds unless said.

use crate::milestones::Detector;

/// Width of a rate bin.
pub const BIN_S: f64 = 2.0;
/// A bin is "loading" when its rate is this many times the final rate.
pub const COLLAPSE_RATIO: f64 = 8.0;
/// ... and at least this many frames per second.
pub const MIN_HIGH_FPS: f64 = 5.0;
/// A loading stretch needs this many bins in all.
pub const MIN_HIGH_BINS: usize = 3;
/// The world window after the start is at least this long, or the signal is ignored.
pub const MIN_WORLD_S: f64 = 5.0;

#[derive(Clone, Debug, PartialEq)]
pub struct WorldStart {
    /// Seconds from the start of the measured range.
    pub t: f64,
    pub via: &'static str,
}

/// The end of the last loading-rate bin in `[t0, t1]`; `between(a, b)` = frames presented in (a, b].
pub fn collapse(between: &dyn Fn(f64, f64) -> Option<f64>, t0: f64, t1: f64) -> Option<f64> {
    let span = t1 - t0;
    if !matches!(span.partial_cmp(&(4.0 * BIN_S)), Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)) {
        return None;
    }
    let tail = (0.2 * span).max(10.0).min(span / 2.0);
    let end_rate = between(t1 - tail, t1)? / tail;
    let floor = (COLLAPSE_RATIO * end_rate).max(MIN_HIGH_FPS);
    let (mut high, mut last) = (0usize, None);
    for k in 0..(span / BIN_S) as usize {
        let (a, b) = (t0 + k as f64 * BIN_S, t0 + (k + 1) as f64 * BIN_S);
        // A bin before the first present has no count: not a loading bin.
        if between(a, b).is_some_and(|f| f / BIN_S >= floor) {
            high += 1;
            last = Some(b);
        }
    }
    let at = last?;
    (high >= MIN_HIGH_BINS && t1 - at >= MIN_WORLD_S).then_some(at)
}

/// Seconds since the log's first line at which the world's indirect draws first had arguments
/// (the `lit` proxy counts too, though it implies it).
pub fn milestone(log: &str) -> Option<f64> {
    let mut det = Detector::default();
    for line in log.lines() {
        det.feed(line);
    }
    let m = det.finish()?;
    ["indirect_nonzero", "lit"].iter().filter_map(|k| m.get(k)).map(|h| h.t).min_by(f64::total_cmp)
}

/// The world's start in `[t0, t1]` (`t0` = the log's first line for the milestone's clock).
pub fn find(between: &dyn Fn(f64, f64) -> Option<f64>, log: &str, t0: f64, t1: f64) -> Option<WorldStart> {
    if let Some(at) = collapse(between, t0, t1) {
        return Some(WorldStart { t: at - t0, via: "frame-rate collapse" });
    }
    let log_t0 = crate::perf_log::parse_ts(log.lines().next()?)?;
    let t = milestone(log)? + log_t0 - t0;
    (t >= 0.0 && (t1 - t0) - t >= MIN_WORLD_S).then_some(WorldStart { t, via: "indirect draws non-zero" })
}

#[cfg(test)]
#[path = "perf_world_tests.rs"]
mod fixture_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// Presents per 10 s of w93-cpuopt-dump (queue-timeline P lines), 5 s windows at 1/s inside.
    const W93: [f64; 10] = [2152.0, 3227.0, 2622.0, 2368.0, 1421.0, 1157.0, 17.0, 11.0, 9.0, 8.0];

    fn between(a: f64, b: f64) -> Option<f64> {
        // Uniform rate inside each 10 s bucket, integrated over (a, b].
        let cum = |t: f64| -> f64 {
            let t = t.clamp(0.0, 100.0);
            let k = (t / 10.0) as usize;
            W93.iter().take(k).sum::<f64>() + W93.get(k).map_or(0.0, |r| r * (t - k as f64 * 10.0) / 10.0)
        };
        Some(cum(b) - cum(a))
    }

    #[test]
    fn w93_world_starts_at_the_collapse_not_at_the_second_half() {
        let at = collapse(&between, 0.0, 94.8).unwrap();
        assert!((59.0..=62.0).contains(&at), "{at}");
    }

    #[test]
    fn a_steady_run_or_a_short_world_has_no_collapse() {
        let flat = |a: f64, b: f64| Some((b - a) * 60.0);
        assert_eq!(collapse(&flat, 0.0, 100.0), None);
        // Loading to 95 s of 100: the world window would be 5 s... under MIN_WORLD_S + margin.
        let late = |a: f64, b: f64| Some(if b <= 97.0 { (b - a) * 100.0 } else { (b - a) * 1.0 });
        assert_eq!(collapse(&late, 0.0, 100.0), None, "tail of 3 s");
        assert_eq!(collapse(&between, 0.0, 6.0), None, "too short a range");
    }

    #[test]
    fn the_milestone_is_the_fallback_when_the_rate_never_collapses() {
        let log = "2026-12-18T18:00:00.000000Z INFO a: x\n\
                   2026-12-18T18:00:30.000000Z INFO victory_gpu::indirect_stats: execute_indirect non-zero telemetry total_draw=12/40\n\
                   2026-12-18T18:01:40.000000Z INFO a: y\n";
        let t0 = crate::perf_log::parse_ts("2026-12-18T18:00:00.000000Z").unwrap();
        let flat = |a: f64, b: f64| Some((b - a) * 60.0);
        let w = find(&flat, log, t0, t0 + 100.0).unwrap();
        assert_eq!((w.t, w.via), (30.0, "indirect draws non-zero"));
        assert_eq!(find(&flat, "", t0, t0 + 100.0), None);
    }
}
