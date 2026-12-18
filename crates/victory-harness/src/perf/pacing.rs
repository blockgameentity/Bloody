//! Present-to-present wall time, independent of the window's loading-inclusive
//! FPS counters. Present calls alone cannot establish that the world rendered.
const BUDGET_US: u64 = 16_667; // 1/60 s rounded to the trace's microsecond resolution
const SUBMISSION_GROUP_THRESHOLD: usize = 30;

#[derive(Clone, Debug, PartialEq)]
pub struct SubmissionGroup {
    pub intervals: usize,
    pub p50_us: Option<u64>,
    pub p95_us: Option<u64>,
}

impl SubmissionGroup {
    fn from_times(mut times: Vec<u64>) -> Self {
        let intervals = times.len();
        if intervals == 0 {
            return Self { intervals: 0, p50_us: None, p95_us: None };
        }
        times.sort_unstable();
        let percentile = |p: usize| times[(intervals * p).div_ceil(100) - 1];
        Self { intervals, p50_us: Some(percentile(50)), p95_us: Some(percentile(95)) }
    }

    fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "intervals": self.intervals,
            "p50_us": self.p50_us,
            "p95_us": self.p95_us,
        })
    }

    fn text(&self, label: &str) -> String {
        match (self.p50_us, self.p95_us) {
            (Some(p50), Some(p95)) => format!(
                "{label} n={} p50/p95 {:.2}/{:.2} ms",
                self.intervals,
                p50 as f64 / 1000.0,
                p95 as f64 / 1000.0
            ),
            _ => format!("{label} n=0 p50/p95 -/- ms"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SubmissionGroups {
    pub threshold: usize,
    pub under_30: SubmissionGroup,
    pub at_least_30: SubmissionGroup,
}

impl SubmissionGroups {
    fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "threshold": self.threshold,
            "under_30": self.under_30.json(),
            "at_least_30": self.at_least_30.json(),
        })
    }

    fn text(&self) -> String {
        format!(
            "submission groups: {}, {}",
            self.under_30.text(&format!("<{} submits", self.threshold)),
            self.at_least_30.text(&format!(">={} submits", self.threshold))
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pacing {
    pub intervals: usize,
    pub over_budget: usize,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub submission_groups: Option<SubmissionGroups>,
}

impl Pacing {
    pub(crate) fn from_trace(timeline: &str) -> Option<Self> {
        let mut points: Vec<(u64, u64)> = Vec::new();
        let mut submits_us: Vec<u64> = Vec::new();
        for line in timeline.lines() {
            if let Some(rest) = line.strip_prefix("P ") {
                let mut fields = rest.split_ascii_whitespace();
                if let (Some(us), Some(frame)) = (
                    fields.next().and_then(|s| s.parse().ok()),
                    fields.next().and_then(|s| s.parse().ok()),
                ) {
                    points.push((frame, us));
                }
            } else if let Some(rest) = line.strip_prefix("S ") {
                let mut fields = rest.split_ascii_whitespace();
                let Some(lane) = fields.next() else { continue };
                if !matches!(lane, "g" | "c") {
                    continue;
                }
                let Some(_value) = fields.next().and_then(|s| s.parse::<u64>().ok()) else {
                    continue;
                };
                if let Some(enter_us) = fields.next().and_then(|s| s.parse::<u64>().ok()) {
                    submits_us.push(enter_us);
                }
            }
        }
        points.sort_unstable();
        submits_us.sort_unstable();
        let first = points.first()?.1;
        let span = points.last()?.1.checked_sub(first)?;
        let midpoint = first + span.div_ceil(2);
        let has_submissions = !submits_us.is_empty();
        let mut times: Vec<u64> = Vec::new();
        let mut under_30_times: Vec<u64> = Vec::new();
        let mut at_least_30_times: Vec<u64> = Vec::new();
        // Keep both ends inside the window. Never charge several frames to
        // one interval if a record was dropped, or sort away a clock reversal.
        for pair in points.windows(2) {
            let [(a, start), (b, end)] = *pair else {
                unreachable!()
            };
            if start < midpoint || a.checked_add(1) != Some(b) {
                continue;
            }
            let Some(dt) = end.checked_sub(start) else {
                continue;
            };
            times.push(dt);
            if has_submissions {
                let lo = submits_us.partition_point(|&t| t < start);
                let hi = submits_us.partition_point(|&t| t < end);
                if hi - lo < SUBMISSION_GROUP_THRESHOLD {
                    under_30_times.push(dt);
                } else {
                    at_least_30_times.push(dt);
                }
            }
        }
        let intervals = times.len();
        if intervals == 0 || span == 0 {
            return None;
        }
        times.sort_unstable();
        let percentile = |p: usize| times[(intervals * p).div_ceil(100) - 1];
        let submission_groups = has_submissions.then(|| SubmissionGroups {
            threshold: SUBMISSION_GROUP_THRESHOLD,
            under_30: SubmissionGroup::from_times(under_30_times),
            at_least_30: SubmissionGroup::from_times(at_least_30_times),
        });
        Some(Self {
            intervals,
            over_budget: intervals - times.partition_point(|&us| us <= BUDGET_US),
            p50_us: percentile(50),
            p95_us: percentile(95),
            p99_us: percentile(99),
            submission_groups,
        })
    }

    pub(crate) fn line(&self) -> String {
        let base = format!(
            "perf pacing   second half of present trace | p50/p95/p99 {:.2}/{:.2}/{:.2} ms | {}/{} intervals over 60 fps budget (16.667 ms)",
            self.p50_us as f64 / 1000.0,
            self.p95_us as f64 / 1000.0,
            self.p99_us as f64 / 1000.0,
            self.over_budget,
            self.intervals
        );
        match &self.submission_groups {
            Some(groups) => format!("{base} | {}", groups.text()),
            None => base,
        }
    }

    pub(super) fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "window": "present_trace_second_half",
            "intervals": self.intervals, "over_budget": self.over_budget, "budget_us": BUDGET_US,
            "p50_us": self.p50_us, "p95_us": self.p95_us, "p99_us": self.p99_us,
            "submission_groups": self.submission_groups.as_ref().map(SubmissionGroups::json),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_submits(trace: &mut String, lane: &str, base_us: u64, count: usize, step_us: u64) {
        for i in 0..count {
            let t = base_us + i as u64 * step_us;
            trace.push_str(&format!("S {lane} {} {t} 0 0 1 0\n", i + 1));
        }
    }

    #[test]
    fn exact_boundary_and_missing_presents() {
        let trace = "P 0 1\nP 49999 2\nP 50000 3\nP 83335 5\nP 66667 4\nP 100000 7\n";
        let p = Pacing::from_trace(trace).unwrap();
        assert_eq!((p.intervals, p.over_budget), (2, 1));
        assert_eq!((p.p50_us, p.p95_us, p.p99_us), (16667, 16668, 16668));
        assert_eq!(p.submission_groups, None);
        assert_eq!(p.json()["over_budget"], 1);
        assert_eq!(p.json()["submission_groups"], serde_json::Value::Null);
        assert!(p.line().contains("1/2 intervals"));
        assert!(!p.line().contains("submission groups"));
        assert_eq!(Pacing::from_trace("P 0 1\nP 50000 2\nP 100000 4"), None);
        assert_eq!(Pacing::from_trace("P bad 2\nS g 0"), None);
    }

    #[test]
    fn nearest_rank_keeps_the_long_tail() {
        let mut trace = String::from("P 0 0\n");
        for i in 1..=101 {
            let us = 2000000 + i * 10000 + if i == 101 { 150000 } else { 0 };
            trace.push_str(&format!("P {us} {i}\n"));
        }
        let p = Pacing::from_trace(&trace).unwrap();
        assert_eq!((p.intervals, p.over_budget, p.p99_us), (100, 1, 10000));
        assert_eq!(p.submission_groups, None);
    }

    #[test]
    fn submission_groups_split_at_thirty_and_respect_interval_boundaries() {
        let mut trace = String::new();
        // First half: [0, 50000) before midpoint 50000, with >=30 submits that must be ignored.
        trace.push_str("P 0 1\n");
        push_submits(&mut trace, "g", 1000, 35, 100);
        // Second half intervals:
        // [50000, 60000) frame 2->3 (10_000 us): 29 submits (boundary <30), including t == 50000;
        // t == 60000 belongs to the next interval, not this one.
        trace.push_str("P 50000 2\n");
        push_submits(&mut trace, "g", 50000, 29, 100);
        // [60000, 80000) frame 3->4 (20_000 us): 30 submits (29 g + 1 c, boundary >=30), starting at t == 60000.
        trace.push_str("P 60000 3\n");
        push_submits(&mut trace, "g", 60000, 29, 100);
        push_submits(&mut trace, "c", 70000, 1, 100);
        // Missing frame 5 between frame 4 (80000) and frame 6 (90000): submits inside must be skipped.
        trace.push_str("P 80000 4\n");
        push_submits(&mut trace, "g", 81000, 40, 100);
        // [90000, 100000) frame 6->7 (10_000 us): 0 submits (<30).
        trace.push_str("P 90000 6\n");
        trace.push_str("P 100000 7\n");

        let p = Pacing::from_trace(&trace).unwrap();
        assert_eq!((p.intervals, p.over_budget), (3, 1));
        assert_eq!((p.p50_us, p.p95_us, p.p99_us), (10000, 20000, 20000));
        let groups = p.submission_groups.as_ref().expect("S rows present");
        assert_eq!(groups.threshold, 30);
        assert_eq!(
            groups.under_30,
            SubmissionGroup { intervals: 2, p50_us: Some(10000), p95_us: Some(10000) }
        );
        assert_eq!(
            groups.at_least_30,
            SubmissionGroup { intervals: 1, p50_us: Some(20000), p95_us: Some(20000) }
        );

        let j = p.json();
        assert_eq!(j["intervals"], 3);
        assert_eq!(j["submission_groups"]["threshold"], 30);
        assert_eq!(j["submission_groups"]["under_30"]["intervals"], 2);
        assert_eq!(j["submission_groups"]["under_30"]["p50_us"], 10000);
        assert_eq!(j["submission_groups"]["under_30"]["p95_us"], 10000);
        assert_eq!(j["submission_groups"]["at_least_30"]["intervals"], 1);
        assert_eq!(j["submission_groups"]["at_least_30"]["p50_us"], 20000);
        assert_eq!(j["submission_groups"]["at_least_30"]["p95_us"], 20000);

        let line = p.line();
        assert!(line.contains("submission groups: <30 submits n=2 p50/p95 10.00/10.00 ms, >=30 submits n=1 p50/p95 20.00/20.00 ms"), "{line}");
        assert!(!line.to_ascii_lowercase().contains("scene"), "{line}");
    }

    #[test]
    fn skips_grouping_when_s_rows_absent_or_malformed_and_handles_empty_group() {
        let malformed = "P 0 1\nP 50000 2\nP 65000 3\nS g 0\nS x 1 55000\n";
        let p_malformed = Pacing::from_trace(malformed).unwrap();
        assert_eq!(p_malformed.submission_groups, None);
        assert!(!p_malformed.line().contains("submission groups"));

        // Valid S row present, but only in the <30 group -> >=30 group is empty (null percentiles).
        let only_low = "P 0 1\nP 50000 2\nS g 1 55000 0 0 1 0\nP 65000 3\n";
        let p_low = Pacing::from_trace(only_low).unwrap();
        let groups = p_low.submission_groups.as_ref().unwrap();
        assert_eq!(groups.under_30, SubmissionGroup { intervals: 1, p50_us: Some(15000), p95_us: Some(15000) });
        assert_eq!(groups.at_least_30, SubmissionGroup { intervals: 0, p50_us: None, p95_us: None });
        assert_eq!(p_low.json()["submission_groups"]["at_least_30"]["p50_us"], serde_json::Value::Null);
        assert!(p_low.line().contains(">=30 submits n=0 p50/p95 -/- ms"));
    }
}
