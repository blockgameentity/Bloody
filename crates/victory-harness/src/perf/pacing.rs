//! Present-to-present wall time, independent of the window's loading-inclusive
//! FPS counters. Present calls alone cannot establish that the world rendered.
const BUDGET_US: u64 = 16_667; // 1/60 s rounded to the trace's microsecond resolution

#[derive(Clone, Debug, PartialEq)]
pub struct Pacing {
    pub intervals: usize,
    pub over_budget: usize,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
}

impl Pacing {
    pub(crate) fn from_trace(timeline: &str) -> Option<Self> {
        let mut points: Vec<(u64, u64)> = timeline
            .lines()
            .filter_map(|line| {
                let mut fields = line.strip_prefix("P ")?.split_ascii_whitespace();
                let us = fields.next()?.parse().ok()?;
                let frame = fields.next()?.parse().ok()?;
                Some((frame, us))
            })
            .collect();
        points.sort_unstable();
        let first = points.first()?.1;
        let span = points.last()?.1.checked_sub(first)?;
        let midpoint = first + span.div_ceil(2);
        // Keep both ends inside the window. Never charge several frames to
        // one interval if a record was dropped, or sort away a clock reversal.
        let mut times: Vec<_> = points
            .windows(2)
            .filter_map(|pair| {
                let [(a, start), (b, end)] = *pair else {
                    unreachable!()
                };
                if start < midpoint || a.checked_add(1)? != b {
                    return None;
                }
                end.checked_sub(start)
            })
            .collect();
        let intervals = times.len();
        if intervals == 0 || span == 0 {
            return None;
        }
        times.sort_unstable();
        let percentile = |p: usize| times[(intervals * p).div_ceil(100) - 1];
        Some(Self {
            intervals,
            over_budget: intervals - times.partition_point(|&us| us <= BUDGET_US),
            p50_us: percentile(50),
            p95_us: percentile(95),
            p99_us: percentile(99),
        })
    }

    pub(crate) fn line(&self) -> String {
        format!(
            "perf pacing   second half of present trace | p50/p95/p99 {:.2}/{:.2}/{:.2} ms | {}/{} intervals over 60 fps budget (16.667 ms)",
            self.p50_us as f64 / 1000.0,
            self.p95_us as f64 / 1000.0,
            self.p99_us as f64 / 1000.0,
            self.over_budget,
            self.intervals
        )
    }

    pub(super) fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "window": "present_trace_second_half",
            "intervals": self.intervals, "over_budget": self.over_budget, "budget_us": BUDGET_US,
            "p50_us": self.p50_us, "p95_us": self.p95_us, "p99_us": self.p99_us,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_boundary_and_missing_presents() {
        let trace = "P 0 1\nP 49999 2\nP 50000 3\nP 83335 5\nP 66667 4\nP 100000 7\n";
        let p = Pacing::from_trace(trace).unwrap();
        assert_eq!((p.intervals, p.over_budget), (2, 1));
        assert_eq!((p.p50_us, p.p95_us, p.p99_us), (16667, 16668, 16668));
        assert_eq!(p.json()["over_budget"], 1);
        assert!(p.line().contains("1/2 intervals"));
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
    }
}
