//! `perf tail` lines: the part of GPU time below the top 40 pipelines, and the profiler's own floor.
//!
//! Two inputs, both from the run log:
//! - the `GPU time by pipeline` windows: everything past [`TOP`] rows is the tail. Its size is always known
//!   (window total minus the listed rows); its rows are only listed with `VICTORY_GPU_TIME_TOP=<n>` or
//!   `VICTORY_GPU_TIME_ALL=1`, then it is split by ms per bind;
//! - the `GPU time intervals:` events (`victory-gpu/src/gpu_time_all.rs`): every interval between two
//!   timestamp marks by length. A mark makes no later command wait (0.04 us a mark, gate G22), but overlapped
//!   work is charged to whichever job finishes last, so read short intervals as attribution, not as cost.

use crate::perf::TOP;
use crate::perf_log::{GpuBlock, parse_ts};

/// Upper edges (us) of the histogram buckets; mirrors `gpu_time_all::EDGES_US`.
const EDGES_US: [f64; 21] =
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 20.0, 30.0, 50.0, 100.0, 300.0];

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tail {
    /// ms/frame in pipelines past the top [`TOP`].
    pub ms_frame: f64,
    pub gpu_ms_frame: f64,
    /// Tail pipelines the log lists, with their ms/frame and binds/frame.
    pub listed: usize,
    pub listed_ms_frame: f64,
    pub listed_binds_frame: f64,
    /// Listed tail pipelines by ms per bind: `(upper edge us, pipelines, ms/frame, binds/frame)`.
    pub by_bind: Vec<(f64, usize, f64, f64)>,
    /// Interval histogram per frame: `(count, ms)` per bucket, `None` when the log has no such events.
    pub hist: Option<Vec<(f64, f64)>>,
}

const BIND_EDGES_US: [f64; 6] = [10.0, 20.0, 50.0, 100.0, 300.0, 1e18];

impl Tail {
    /// `rows`: every pipeline of the steady windows, busiest first, as `(ms, binds)`.
    pub fn build(rows: &[(f64, u64)], total_ms: f64, frames: f64, log: &str, used: &[&GpuBlock]) -> Option<Tail> {
        if frames < 1.0 || rows.is_empty() {
            return None;
        }
        let top_ms: f64 = rows.iter().take(TOP).map(|r| r.0).sum();
        let beyond = rows.get(TOP..).unwrap_or(&[]);
        let mut t = Tail {
            ms_frame: (total_ms - top_ms).max(0.0) / frames,
            gpu_ms_frame: total_ms / frames,
            listed: beyond.len(),
            listed_ms_frame: beyond.iter().map(|r| r.0).sum::<f64>() / frames,
            listed_binds_frame: beyond.iter().map(|r| r.1 as f64).sum::<f64>() / frames,
            ..Tail::default()
        };
        for &edge in &BIND_EDGES_US {
            t.by_bind.push((edge, 0, 0.0, 0.0));
        }
        for &(ms, binds) in beyond {
            let us = 1000.0 * ms / binds.max(1) as f64;
            let b = BIND_EDGES_US.iter().position(|&e| us < e).unwrap_or(BIND_EDGES_US.len() - 1);
            t.by_bind[b].1 += 1;
            t.by_bind[b].2 += ms / frames;
            t.by_bind[b].3 += binds as f64 / frames;
        }
        t.hist = intervals(log, used, frames);
        Some(t)
    }

    pub fn lines(&self) -> Vec<String> {
        let share = 100.0 * self.ms_frame / self.gpu_ms_frame.max(1e-9);
        let mut out = vec![format!(
            "perf tail     ranks {}+: {:.1} ms/frame = {share:.0}% of {:.1} ms GPU/frame | {}",
            TOP + 1,
            self.ms_frame,
            self.gpu_ms_frame,
            if self.listed == 0 {
                "rows not listed (VICTORY_GPU_TIME_ALL=1 lists them and writes gpu-time-all-*.tsv)".to_owned()
            } else {
                format!(
                    "{} pipelines listed: {:.1} ms/frame, {:.0} binds/frame, {:.1} us/bind",
                    self.listed,
                    self.listed_ms_frame,
                    self.listed_binds_frame,
                    1000.0 * self.listed_ms_frame / self.listed_binds_frame.max(1e-9)
                )
            }
        )];
        if self.listed > 0 {
            let cells: Vec<String> = self
                .by_bind
                .iter()
                .enumerate()
                .filter(|(_, c)| c.1 > 0)
                .map(|(i, c)| {
                    let lo = if i == 0 { 0.0 } else { BIND_EDGES_US[i - 1] };
                    let hi = if c.0 > 1e17 { "+".to_owned() } else { format!("-{}", c.0) };
                    format!("{lo}{hi} us: {} pipes {:.2} ms ({:.0} binds)", c.1, c.2, c.3)
                })
                .collect();
            out.push(format!("perf tail     listed tail by us/bind: {}", cells.join(" | ")));
        }
        if let Some(h) = &self.hist {
            let marks: f64 = h.iter().map(|c| c.0).sum();
            let ms_under = |n: usize| h.iter().take(n).map(|c| c.1).sum::<f64>();
            let cnt_under = |n: usize| h.iter().take(n).map(|c| c.0).sum::<f64>();
            let edge = |us: f64| EDGES_US.iter().position(|&e| e >= us).map_or(EDGES_US.len(), |p| p + 1);
            let mut half = 0.0;
            let mut median = f64::NAN;
            for (i, c) in h.iter().enumerate() {
                half += c.0;
                if half >= marks / 2.0 {
                    median = if i == 0 { 0.5 } else { EDGES_US[(i - 1).min(EDGES_US.len() - 1)] };
                    break;
                }
            }
            out.push(format!(
                "perf tail     {marks:.0} marks/frame (profiling only, none stalls later work): median interval {median:.0}-{:.0} us | under 6 us {:.0} marks = {:.2} ms/frame, under 12 us {:.0} = {:.2}, under 20 us {:.0} = {:.2}, under 50 us {:.0} = {:.2} | a mark itself cost 0.04 us in gate G22",
                median + 1.0,
                cnt_under(edge(6.0)),
                ms_under(edge(6.0)),
                cnt_under(edge(12.0)),
                ms_under(edge(12.0)),
                cnt_under(edge(20.0)),
                ms_under(edge(20.0)),
                cnt_under(edge(50.0)),
                ms_under(edge(50.0)),
            ));
        }
        out
    }
}

/// Sums the `GPU time intervals:` events that belong to the `used` windows, per frame.
fn intervals(log: &str, used: &[&GpuBlock], frames: f64) -> Option<Vec<(f64, f64)>> {
    let mut sum = vec![(0.0, 0.0); EDGES_US.len() + 1];
    let mut seen = 0;
    for line in log.lines().filter(|l| l.contains("GPU time intervals:")) {
        let Some(t) = parse_ts(line) else { continue };
        if !used.iter().any(|b| (b.t - t).abs() < 0.5) {
            continue;
        }
        let Some(cells) = line.split("hist=").nth(1).and_then(|r| r.split_whitespace().next()) else { continue };
        let cells: Vec<&str> = cells.trim_matches('"').split(',').collect();
        if cells.len() != sum.len() {
            continue;
        }
        for (s, c) in sum.iter_mut().zip(cells) {
            let (n, ms) = c.split_once('/')?;
            s.0 += n.parse::<f64>().ok()?;
            s.1 += ms.parse::<f64>().ok()?;
        }
        seen += 1;
    }
    (seen > 0).then(|| sum.into_iter().map(|(n, ms)| (n / frames, ms / frames)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(t: f64) -> GpuBlock {
        GpuBlock { t, window_s: 5.0, gpu_ms: 0.0, busy_pct: 0.0, entries: Vec::new() }
    }

    #[test]
    fn the_tail_is_what_the_top_rows_do_not_cover_and_is_split_by_ms_per_bind() {
        let mut rows: Vec<(f64, u64)> = (0..TOP).map(|_| (10.0, 10)).collect();
        rows.extend([(1.0, 10), (5.0, 10), (0.2, 100)]); // 100, 500, 2 us per bind
        let total = 400.0 + 6.2 + 3.0; // 3 ms of rows the log never listed
        let t = Tail::build(&rows, total, 2.0, "", &[]).unwrap();
        assert!((t.ms_frame - 4.6).abs() < 1e-9, "{}", t.ms_frame);
        assert_eq!(t.listed, 3);
        assert_eq!(t.by_bind[0].1, 1, "2 us/bind is under 10");
        assert_eq!(t.by_bind[4].1, 1, "100 us/bind is under 300, not under 100");
        assert_eq!(t.by_bind[5].1, 1, "500 us/bind is the open bucket");
        let text = t.lines().join("\n");
        assert!(text.contains("ranks 41+: 4.6 ms/frame"), "{text}");
        assert!(text.contains("3 pipelines listed"), "{text}");
    }

    #[test]
    fn an_unlisted_tail_says_how_to_list_it() {
        let rows: Vec<(f64, u64)> = (0..TOP).map(|_| (10.0, 10)).collect();
        let t = Tail::build(&rows, 500.0, 5.0, "", &[]).unwrap();
        assert!(t.lines()[0].contains("VICTORY_GPU_TIME_ALL=1"));
        assert_eq!(t.lines().len(), 1);
    }

    #[test]
    fn interval_events_of_the_used_windows_are_summed_per_frame() {
        let cells = |n: u64| (0..=EDGES_US.len()).map(|i| if i == 5 { format!("{n}/{:.3}", n as f64 * 0.0054) } else { "0/0.000".into() }).collect::<Vec<_>>().join(",");
        let log = format!(
            "2026-12-19T22:06:32.000Z INFO victory_gpu::gpu_time: GPU time intervals: window_s=5.0 pipelines=9 intervals=1000 hist={}\n\
             2026-12-19T22:06:37.000Z INFO victory_gpu::gpu_time: GPU time intervals: window_s=5.0 pipelines=9 intervals=3000 hist={}\n",
            cells(1000),
            cells(3000)
        );
        let t0 = parse_ts("2026-12-19T22:06:37.010Z").unwrap();
        let rows: Vec<(f64, u64)> = (0..TOP).map(|_| (10.0, 10)).collect();
        let t = Tail::build(&rows, 500.0, 2.0, &log, &[&block(t0)]).unwrap();
        let h = t.hist.unwrap();
        assert!((h[5].0 - 1500.0).abs() < 1e-9, "only the second window counts: 3000 marks / 2 frames");
        let lines = Tail::build(&rows, 500.0, 2.0, &log, &[&block(t0)]).unwrap().lines();
        assert!(lines[1].contains("1500 marks/frame"), "{}", lines[1]);
        assert!(!lines[1].contains("drain"), "a mark is not a drain: {}", lines[1]);
        assert!(lines[1].contains("under 6 us 1500 marks = 8.10 ms/frame"), "{}", lines[1]);
    }
}
