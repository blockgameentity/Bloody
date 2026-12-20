//! `perf mode`: which of the two frame-time modes a plain game load landed in.
//!
//! Identical plain loads of one binary come out at ~10-12.5 fps (frame 80-101 ms) or ~5.5 fps
//! (frame 176-181 ms), with the GPU's own work the same (58-62 ms/frame) and the title's
//! stamping work per frame the same (6.0-7.0k root tables a frame, `w148..w152`): the spread is
//! the run, not the switch under test. An A/B whose sides sit in different modes measures the
//! modes. This line names the mode with the numbers that decide it, so a later A/B can pair
//! sides of one mode (`ab-live` flags a pair that differs).
//!
//! Classes by the steady window's frame time: `fast` < [`MID_MS`], `mid` up to [`SLOW_MS`],
//! `slow` beyond. The evidence cells are the ones that separated the two modes in the 20 sides
//! of `w148..w152`: GPU busy (63-70 % fast, 36-45 % slow), the five job threads' share of a
//! core (36-38 % fast, 22-24 % slow, at about the same CPU ms/frame), how often the ring ran
//! dry, and root tables per frame against the cost of each (`table_stamp` wall time per call:
//! 8-10 us fast, 12-18 us slow). The cause hint compares those two with [`REF_TABLES`] and
//! [`REF_US`]: more tables per frame = more work (a scene/streaming surge); the same tables at
//! a higher cost = the same work done slower (descheduled, contended, stalled in the kernel).
//! `VICTORY_STAGE_TIMERS=cpu` makes the per-call figure CPU time: read the cost factor low then.

use crate::perf::Perf;

/// Frame time (ms) from which a window counts as `mid`.
pub const MID_MS: f64 = 105.0;
/// Frame time (ms) from which a window counts as `slow`.
pub const SLOW_MS: f64 = 140.0;
/// Root tables stamped per frame in the fast sides of w148..w152 (median).
pub const REF_TABLES: f64 = 6100.0;
/// Wall microseconds per `table_stamp` call in the fast sides (median).
pub const REF_US: f64 = 9.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Fast,
    Mid,
    Slow,
}

impl Class {
    pub fn name(self) -> &'static str {
        match self {
            Class::Fast => "fast",
            Class::Mid => "mid",
            Class::Slow => "slow",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mode {
    pub class: Class,
    pub frame_ms: f64,
    pub gpu_busy_pct: Option<f64>,
    /// Share of the graphics submissions that found the GPU dry, percent.
    pub ring_dry_pct: Option<f64>,
    /// Mean share of a core of the five busiest `guest-*` threads, percent.
    pub job_core_pct: Option<f64>,
    pub tables_frame: Option<f64>,
    pub us_per_table: Option<f64>,
}

/// Classifies a frame time.
pub fn class_of(frame_ms: f64) -> Class {
    if frame_ms >= SLOW_MS {
        Class::Slow
    } else if frame_ms >= MID_MS {
        Class::Mid
    } else {
        Class::Fast
    }
}

/// The mode of a run's steady window, or `None` without a frame time.
pub fn classify(p: &Perf) -> Option<Mode> {
    let frame_ms = p
        .budget
        .as_ref()
        .map(|b| b.wall_ms)
        .or_else(|| p.steady_frames.filter(|f| *f >= 1.0).map(|f| p.steady_s * 1000.0 / f))
        .filter(|m| m.is_finite() && *m > 0.0)?;
    let table = p.budget.as_ref().and_then(|b| b.stages.iter().find(|s| s.stage == "table_stamp"));
    let mut jobs: Vec<f64> = p.threads.iter().filter(|t| t.name.starts_with("guest-")).map(|t| t.core_pct).collect();
    jobs.sort_by(|a, b| b.total_cmp(a));
    jobs.truncate(5);
    Some(Mode {
        class: class_of(frame_ms),
        frame_ms,
        gpu_busy_pct: p.gpu_busy_pct,
        ring_dry_pct: p.queue.as_ref().filter(|q| q.submits > 0).map(|q| 100.0 * q.dry as f64 / q.submits as f64),
        job_core_pct: (!jobs.is_empty()).then(|| jobs.iter().sum::<f64>() / jobs.len() as f64),
        tables_frame: table.map(|s| s.calls_frame).filter(|c| *c > 0.0),
        us_per_table: table.filter(|s| s.calls_frame > 0.0).map(|s| 1000.0 * s.ms_frame / s.calls_frame),
    })
}

impl Mode {
    /// Tables per frame against the fast sides.
    pub fn work(&self) -> Option<f64> {
        self.tables_frame.map(|t| t / REF_TABLES)
    }

    /// Cost per table against the fast sides.
    pub fn cost(&self) -> Option<f64> {
        self.us_per_table.map(|u| u / REF_US)
    }

    /// What the stamping numbers say about a window that is not fast.
    pub fn cause(&self) -> &'static str {
        if self.class == Class::Fast {
            return "";
        }
        match (self.work(), self.cost()) {
            (Some(w), _) if w >= 1.25 => "more work (tables per frame)",
            (_, Some(c)) if c >= 1.25 => "same work, slower (cost per table)",
            (Some(_), Some(_)) => "not the stamping (tables and cost per table as in a fast window; look at streaming)",
            _ => "no stamping timers in this run",
        }
    }

    pub fn line(&self) -> String {
        let cell = |name: &str, v: Option<f64>, unit: &str, digits: usize| {
            v.filter(|v| v.is_finite()).map_or_else(|| format!("{name} ?"), |v| format!("{name} {v:.digits$}{unit}"))
        };
        let x = |v: Option<f64>| v.map_or_else(|| "?".to_owned(), |v| format!("x{v:.2}"));
        let cause = self.cause();
        format!(
            "perf mode     {} | frame {:.0} ms | {} | {} | {} | ring dry {} | tables/frame {} ({}) at {} ({}){}",
            self.class.name(),
            self.frame_ms,
            cell("GPU busy", self.gpu_busy_pct, "%", 0),
            cell("job threads", self.job_core_pct, "% core", 0),
            cell("table_stamp", self.us_per_table, " us/call", 1),
            self.ring_dry_pct.map_or_else(|| "?".to_owned(), |v| format!("{v:.0}%")),
            self.tables_frame.map_or_else(|| "?".to_owned(), |v| format!("{v:.0}")),
            x(self.work()),
            self.us_per_table.map_or_else(|| "? us".to_owned(), |v| format!("{v:.1} us")),
            x(self.cost()),
            if cause.is_empty() { String::new() } else { format!(" | {cause}") },
        )
    }

    pub fn json(&self) -> String {
        let n = |v: Option<f64>| v.filter(|v| v.is_finite()).map_or_else(|| "null".to_owned(), |v| format!("{v:.3}"));
        format!(
            "{{\"class\":\"{}\",\"frame_ms\":{:.2},\"gpu_busy_pct\":{},\"ring_dry_pct\":{},\"job_core_pct\":{},\"tables_frame\":{},\"us_per_table\":{},\"work\":{},\"cost\":{},\"cause\":\"{}\"}}",
            self.class.name(),
            self.frame_ms,
            n(self.gpu_busy_pct),
            n(self.ring_dry_pct),
            n(self.job_core_pct),
            n(self.tables_frame),
            n(self.us_per_table),
            n(self.work()),
            n(self.cost()),
            self.cause(),
        )
    }
}

/// A note for an A/B whose sides ran in different modes (`None` when they agree or are unknown).
pub fn mismatch(sides: &[(&str, Option<Class>)]) -> Option<String> {
    let known: Vec<_> = sides.iter().filter_map(|(n, c)| Some((*n, (*c)?))).collect();
    let first = known.first()?.1;
    if known.iter().all(|(_, c)| *c == first) {
        return None;
    }
    let cells: Vec<String> = known.iter().map(|(n, c)| format!("{n}={}", c.name())).collect();
    Some(format!(
        "MODE MISMATCH {} : the sides ran in different frame-time modes; their fps and ms/frame differ by the run, not only by the switch (repeat the sides until two of one mode pair up)",
        cells.join(" ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf::ThreadCost;
    use crate::perf_frame::{FrameBudget, StageCost};

    fn perf(wall: f64, ms: f64, calls: f64, busy: f64, core: f64) -> Perf {
        Perf {
            gpu_busy_pct: Some(busy),
            threads: (23..28)
                .map(|n| ThreadCost { name: format!("guest-{n}"), tid: n, core_pct: core, ms_frame: Some(38.0) })
                .collect(),
            budget: Some(FrameBudget {
                frames: 300.0,
                wall_ms: wall,
                gpu_ms: None,
                stages: vec![StageCost { stage: "table_stamp".into(), ms_frame: ms, calls_frame: calls, top: None }],
            }),
            ..Perf::default()
        }
    }

    #[test]
    fn classes_follow_the_frame_time() {
        assert_eq!(class_of(97.1), Class::Fast);
        assert_eq!(class_of(117.0), Class::Mid);
        assert_eq!(class_of(175.6), Class::Slow);
    }

    #[test]
    fn w152_plain_sides_read_as_measured() {
        // 0-plain: 97.1 ms, table_stamp 63.7 ms over 6318 calls, GPU busy 63 %, jobs 37 % core.
        let fast = classify(&perf(97.1, 63.7, 6318.0, 63.0, 37.0)).unwrap();
        assert_eq!(fast.class, Class::Fast);
        assert_eq!(fast.cause(), "");
        // 2-plain: 175.6 ms, 115.8 ms over 6457 calls (17.9 us), GPU busy 36 %, jobs 23 % core.
        let slow = classify(&perf(175.6, 115.8, 6457.0, 36.0, 23.0)).unwrap();
        assert_eq!(slow.class, Class::Slow);
        assert!((slow.us_per_table.unwrap() - 17.9).abs() < 0.1);
        assert_eq!(slow.cause(), "same work, slower (cost per table)");
        assert!(slow.line().starts_with("perf mode     slow | frame 176 ms | GPU busy 36% | job threads 23% core"), "{}", slow.line());
    }

    #[test]
    fn a_surge_of_tables_reads_as_more_work() {
        // w149-3: 181 ms, 86.1 ms over 7003 calls would be x1.15 work; a 1.4x run is more work.
        let m = classify(&perf(181.0, 120.0, 8700.0, 45.0, 30.0)).unwrap();
        assert_eq!(m.cause(), "more work (tables per frame)");
    }

    #[test]
    fn a_run_without_timers_still_gets_a_class_from_its_steady_fps() {
        let p = Perf { steady_s: 40.0, steady_frames: Some(220.0), ..Perf::default() };
        let m = classify(&p).unwrap();
        assert_eq!(m.class, Class::Slow);
        assert_eq!(m.cause(), "no stamping timers in this run");
        assert!(classify(&Perf::default()).is_none());
    }

    #[test]
    fn a_pair_of_different_modes_is_flagged() {
        assert!(mismatch(&[("0-plain", Some(Class::Fast)), ("1-x", Some(Class::Fast))]).is_none());
        assert!(mismatch(&[("0-plain", Some(Class::Fast)), ("1-x", None)]).is_none());
        let m = mismatch(&[("0-plain", Some(Class::Fast)), ("2-plain", Some(Class::Slow))]).unwrap();
        assert!(m.contains("0-plain=fast 2-plain=slow"), "{m}");
    }
}
