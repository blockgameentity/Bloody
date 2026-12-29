//! What a window's presents did: the numbers a windowed soak reports.
//!
//! Frame duration is the gap between the ends of two consecutive presents (the
//! title's cadence as the screen is given it); `call` is the whole present call
//! and `blocked` the part of it spent in the acquire. On this NVIDIA driver the
//! FIFO pacing shows up in `call` (the queue present blocks), not in the
//! acquire, so `blocked` near zero with a `call` of one refresh interval is a
//! paced run, and a `call` far under the gap is a title that is slow itself.

use std::time::{Duration, Instant};

/// Per-run present statistics, kept by [`super::Presenter`].
#[derive(Debug)]
pub struct Stats {
    /// The present mode of the current swapchain (`FIFO`, `MAILBOX`, ...).
    pub mode: String,
    /// Frames presented.
    pub frames: u64,
    /// Swapchains made after the first (a resize, or `OUT_OF_DATE`).
    pub recreations: u64,
    /// Presents or acquires that answered `OUT_OF_DATE`.
    pub out_of_date: u64,
    /// Presents that answered `SUBOPTIMAL`.
    pub suboptimal: u64,
    /// Present-mode changes ([`super::Presenter::set_present_mode`]), and how many
    /// of them rebuilt the swapchain.
    pub mode_switches: u64,
    /// Frames not shown because the display did not release an image in time.
    pub dropped: u64,
    pub mode_recreations: u64,
    /// Each resize's wait for the old swapchain's presents, in ms.
    resize_waits_ms: Vec<f64>,
    /// Gap between consecutive presents, in ms.
    durations_ms: Vec<f32>,
    /// Time inside the acquire per frame, in ms.
    blocked_ms: Vec<f32>,
    /// Time from the frame's start to its present returning, in ms.
    work_ms: Vec<f32>,
    /// Overwrite cursor for the bounded rolling window (`VICTORY_PRESENT_144_V3=1`).
    rolling_cursor: usize,
    started: Instant,
    last: Option<Instant>,
    published: Option<Instant>,
}

/// Percentiles of one series.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Summary {
    pub p50: f64,
    pub p99: f64,
    pub max: f64,
    pub mean: f64,
}

impl Summary {
    /// The summary of `values`, all zero for none.
    pub fn of(values: &[f32]) -> Summary {
        if values.is_empty() {
            return Summary::default();
        }
        let mut sorted: Vec<f32> = values.to_vec();
        sorted.sort_by(f32::total_cmp);
        let at = |q: f64| {
            let index = ((sorted.len() - 1) as f64 * q).round() as usize;
            f64::from(sorted[index])
        };
        Summary {
            p50: at(0.5),
            p99: at(0.99),
            max: f64::from(sorted[sorted.len() - 1]),
            mean: sorted.iter().map(|v| f64::from(*v)).sum::<f64>() / sorted.len() as f64,
        }
    }
}

impl Default for Stats {
    fn default() -> Stats {
        Stats::new()
    }
}

impl Stats {
    /// An empty record, the clock started now.
    pub fn new() -> Stats {
        Stats {
            mode: String::new(),
            frames: 0,
            recreations: 0,
            out_of_date: 0,
            suboptimal: 0,
            mode_switches: 0,
            dropped: 0,
            mode_recreations: 0,
            resize_waits_ms: Vec::new(),
            durations_ms: Vec::new(),
            blocked_ms: Vec::new(),
            work_ms: Vec::new(),
            rolling_cursor: 0,
            started: Instant::now(),
            last: None,
            published: None,
        }
    }

    /// A frame presented: `began` is when the call started and `blocked` the
    /// time it spent in the acquire.
    pub fn frame(&mut self, began: Instant, blocked: Duration) {
        self.record_sample(began, blocked, super::pacing_v3::present_144_v3_on());
    }

    fn record_sample(&mut self, began: Instant, blocked: Duration, bounded: bool) {
        let now = Instant::now();
        let blocked_ms = blocked.as_secs_f32() * 1000.0;
        let work_ms = now.duration_since(began).as_secs_f32() * 1000.0;
        if bounded {
            let cap = super::pacing_v3::STATS_WINDOW_CAP;
            let cursor = self.rolling_cursor;
            if let Some(last) = self.last {
                super::pacing_v3::push_rolling(
                    &mut self.durations_ms,
                    now.duration_since(last).as_secs_f32() * 1000.0,
                    cursor,
                    cap,
                );
            }
            super::pacing_v3::push_rolling(&mut self.blocked_ms, blocked_ms, cursor, cap);
            super::pacing_v3::push_rolling(&mut self.work_ms, work_ms, cursor, cap);
            self.rolling_cursor = (cursor + 1) % cap;
        } else {
            if let Some(last) = self.last {
                self.durations_ms
                    .push(now.duration_since(last).as_secs_f32() * 1000.0);
            }
            self.blocked_ms.push(blocked_ms);
            self.work_ms.push(work_ms);
        }
        self.last = Some(now);
        self.frames += 1;
    }

    /// A swapchain was replaced, after waiting `waited` for the old one.
    pub fn resize_wait(&mut self, waited: Duration) {
        self.recreations += 1;
        self.resize_waits_ms.push(waited.as_secs_f64() * 1000.0);
    }

    /// Writes [`Stats::json`] to `VICTORY_WINDOW_STATS` when that names a file,
    /// at most once a second (the soak ends a run with SIGKILL, so there is no
    /// exit to write at: the same convention as `VICTORY_GPU_STATS`).
    pub fn publish(&mut self, size: (u32, u32)) {
        static PATH: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        let Some(path) = PATH.get_or_init(|| std::env::var_os("VICTORY_WINDOW_STATS").map(std::path::PathBuf::from)) else {
            return;
        };
        if self
            .published
            .is_some_and(|at| at.elapsed() < Duration::from_secs(1))
        {
            return;
        }
        self.published = Some(Instant::now());
        let _ = std::fs::write(path, self.json(size));
    }

    /// [`Stats::publish`] now, whatever the clock says: the last write of a run.
    pub fn flush(&mut self, size: (u32, u32)) {
        self.published = None;
        self.publish(size);
    }

    /// Frame-to-frame gap summary, in ms.
    pub fn durations(&self) -> Summary {
        Summary::of(&self.durations_ms)
    }

    /// The longest resize wait, in ms.
    pub fn worst_resize_wait_ms(&self) -> f64 {
        self.resize_waits_ms.iter().copied().fold(0.0, f64::max)
    }

    /// The report as JSON: what `victory-soak` reads from `VICTORY_WINDOW_STATS`.
    pub fn json(&self, size: (u32, u32)) -> String {
        let d = self.durations();
        let b = Summary::of(&self.blocked_ms);
        let w = Summary::of(&self.work_ms);
        let ran = self.started.elapsed().as_secs_f64();
        let fps = if d.mean > 0.0 { 1000.0 / d.mean } else { 0.0 };
        format!(
            "{{\"present_mode\":\"{}\",\"frames\":{},\"ran_s\":{:.3},\"fps\":{:.2},\
             \"duration_p50_ms\":{:.3},\"duration_p99_ms\":{:.3},\"duration_max_ms\":{:.3},\
             \"duration_mean_ms\":{:.3},\"blocked_p50_ms\":{:.3},\"blocked_p99_ms\":{:.3},\
             \"blocked_max_ms\":{:.3},\"call_p50_ms\":{:.3},\"call_p99_ms\":{:.3},\
             \"call_max_ms\":{:.3},\"recreations\":{},\"out_of_date\":{},\"suboptimal\":{},\
             \"dropped\":{},\"mode_switches\":{},\"mode_recreations\":{},\"resize_wait_max_ms\":{:.3},\"width\":{},\"height\":{}}}\n",
            self.mode,
            self.frames,
            ran,
            fps,
            d.p50,
            d.p99,
            d.max,
            d.mean,
            b.p50,
            b.p99,
            b.max,
            w.p50,
            w.p99,
            w.max,
            self.recreations,
            self.out_of_date,
            self.suboptimal,
            self.dropped,
            self.mode_switches,
            self.mode_recreations,
            self.worst_resize_wait_ms(),
            size.0,
            size.1,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_are_taken_from_the_sorted_series() {
        let values: Vec<f32> = (1..=100).map(|v| v as f32).collect();
        let s = Summary::of(&values);
        assert_eq!(s.p50, 51.0);
        assert_eq!(s.p99, 99.0);
        assert_eq!(s.max, 100.0);
        assert!((s.mean - 50.5).abs() < 1e-9);
        assert_eq!(Summary::of(&[]), Summary::default());
    }

    #[test]
    fn a_report_names_its_mode_and_counts() {
        let mut stats = Stats::new();
        stats.mode = "FIFO".to_owned();
        stats.resize_wait(Duration::from_millis(3));
        let json = stats.json((1280, 720));
        assert!(json.contains("\"present_mode\":\"FIFO\""), "{json}");
        assert!(json.contains("\"recreations\":1"), "{json}");
        assert!(json.contains("\"width\":1280"), "{json}");
    }

    #[test]
    fn bounded_stats_window_caps_sample_arrays_at_300fps() {
        let mut stats = Stats::new();
        let now = Instant::now();
        for _ in 0..(super::super::pacing_v3::STATS_WINDOW_CAP + 512) {
            stats.record_sample(now, Duration::from_micros(3333), true);
        }
        let cap = super::super::pacing_v3::STATS_WINDOW_CAP;
        assert_eq!(stats.durations_ms.len(), cap);
        assert_eq!(stats.blocked_ms.len(), cap);
        assert_eq!(stats.work_ms.len(), cap);
        assert_eq!(stats.frames, (cap + 512) as u64);
    }
}
