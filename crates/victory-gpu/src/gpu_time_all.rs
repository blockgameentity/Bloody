//! The whole distribution of GPU time over pipelines, not only the top 40 (`gpu_time`'s log lines).
//!
//! Two parts, both from the intervals `gpu_time` already resolves (no extra GPU work):
//!
//! - **An interval histogram, always on with `VICTORY_GPU_TIMESTAMPS=1`**: how many marks a window had and
//!   how long each interval was, in 1 us steps up to 16 us and coarser above. A mark is written
//!   when everything before it has finished (`ALL_COMMANDS`) and holds nothing back: an interval runs from
//!   one completion to the next, so work that overlapped shows as short intervals beside a long one. Logged as one
//!   `GPU time intervals:` event per window, read by the harness (`perf tail` lines).
//! - **`VICTORY_GPU_TIME_ALL=1` (off)**: every pipeline of every window as a row of
//!   `gpu-time-all-<suffix>.tsv` beside `VICTORY_COUNTERS` (or `VICTORY_GPU_TIME_ALL=<file>`), and the log's
//!   `GPU time by pipeline` block lists all of them instead of the top `VICTORY_GPU_TIME_TOP` (40).

use std::io::Write;
use std::path::PathBuf;
use std::sync::OnceLock;

/// Upper edges in microseconds; the last bucket is open.
pub(crate) const EDGES_US: [f64; 21] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 20.0, 30.0, 50.0, 100.0, 300.0,
];

/// Count and milliseconds per interval-length bucket.
#[derive(Clone, Copy, Default)]
pub(crate) struct Hist(pub(crate) [(u64, f64); EDGES_US.len() + 1]);

impl Hist {
    pub(crate) fn add(&mut self, ms: f64) {
        let us = ms * 1000.0;
        let b = EDGES_US.iter().position(|&e| us < e).unwrap_or(EDGES_US.len());
        self.0[b].0 += 1;
        self.0[b].1 += ms;
    }

    /// `n/ms,n/ms,...` for the log line, one cell per bucket.
    pub(crate) fn cells(&self) -> String {
        let cells: Vec<String> = self.0.iter().map(|(n, ms)| format!("{n}/{ms:.3}")).collect();
        cells.join(",")
    }
}

/// `VICTORY_GPU_TIME_ALL`: unset/`0` = off, `1` = a file beside the counters, else the file's path.
fn target() -> Option<&'static PathBuf> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        let v = std::env::var_os("VICTORY_GPU_TIME_ALL").filter(|v| !v.is_empty() && v != "0")?;
        let path = if v == "1" { beside_counters(&PathBuf::from(std::env::var_os("VICTORY_COUNTERS")?)) } else { PathBuf::from(v) };
        let mut file = std::fs::File::create(&path).ok()?;
        file.write_all(b"window\tend_unix_ms\twindow_s\tms\tbinds\tlabel\n").ok()?;
        Some(path)
    })
    .as_ref()
}

/// `counters-1-1.json` -> `gpu-time-all-1-1.tsv` in the same directory.
pub(crate) fn beside_counters(counters: &std::path::Path) -> PathBuf {
    beside(counters, "gpu-time-all")
}

/// `counters-1-1.json` -> `<what>-1-1.tsv` in the same directory.
pub(crate) fn beside(counters: &std::path::Path, what: &str) -> PathBuf {
    let name = counters.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let stem = name.strip_suffix(".json").unwrap_or(name);
    counters.with_file_name(format!("{what}{}.tsv", stem.strip_prefix("counters").unwrap_or("")))
}

/// Whether the log and the file list every pipeline.
pub(crate) fn enabled() -> bool {
    target().is_some()
}

/// Appends one window: `(label text, ms, binds)` per pipeline, busiest first.
pub(crate) fn append(index: u64, window_s: f64, rows: &[(String, f64, u64)]) {
    let Some(path) = target() else { return };
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
    let mut out = String::new();
    for (label, ms, binds) in rows {
        out.push_str(&format!("{index}\t{now}\t{window_s:.3}\t{ms:.4}\t{binds}\t{}\n", label.replace(['\t', '\n'], " ")));
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(path) {
        let _ = f.write_all(out.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intervals_land_in_one_microsecond_buckets_then_coarse_ones() {
        let mut h = Hist::default();
        for us in [0.4, 5.4, 5.9, 6.0, 15.5, 16.0, 25.0, 299.0, 5000.0] {
            h.add(us / 1000.0);
        }
        assert_eq!(h.0[0].0, 1, "< 1 us");
        assert_eq!(h.0[5].0, 2, "5.4 and 5.9 us are < 6");
        assert_eq!(h.0[6].0, 1, "6.0 us is < 7");
        assert_eq!(h.0[15].0, 1, "15.5 us is < 16");
        assert_eq!(h.0[16].0, 1, "16.0 us is < 20");
        assert_eq!(h.0[17].0, 1, "25 us is < 30");
        assert_eq!(h.0[20].0, 1, "299 us is < 300");
        assert_eq!(h.0[21].0, 1, "5 ms is the open bucket");
        assert_eq!(h.0.iter().map(|c| c.0).sum::<u64>(), 9);
        assert!(h.cells().starts_with("1/0.000,"));
    }

    #[test]
    fn the_file_sits_beside_the_counters() {
        assert_eq!(beside_counters(std::path::Path::new("/o/counters-1-1.json")), std::path::Path::new("/o/gpu-time-all-1-1.tsv"));
        assert_eq!(beside_counters(std::path::Path::new("/o/c.json")), std::path::Path::new("/o/gpu-time-all.tsv"));
    }
}
