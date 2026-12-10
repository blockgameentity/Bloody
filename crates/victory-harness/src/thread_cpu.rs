//! Per-thread CPU snapshots of the child (`/proc/<pid>/task/*/stat`), taken
//! every few seconds so a report can say which thread costs how many
//! milliseconds per presented frame over the run's steady window.

use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Snapshot spacing.
pub const CLOCK: Duration = Duration::from_secs(5);
/// `_SC_CLK_TCK` on every Linux the project runs on.
pub const TICK_S: f64 = 0.01;

/// One thread at one snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct ThreadTicks {
    pub tid: u32,
    pub comm: String,
    /// utime + stime, clock ticks.
    pub ticks: u64,
}

/// All threads of the child at one moment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snap {
    /// Wall clock, seconds since the epoch (the log's timestamps are UTC too).
    pub unix: f64,
    /// Frames the window had presented by then (`VICTORY_WINDOW_STATS`), when it says.
    pub frames: Option<f64>,
    pub threads: Vec<ThreadTicks>,
}

/// `(comm, utime + stime)` of one `stat` line. The name sits in parentheses and
/// may itself hold spaces or parentheses, so the fields are counted from the last `)`.
pub fn parse_stat(stat: &str) -> Option<(String, u64)> {
    let open = stat.find('(')?;
    let close = stat.rfind(')')?;
    let comm = stat.get(open + 1..close)?.to_owned();
    let rest: Vec<&str> = stat.get(close + 1..)?.split_whitespace().collect();
    // After the name: state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime stime
    Some((comm, rest.get(11)?.parse::<u64>().ok()? + rest.get(12)?.parse::<u64>().ok()?))
}

/// `"frames":N` of a window-stats file's text.
pub fn frames_of(stats: &str) -> Option<f64> {
    let at = stats.find("\"frames\":")? + 9;
    let end = stats[at..].find(|c: char| !(c.is_ascii_digit() || c == '.')).map_or(stats.len(), |e| e + at);
    stats[at..end].parse().ok()
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// Reads every thread of `pid` now.
pub fn take(pid: u32, window_stats: Option<&Path>) -> Snap {
    let mut threads = Vec::new();
    if let Ok(dir) = std::fs::read_dir(format!("/proc/{pid}/task")) {
        for e in dir.flatten() {
            let Some(tid) = e.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else { continue };
            if let Ok(text) = std::fs::read_to_string(e.path().join("stat"))
                && let Some((comm, ticks)) = parse_stat(&text)
            {
                threads.push(ThreadTicks { tid, comm, ticks });
            }
        }
    }
    let frames = window_stats.and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| frames_of(&t));
    Snap { unix: now(), frames, threads }
}

/// Takes a snapshot whenever [`CLOCK`] has passed.
pub struct Sampler {
    pub snaps: Vec<Snap>,
    last: Instant,
}

impl Sampler {
    pub fn start(pid: u32, window_stats: Option<&Path>) -> Sampler {
        Sampler { snaps: vec![take(pid, window_stats)], last: Instant::now() }
    }

    pub fn tick(&mut self, pid: u32, window_stats: Option<&Path>) {
        if self.last.elapsed() >= CLOCK {
            self.last = Instant::now();
            self.snaps.push(take(pid, window_stats));
        }
    }

    /// One last reading while the child is still ending.
    pub fn finish(&mut self, pid: u32, window_stats: Option<&Path>) {
        let s = take(pid, window_stats);
        if !s.threads.is_empty() {
            self.snaps.push(s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_with_awkward_names_parses() {
        let line = "4242 (guest-19 (x) y) S 1 4242 4242 0 -1 4194304 100 0 0 0 250 75 0 0 20 0 1 0 5 100 100 18446744073709551615";
        assert_eq!(parse_stat(line), Some(("guest-19 (x) y".to_owned(), 325)));
        assert_eq!(parse_stat("garbage"), None);
    }

    #[test]
    fn frames_come_out_of_the_window_stats() {
        let t = include_str!("../fixtures/window-stats.json");
        assert_eq!(frames_of(t), Some(11335.0));
        assert_eq!(frames_of("{}"), None);
    }

    #[test]
    fn this_process_can_be_sampled() {
        let s = take(std::process::id(), None);
        assert!(!s.threads.is_empty());
        assert!(s.unix > 1.7e9);
    }
}
