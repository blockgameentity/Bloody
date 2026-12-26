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
    /// Time spent runnable but not running (`schedstat`, ns): the thread was descheduled. 0 where unknown.
    pub run_delay_ns: u64,
    /// The CPU it last ran on (`stat` field 39); `None` where unknown.
    pub cpu: Option<u32>,
}

/// All threads of the child at one moment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snap {
    /// Wall clock, seconds since the epoch (the log's timestamps are UTC too).
    pub unix: f64,
    /// Frames the window had presented by then (`VICTORY_WINDOW_STATS`), when it says.
    pub frames: Option<f64>,
    pub threads: Vec<ThreadTicks>,
    /// Stage timers (`t.<stage>.<thread>.sum_us` / `.count`) of the counters file at that moment.
    pub stages: Vec<(String, u64)>,
    /// System-wide CPU time per logical CPU and the load average at that moment.
    pub sys: crate::perf_host::SysStat,
    /// Swap, reclaim and compaction of the machine, and the child's own swapped memory, at that moment.
    pub mem: crate::perf_memory::MemStat,
}

/// `(comm, utime + stime)` of one `stat` line. The name sits in parentheses and
/// may itself hold spaces or parentheses, so the fields are counted from the last `)`.
#[cfg_attr(windows, allow(dead_code))]
pub fn parse_stat(stat: &str) -> Option<(String, u64)> {
    let open = stat.find('(')?;
    let close = stat.rfind(')')?;
    let comm = stat.get(open + 1..close)?.to_owned();
    let rest: Vec<&str> = stat.get(close + 1..)?.split_whitespace().collect();
    // After the name: state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime stime
    Some((comm, rest.get(11)?.parse::<u64>().ok()? + rest.get(12)?.parse::<u64>().ok()?))
}

/// Field 39 of a `stat` line: the CPU the thread last ran on.
#[cfg_attr(windows, allow(dead_code))]
pub fn parse_cpu(stat: &str) -> Option<u32> {
    let rest: Vec<&str> = stat.get(stat.rfind(')')? + 1..)?.split_whitespace().collect();
    // The fields after the name start at field 3 (`state`).
    rest.get(36)?.parse().ok()
}

/// The run-queue wait (second field, ns) of a `schedstat` line: `cpu_ns run_delay_ns timeslices`.
#[cfg_attr(windows, allow(dead_code))]
pub fn parse_run_delay(text: &str) -> Option<u64> {
    text.split_whitespace().nth(1)?.parse().ok()
}

/// The stage timers (`t.<stage>.<thread>.sum_us` and `.count`) and `hook_pmc.*` of a counters file
/// (a flat JSON object of integers).
pub fn stages_of(json: &str) -> Vec<(String, u64)> {
    json.trim().trim_start_matches('{').trim_end_matches('}')
        .split(',')
        .filter_map(|kv| {
            let (k, v) = kv.split_once(':')?;
            let k = k.trim().trim_matches('"');
            (k.starts_with("hook_pmc.") || k.starts_with("t.") && (k.ends_with(".sum_us") || k.ends_with(".count"))).then_some(())?;
            Some((k.to_owned(), v.trim().parse().ok()?))
        })
        .collect()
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
///
/// Windows: Toolhelp thread snapshot + `GetThreadTimes` (kernel + user, 10 ms ticks) + the name
/// from `GetThreadDescription` (what `std::thread::Builder::name` sets; `thread-<tid>` when a
/// thread has none, which is every thread of the title that never named itself).
pub fn take(pid: u32, window_stats: Option<&Path>, counters: Option<&Path>) -> Snap {
    let mut threads = Vec::new();
    #[cfg(windows)]
    for t in crate::winhost::threads::snapshot(pid) {
        threads.push(ThreadTicks { tid: t.tid, comm: t.name, ticks: crate::winhost::proc::to_ticks(t.cpu_100ns), run_delay_ns: 0, cpu: None });
    }
    #[cfg(not(windows))]
    if let Ok(dir) = std::fs::read_dir(format!("/proc/{pid}/task")) {
        for e in dir.flatten() {
            let Some(tid) = e.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else { continue };
            if let Ok(text) = std::fs::read_to_string(e.path().join("stat"))
                && let Some((comm, ticks)) = parse_stat(&text)
            {
                let run_delay_ns = std::fs::read_to_string(e.path().join("schedstat")).ok().and_then(|s| parse_run_delay(&s)).unwrap_or(0);
                threads.push(ThreadTicks { tid, comm, ticks, run_delay_ns, cpu: parse_cpu(&text) });
            }
        }
    }
    let frames = window_stats.and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| frames_of(&t));
    let stages = counters.and_then(|p| std::fs::read_to_string(p).ok()).map(|t| stages_of(&t)).unwrap_or_default();
    Snap { unix: now(), frames, threads, stages, sys: crate::perf_host::SysStat::read(), mem: crate::perf_memory::MemStat::read(pid) }
}

/// Takes a snapshot whenever [`CLOCK`] has passed.
pub struct Sampler {
    pub snaps: Vec<Snap>,
    last: Instant,
    counters: Option<std::path::PathBuf>,
}

impl Sampler {
    pub fn start(pid: u32, window_stats: Option<&Path>) -> Sampler {
        Sampler { snaps: vec![take(pid, window_stats, None)], last: Instant::now(), counters: None }
    }

    /// Also read the stage timers of this `VICTORY_COUNTERS` file at every snapshot.
    pub fn with_counters(mut self, path: std::path::PathBuf) -> Sampler {
        self.counters = Some(path);
        self
    }

    pub fn tick(&mut self, pid: u32, window_stats: Option<&Path>) {
        if self.last.elapsed() >= CLOCK {
            self.last = Instant::now();
            self.snaps.push(take(pid, window_stats, self.counters.as_deref()));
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
    fn stage_timers_come_out_of_the_counters_file() {
        let t = "{\"t.submit.guest-20.sum_us\":5,\"t.submit.all.count\":2,\"t.submit.all.p50_us\":1,\"heap.count\":9}";
        assert_eq!(stages_of(t), vec![("t.submit.guest-20.sum_us".to_owned(), 5), ("t.submit.all.count".to_owned(), 2)]);
    }

    #[test]
    fn frames_come_out_of_the_window_stats() {
        let t = include_str!("../fixtures/window-stats.json");
        assert_eq!(frames_of(t), Some(11335.0));
        assert_eq!(frames_of("{}"), None);
    }

    #[test]
    fn this_process_can_be_sampled() {
        let s = take(std::process::id(), None, None);
        assert!(!s.threads.is_empty());
        assert!(s.unix > 1.7e9);
    }
}
