//! `perf host`: what the machine did to the child during the steady window.
//!
//! Two plain loads of one binary come out at 10 or 5.5 fps with the same work per frame and almost
//! the same CPU ms/frame (`perf mode`): the time is spent *waiting*. The counters cannot say for
//! what; the host can. Per snapshot (every 5 s) the soak reads `/proc/stat` per logical CPU, the
//! load average, and for each child thread the run-queue wait of `schedstat` (time runnable but not
//! running: a descheduled thread, a busy SMT sibling or another tenant's work shows here) and the CPU
//! it last ran on (`stat`). The line gives, over the steady window: system CPU busy on the P and E
//! cores split into the child's share and everyone else's, the job threads' run-queue wait per frame,
//! and how many of the child's busiest threads were last seen on an E core (title threads are
//! pinned to the P cores; `VICTORY_PIN_CORES=0` or a hybrid scheduler can undo that).
//! A slow window with a large "other" share or run-queue wait is a loaded machine, not the title.

use crate::thread_cpu::{Snap, TICK_S};

/// System-wide CPU time at one moment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SysStat {
    /// `(busy, total)` jiffies per logical CPU (index = CPU number); empty where unknown.
    pub cpus: Vec<(u64, u64)>,
    pub load1: Option<f64>,
}

/// `(busy, total)` per `cpuN` line of a `/proc/stat` text. Busy = total less idle and iowait.
pub fn parse_proc_stat(text: &str) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for line in text.lines() {
        // `cpu ` (with a space) is the sum of all CPUs; only `cpuN` lines count.
        let Some(rest) = line.strip_prefix("cpu").filter(|r| r.starts_with(|c: char| c.is_ascii_digit())) else { continue };
        let mut it = rest.split_whitespace();
        let Some(n) = it.next().and_then(|n| n.parse::<usize>().ok()) else { continue };
        let f: Vec<u64> = it.filter_map(|v| v.parse().ok()).collect();
        if f.len() < 5 {
            continue;
        }
        let total: u64 = f.iter().take(8).sum();
        if out.len() <= n {
            out.resize(n + 1, (0, 0));
        }
        out[n] = (total - f[3] - f[4], total);
    }
    out
}

impl SysStat {
    pub fn read() -> SysStat {
        #[cfg(target_os = "linux")]
        {
            SysStat {
                cpus: std::fs::read_to_string("/proc/stat").map(|t| parse_proc_stat(&t)).unwrap_or_default(),
                load1: std::fs::read_to_string("/proc/loadavg").ok().and_then(|t| t.split_whitespace().next()?.parse().ok()),
            }
        }
        #[cfg(not(target_os = "linux"))]
        SysStat::default()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Host {
    pub p_busy_pct: f64,
    pub e_busy_pct: Option<f64>,
    /// Of the P-core busy time, the part the child's own threads used, percent of the P-core capacity: per 5 s sample
    /// the threads it found on a P core (reports before 2026-12-26 counted those on the E cores too).
    pub child_p_pct: f64,
    pub load1: (Option<f64>, Option<f64>),
    /// Run-queue wait of the child's five busiest `guest-*` threads, ms per frame, summed.
    pub job_wait_ms_frame: Option<f64>,
    /// Child threads of the top 12 by CPU last seen on an E core, over all their samples.
    pub on_e_samples: (usize, usize),
}

/// CPU ticks the child spent on the P cores. A thread's ticks between two snapshots go where the later one saw it;
/// where that is not known they count as P-core time, as all of them once did.
fn child_p_ticks(snaps: &[Snap], p_cpus: &[usize]) -> u64 {
    let on_p = |cpu: Option<u32>| cpu.is_none_or(|c| p_cpus.contains(&(c as usize)));
    snaps
        .windows(2)
        .flat_map(|w| w[1].threads.iter().filter(|t| on_p(t.cpu)).map(move |t| (&w[0], t)))
        .filter_map(|(was, t)| Some(t.ticks.saturating_sub(was.threads.iter().find(|o| o.tid == t.tid)?.ticks)))
        .sum()
}

/// The host's view of the window from the first of `snaps` to the last.
pub fn window(snaps: &[Snap], frames: f64, p_cpus: &[usize], e_cpus: &[usize]) -> Option<Host> {
    let (first, last) = (snaps.first()?, snaps.last()?);
    let dt = last.unix - first.unix;
    if dt <= 0.0 || first.sys.cpus.is_empty() || last.sys.cpus.len() != first.sys.cpus.len() {
        return None;
    }
    let share = |set: &[usize]| {
        let (mut busy, mut total) = (0u64, 0u64);
        for &c in set {
            let (Some(a), Some(b)) = (first.sys.cpus.get(c), last.sys.cpus.get(c)) else { continue };
            busy += b.0.saturating_sub(a.0);
            total += b.1.saturating_sub(a.1);
        }
        (total > 0).then_some(100.0 * busy as f64 / total as f64)
    };
    let p_busy_pct = share(p_cpus)?;
    let e_busy_pct = share(e_cpus);
    let child_ticks = child_p_ticks(snaps, p_cpus);
    let capacity_s = p_cpus.len() as f64 * dt;
    let child_p_pct = if capacity_s > 0.0 { 100.0 * child_ticks as f64 * TICK_S / capacity_s } else { 0.0 };
    let mut jobs: Vec<(f64, u64)> = last
        .threads
        .iter()
        .filter(|t| t.comm.starts_with("guest-"))
        .filter_map(|t| {
            let was = first.threads.iter().find(|o| o.tid == t.tid)?;
            Some((t.ticks.saturating_sub(was.ticks) as f64, t.run_delay_ns.saturating_sub(was.run_delay_ns)))
        })
        .collect();
    jobs.sort_by(|a, b| b.0.total_cmp(&a.0));
    jobs.truncate(5);
    let wait_ms: f64 = jobs.iter().map(|j| j.1 as f64 / 1e6).sum();
    let known = last.threads.iter().any(|t| t.run_delay_ns > 0);
    let mut top: Vec<_> = last.threads.iter().collect();
    top.sort_by_key(|t| std::cmp::Reverse(t.ticks));
    let (mut on_e, mut seen) = (0, 0);
    for t in top.into_iter().take(12) {
        if let Some(c) = t.cpu {
            seen += 1;
            on_e += usize::from(e_cpus.contains(&(c as usize)));
        }
    }
    Some(Host {
        p_busy_pct,
        e_busy_pct,
        child_p_pct,
        load1: (first.sys.load1, last.sys.load1),
        job_wait_ms_frame: (known && frames >= 1.0).then_some(wait_ms / frames),
        on_e_samples: (on_e, seen),
    })
}

impl Host {
    pub fn line(&self) -> String {
        let l = |v: Option<f64>| v.map_or_else(|| "?".to_owned(), |v| format!("{v:.1}"));
        format!(
            "perf host     P cores {:.0}% busy (the child {:.0}%, others {:.0}%){} | load {} -> {} | job threads waited runnable {} ms/frame | {} of the child's {} busiest threads last on an E core",
            self.p_busy_pct,
            self.child_p_pct,
            (self.p_busy_pct - self.child_p_pct).max(0.0),
            self.e_busy_pct.map_or(String::new(), |e| format!(", E cores {e:.0}% busy")),
            l(self.load1.0),
            l(self.load1.1),
            self.job_wait_ms_frame.map_or_else(|| "?".to_owned(), |v| format!("{v:.1}")),
            self.on_e_samples.0,
            self.on_e_samples.1,
        )
    }

    pub fn json(&self) -> String {
        let n = |v: Option<f64>| v.filter(|v| v.is_finite()).map_or_else(|| "null".to_owned(), |v| format!("{v:.3}"));
        format!(
            "{{\"p_busy_pct\":{:.2},\"e_busy_pct\":{},\"child_p_pct\":{:.2},\"others_p_pct\":{:.2},\"load1_start\":{},\"load1_end\":{},\"job_wait_ms_frame\":{},\"on_e\":{},\"threads_seen\":{}}}",
            self.p_busy_pct,
            n(self.e_busy_pct),
            self.child_p_pct,
            (self.p_busy_pct - self.child_p_pct).max(0.0),
            n(self.load1.0),
            n(self.load1.1),
            n(self.job_wait_ms_frame),
            self.on_e_samples.0,
            self.on_e_samples.1,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thread_cpu::ThreadTicks;

    const STAT: &str = "cpu  10 0 10 80 0 0 0 0 0 0\ncpu0 5 0 5 40 0 0 0 0 0 0\ncpu1 5 0 5 40 0 0 0 0 0 0\nintr 1\n";

    #[test]
    fn proc_stat_gives_busy_and_total_per_cpu() {
        assert_eq!(parse_proc_stat(STAT), vec![(10, 50), (10, 50)]);
    }

    fn snap(unix: f64, p: (u64, u64), e: (u64, u64), tick: u64, delay: u64, cpu: u32) -> Snap {
        Snap {
            unix,
            sys: SysStat { cpus: vec![p, e], load1: Some(3.0) },
            threads: vec![ThreadTicks { tid: 1, comm: "guest-23".into(), ticks: tick, run_delay_ns: delay, cpu: Some(cpu) }],
            ..Snap::default()
        }
    }

    #[test]
    fn a_window_splits_the_child_from_the_rest() {
        // CPU 0 is a P core, CPU 1 an E core; 10 s window of 100 ticks/s: P busy 60 of 100 ticks.
        let a = snap(0.0, (0, 0), (0, 0), 0, 0, 0);
        let b = snap(10.0, (60, 100), (10, 100), 400, 5_000_000_000, 0);
        let h = window(&[a, b.clone()], 100.0, &[0], &[1]).unwrap();
        assert!((h.p_busy_pct - 60.0).abs() < 1e-9);
        assert!((h.child_p_pct - 40.0).abs() < 1e-9);
        assert_eq!(h.e_busy_pct, Some(10.0));
        assert_eq!(h.job_wait_ms_frame, Some(50.0));
        assert_eq!(h.on_e_samples, (0, 1));
        assert!(h.line().contains("P cores 60% busy (the child 40%, others 20%)"), "{}", h.line());
        assert!(window(&[Snap::default(), b], 1.0, &[0], &[1]).is_none());
        assert!(window(&[], 1.0, &[0], &[1]).is_none());
    }

    #[test]
    fn work_of_the_child_on_e_cores_hides_no_other_program() {
        // 5 s samples; the thread runs 2 s on the P core, then 4 s on the E core, then 1 s on the P core again.
        let run = |cpus: [u32; 3]| {
            let at = |k: u64, ticks, cpu| snap(k as f64 * 5.0, (k * 300, k * 500), (k * 400, k * 500), ticks, 0, cpu);
            window(&[at(0, 0, 0), at(1, 200, cpus[0]), at(2, 600, cpus[1]), at(3, 700, cpus[2])], 1.0, &[0], &[1]).unwrap()
        };
        let h = run([0, 1, 0]);
        assert!((h.child_p_pct - 20.0).abs() < 1e-9, "{h:?}");
        assert!(h.line().contains("P cores 60% busy (the child 20%, others 40%)"), "{}", h.line());
        assert_eq!(run([1, 1, 1]).child_p_pct, 0.0);
        // Snapshots that do not say where a thread ran keep the old sum.
        let mut old = [snap(0.0, (0, 0), (0, 0), 0, 0, 0), snap(10.0, (600, 1000), (0, 1000), 400, 0, 1)];
        old[1].threads[0].cpu = None;
        assert!((window(&old, 1.0, &[0], &[1]).unwrap().child_p_pct - 40.0).abs() < 1e-9);
    }
}
