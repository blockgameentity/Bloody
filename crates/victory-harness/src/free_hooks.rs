//! What the report says about a `VICTORY_FREE_HOOKS` run (`victory_gpu::free_hooks`): from the line the
//! window begins on, the child records and submits nothing. Every `perf` line then describes the
//! *normal* part before it, and the window gets lines of its own: the child's frame statistics, the
//! threads' CPU per frame and the critical path.

use std::path::Path;

use crate::perf::{Inputs, Perf};
use crate::thread_cpu::{Snap, TICK_S};

/// The line the window begins on, and the line it ends on (the run is stopped on it).
pub const BEGINS: &str = "free hooks: window begins unix=";
pub const DONE: &str = "free hooks: window done";
/// Seconds of the window left out of the thread costs (queued normal work drains).
const SETTLE_S: f64 = 2.0;
/// A thread below this share of one core is left out.
const MIN_CORE_PCT: f64 = 3.0;
const THREADS: usize = 14;

/// The window's end as a `--stop-on`, when the switch gives it a length.
pub fn stop_line(spec: Option<&str>) -> Option<String> {
    let length = spec?.trim().strip_prefix("t:")?.split(':').nth(1)?;
    length.trim().parse::<f64>().is_ok_and(|l| l > 0.0).then(|| DONE.to_owned())
}

#[derive(Debug, Clone, PartialEq)]
pub struct Window {
    /// Where the log's normal part ends (the start of the line the window begins on).
    pub at: usize,
    pub begin_unix: f64,
    pub done_unix: Option<f64>,
    /// The child's statistics of the last normal frames and of the window so far.
    pub normal: Option<String>,
    pub window: Option<String>,
}

fn unix_after(line: &str, what: &str) -> Option<f64> {
    line.split_once(what)?.1.split_ascii_whitespace().next()?.parse().ok()
}

/// The window of a run's log, `None` when none began.
pub fn find(log: &str) -> Option<Window> {
    let begins = log.find(BEGINS)?;
    let at = log[..begins].rfind('\n').map_or(0, |n| n + 1);
    let mut w = Window { at, begin_unix: unix_after(log[begins..].lines().next()?, "unix=")?, done_unix: None, normal: None, window: None };
    for line in log[at..].lines() {
        if let Some((_, rest)) = line.split_once("free hooks: normal ") {
            w.normal = Some(rest.trim().to_owned());
        } else if let Some((_, rest)) = line.split_once("free hooks: window frames=") {
            w.window = Some(format!("frames={}", rest.trim()));
        } else if line.contains(DONE) {
            w.done_unix = unix_after(line, "unix=");
        }
    }
    Some(w)
}

/// `key=value` of a statistics line (`mean=12.3`).
pub fn field(stats: &str, key: &str) -> Option<f64> {
    stats.split_ascii_whitespace().find_map(|word| word.strip_prefix(key)?.strip_prefix('=')?.parse().ok())
}

/// The snapshots of the normal part.
pub fn normal_snaps(snaps: &[Snap], w: &Window) -> Vec<Snap> {
    snaps.iter().filter(|s| s.unix <= w.begin_unix).cloned().collect()
}

/// The queue timeline without the presents of the window.
pub fn normal_timeline(timeline: &str, w: &Window) -> String {
    let end_us = (w.begin_unix * 1e6) as u64;
    let kept = timeline.lines().filter(|l| {
        !l.strip_prefix("P ").and_then(|r| r.split_ascii_whitespace().next()?.parse::<u64>().ok()).is_some_and(|t| t > end_us)
    });
    kept.collect::<Vec<_>>().join("\n")
}

/// `report.perf` and the queue timeline it is derived from: of the whole run, or with a window of the
/// part before it, the window's own lines in `perf.free`.
pub fn perf(i: &Inputs, timeline: String, counters: &Path) -> (Perf, String) {
    let Some(w) = find(i.log) else {
        return (crate::perf::with_timeline(i, &timeline), timeline);
    };
    let normal = normal_timeline(&timeline, &w);
    let snaps = normal_snaps(i.snaps, &w);
    let cut = Inputs { log: &i.log[..w.at], window: i.window, snaps: &snaps, names: i.names, ran_s: i.ran_s };
    let mut p = crate::perf::with_timeline(&cut, &normal);
    p.free = lines(&w, i.snaps, |from, to| crate::critpath::perf_lines(&victory_core::critpath::default_path_for(counters), from, to, &timeline));
    (p, normal)
}

/// `free threads` line: CPU ms per window frame of the busy threads.
fn threads(snaps: &[Snap], w: &Window, fps: f64) -> String {
    let (from, to) = (w.begin_unix + SETTLE_S, w.done_unix.unwrap_or(f64::INFINITY));
    let inside: Vec<&Snap> = snaps.iter().filter(|s| s.unix >= from && s.unix <= to).collect();
    let (Some(first), Some(last)) = (inside.first(), inside.last()) else {
        return "free threads  no thread snapshot inside the window".to_owned();
    };
    let dt = last.unix - first.unix;
    let frames = fps * dt;
    if frames < 1.0 {
        return "free threads  fewer than two thread snapshots inside the window: give it 20 s or more".to_owned();
    }
    let mut costs: Vec<(f64, &str, f64)> = last
        .threads
        .iter()
        .filter_map(|t| {
            let was = first.threads.iter().find(|o| o.tid == t.tid)?;
            let cpu_s = t.ticks.saturating_sub(was.ticks) as f64 * TICK_S;
            (100.0 * cpu_s / dt >= MIN_CORE_PCT).then_some((cpu_s * 1000.0 / frames, t.comm.as_str(), 100.0 * cpu_s / dt))
        })
        .collect();
    costs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let list: Vec<String> = costs.iter().take(THREADS).map(|(ms, name, pct)| format!("{name} {ms:.2} ({pct:.0}% core)")).collect();
    format!("free threads  CPU ms/frame over {dt:.0} s of the window: {}", list.join(", "))
}

/// Frame time and the title's calls per frame, window against normal.
fn compare(normal: &str, window: &str) -> Option<String> {
    let (a, b) = (field(normal, "mean")?, field(window, "mean")?);
    let mut out = format!("free frame    mean {a:.2} ms normal -> {b:.2} ms free ({:.1} fps) | title's calls/frame, free/normal:", 1000.0 / b.max(1e-9));
    for key in ["draws", "indirect", "dispatches", "pipelines", "state", "lists", "submitted_lists"] {
        if let (Some(n), Some(f)) = (field(normal, key), field(window, key))
            && n > 0.0
        {
            out.push_str(&format!(" {key} {:.2}", f / n));
        }
    }
    Some(out)
}

/// The lines about the window; `crit` = the critical path's lines over `[from, to]` Unix s.
pub fn lines(w: &Window, snaps: &[Snap], crit: impl FnOnce(f64, f64) -> Vec<String>) -> Vec<String> {
    let end = w.done_unix.or_else(|| snaps.last().map(|s| s.unix)).unwrap_or(w.begin_unix);
    let mut out = vec![format!(
        "free hooks    recording and submits returned at once for {:.0} s{}. Every other perf line is of the normal part before it",
        end - w.begin_unix,
        if w.done_unix.is_some() { "" } else { " (to the end of the run)" },
    )];
    out.extend(w.normal.iter().map(|s| format!("free normal   {s}")));
    let Some(window) = &w.window else {
        out.push("free window   no statistics: the window ended before its first report".to_owned());
        return out;
    };
    out.push(format!("free window   {window}"));
    out.extend(w.normal.as_deref().and_then(|n| compare(n, window)));
    out.push(threads(snaps, w, field(window, "fps").unwrap_or(0.0)));
    let from = w.begin_unix + SETTLE_S.min((end - w.begin_unix) / 4.0);
    out.extend(crit(from, end).into_iter().map(|l| l.replacen("perf crit", "free crit", 1)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thread_cpu::ThreadTicks;

    const LOG: &str = "\
2026-12-22T10:00:01.000000Z  INFO free hooks: configured after=60s length=Some(20.0) min_draws=200
2026-12-22T10:01:00.000000Z  INFO frame presented
2026-12-22T10:01:00.100000Z  INFO free hooks: window begins unix=1000.000000 present=900 after=60.0s
2026-12-22T10:01:00.100001Z  INFO free hooks: normal frames=130 span_s=10.00 fps=13.00 frame_ms mean=76.92 p50=76.00 p90=80.00 p99=90.00 max=99.00 per_frame draws=100.0 dispatches=800.0 indirect=300.0 pipelines=2000.0 state=9000.0 barriers=1.0 copies=1.0 lists=20.0 submits=8.0 submitted_lists=20.0
2026-12-22T10:01:02.000000Z  INFO free hooks: window frames=5 span_s=1.00 fps=5.00 frame_ms mean=200.00 per_frame draws=100.0
2026-12-22T10:01:20.100000Z  INFO free hooks: window frames=1800 span_s=18.00 fps=100.00 frame_ms mean=10.00 p50=10.00 p90=11.00 p99=12.00 max=20.00 per_frame draws=100.0 dispatches=800.0 indirect=150.0 pipelines=2000.0 state=9000.0 barriers=1.0 copies=1.0 lists=20.0 submits=8.0 submitted_lists=20.0
2026-12-22T10:01:20.100001Z  INFO free hooks: window done unix=1020.000000 present=2800
";

    #[test]
    fn the_window_is_cut_out_of_the_log_and_its_last_statistics_kept() {
        let w = find(LOG).unwrap();
        assert!(LOG[..w.at].ends_with("frame presented\n"));
        assert_eq!((w.begin_unix, w.done_unix), (1000.0, Some(1020.0)));
        assert_eq!(field(w.window.as_deref().unwrap(), "fps"), Some(100.0));
        assert_eq!(field(w.normal.as_deref().unwrap(), "mean"), Some(76.92));
        assert!(find("no window here").is_none());
    }

    #[test]
    fn a_length_stops_the_run_at_the_end_of_the_window() {
        assert_eq!(stop_line(Some("t:60:20")).as_deref(), Some(DONE));
        for none in [None, Some("t:60"), Some("0"), Some("t:60:x")] {
            assert_eq!(stop_line(none), None, "{none:?}");
        }
    }

    #[test]
    fn the_report_compares_the_window_with_the_normal_part() {
        let w = find(LOG).unwrap();
        let thread = |ticks| ThreadTicks { tid: 1, comm: "guest-19".into(), ticks, run_delay_ns: 0, cpu: None };
        let snap = |unix, ticks| Snap { unix, threads: vec![thread(ticks)], ..Snap::default() };
        // 10 s of the window, 1000 frames, 5 s of CPU: 5 ms a frame. The snapshots outside it do not count.
        let snaps = [snap(990.0, 0), snap(1005.0, 100), snap(1015.0, 100 + (5.0 / TICK_S) as u64), snap(1025.0, 1_000_000)];
        let out = lines(&w, &snaps, |from, to| {
            assert_eq!((from, to), (1002.0, 1020.0));
            vec!["perf crit     job title".to_owned()]
        })
        .join("\n");
        assert!(out.contains("for 20 s"), "{out}");
        assert!(out.contains("76.92 ms normal -> 10.00 ms free (100.0 fps)"), "{out}");
        assert!(out.contains("indirect 0.50") && out.contains("dispatches 1.00"), "{out}");
        assert!(out.contains("guest-19 5.00 (50% core)"), "{out}");
        assert!(out.contains("free crit     job title") && !out.contains("perf crit"), "{out}");
        assert_eq!(normal_snaps(&snaps, &w).len(), 1);
        assert_eq!(normal_timeline("P 999000000 1\nS x\nP 1001000000 2", &w), "P 999000000 1\nS x");
    }
}
