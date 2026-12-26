use super::*;
use crate::thread_cpu::ThreadTicks;

const LOG: &str = include_str!("../../fixtures/crawl1-log.txt");

fn snaps() -> Vec<Snap> {
    // The fixture's blocks are logged 05:58:22..05:58:43 (the run began 05:57:04).
    let t = perf_log::parse_ts("2026-12-10T05:57:04.000Z").unwrap();
    let th = |render: u64, main: u64| {
        vec![
            ThreadTicks { tid: 1, comm: "title-main".into(), ticks: main, run_delay_ns: 0, cpu: None },
            ThreadTicks { tid: 2, comm: "guest-19".into(), ticks: render, run_delay_ns: 0, cpu: None },
            ThreadTicks { tid: 3, comm: "idle".into(), ticks: 1, run_delay_ns: 0, cpu: None },
        ]
    };
    vec![
        Snap { unix: t, frames: Some(0.0), threads: th(0, 0), ..Snap::default() },
        Snap { unix: t + 50.0, frames: Some(1000.0), threads: th(2000, 1000), stages: vec![("t.submit.all.sum_us".into(), 0), ("t.submit.all.count".into(), 0)], ..Snap::default() },
        Snap { unix: t + 100.0, frames: Some(2000.0), threads: th(4000, 1500), stages: vec![("t.submit.all.sum_us".into(), 10_000_000), ("t.submit.all.count".into(), 2000), ("t.submit.guest-19.sum_us".into(), 10_000_000)], ..Snap::default() },
    ]
}

#[test]
fn present_counts_are_exact_for_covered_windows_and_fall_back_on_truncation() {
    let names = HashMap::new();
    let i = Inputs { log: "", window: None, snaps: &[], names: &names, ran_s: 10.0 };
    let mut c = Counts::new(&i, "P 1000000 1\nP 1200000 2\nS g 2\nP 1300000 3\nP 4000000 4\n");
    c.samples = vec![(0.0, 0.0), (10.0, 10.0)];
    assert_eq!(c.between(1.0, 1.3), Some(2.0));
    assert_eq!(c.between(1.3, 3.9), Some(0.0));
    assert_eq!(c.between(1.0, 8.0), Some(7.0));
}

#[test]
fn a_dead_tail_does_not_dilute_the_steady_window() {
    // Frames rise to t=60, then nothing until t=100.
    let f: Vec<(f64, f64)> = (0..=20).map(|k| (k as f64 * 5.0, (k.min(12) * 10) as f64)).collect();
    assert_eq!(live_end(&f, 0.0, 100.0), 60.0);
    // A short stall at the end is not a dead tail.
    let g: Vec<(f64, f64)> = (0..=20).map(|k| (k as f64 * 5.0, (k.min(19) * 10) as f64)).collect();
    assert_eq!(live_end(&g, 0.0, 100.0), 100.0);
}

#[test]
fn steady_window_costs_come_from_the_second_half() {
    let names = HashMap::new();
    let w = WindowStats::parse(include_str!("../../fixtures/window-stats.json"));
    let p = compute(&Inputs { log: LOG, window: Some(&w), snaps: &snaps(), names: &names, ran_s: 98.5 });
    assert!((p.fps_p50.unwrap() - 1000.0).abs() < 1.0, "{p:?}");
    assert!(p.fps_low1.unwrap() < 5.0);
    // Second half of 100 s = 50 s, 1000 frames.
    assert_eq!(p.steady_frames, Some(1000.0));
    // render thread: 2000 ticks = 20 s over 1000 frames = 20 ms/frame, 40% of a core.
    let render = p.threads.iter().find(|t| t.name == "guest-19").unwrap();
    assert!((render.ms_frame.unwrap() - 20.0).abs() < 1e-6);
    assert!((render.core_pct - 40.0).abs() < 1e-6);
    assert!(p.threads.iter().all(|t| t.name != "idle"));
    assert_eq!(p.threads[0].name, "guest-19");
    // GPU blocks at +78..+99 s lie inside the steady window (from +50 s).
    assert!(p.gpu_blocks >= 3, "{p:?}");
    assert!(p.gpu_ms_frame.unwrap() > 0.0);
    assert!(!p.pipelines.is_empty() && p.pipelines.len() <= TOP);
    assert!(p.pipelines.windows(2).all(|w| w[0].ms_frame >= w[1].ms_frame));
    let text = p.lines().join("\n");
    assert!(text.contains("perf cpu") && text.contains("guest-19 20.00 ms"), "{text}");
    assert!(text.contains("ms/bind"), "{text}");
    assert!(p.json().contains("\"gpu_blocks\":"));
    // Stage timers: 10 s of submit over the 1000 frames after the +50 s snapshot = 10 ms/frame.
    let b = p.budget.as_ref().expect("a budget");
    assert!((b.stages[0].ms_frame - 10.0).abs() < 1e-6, "{b:?}");
    assert!(text.contains("perf frame    wall 50.0 ms/frame"), "{text}");
}

#[test]
fn vs_line_compares_with_a_previous_report() {
    let names = HashMap::new();
    let w = WindowStats::parse(include_str!("../../fixtures/window-stats.json"));
    let p = compute(&Inputs { log: LOG, window: Some(&w), snaps: &snaps(), names: &names, ran_s: 98.5 });
    let prev = format!("{{\"perf\":{}}}", p.json());
    let line = vs_line(&prev, &p).unwrap();
    assert!(line.starts_with("delta perf   : fps p50 1000.0 -> 1000.0"), "{line}");
    assert!(line.contains("steady fps 20.0 -> 20.0"), "{line}");
    assert!(vs_line("{}", &Perf::default()).is_none());
}

#[test]
fn names_are_added_from_the_table() {
    let mut names = HashMap::new();
    names.insert("ffdf73bddb63bc03".to_owned(), "CS_X".to_owned());
    assert_eq!(named("compute:ffdf73bddb63bc03", "compute:ffdf73bddb63bc03", &names), "compute:ffdf73bddb63bc03(CS_X)");
    assert_eq!(named("compute:a(N)", "compute:a", &names), "compute:a(N)");
}

#[test]
fn no_snapshots_falls_back_to_the_log_range() {
    let names = HashMap::new();
    let p = compute(&Inputs { log: LOG, window: None, snaps: &[], names: &names, ran_s: 80.0 });
    assert!(p.steady_s > 0.0);
    assert!(p.threads.is_empty());
    assert!(p.fps_p50.is_none());
}
