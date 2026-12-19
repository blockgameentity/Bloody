//! `w93-cpuopt-dump` (2026-12-18), trimmed: the log keeps its first line, the indirect-draw
//! telemetry and each `GPU time by pipeline` window's last line; the presents of the loading
//! screen (before 57 s into the trace) are every 25th, those of the world are all there.

use std::collections::HashMap;

use crate::perf::{Inputs, with_timeline};

const LOG: &str = include_str!("../fixtures/w93-trimmed-log.txt");
const PRESENTS: &str = include_str!("../fixtures/w93-presents.txt");

fn perf() -> crate::perf::Perf {
    let names = HashMap::new();
    with_timeline(&Inputs { log: LOG, window: None, snaps: &[], names: &names, ran_s: 98.0 }, PRESENTS)
}

#[test]
fn w93_steady_window_starts_at_the_world_and_scores_its_frames() {
    let p = perf();
    let w = p.world.as_ref().expect("a world start");
    assert_eq!(w.via, "frame-rate collapse");
    assert!((55.0..=62.0).contains(&w.t), "the loading screen ends ~60 s into the log: {}", w.t);
    // The old window was the second half (47..94 s): 1541 presents = 33.3 fps. The world window
    // holds the ~45 presents of 60..94 s.
    let fps = p.steady_frames.unwrap() / p.steady_s;
    assert!((0.5..5.0).contains(&fps), "{fps} fps over {} s", p.steady_s);
    assert!(p.steady_s < 40.0 && p.steady_s > 25.0, "{}", p.steady_s);
    assert!(p.gpu_ms_frame.is_some() && p.gpu_blocks >= 1, "world-window GPU windows: {}", p.gpu_blocks);
    let line = p.lines().into_iter().find(|l| l.starts_with("perf steady")).unwrap();
    assert!(line.contains("from the world at") && line.contains("frame-rate collapse"), "{line}");
    let v: serde_json::Value = serde_json::from_str(&p.json()).unwrap();
    assert_eq!(v["world_via"], "frame-rate collapse");
    assert!(v["world_from_s"].as_f64().unwrap() > 55.0);
}

#[test]
fn without_the_collapse_the_old_half_window_stays() {
    // Only the world's presents: a flat ~1.5 fps run.
    let flat: String = PRESENTS.lines().filter(|l| l.split_whitespace().nth(1).and_then(|t| t.parse::<f64>().ok()).is_some_and(|t| t / 1e6 > 1_797_620_068.0 + 59.0)).map(|l| format!("{l}\n")).collect();
    let names = HashMap::new();
    let p = with_timeline(&Inputs { log: "", window: None, snaps: &[], names: &names, ran_s: 40.0 }, &flat);
    assert_eq!(p.world, None);
}

#[test]
fn a_report_without_gpu_windows_says_why() {
    let mut p = perf();
    p.gpu_ms_frame = None;
    p.gpu_blocks = 0;
    p.gpu_blocks_all = 0;
    assert!(p.gpu_cell().contains("VICTORY_GPU_TIMESTAMPS unset"), "{}", p.gpu_cell());
    p.gpu_blocks_all = 17;
    assert!(p.gpu_cell().contains("all lie outside the steady window"), "{}", p.gpu_cell());
    p.fps_p50 = None;
    assert!(p.lines()[0].contains("no window stats"), "{}", p.lines()[0]);
}
