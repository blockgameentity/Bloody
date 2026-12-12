use super::*;

/// `dl1` (2026-12-12, plain world load) and `bs3` (`--capture` + pass targets): their report.json
/// `perf` objects, pipelines cut to 12.
const DL1: &str = include_str!("../fixtures/report-dl1-perf.json");
const BS3: &str = include_str!("../fixtures/report-bs3-perf.json");

fn board(text: &str) -> Scoreboard {
    Scoreboard::from_json(&serde_json::from_str(text).unwrap()).unwrap()
}

#[test]
fn dl1_is_cpu_bound_on_stamping() {
    let s = board(DL1);
    assert_eq!(s.bound(), Bound::Cpu);
    assert_eq!(s.cpu_top.as_ref().unwrap().stage, "stamp");
    assert_eq!(s.cpu_thread.as_ref().unwrap().0, "guest-20", "the busiest title thread (no submit top in an old report)");
    let text = s.lines().join("\n");
    assert!(
        text.contains("score         1.07 fps steady, 300 fps is x282 to go | CPU-bound (GPU busy 31%): stamp 615.7 ms/frame"),
        "{text}"
    );
    assert!(
        text.contains("score         frame 941.7 ms | CPU guest-20 577.3 ms/frame (61% core) | GPU 295.6 ms/frame | top CPU stamp 615.7 | top GPU 37.7 ms 3476ab18 smh_sim_1:CS_SolvePerSplineConstraint"),
        "{text}"
    );
    let v: Value = serde_json::from_str(&s.json()).unwrap();
    assert_eq!(v["bound"], "CPU-bound");
    assert_eq!(v["cpu_top"], "stamp");
}

#[test]
fn an_outer_stage_names_the_inner_one_that_holds_most_of_it() {
    let s = board(BS3);
    assert_eq!(s.culprit().unwrap(), "bind_placed 845.5 ms/frame, stamp 745.9 of it");
    assert_eq!(s.lines()[0], "score         0.80 fps steady, 300 fps is x377 to go | CPU-bound (GPU busy 31%): bind_placed 845.5 ms/frame, stamp 745.9 of it");
}

#[test]
fn waits_are_not_a_cpu_bucket_and_the_submit_thread_is_preferred() {
    let root = serde_json::json!({"perf": {
        "steady_fps": 100.0, "gpu_ms_frame": 9.0,
        "threads": [{"name": "guest-3", "ms_frame": 8.0, "core_pct": 80.0}, {"name": "guest-20", "ms_frame": 5.0, "core_pct": 50.0},
                    {"name": "pipeline-0", "ms_frame": 50.0, "core_pct": 99.0}],
        "pipelines": [{"key": "(no pipeline bound)", "label": "(no pipeline bound)", "ms_frame": 3.0},
                      {"key": "compute:aaaaaaaabbbbbbbb", "label": "compute:aaaaaaaabbbbbbbb(CS_X)", "ms_frame": 2.0}],
        "frame": {"wall_ms": 10.0, "gpu_ms": 9.0, "stages": [
            {"stage": "submit", "ms_frame": 6.0, "top": "guest-20", "top_ms": 6.0}, {"stage": "slot_wait", "ms_frame": 5.0},
            {"stage": "guest_wait", "ms_frame": 900.0}, {"stage": "execute", "ms_frame": 0.5}, {"stage": "present", "ms_frame": 0.7}]}}});
    let s = Scoreboard::from_json(&root).unwrap();
    assert_eq!(s.bound(), Bound::Gpu, "busy 90%");
    assert_eq!(s.cpu_thread.as_ref().unwrap().0, "guest-20");
    let b = s.cpu_top.as_ref().unwrap();
    assert_eq!((b.stage.as_str(), (b.ms * 10.0).round()), ("present", 7.0), "submit's own is 6 - 5 - 0.5 = 0.5");
    assert_eq!(s.culprit().unwrap(), "2.0 ms/frame aaaaaaaa CS_X", "GPU-bound: the top pipeline, the null bind skipped");
    assert_eq!(s.lines()[0], "score         100.0 fps steady, 300 fps is x3 to go | GPU-bound (GPU busy 90%): 2.0 ms/frame aaaaaaaa CS_X");
    assert!(Scoreboard::from_json(&serde_json::json!({"perf": null})).is_none());
    let empty = Scoreboard::from_json(&serde_json::json!({"perf": {}})).unwrap();
    assert!(empty.lines()[0].contains("no steady window"));
}

#[test]
fn vs_reads_any_older_report() {
    let prev: Value = serde_json::from_str(BS3).unwrap();
    let line = vs_line(&prev, &board(DL1)).unwrap();
    assert_eq!(
        line,
        "delta score  : fps 0.80 -> 1.07 (x1.34) | to go x377 -> x282 | CPU guest-20 689.4 -> 577.3 ms | GPU 389.6 -> 295.6 ms | busy 31% -> 31% | CPU-bound -> CPU-bound | top CPU bind_placed 845.5 -> stamp 615.7 ms"
    );
    assert!(vs_line(&serde_json::json!({}), &board(DL1)).is_none());
}
