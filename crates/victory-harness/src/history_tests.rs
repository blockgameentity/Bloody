use super::*;

const DL1: &str = include_str!("../fixtures/report-dl1-perf.json");
const BS3: &str = include_str!("../fixtures/report-bs3-perf.json");

#[test]
fn utc_dates() {
    assert_eq!(utc(0), "1970-01-01 00:00");
    // 2026-12-12T06:13:36Z
    assert_eq!(utc(1_797_056_016), "2026-12-12 06:13");
    assert_eq!(utc(951_782_400), "2000-02-29 00:00");
}

#[test]
fn a_row_holds_the_scoreboard_and_the_switches() {
    let root: Value = serde_json::from_str(DL1).unwrap();
    let r = row(&root, Path::new("/r/target/loop/dl1"), "2026-12-12 06:15").unwrap();
    let c: Vec<&str> = r.split('\t').collect();
    assert_eq!(c.len(), HEADER.split('\t').count());
    assert_eq!(&c[..5], ["2026-12-12 06:15", "/r/target/loop/dl1", "a7dae9f20c+", "ran past --for", "1.0651"]);
    assert_eq!((c[6], c[7], c[8], c[9], c[10]), ("guest-20", "577.3", "295.6", "31", "CPU-bound"));
    assert_eq!(c[11], "stamp 615.7 ms/frame");
    assert_eq!(c[12], "3476ab18 smh_sim_1:CS_SolvePerSplineConstraint");
    assert_eq!((c[14], c[15], c[16]), ("47.4", "5.4", "7.5"));
    assert_eq!(c[17], "--window VICTORY_GPU_TIMESTAMPS=1", "where/how-long overrides are left out");
    assert!(row(&serde_json::json!({"perf": {}}), Path::new("x"), "t").is_none(), "no frames, no row");
}

#[test]
fn appends_and_renders_the_trend_against_the_same_switches() {
    let dir = std::env::temp_dir().join(format!("history-{}", std::process::id()));
    let path = dir.join("loop/history.tsv");
    let dl1: Value = serde_json::from_str(DL1).unwrap();
    let mut slow = dl1.clone();
    slow["perf"]["steady_fps"] = 0.5.into();
    let bs3: Value = serde_json::from_str(BS3).unwrap();
    append(&path, &row(&dl1, Path::new("/x/dl1"), "2026-12-12 06:15").unwrap()).unwrap();
    append(&path, &row(&bs3, Path::new("/x/bs3"), "2026-12-12 07:00").unwrap()).unwrap();
    append(&path, &row(&slow, Path::new("/x/slow"), "2026-12-12 08:00").unwrap()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(text.lines().next(), Some(HEADER), "one header");
    assert_eq!(text.lines().filter(|l| l.starts_with("when\t")).count(), 1);
    let lines = render(&text, &path, 20);
    let joined = lines.join("\n");
    assert!(lines[0].ends_with("3 runs, the last 3 (oldest first)"), "{joined}");
    let bs3_line = lines.iter().find(|l| l.contains(" bs3 ")).unwrap();
    assert!(bs3_line.contains("   - "), "bs3 has other switches (--capture, pass targets): no previous: {bs3_line}");
    let slow_line = lines.iter().find(|l| l.contains(" slow ")).unwrap();
    assert!(slow_line.contains("-53% REGRESSED"), "{slow_line}");
    assert!(joined.contains("best          1.07 fps (dl1, a7dae9f20c+, 2026-12-12 06:15) with the last run's switches: 300 fps is x282 to go"), "{joined}");
    let last1 = render(&text, &path, 1);
    assert_eq!(last1.len(), 4, "title, header, one row, best: {last1:?}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn an_ab_folder_adds_its_sides() {
    let dir = std::env::temp_dir().join(format!("history-ab-{}", std::process::id()));
    for side in ["1-x", "0-plain"] {
        std::fs::create_dir_all(dir.join(side)).unwrap();
        std::fs::write(dir.join(side).join("report.json"), "{}").unwrap();
    }
    std::fs::create_dir_all(dir.join("empty")).unwrap();
    let got = runs_under(&[dir.display().to_string(), dir.join("empty").display().to_string()]);
    assert_eq!(got, vec![dir.join("0-plain"), dir.join("1-x"), dir.join("empty")]);
    assert!(record(&dir.join("0-plain")).unwrap_err().contains("no steady window"));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn soak_history_names_or_disables_the_file() {
    // Only this test touches the variable.
    unsafe { std::env::set_var("SOAK_HISTORY", "/tmp/h.tsv") };
    assert_eq!(path_for(Path::new("/nonexistent")), Some(PathBuf::from("/tmp/h.tsv")));
    unsafe { std::env::set_var("SOAK_HISTORY", "0") };
    assert_eq!(path_for(Path::new("/nonexistent")), None);
    unsafe { std::env::remove_var("SOAK_HISTORY") };
}

#[test]
fn excludes_invalid_runs_from_best_and_flags_apparent_speedups() {
    let base = serde_json::json!({
        "verdict": "ran past --for",
        "perf": {"steady_fps": 2.8122, "gpu_ms_frame": 332.2},
        "pipelines": {"made": 964, "keys": 964},
        "milestones": {"span": 90.0, "lit": {"t": 55.0, "frame": 120}}
    });
    let mut fasttiles = base.clone();
    fasttiles["perf"]["steady_fps"] = 93.7182.into();
    fasttiles["perf"]["gpu_ms_frame"] = 3.38.into();
    fasttiles["pipelines"] = serde_json::json!({"made": 17, "keys": 17});
    fasttiles["milestones"] = serde_json::json!({"span": 90.0, "first_present": {"t": 15.0, "frame": 1}});

    let mut crashed_host = base.clone();
    crashed_host["verdict"] = "exited on its own (non-zero)".into();
    crashed_host["perf"]["steady_fps"] = 241.9.into();
    crashed_host["pipelines"] = serde_json::json!({"made": 15, "keys": 15});
    crashed_host["milestones"] = serde_json::json!({"span": 5.0});

    let mut hot = base.clone();
    hot["perf"]["steady_fps"] = 4.4343.into();
    hot["pipelines"] = serde_json::json!({"made": 864, "keys": 865});

    let text = [
        HEADER.to_owned(),
        row(&base, Path::new("/x/w35-nobg"), "2026-12-17 14:00").unwrap(),
        row(&crashed_host, Path::new("/x/w34-host"), "2026-12-17 14:02").unwrap(),
        row(&fasttiles, Path::new("/x/w35-fasttiles"), "2026-12-17 14:06").unwrap(),
        row(&hot, Path::new("/x/w34-hot"), "2026-12-17 14:10").unwrap(),
    ]
    .join("\n");
    let lines = render(&text, Path::new("history.tsv"), 20);
    let joined = lines.join("\n");
    let ft_line = lines.iter().find(|l| l.contains(" w35-fasttiles ")).unwrap();
    assert!(ft_line.contains("+3233% INVALID"), "{ft_line}");
    let hot_line = lines.iter().find(|l| l.contains(" w34-hot ")).unwrap();
    assert!(hot_line.contains("+58%") && !hot_line.contains("REGRESSED"), "{hot_line}");
    assert!(joined.contains("best          4.43 fps (w34-hot,"), "{joined}");
    assert!(!joined.contains("best          93.7") && !joined.contains("best          241.9"), "{joined}");

    let only_bad = [
        HEADER.to_owned(),
        row(&base, Path::new("/x/w35-nobg"), "2026-12-17 14:00").unwrap(),
        row(&{
            let mut f = fasttiles;
            f["overrides"] = serde_json::json!(["VICTORY_VRAM_TILES_FAST=1"]);
            f
        }, Path::new("/x/w35-fasttiles"), "2026-12-17 14:06").unwrap(),
    ]
    .join("\n");
    let only_bad_lines = render(&only_bad, Path::new("history.tsv"), 20).join("\n");
    assert!(only_bad_lines.contains("best          none valid with the last run's switches (1 invalid run(s) excluded:"), "{only_bad_lines}");
}
