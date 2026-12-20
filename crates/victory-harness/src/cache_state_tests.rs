use super::*;
use std::path::Path;

fn perf(steady_s: f64) -> Value {
    json!({"steady_s": steady_s, "threads": [
        {"name": "pipeline-warm-0", "core_pct": 92.22, "ms_frame": 90.97},
        {"name": "guest-19", "core_pct": 38.0, "ms_frame": 37.5},
    ]})
}

const COLD: &str = "\
2026-12-20T13:54:30.992415Z  INFO victory_shaders::fast_cache: the SPIR-V cache of this translator build dir=/home/desu/.cache/victory/cache/spirv-fcdbb4bff6fb5354-w32-fc788-sf3f-il
2026-12-20T13:54:32.456937Z  INFO victory_gpu::pipeline::compute: a title compute pipeline is now a Vulkan pipeline hash=6336e4df6462a5d6 ms=152.35 cached=false
2026-12-20T13:54:32.484375Z  INFO victory_gpu::pipeline::compute: a title compute pipeline is now a Vulkan pipeline hash=d840c7952d7c3de2 ms=207.8 cached=true
2026-12-20T13:54:32.316459Z  INFO victory_gpu::pipeline::boot_warm: boot shader pre-warmer finished wanted=3061 translated=0 cached=0 stopped_early=true threads=8 ms=40
2026-12-20T13:54:33.000000Z  INFO victory_gpu::pipeline::warm_book: warm book started done=0 total=3070 translated=0 cached=0 refused=0 ms=0
2026-12-20T13:54:39.703694Z  INFO victory_shaders::fast_cache: shader translation time hash=\"604edbaf83b23257\" translate_ms=3120.5 spirv_bytes=2072876 ok=true
2026-12-20T13:55:20.000000Z  INFO victory_gpu::pipeline::warm_book: warm book progress done=1200 total=3070 translated=400 cached=780 refused=2 ms=47000
2026-12-20T13:55:30.000000Z  INFO victory_shaders::fast_cache: shader translation time hash=\"cef19eecb647e690\" translate_ms=2000 spirv_bytes=1 ok=true
2026-12-20T13:55:50.000000Z  INFO victory_shaders::fast_cache: shader translation time hash=\"32d357a08275ad0b\" translate_ms=748.5 spirv_bytes=2 ok=true
2026-12-20T13:55:53.000000Z  INFO victory_gpu::pipeline: frame presented frame=18635
";

#[test]
fn a_half_warm_run_is_flagged_with_its_steady_window_translations() {
    let c = CacheState::from_reader(COLD.as_bytes(), Some(&perf(10.0)));
    assert_eq!((c.translations, c.cached_false), (3, 1));
    assert!((c.translation_ms - 5869.0).abs() < 1e-6);
    // The steady window is the last 10 s of the log (13:55:43..13:55:53): one translation.
    assert_eq!(c.steady, Some((1, 748.5)));
    assert_eq!(c.folder.as_deref(), Some("spirv-fcdbb4bff6fb5354-w32-fc788-sf3f-il"));
    let w = c.warmer.clone().unwrap();
    assert_eq!((w.done, w.total, w.translated, w.cached, w.refused, w.finished), (1200, 3070, 400, 780, 2, false));
    assert_eq!(c.warm_cpu, Some((90.97, 92.22)));
    let why = c.cold_reason().unwrap();
    assert!(why.contains("1 translations (0.7 s) in the steady window"), "{why}");
    assert!(why.contains("still translating at the end (1200/3070 records, 400 translated)"), "{why}");
    let line = c.line();
    assert!(line.starts_with("cache         NOT WARM: "), "{line}");
    assert!(line.contains("warm with scripts/warmd using the load's VICTORY_CACHE_DIR/VICTORY_PIPELINE_STORE/VICTORY_RAYTRACING first)"), "{line}");
    assert!(line.contains("pipeline-warm-* 91.0 ms/frame (92% of a core)"), "{line}");
}

#[test]
fn translations_before_the_steady_window_do_not_make_a_run_cold() {
    // 5 s steady window: only the last log second counts, no translation in it, warmer finished.
    let log = COLD.replace("warm book progress", "warm book finished");
    let c = CacheState::from_reader(log.as_bytes(), Some(&perf(2.0)));
    assert_eq!(c.steady, Some((0, 0.0)));
    assert!(c.warmer.as_ref().unwrap().finished);
    assert_eq!(c.cold_reason(), None);
    assert!(c.line().starts_with("cache         warm: 3 translations"), "{}", c.line());
}

#[test]
fn a_warmer_still_running_on_a_full_cache_is_not_cold() {
    let log = "2026-12-20T00:00:00.000000Z  INFO x: warm book progress done=50 total=3070 translated=0 cached=120 refused=0 ms=900\n2026-12-20T00:01:00.000000Z INFO x: frame presented frame=1\n";
    let c = CacheState::from_reader(log.as_bytes(), Some(&perf(30.0)));
    assert_eq!(c.cold_reason(), None);
    assert_eq!(c.warmer.as_ref().unwrap().cached, 120);
}

#[test]
fn no_steady_window_and_no_warmer_lines_say_nothing_either_way() {
    let c = CacheState::from_reader("2026-12-20T00:00:00.000000Z INFO a: shader translation time hash=\"aa\" translate_ms=10 ok=true\n".as_bytes(), None);
    assert_eq!((c.translations, c.steady, c.warmer.is_none(), c.warm_cpu), (1, None, true, None));
    assert_eq!(c.cold_reason(), None);
    assert!(c.line().contains("warm book: no log lines"), "{}", c.line());
}

#[test]
fn json_round_trips_and_an_old_report_reads_as_none() {
    let c = CacheState::from_reader(COLD.as_bytes(), Some(&perf(10.0)));
    let v = c.json();
    assert_eq!(v["cold"], true);
    assert_eq!(v["translations"], 3);
    let back = CacheState::from_json(&v).unwrap();
    assert_eq!(back.cold_reason(), c.cold_reason());
    assert_eq!(back.warmer, c.warmer);
    assert_eq!(CacheState::from_json(&Value::Null), None);
}

#[test]
fn the_warm_book_lines_the_warmer_logs_parse_as_it_prints_them() {
    // Mirrors `Tally::describe` in victory-gpu's warm_tally.rs.
    let w = Warmer::from_line("finished done=3070 total=3070 translated=7 cached=6000 refused=1 ms=61234").unwrap();
    assert_eq!((w.done, w.total, w.translated, w.cached, w.refused, w.finished), (3070, 3070, 7, 6000, 1, true));
    assert_eq!(Warmer::from_line("something else done=1"), None);
}

fn cold_cache_object() -> Value {
    CacheState::from_reader(COLD.as_bytes(), Some(&perf(10.0))).json()
}

#[test]
fn the_score_line_says_cold_cache_and_the_cache_line_follows_it() {
    let mut root: Value = serde_json::from_str(include_str!("../fixtures/report-dl1-perf.json")).unwrap();
    let plain = crate::scoreboard::Scoreboard::from_json(&root).unwrap().lines();
    assert_eq!(plain.len(), 2, "no cache object, no cache line");
    root["cache"] = cold_cache_object();
    let s = crate::scoreboard::Scoreboard::from_json(&root).unwrap();
    let lines = s.lines();
    assert!(lines[0].starts_with("score         1.07 fps steady (cold cache), 300 fps is x282 to go"), "{lines:?}");
    assert!(lines[1].starts_with("score         frame "), "{lines:?}");
    assert!(lines[2].starts_with("cache         NOT WARM: "), "{lines:?}");
    assert!(s.health.self_invalid_reason().unwrap().starts_with("cold cache: "));
    assert_eq!(s.invalid_reason(), None, "the race text is not INVALID, the mark says it");
}

#[test]
fn a_cold_row_is_neither_best_nor_a_baseline_for_regressed() {
    let dir = std::env::temp_dir().join(format!("history-cold-{}", std::process::id()));
    let path = dir.join("history.tsv");
    let base: Value = serde_json::from_str(include_str!("../fixtures/report-dl1-perf.json")).unwrap();
    let mut warm = base.clone();
    warm["cache"] = CacheState::default().json();
    warm["perf"]["steady_fps"] = 2.0.into();
    let mut cold = base.clone();
    cold["cache"] = cold_cache_object();
    cold["perf"]["steady_fps"] = 9.0.into();
    let mut after = warm.clone();
    after["perf"]["steady_fps"] = 1.9.into();
    for (name, v) in [("warm", &warm), ("cold", &cold), ("after", &after)] {
        let r = crate::history::row(v, Path::new(name), "2026-12-20 10:00").unwrap();
        crate::history::append(&path, &r).unwrap();
    }
    let text = std::fs::read_to_string(&path).unwrap();
    let rows: Vec<&str> = text.lines().skip(1).collect();
    let cache_col = |r: &str| r.split('\t').nth(20).unwrap().to_owned();
    assert_eq!(rows.iter().map(|r| cache_col(r)).collect::<Vec<_>>(), ["warm", "cold", "warm"]);
    let out = crate::history::render(&text, &path, 10).join("\n");
    let cold_line = out.lines().find(|l| l.contains(" cold ")).unwrap();
    assert!(cold_line.contains("COLD"), "{cold_line}");
    // 1.9 against the warm 2.0 (-5%), not against the cold 9.0 (which would read REGRESSED).
    let after_line = out.lines().find(|l| l.contains(" after ")).unwrap();
    assert!(after_line.contains("-5%") && !after_line.contains("REGRESSED"), "{after_line}");
    assert!(out.contains("best          2.00 fps (warm,"), "{out}");
    std::fs::remove_dir_all(&dir).ok();
}
