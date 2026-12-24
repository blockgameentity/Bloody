use super::*;

const LOG: &str = "\
2026-12-12T06:13:40.000000Z  INFO victory_gpu::pipeline::waits: pipeline-wait-open-batch|open=3|dropped=40
2026-12-12T06:13:40.000001Z  INFO victory_gpu::pipeline::waits: pipeline-wait-open|1000|30|2|CS_Gather_Classified_0|hot-pipeline|c|00000000000000aa
2026-12-12T06:13:40.000002Z  INFO victory_gpu::pipeline::waits: pipeline-wait-open|900|9|1|-|hot-pipeline|g|97|-|3|-|vertex:00000000000000b1,pixel:00000000000000b2
2026-12-12T06:13:41.000000Z  INFO victory_gpu::pipeline::waits: pipeline-wait|made|2500|31|4|CS_Gather_Classified_0|hot-pipeline|c|00000000000000aa
2026-12-12T06:13:42.000000Z  INFO victory_gpu::pipeline::waits: pipeline-wait|made|500|3|1|CS_Gather_Classified_1|hot-pipeline|c|00000000000000ab
2026-12-12T06:13:43.000000Z  INFO victory_gpu::pipeline::waits: pipeline-wait|refused|100|1|0|PS_Broken|hot-pipeline|c|00000000000000ac
2026-12-12T06:13:50.000000Z  INFO victory_gpu::pipeline::waits: pipeline-wait-open-batch|open=2|dropped=25\x1b[0m
2026-12-12T06:13:50.000001Z  INFO victory_gpu::pipeline::waits: pipeline-wait-open|20000|20|30|-|hot-pipeline|g|97|-|3|-|vertex:00000000000000b1,pixel:00000000000000b2\x1b[0m
2026-12-12T06:13:50.000002Z  INFO victory_gpu::pipeline::waits: pipeline-wait-open|11000|5|12|CS_Late|hot-pipeline|c|00000000000000ad
";

#[test]
fn done_waits_and_the_last_open_batch_are_read() {
    let w = Waits::parse(LOG).expect("waits");
    assert_eq!((w.open_total, w.open_dropped), (2, 25));
    assert_eq!(w.waits.len(), 5, "3 done + 2 open of the last batch");
    let open: Vec<&Wait> = w.waits.iter().filter(|w| w.open).collect();
    assert_eq!(open.len(), 2);
    assert!(open[0].token.ends_with("pixel:00000000000000b2"), "colour code cut: {}", open[0].token);
    assert!(w.waits.iter().any(|w| w.refused && w.name == "PS_Broken"));
    let lines = w.lines();
    assert!(lines[0].starts_with("waits         5 pipelines a frame waited on (4 compute, 1 graphics): 3 made after a wait, 35 binds dropped"), "{}", lines[0]);
    assert!(lines[0].contains("p50 0.50 s p99 2.50 s max 2.50 s, 1 refused; open at the end: 2 (25 binds dropped, oldest 20 s)"), "{}", lines[0]);
    // Families fold the variant number; most dropped first.
    let fams = w.families();
    assert_eq!(fams[0].0, "CS_Gather_Classified");
    assert_eq!((fams[0].1, fams[0].2), (2, 34));
    assert!(lines.iter().any(|l| l.starts_with("waits open") && l.contains("vertex:00000000000000b1")));
    assert!(w.json().contains("\"open\":2"));
}

#[test]
fn the_warm_list_puts_waited_pipelines_first() {
    let all = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
    let waited = ["c".to_owned(), "z".to_owned()];
    assert_eq!(waited_first(all.clone(), &waited), ["c", "z", "a", "b"]);
    assert_eq!(waited_first(all, &[]), ["a", "b", "c"]);
}

#[test]
fn no_wait_lines_means_no_section() {
    assert_eq!(Waits::parse("2026 INFO something else\n"), None);
}

#[test]
fn families_keep_names_without_a_variant_number() {
    let mk = |name: &str| Wait { ms: 0, dropped: 0, frames: 0, name: name.into(), token: "hot-pipeline|c|x".into(), open: false, refused: false, queue_ms: None, work_ms: None };
    assert_eq!(mk("CS_Gather_Classified_12").family(), "CS_Gather_Classified");
    assert_eq!(mk("PS_LinearDepthOpaque").family(), "PS_LinearDepthOpaque");
    assert_eq!(mk("TL_PS_PBR_MATERIAL_STANDARD2").family(), "TL_PS_PBR_MATERIAL_STANDARD2");
    assert_eq!(mk("-").family(), "unnamed compute");
}

#[test]
fn tokens_go_most_dropped_first_and_the_book_keeps_this_run_ahead() {
    let w = Waits::parse(LOG).expect("waits");
    let t = w.ordered_tokens();
    assert_eq!(t[0], "hot-pipeline|c|00000000000000aa");
    assert_eq!(t[1], "hot-pipeline|g|97|-|3|-|vertex:00000000000000b1,pixel:00000000000000b2");
    assert!(!t.iter().any(|t| t.ends_with("ac")), "a refused pipeline is not warmed first");
    let merged = merge(&t[..1], "hot-pipeline|c|00000000000000ff\nhot-pipeline|c|00000000000000aa\n");
    assert_eq!(merged, ["hot-pipeline|c|00000000000000aa", "hot-pipeline|c|00000000000000ff"]);
    let dir = std::env::temp_dir().join(format!("victory-waits-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    let book = dir.join("book").join(FILE);
    assert_eq!(persist(&w, &dir, Some(&book)).expect("persist"), t.len());
    let text = std::fs::read_to_string(dir.join(FILE)).expect("run file");
    assert_eq!(text.lines().next(), Some("hot-pipeline|c|00000000000000aa"));
    assert_eq!(std::fs::read_to_string(&book).expect("book"), text);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn queue_and_work_are_split_where_the_log_has_them() {
    let log = "\
x INFO w: pipeline-wait|made|3000|10|5|2900|100|CS_RaytracingResolve_3|hot-pipeline|c|00000000000000a1
x INFO w: pipeline-wait|made|1000|4|2|200|800|CS_RaytracingResolve_4|hot-pipeline|c|00000000000000a2
x INFO w: pipeline-wait|made|500|1|1|PS_Old|hot-pipeline|g|pixel:00000000000000a3
";
    let w = Waits::parse(log).expect("waits");
    assert_eq!(w.waits.len(), 3);
    assert_eq!((w.waits[0].queue_ms, w.waits[0].work_ms), (Some(2900), Some(100)));
    assert_eq!((w.waits[2].queue_ms, w.waits[2].name.as_str()), (None, "PS_Old"));
    assert_eq!(w.waits[2].token, "hot-pipeline|g|pixel:00000000000000a3");
    let lines = w.lines();
    // Median of two = the upper one (`pct` rounds the index .5 up).
    assert!(lines[0].contains("bind->made p50 1.00 s (queue 2.90 s, work 0.80 s) p99"), "{}", lines[0]);
    let fam = lines.iter().find(|l| l.contains("CS_RaytracingResolve")).expect("family");
    assert!(fam.contains("(queue 2.90 s, work 0.80 s)"), "{fam}");
    assert!(!lines.iter().find(|l| l.contains("PS_Old")).expect("old family").contains("queue"));
    assert!(w.json().contains("\"queue_p50_s\":2.900,\"work_p50_s\":0.800"), "{}", w.json());
}

/// A report line names a pipeline by its stages, and a dual-source or quad-masked variant says so.
#[test]
fn short_names_stages_and_the_variant_tags() {
    assert_eq!(short("hot-pipeline|c|40e9956a6e4ab26a"), "compute:40e9956a6e4ab26a");
    let g = "hot-pipeline|g|97|-|3|-|vertex:5fdfc8d9993a7b3b,pixel:a65d3d1c7388e353";
    assert_eq!(short(g), "vertex:5fdfc8d9993a7b3b,pixel:a65d3d1c7388e353");
    assert_eq!(short(&format!("{g}|dual")), "vertex:5fdfc8d9993a7b3b,pixel:a65d3d1c7388e353 dual");
    assert_eq!(short(&format!("{g}|quad:5")), "vertex:5fdfc8d9993a7b3b,pixel:a65d3d1c7388e353 quad:5");
    assert_eq!(short(&format!("{g}|dual|quad:5")), "vertex:5fdfc8d9993a7b3b,pixel:a65d3d1c7388e353 dual quad:5");
}

#[test]
fn finishing_after_the_last_snapshot_also_updates_open_totals() {
    let log = format!("{LOG}INFO pipeline-wait|made|12000|9|13|CS_Late|hot-pipeline|c|00000000000000ad\n");
    let w = Waits::parse(&log).unwrap();
    assert_eq!((w.open_total, w.open_dropped), (1, 20));
    assert_eq!(w.waits.iter().filter(|w| w.open).count(), 1);
}
