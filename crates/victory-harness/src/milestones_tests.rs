use crate::milestones::*;
use std::path::Path;

#[test]
fn timing_only_log_has_valid_milestones_json() {
    let m = feed(&[(1, "shader translation time hash=0123456789abcdef translate_ms=1.5")]);
    assert!(m.hits.is_empty());
    let data: serde_json::Value = serde_json::from_str(&m.json()).unwrap();
    assert_eq!(data["span"], 0.0);
}

fn ts(sec: u32, ms: u32) -> String {
    format!("2026-12-09T03:{:02}:{:02}.{ms:03}000Z", sec / 60, sec % 60)
}

fn feed(lines: &[(u32, &str)]) -> Milestones {
    let mut d = Detector::default();
    for (t, l) in lines {
        d.feed(&format!("{}  INFO x: {l}", ts(*t, 0)));
    }
    d.finish().unwrap()
}

fn fp(frame: u64, draws: u64, drawn: u64) -> String {
    format!("frame presented (since the last line) frame={frame} draws={draws} drawn={drawn} dispatches=0")
}

#[test]
fn parses_timestamps_across_midnight_and_fraction() {
    let a = parse_time("2026-12-09T23:59:59.500000Z x").unwrap();
    let b = parse_time("2026-12-10T00:00:00.250000Z x").unwrap();
    assert_eq!(b - a, 750);
    assert!(parse_time("not a log line").is_none());
}

#[test]
fn finds_each_milestone_in_synthetic_lines() {
    let p1 = fp(1, 0, 0);
    let p2 = fp(500, 400, 380);
    let p3 = fp(900, 600, 590);
    let ind0 = "execute_indirect non-zero telemetry frame=100 window_s=10 total_draw=0/50 total_indexed=0/5 total_mesh=3/9";
    let ind1 = "execute_indirect non-zero telemetry frame=700 window_s=10 total_draw=4/60 total_indexed=0/5";
    let m = feed(&[
        (0, "start"),
        (2, &p1),
        (3, "shader stats pipeline=\"mesh:1(MS_VS_Transform_X_Wrapped)\""),
        (4, &p2), // not lit: no indirect yet
        (5, "shader stats pipeline=\"pixel:2(PS_DeferredTextured_Y)\""),
        (10, ind0),
        (12, "compile queue depth frame=600 queued=40 pending_binds=3"),
        (20, ind1),
        (22, "compile queue depth frame=800 queued=1 pending_binds=0"),
        (25, &p3),
        (26, "dstorage(portable): reads so far reads=4096 failed=0"),
        (60, "end"),
    ]);
    let at = |k: &str| m.get(k).map(|h| (h.t, h.frame));
    assert_eq!(at("first_present"), Some((2.0, 1)));
    assert_eq!(at("mesh_pipelines").map(|x| x.0), Some(5.0));
    assert_eq!(at("indirect_nonzero").map(|x| x.0), Some(20.0));
    assert_eq!(at("lit"), Some((25.0, 900)));
    assert_eq!(at("queue_drained").map(|x| x.0), Some(22.0));
    assert_eq!(at("streaming_quiet").map(|x| x.0), Some(26.0));
    assert_eq!(m.span, 60.0);
    // series: window 0..10 holds p1,p2 draws 400, drawn 380
    let s0 = &m.series[0];
    assert_eq!((s0.draws, s0.drawn), (400, 380));
    assert!(m.series.iter().any(|s| s.queue == Some(40)));
}

#[test]
fn cached_graphics_waits_confirm_builds_only_on_success() {
    let m = feed(&[
        (0, "start"),
        (1, "pipeline-wait|made|29|6|0|4|24|MS_VS_Transform_PositionOnly|hot-pipeline|g||130|4|-|mesh:1"),
        (2, "pipeline-wait-open|0|1|0|PS_DeferredTextured|hot-pipeline|g|43|130|4|-|mesh:1,pixel:2"),
        (3, "pipeline-wait|refused|1|1|0|0|1|PS_DeferredTextured|hot-pipeline|g|43|130|4|-|mesh:1,pixel:2"),
        (4, "pipeline-wait|made|1|1|0|0|1|PS_DeferredTextured|hot-pipeline|c|2"),
        (5, "execute_indirect non-zero telemetry total_draw=1/10 total_indexed=0/1"),
        (6, &fp(30, 400, 380)),
        (7, "pipeline-wait|made|0|1|0|0|0|PS_DeferredTextured|hot-pipeline|g|43|130|4|-|mesh:1,pixel:2"),
        (8, &fp(31, 400, 380)),
    ]);
    assert_eq!(m.get("mesh_pipelines").unwrap().t, 7.0);
    assert_eq!(m.get("lit").unwrap().t, 8.0);
}

#[test]
fn unreached_stages_are_absent_and_quiet_needs_a_tail() {
    let m = feed(&[
        (0, "start"),
        (1, &fp(1, 0, 0)),
        (5, "dstorage(portable): reads so far reads=4096"),
        (10, "end"),
    ]);
    assert!(m.get("lit").is_none() && m.get("mesh_pipelines").is_none());
    assert!(m.get("streaming_quiet").is_none(), "only 5 s of log after the last read");
}

#[test]
fn null_bind_fallback_when_no_queue_line_exists() {
    let mut lines: Vec<(u32, String)> = vec![(0, "start".into())];
    for i in 0..30 {
        lines.push((i % 9 + 1, "WARN a null host pipeline was bound: the bind is dropped".into()));
    }
    lines.push((25, fp(9, 10, 10)));
    lines.push((40, "end".into()));
    let refs: Vec<(u32, &str)> = lines.iter().map(|(t, l)| (*t, l.as_str())).collect();
    let m = feed(&refs);
    let h = m.get("queue_drained").expect("fallback fires");
    assert_eq!(h.via, "null binds quiet");
    assert_eq!(m.series[0].null_binds, 30);
}

#[test]
fn json_round_trips_hits_and_deltas_read_like_a_diff() {
    let a = feed(&[(0, "s"), (3, &fp(1, 0, 0)), (9, "end")]);
    let b = feed(&[(0, "s"), (1, &fp(1, 0, 0)), (9, "end")]);
    let json = format!("{{\"milestones\":{}}}", b.json());
    let back = Milestones::from_json(&json).unwrap();
    assert_eq!(back.get("first_present").map(|h| (h.t, h.frame)), Some((1.0, 1)));
    let lines = b.delta_lines(Some(&a), "d ");
    assert_eq!(lines, vec!["d first presented frame: 3.0 s -> 1.0 s (-2.0 s)"]);
}

/// Real logs from earlier runs, when this machine still has them.
#[test]
fn reads_a_real_log_when_present() {
    let log = Path::new("/home/desu/proj/Bloody/target/loop/rect-lit1/run-1-1.log");
    if !log.exists() {
        return;
    }
    let m = Milestones::from_log(log).unwrap();
    assert!(m.get("first_present").is_some());
    assert!(m.get("indirect_nonzero").is_some());
    assert!(m.span > 60.0);
}

/// Prints the section for the run dirs in `MILESTONE_DIRS` (space separated):
/// `MILESTONE_DIRS="a b" cargo nextest run -p victory-harness --run-ignored only print_milestones --no-capture`.
#[test]
#[ignore = "manual: reads run dirs named by MILESTONE_DIRS"]
fn print_milestones() {
    for dir in std::env::var("MILESTONE_DIRS").unwrap_or_default().split_whitespace() {
        match Milestones::from_dir(Path::new(dir)) {
            Some(m) => println!("== {dir}\n{}", m.lines().join("\n")),
            None => println!("== {dir}: no log"),
        }
    }
}

#[test]
fn null_binds_are_split_by_bind_point() {
    let line = |p: &str, n: u64| format!("WARN a null host pipeline was bound: the bind is dropped bind_point={p} n={n}");
    let (g, c1, c2) = (line("GRAPHICS", 1), line("COMPUTE", 1), line("COMPUTE", 900));
    let m = feed(&[(0, "start"), (1, &g), (2, &c1), (3, &c2)]);
    assert_eq!((m.series[0].null_binds, m.series[0].null_graphics), (901, 1));
    assert!(m.lines().iter().any(|l| l.contains(" 1/900 ")), "{:?}", m.lines());
}

#[test]
fn warm_binary_cache_reaches_mesh_pipelines_and_lit_without_shader_names() {
    let m = feed(&[
        (0, "start"),
        (1, &fp(1, 0, 0)),
        // UI/key-art single-target vertex pipeline must not trigger mesh_pipelines.
        (2, "hot-pipeline|g|37|-|4|-|vertex:5fdfc8d9993a7b3b,pixel:a65d3d1c7388e353"),
        (3, "store prefetch: finished planned=1894 done=1894 imported=1894 prelinked=1894 reused=4 missed=0 ms=2693"),
        // Refused/open/compute lines must never trigger mesh_pipelines.
        (4, "pipeline-wait-open|0|1|0|PS_LinearDepthOpaque|hot-pipeline|g|43,37,37,37,83,37|130|4|-|mesh:1,pixel:2"),
        (5, "pipeline-wait|refused|1|1|0|0|1|PS_LinearDepthOpaque|hot-pipeline|g|43,37,37,37,83,37|130|4|-|mesh:1,pixel:2"),
        (6, "hot-pipeline|c|40e9956a6e4ab26a"),
        // Still UI only: should not have triggered yet.
        (7, "hot-pipeline|g|43|-|4|-|vertex:e889e5f756f244a9,pixel:520165cab97ecb20"),
        // Multi-target G-buffer mesh+pixel pipeline bound from prelinked warm cache.
        (13, "hot-pipeline|g|43,37,37,37,83,37|130|4|-|mesh:be45bb1201a39982,pixel:9e93b8cb9fa4a3a8"),
        (23, "execute_indirect non-zero telemetry frame=12287 window_s=10 total_mesh=30382/457738 total_indexed=825/13140 total_dispatch=9716/169774 total_draw=65/44660"),
        (24, &fp(12290, 4000, 3990)),
    ]);
    let mp = m.get("mesh_pipelines").expect("warm cache mesh_pipelines");
    assert_eq!((mp.t, mp.via), (13.0, "warm mesh+gbuffer"));
    let lit = m.get("lit").expect("warm cache lit");
    assert_eq!((lit.t, lit.frame), (24.0, 12290));
}

#[test]
fn warm_binary_cache_mesh_wait_without_prefetch_confirms_gbuffer_mesh() {
    let m = feed(&[
        (0, "start"),
        (10, "hot-pipeline|g|43,37,37,37,83,37|130|4|-|mesh:be45bb1201a39982,pixel:9e93b8cb9fa4a3a8"),
        // Without prefetch or a completed mesh wait, hot-pipeline request alone does not confirm.
        (11, "execute_indirect non-zero telemetry frame=100 window_s=10 total_draw=1/10 total_indexed=0/1"),
        (12, &fp(101, 500, 500)),
        (14, "pipeline-wait|made|0|1|0|0|0|PS_LinearDepthOpaque|hot-pipeline|g||124|4|-|mesh:f868a5be2b5d5aae,pixel:1a149a53da0696b6"),
        (15, &fp(102, 500, 500)),
    ]);
    assert_eq!(m.get("mesh_pipelines").map(|h| h.t), Some(14.0));
    assert_eq!(m.get("lit").map(|h| h.t), Some(15.0));
}

#[test]
fn warm_ui_only_with_prelink_does_not_reach_mesh_or_lit() {
    let m = feed(&[
        (0, "start"),
        (1, "store prefetch: finished planned=17 done=17 imported=17 prelinked=17 reused=0 missed=0 ms=50"),
        (2, "hot-pipeline|g|37|-|4|-|vertex:5fdfc8d9993a7b3b,pixel:a65d3d1c7388e353"),
        (3, "execute_indirect non-zero telemetry frame=50 window_s=10 total_draw=1/10 total_indexed=0/1"),
        (4, &fp(51, 500, 500)),
    ]);
    assert!(m.get("mesh_pipelines").is_none());
    assert!(m.get("lit").is_none());
}
