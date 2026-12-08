use super::*;

const PASSES_MD: &str = "# Offscreen Pass Targets (frame 6859)\n\n\
| #N | addr | WxH | format | shaders | non-zero % | min/max luma | NaN / Inf / neg | PNG |\n\
|---:|---|---|---|---|---:|---|---|---|\n\
| #4 | `0x20006ed8800` | 1024x1024 | `R8G8B8A8_UNORM` | vertex:5f(VVertexCxformEAlpha)+pixel:a6 | 100.00% | 0.566..0.566 | 0 / 0 / - | `pass-4.png` |\n\
| #5 | `0x20062599800` | 128x128 | `R16G16B16A16_SFLOAT` | vertex:3f(vs_fullscreen_quad)+pixel:b2 | 0.00% | 0.000..0.000 | 0 / 0 / 0 | `pass-5.png` |\n\
| #6 | `0x2006259e800` | 2560x1440 | `R8G8B8A8_SRGB` | mesh:be(MS_VS_TransformD)+pixel:9e | 0.00% | 0.000..0.000 | 0 / 0 / - | `pass-6.png` |\n\
| #28 | `0x200204d0800` | 2560x1440 | `R16G16B16A16_SFLOAT` | vertex:60(VS_TiledLighting)+pixel:00 | 0.00% | 0.000..0.000 | 0 / 0 / 0 | `pass-28.png` |\n\
| #40 | `0x200204d0800` | 64x64 | `R8G8B8A8_UNORM` | vertex:11+pixel:22 | 0.004% | 0..0 | 0 / 0 / - | `pass-40.png` |\n";

const DUMP: &str = "frame=6859 shown=0x20001cd0800 passes=78 draws=5939 dispatches=4179\n\
pass #4: target=0x20006ed8800 1024x1024 fmts=[37] depth=None draws=11\n\
  order: a65dx1\n\
  11x draw(6x1) param=+1 rc4=[0x596b755a,0x2e7efd0] vertex:5f+pixel:a6 topo=17 state=dynamic\n\
pass #5: target=0x20062599800 128x128 fmts=[97] depth=None draws=1\n\
  order: nonex1\n\
  1x draw(6x1) param=+2 rc4=[0x5,0x6] pipe:0x0\n\
pass #6: target=0x2006259e800 2560x1440 fmts=[43] depth=Some(130) draws=206\n\
  order: ?x103 nonex59\n\
  59x draw_mesh_indirect(1x1) param=+31484928 rc4=[0x10050893,0x34cafd0] pipe:0x0\n\
  100x draw_mesh_indirect(1x1) param=+29597696 rc4=[0x0,0x3252710] mesh:fd(MS_VS_Transform) topo=4 state=dynamic\n\
  47x draw_mesh(3x1) param=+3 rc4=[0x1003d493,0x308ea00] mesh:aa(MS) topo=4 state=dynamic\n\
pass #28: target=0x200204d0800 2560x1440 fmts=[97, 98] depth=None draws=180\n\
  order: nonex180\n\
  180x draw_indirect(1x1) param=+9 rc4=[0x1,0x2] pipe:0x0\n\
pass #40: target=0x1 64x64 fmts=[37] depth=None draws=3\n\
  3x draw(6x1) param=+9 rc4=[0x1,0x2] vertex:11+pixel:22 topo=17 state=dynamic\n";

fn context() -> Context {
    Context {
        refused: 15,
        queued_graphics: 0,
        queued_giant: 332,
        uncompiled_compute: vec!["8a807bf7cf216f60".into(), "9c6a0916b376a83f".into()],
        mesh: Some((1064, 10742)),
        indexed: Some((0, 156)),
        draw: Some((0, 526)),
    }
}

fn triage() -> ZeroPassTriage {
    let (frame, rows) = parse_passes_md(PASSES_MD);
    let (dump_frame, dump) = parse_frame_dump(DUMP);
    ZeroPassTriage::build(frame, dump_frame, rows, Some(&dump), &context())
}

#[test]
fn passes_md_rows_and_frame_are_parsed() {
    let (frame, rows) = parse_passes_md(PASSES_MD);
    assert_eq!(frame, Some(6859));
    assert_eq!(rows.len(), 5);
    assert_eq!(rows[2].idx, 6);
    assert_eq!(rows[2].size, "2560x1440");
    assert_eq!(rows[1].format, "R16G16B16A16_SFLOAT");
    assert!((rows[0].nonzero_pct - 100.0).abs() < f64::EPSILON);
}

#[test]
fn frame_dump_counts_null_indirect_and_rc4_draws_per_pass() {
    let (frame, dump) = parse_frame_dump(DUMP);
    assert_eq!(frame, Some(6859));
    let p6 = &dump[&6];
    assert_eq!((p6.draws, p6.null_draws, p6.mesh_indirect, p6.rc4_zero), (206, 59, 159, 100));
    assert_eq!(dump[&28].plain_indirect, 180);
    assert_eq!(dump[&28].null_draws, 180);
    assert_eq!(dump[&4].null_draws, 0);
}

#[test]
fn only_all_zero_passes_are_explained() {
    let t = triage();
    let idx: Vec<usize> = t.findings.iter().map(|f| f.row.idx).collect();
    // #40 at 0.004% rounds to 0.00% in passes.md, so it counts as zero too.
    assert_eq!(idx, vec![5, 6, 28, 40]);
    assert_eq!(t.passes, 5);
}

#[test]
fn pipe_0x0_pass_names_queued_lanes_and_refusals() {
    let t = triage();
    let p5 = &t.findings[0].reasons;
    assert_eq!(p5[0], "all 1 draws are pipe:0x0 (no host pipeline bound)");
    assert!(p5.iter().any(|r| r.contains("332 graphics pipelines still queued (G=0 GiantG=332)")));
    assert!(p5.iter().any(|r| r.contains("15 pipelines refused")));
}

#[test]
fn mesh_indirect_pass_reports_args_rc4_and_uncompiled_compute() {
    let t = triage();
    let p6 = &t.findings[1].reasons;
    assert!(p6[0].starts_with("59/206 draws are pipe:0x0"), "{p6:?}");
    assert!(p6.iter().any(|r| r.contains("159 draw_mesh_indirect: args 1064/10742 non-zero")));
    assert!(p6.iter().any(|r| r.contains("100 of 206 draws have rc4[0]=0x0")));
    assert!(p6.iter().any(|r| r.contains("2 compute pipelines still compiling at exit: 8a807bf7cf216f60,9c6a0916b376a83f")));
}

#[test]
fn zero_indirect_args_and_tiled_lighting_are_flagged() {
    let t = triage();
    let p28 = &t.findings[2].reasons;
    assert!(p28.iter().any(|r| r.contains("180 draw_indirect: args all zero (0/526 non-zero)")));
    assert!(p28.iter().any(|r| r.contains("compute pipelines still compiling")));
}

#[test]
fn a_fully_bound_pass_with_no_pixels_points_at_state() {
    let t = triage();
    let p40 = &t.findings[3].reasons;
    assert_eq!(p40.len(), 1);
    assert!(p40[0].contains("3 bound draws drew nothing"));
}

#[test]
fn without_a_dump_the_reason_says_how_to_get_one() {
    let (frame, rows) = parse_passes_md(PASSES_MD);
    let t = ZeroPassTriage::build(frame, None, rows, None, &Context::default());
    assert!(t.findings[0].reasons[0].contains("--frame-dump"));
    let (_, dump) = parse_frame_dump("frame=1 passes=0 draws=0 dispatches=0\n");
    let (frame, rows) = parse_passes_md(PASSES_MD);
    let t = ZeroPassTriage::build(frame, Some(1), rows, Some(&dump), &Context::default());
    assert!(t.findings[0].reasons[0].starts_with("absent from frame-dump.txt"));
}

#[test]
fn mostly_zero_indirect_args_are_called_out() {
    let row = PassRow { idx: 1, size: "1x1".into(), format: "F".into(), shaders: String::new(), nonzero_pct: 0.0 };
    let d = DumpPass { draws: 4, mesh_indirect: 4, ..Default::default() };
    let ctx = Context { mesh: Some((3, 1000)), ..Default::default() };
    assert!(explain(&row, Some(&d), true, &ctx)[0].contains("args mostly zero (3/1000 non-zero)"));
}

#[test]
fn lines_and_json_cover_every_finding() {
    let t = triage();
    let lines = t.lines();
    assert_eq!(
        lines[0],
        "zero-pass triage 4 of 5 passes at 0.00% (passes.md frame 6859, frame-dump frame 6859)"
    );
    assert!(lines[1].starts_with("  #5 128x128 R16G16B16A16_SFLOAT: all 1 draws are pipe:0x0"));
    let json = t.json();
    assert!(json.starts_with("{\"passes\":5,\"zero\":4,\"frame\":6859,\"dump_frame\":6859,\"findings\":["));
    assert!(json.contains("\"pass\":6,\"size\":\"2560x1440\""));
    assert!(json.contains("\"null_draws\":59,\"indirect_draws\":159"));
}

#[test]
fn load_reads_files_and_the_last_indirect_telemetry_line() {
    let dir = std::env::temp_dir().join(format!("victory-zeropass-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("passes.md"), PASSES_MD).unwrap();
    std::fs::write(dir.join("frame-dump.txt"), DUMP).unwrap();
    let log = dir.join("run.log");
    std::fs::write(
        &log,
        "INFO x: execute_indirect non-zero telemetry frame=1 total_mesh=1/10 total_indexed=0/5 total_dispatch=1/2 total_draw=0/9\n\
         INFO x: other\n\
         INFO x: execute_indirect non-zero telemetry frame=2 total_mesh=7/70 total_indexed=0/5 total_dispatch=1/2 total_draw=0/9\n",
    )
    .unwrap();
    let got = ZeroPassTriage::load(&dir, Some(&log), None, None).unwrap();
    assert_eq!(got.findings.len(), 4);
    assert!(got.findings[1].reasons.iter().any(|r| r.contains("args 7/70 non-zero")));
    assert!(ZeroPassTriage::load(&dir.join("missing"), None, None, None).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}
