use super::*;
use victory_shaders::fast_cache::{CachedSpirv, encode_zstd};

/// main with one loop holding two calls to a `DontInline` guard helper.
fn module() -> Vec<u8> {
    let mut m = vec![0x0723_0203u32, 0x0001_0600, 0, 100, 0];
    let mut op = |code: u32, operands: &[u32]| {
        m.push(((operands.len() as u32 + 1) << 16) | code);
        m.extend_from_slice(operands);
    };
    op(15, &[5, 2, 0x6e69_616d, 0]);
    op(5, &[3, u32::from_le_bytes(*b"guar"), u32::from_le_bytes(*b"ded_"), u32::from_le_bytes(*b"load"), u32::from_le_bytes(*b"_1\0\0")]);
    op(54, &[20, 3, 2, 21]);
    op(248, &[30]);
    op(253, &[]);
    op(56, &[]);
    op(54, &[20, 2, 0, 21]);
    op(248, &[9]);
    op(249, &[10]);
    op(248, &[10]);
    op(246, &[12, 11, 0]);
    op(57, &[20, 40, 3]);
    op(57, &[20, 41, 3]);
    op(249, &[11]);
    op(248, &[11]);
    op(249, &[10]);
    op(248, &[12]);
    op(253, &[]);
    op(56, &[]);
    m.iter().flat_map(|w| w.to_le_bytes()).collect()
}

struct Fixture {
    root: PathBuf,
    facts: LogFacts,
    rpf: PathBuf,
}

fn fixture(tag: &str) -> Fixture {
    let root = std::env::temp_dir().join(format!("tax-{tag}-{}", std::process::id()));
    let spirv = root.join("spirv-aaaaaaaaaaaaaaaa-w32");
    std::fs::create_dir_all(spirv.join("34")).unwrap();
    let entry = CachedSpirv {
        spirv: module(),
        vertex_inputs: Vec::new(),
        vertex_outputs: Vec::new(),
        mesh_pull: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
    };
    std::fs::write(spirv.join("34/3476ab1802095759.zst"), encode_zstd(&entry).unwrap()).unwrap();
    let rpf = root.join("shaders.rpf");
    std::fs::write(&rpf, b"archive").unwrap();
    let mut t = crate::tax_native::Table::new();
    t.insert("3476ab1802095759".into(), vec![("cs".into(), 400, 5)]);
    let cache = crate::tax_native::cache_file(&root);
    std::fs::create_dir_all(cache.parent().unwrap()).unwrap();
    std::fs::write(&cache, crate::tax_native::render_cache(&t, crate::tax_native::stamp(&rpf).unwrap())).unwrap();
    let mut facts = LogFacts { spirv_dir: Some(spirv), ..LogFacts::default() };
    facts.sass.insert("3476ab1802095759".into(), Sass { regs: 96, spill: 0, bytes: 43008, insts: None });
    Fixture { root, facts, rpf }
}

fn pipes() -> Vec<Pipe> {
    vec![
        Pipe { key: "(no pipeline bound)".into(), label: "(no pipeline bound)".into(), ms_frame: 50.0 },
        Pipe {
            key: "compute:3476ab1802095759".into(),
            label: "compute:3476ab1802095759(smh_sim_1:CS_SolvePerSplineConstraint)".into(),
            ms_frame: 37.736,
        },
        Pipe {
            key: "mesh:0eef6c957b18b114+pixel:7638ef47ca974229".into(),
            label: "mesh:0eef6c957b18b114(MSNC_VS_BakeDecorations)+pixel:7638ef47ca974229(PS_BakeDecorations_0000)".into(),
            ms_frame: 33.6,
        },
    ]
}

#[test]
fn joins_native_spirv_sass_and_the_frame_cost() {
    let f = fixture("join");
    let tax = compute(&pipes(), &f.facts, Some(&f.root), Some(&f.rpf), TOP);
    assert_eq!(tax.rows.len(), 2, "the row with no shader is skipped");
    let r = &tax.rows[0];
    assert_eq!(r.native, Some((5, 400)));
    let s = r.spirv.as_ref().unwrap();
    // helper: return; main: branch, 2 calls, branch, branch, return.
    assert_eq!((s.insts, s.loop_calls, s.loop_dont_inline, s.guard), (7, 2, 2, 2), "{s:?}");
    assert!((r.ratio().unwrap() - 1.4).abs() < 1e-9);
    let text = tax.lines().join("\n");
    assert!(
        text.contains("tax  #1  3476ab18 smh_sim_1:CS_SolvePerSplineConstraint  native 5 | spirv 7 (1.4x) | loop calls 2 (2 DontInline) | sass 96 regs 0 spill 42 KB | 37.7 ms/frame"),
        "{text}"
    );
    assert!(text.contains("tax  #2  0eef6c95+7638ef47 MSNC_VS_BakeDecorations+PS_BakeDecorations_0000  native ? | spirv ? (?)"), "{text}");
    assert!(text.contains("missing native 0eef6c95, spirv 0eef6c95, native 7638ef47, spirv 7638ef47"), "{text}");
    assert!(text.starts_with("tax           top 2 GPU pipelines, console RDNA2 vs our SPIR-V: native 5 | spirv 7 (1.4x) | loop calls max 2 | 71.3 ms/frame"), "{text}");
    let v: Value = serde_json::from_str(&tax.json()).unwrap();
    assert_eq!(v["rows"][0]["spirv_insts"], 7);
    assert_eq!(v["rows"][1]["native_insts"], Value::Null);
    std::fs::remove_dir_all(&f.root).ok();
}

#[test]
fn vs_compares_the_pipelines_both_measured() {
    let f = fixture("vs");
    let now = compute(&pipes(), &f.facts, Some(&f.root), Some(&f.rpf), TOP);
    let mut before: Value = serde_json::from_str(&format!("{{\"tax\":{}}}", now.json())).unwrap();
    before["tax"]["rows"][0]["spirv_insts"] = 18.into();
    before["tax"]["rows"][0]["loop_calls"] = 5.into();
    let line = vs_line(&before, &now).unwrap();
    assert_eq!(line, "delta tax    : spirv/native 3.60x -> 1.40x | loop calls 5 -> 2 (shared pipelines) | 3476ab18 spirv 18 -> 7 loop 5 -> 2");
    assert!(vs_line(&serde_json::json!({}), &now).is_none());
    std::fs::remove_dir_all(&f.root).ok();
}

#[test]
fn no_archive_is_a_note_not_a_failure() {
    let f = fixture("norpf");
    let tax = compute(&pipes(), &f.facts, Some(&f.root), None, 1);
    assert_eq!(tax.rows.len(), 1);
    assert!(tax.rows[0].native.is_none() && tax.rows[0].spirv.is_some());
    assert!(tax.lines().join("\n").contains("native sizes left out"));
    let empty = compute(&[], &f.facts, None, None, TOP);
    assert!(empty.lines()[0].contains("no pipeline with a shader"));
    std::fs::remove_dir_all(&f.root).ok();
}

#[test]
fn reads_the_perf_table_of_a_report() {
    let root: Value = serde_json::json!({"perf": {"pipelines": [{"key": "compute:aa", "label": "compute:aa(X)", "ms_frame": 1.5}]}});
    let p = pipes_from_json(&root);
    assert_eq!(p, vec![Pipe { key: "compute:aa".into(), label: "compute:aa(X)".into(), ms_frame: 1.5 }]);
}

/// `TAX_SPV_DIR=<dir>`: the static cost of every `<hash>.spv` there (e.g. `archdiff`'s
/// `ARCHDIFF_DUMP`), one line each and the totals: how an emitter change moves the `tax`
/// columns without a run (`cargo nextest run -p victory-harness spv_dir_cost --no-capture`).
#[test]
fn spv_dir_cost() {
    let Some(dir) = std::env::var_os("TAX_SPV_DIR") else { return };
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).collect();
    files.retain(|p| p.extension().is_some_and(|e| e == "spv"));
    files.sort();
    let mut total = crate::tax_spirv::SpirvCost::default();
    for p in &files {
        let Some(c) = std::fs::read(p).ok().as_deref().and_then(crate::tax_spirv::words).as_deref().and_then(crate::tax_spirv::analyse) else {
            continue;
        };
        println!(
            "{} insts {} calls {} (guard {} resolve {}) loop calls {} ({} DontInline) loop insts {}",
            p.file_stem().unwrap_or_default().to_string_lossy(),
            c.insts,
            c.calls,
            c.guard,
            c.resolve,
            c.loop_calls,
            c.loop_dont_inline,
            c.loop_insts
        );
        total.insts += c.insts;
        total.calls += c.calls;
        total.guard += c.guard;
        total.resolve += c.resolve;
        total.loop_calls += c.loop_calls;
    }
    println!(
        "total {} modules: insts {} calls {} (guard {} resolve {}) hottest-loop calls {}",
        files.len(),
        total.insts,
        total.calls,
        total.guard,
        total.resolve,
        total.loop_calls
    );
}

#[test]
fn top_ten_use_frame_time_and_keep_partial_driver_stats() {
    let pipes: Vec<_> = (1..=12).map(|i| {
        let key = format!("compute:{i:016x}");
        Pipe { label: key.clone(), key, ms_frame: i as f64 }
    }).collect();
    let facts = LogFacts::read(r#"shader stats pipeline="compute:000000000000000c(test)" executable=CS stats=Register Count=128, Local Memory Size=64 exec_index=0 subgroup=32"#);
    let tax = compute(&pipes, &facts, None, None, TOP);
    assert_eq!(tax.rows.len(), 10);
    assert_eq!(tax.rows[0].ms_frame, 12.0);
    assert_eq!(tax.rows[9].ms_frame, 3.0);
    let json: Value = serde_json::from_str(&tax.json()).unwrap();
    let peak = &json["rows"][0]["executable_peaks"][0];
    assert_eq!(peak["regs"], 128);
    assert_eq!(peak["local_bytes"], 64);
    assert_eq!(peak["binary_bytes"], Value::Null);
    assert!(tax.lines().join("\n").contains("check spills vs stack"));
}

#[test]
fn a_sass_stats_file_beside_the_log_fills_the_sass_cell_with_instructions() {
    use victory_vulkan::shader_stats::table::{Row, render_tsv};
    let mut f = fixture("sassfile");
    f.facts.sass.clear();
    let row = Row {
        pipeline: "3476ab1802095759".into(),
        kind: "compute".into(),
        executable: "CS".into(),
        index: Some(0),
        stages: "COMPUTE".into(),
        subgroup: Some(32),
        counters: victory_vulkan::shader_stats::Counters { regs: Some(96), binary: Some(43008), local: Some(0), ..Default::default() },
        status: "ok".into(),
        ..Row::default()
    }
    .with_instruction_estimate();
    std::fs::write(f.root.join("sass-stats.tsv"), render_tsv(&[row])).unwrap();
    f.facts.merge_sass_dir(&f.root);
    let tax = compute(&pipes(), &f.facts, Some(&f.root), Some(&f.rpf), TOP);
    let text = tax.lines().join("\n");
    assert!(text.contains("sass 2688 insts (537.6x native) 96 regs 0 spill 42 KB | 37.7 ms/frame"), "{text}");
    assert!(text.contains("executable stats 1/2 pipelines"), "{text}");
    let v: Value = serde_json::from_str(&tax.json()).unwrap();
    assert_eq!(v["rows"][0]["sass_insts"], 2688);
    assert_eq!(v["rows"][0]["executable_peaks"][0]["regs"], 96);
    std::fs::remove_dir_all(&f.root).ok();
}

#[test]
fn resolves_w9_stage_cache_spirv_dirs() {
    let root = std::env::temp_dir().join(format!("tax-stage-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let empty_combined = root.join("spirv-787aec4435ba5ea2-w32-fc788-sf7f-il-peb8c3349b5e852f8");
    let final_stage = root.join("spirv-43320fc42fd4ffbd-w32-fc788-sf7f-il-pef5839e1921dcbf1");
    let base_stage = root.join("spirv-base-0b47cc022af570b6-db23095eb7702df4-w32-fc788-sf7f-il");
    let explicit_stage = root.join("spirv-stage-compute-w32-fc788-sf7f-il");
    let wrong_wave = root.join("spirv-9999999999999999-fc788-sf7f-il-pef5839e1921dcbf1");
    for d in [&empty_combined, &final_stage, &base_stage, &explicit_stage, &wrong_wave] {
        std::fs::create_dir_all(d).unwrap();
    }
    let entry = CachedSpirv {
        spirv: module(),
        vertex_inputs: Vec::new(),
        vertex_outputs: Vec::new(),
        mesh_pull: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
    };
    let bytes = encode_zstd(&entry).unwrap();
    let h_final = "eed314cee7b7ecba";
    let h_base = "1122334455667788";
    let h_stage = "aabbccddeeff0011";
    let h_wrong = "deadbeef00001111";
    for (d, h) in [
        (&final_stage, h_final),
        (&base_stage, h_final),
        (&base_stage, h_base),
        (&explicit_stage, h_stage),
        (&wrong_wave, h_wrong),
    ] {
        std::fs::create_dir_all(d.join(&h[..2])).unwrap();
        std::fs::write(d.join(&h[..2]).join(format!("{h}.zst")), &bytes).unwrap();
    }
    let facts = LogFacts {
        spirv_dir: Some(empty_combined),
        wave: Some(32),
        ..LogFacts::default()
    };
    // Prefers final per-stage dir over base dir when both hold the hash.
    let p_final = crate::tax_find::spirv_file(&facts, &root, h_final).unwrap();
    assert!(p_final.starts_with(&final_stage), "{p_final:?}");
    // Falls back to spirv-base-* when final stage dir does not hold the hash.
    let p_base = crate::tax_find::spirv_file(&facts, &root, h_base).unwrap();
    assert!(p_base.starts_with(&base_stage), "{p_base:?}");
    // Also resolves explicit spirv-stage-* folders.
    let p_stage = crate::tax_find::spirv_file(&facts, &root, h_stage).unwrap();
    assert!(p_stage.starts_with(&explicit_stage), "{p_stage:?}");
    // Rejects mismatched wave/form suffix.
    assert!(crate::tax_find::spirv_file(&facts, &root, h_wrong).is_none());
    // End-to-end tax::compute resolves and updates source to the stage dir.
    let pipes = vec![Pipe {
        key: format!("compute:{h_final}"),
        label: format!("compute:{h_final}(CS_Test)"),
        ms_frame: 1.0,
    }];
    let tax = compute(&pipes, &facts, Some(&root), None, TOP);
    assert!(tax.rows[0].spirv.is_some());
    assert!(!tax.rows[0].missing.iter().any(|m| m.starts_with("spirv")), "{:?}", tax.rows[0].missing);
    assert!(tax.source.contains("spirv-43320fc42fd4ffbd-"), "{}", tax.source);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn real_cache_resolves_eed314ce_from_stage_cache() {
    if std::env::var_os("TAX_CHECK_REAL_CACHE").is_none() {
        return;
    }
    let cache = Path::new("/home/desu/.cache/victory/cache");
    let facts = LogFacts {
        spirv_dir: Some(cache.join("spirv-787aec4435ba5ea2-w32-fc788-sf7f-il-peb8c3349b5e852f8")),
        wave: Some(32),
        ..LogFacts::default()
    };
    let found = crate::tax_find::spirv_file(&facts, cache, "eed314cee7b7ecba")
        .expect("should resolve eed314cee7b7ecba from stage cache");
    let cost = crate::tax_find::spirv_cost(&found).expect("valid cached spirv");
    println!("REAL_CACHE_RESOLVED={} insts={} bytes={}", found.display(), cost.insts, cost.bytes);
    assert!(cost.insts > 0);
}
