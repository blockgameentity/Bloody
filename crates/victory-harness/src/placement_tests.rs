use super::*;
use crate::placement_used::{Access, Table, Used};
use crate::placement_views::{Place, parse};
use crate::report_counters::Counters;

/// A real block of `w47-diag`'s dump: `CS_ComputeDerivedLightClusters`, the kernel gate `g14_real` times.
const FA26: &str = include_str!("placement_fixtures/fa264909.txt");
/// A real graphics block with tiled and pool+tiled views.
const TL: &str = include_str!("placement_fixtures/tl_draw.txt");
const FA26_KEY: &str = "compute:fa264909039d99a6(deferred_tiled:CS_ComputeDerivedLightClusters)";

fn used_table() -> Table {
    // What `victory shader-info --disasm` prints for it: SRV table0+0xe0, SRV table1+0x0, UAV table1+0x20.
    let u = |access, table, offset| Used { access, table, offset };
    let mut t = Table::new();
    t.insert(
        "fa264909039d99a6".into(),
        vec![("cs".into(), vec![u(Access::Read, 0, 56 * 4), u(Access::Read, 1, 0), u(Access::Write, 1, 8 * 4)])],
    );
    t
}

fn pipe(ms: f64) -> Pipe {
    Pipe { key: FA26_KEY.into(), label: FA26_KEY.into(), ms_frame: ms }
}

#[test]
fn a_real_block_parses_into_placed_views() {
    let d = parse(FA26);
    assert_eq!((d.instances.len(), d.blocks.len()), (1, 1));
    assert_eq!(d.instances[0].label, FA26_KEY);
    let b = &d.blocks[0];
    let at = |t: u32, o: u32| b.iter().find(|v| v.table == t && v.offset == o).unwrap();
    assert_eq!((at(0, 0xe0).place, at(0, 0xe0).bytes, at(0, 0xe0).stride), (Place::Host, 5_990_400, 4));
    assert_eq!(at(1, 0x20).bytes, 5_990_400);
    assert_eq!(at(0, 0x100).place, Place::Image);
    assert!(!at(1, 0x20).neighbor && at(1, 0x40).neighbor && at(1, 0x60).neighbor);
    assert_eq!(at(1, 0x60).place, Place::Unbound, "len=0 is unbound");
}

#[test]
fn tiled_wins_over_pool_and_the_graphics_label_is_one_instance() {
    let d = parse(TL);
    assert_eq!(d.instances.len(), 1);
    assert!(d.instances[0].label.starts_with("vertex:606e9beec814e224(VS_TiledLighting)+rect:+pixel:70b2acafa6820847"));
    let b = &d.blocks[0];
    let at = |o: u32| b.iter().find(|v| v.offset == o).unwrap().place;
    assert_eq!((at(0x0), at(0x60), at(0x1a0)), (Place::Host, Place::Tile, Place::Tile));
}

#[test]
fn repeated_blocks_count_as_dispatches_and_left_out_blocks_as_unresolved() {
    let text = "    [VIEWS] compute:aaaaaaaaaaaaaaaa(A) (block #1)\n\
      table0+0x0 slot 0: len=1000 stride=4 dev=0x1 full=1000 room=1000 host=0x10000 pool=false tiled=false\n\
      table0+0x20 slot 1: len=2000 stride=4 dev=0x2 full=2000 room=2000 host=0x20000 pool=false tiled=true\n\
    [VIEWS] compute:aaaaaaaaaaaaaaaa(A): same views as block #1\n\
    [VIEWS] compute:aaaaaaaaaaaaaaaa(A): same views as block #1\n\
    [VIEWS] compute:bbbbbbbbbbbbbbbb(B): left out (VICTORY_DUMP_VIEWS_BUDGET_KIB reached)\n\
    [VIEWS] compute:cccccccccccccccc(C): no root tables recorded for param None\n\
    [VIEWS] compute:aaaaaaaaaaaaaaaa(A): same views as block #9\n";
    let d = parse(text);
    assert_eq!(d.blocks.len(), 1);
    assert_eq!(d.instances.len(), 6);
    assert_eq!(d.instances.iter().filter(|i| i.block == Some(0)).count(), 3);
    assert_eq!(d.instances.iter().filter(|i| i.block.is_none()).count(), 3, "left out, no tables, unknown ordinal");
    let p = compute(
        &[Pipe { key: "compute:aaaaaaaaaaaaaaaa(A)".into(), label: "compute:aaaaaaaaaaaaaaaa(A)".into(), ms_frame: 100.0 }],
        &d,
        None,
        Model { read: 1.0, scatter: 5.0 },
        TOP,
    );
    let r = &p.rows[0];
    // No console table: the buffer views all count as read; 3 dispatches share the block.
    assert_eq!((r.dispatches, r.access_known, r.host, r.vram), (3, false, [3000, 0], [6000, 0]));
}

#[test]
fn reads_and_writes_come_from_the_console_program_and_cost_follows_the_model() {
    let d = parse(FA26);
    let m = Model { read: READ_MS_PER_MB, scatter: SCATTER_MS_PER_MB };
    let t = used_table();
    let p = compute(&[pipe(50.0)], &d, Some(&t), m, TOP);
    let r = &p.rows[0];
    assert!(r.access_known);
    assert_eq!(r.host, [5_990_400 + 48, 5_990_400]);
    assert_eq!(r.vram, [0, 0]);
    // The seven table0 views the program does not name (slots 0..6); neighbour slots are not counted.
    assert_eq!(r.unnamed, 14144 + 3072 + 4100 + 2044 + 2048 + 196_608 + 6144);
    // The g14 number: 12 MB of host views cost 3.9 ms.
    assert!((r.est_lo - 3.9).abs() < 0.01, "{}", r.est_lo);
    // A byte-scattered UAV bounds it from above: 6 MB read at 0.325 + 6 MB written at 4.57.
    assert!((r.est_hi - (5.99 * READ_MS_PER_MB + 5.99 * SCATTER_MS_PER_MB)).abs() < 0.2, "{}", r.est_hi);
    // The heaviest views, written first by size: the 6 MB UAV is a write.
    assert_eq!(r.top_views[0].bytes, 5_990_400);
    assert!(r.top_views.iter().any(|v| v.access == Some(Access::Write) && (v.table, v.offset) == (1, 0x20)));
    // A pipeline cannot recover more than it costs.
    let capped = compute(&[pipe(2.0)], &d, Some(&t), m, TOP);
    assert_eq!((capped.rows[0].est_lo, capped.rows[0].est_hi), (2.0, 2.0));
    let (hr, hw, lo, _, ms) = p.totals();
    assert_eq!((hr, hw, ms), (5_990_448, 5_990_400, 50.0));
    assert!((lo - 3.9).abs() < 0.01);
}

#[test]
fn views_in_vram_cost_nothing() {
    let text = "    [VIEWS] compute:fa264909039d99a6(X) (block #1)\n\
      table0+0xe0 slot 7: len=5990400 stride=4 dev=0x1 full=5990400 room=5990400 host=0x10000 pool=false tiled=true\n\
      table1+0x20 slot 1: len=5990400 stride=4 dev=0x2 full=5990400 room=5990400 host=0x20000 pool=true tiled=false\n";
    let p = compute(&[pipe(50.0)], &parse(text), Some(&used_table()), Model::from_env(), TOP);
    let r = &p.rows[0];
    assert_eq!((r.host, r.vram, r.est_lo, r.est_hi), ([0, 0], [5_990_400, 5_990_400], 0.0, 0.0));
}

#[test]
fn a_view_served_by_a_shadow_is_in_vram() {
    let dump = |shadow: &str| {
        let line = "table1+0x20 slot 1: len=5990400 stride=4 dev=0x2 full=5990400 room=5990400 host=0x20000 pool=false tiled=false";
        parse(&format!("    [VIEWS] compute:fa264909039d99a6(X) (block #1)\n      {line}{shadow}\n"))
    };
    assert_eq!(dump(" shadow=true").blocks[0][0].place, Place::Tile);
    assert_eq!(dump(" shadow=false SHORT").blocks[0][0].place, Place::Host);
    assert_eq!(dump("").blocks[0][0].place, Place::Host, "older dumps do not say");
}

#[test]
fn a_pipeline_without_a_block_is_reported_as_missing_not_zero() {
    let other = Pipe { key: "compute:dddddddddddddddd(D)".into(), label: "compute:dddddddddddddddd(D)".into(), ms_frame: 9.0 };
    let p = compute(&[pipe(50.0), other], &parse(FA26), Some(&used_table()), Model::from_env(), TOP);
    assert_eq!(p.rows.len(), 2);
    assert_eq!(p.rows[1].dispatches, 0);
    let text = p.lines().join("\n");
    assert!(text.contains("1 of the top pipelines have no [VIEWS] block"), "{text}");
    assert!(text.contains("recoverable by placement 3.9 .."), "{text}");
    assert!(text.contains("placement #1  fa264909 deferred_tiled:CS_ComputeDerivedLightClusters"), "{text}");
    assert!(text.contains("W table1+0x20 5.99 MB"), "{text}");
    let json: serde_json::Value = serde_json::from_str(&p.json()).unwrap();
    assert_eq!(json["rows"][0]["host_write_bytes"], 5_990_400);
    assert_eq!(json["host_read_bytes"], 5_990_448);
}

#[test]
fn an_empty_dump_says_how_to_get_views() {
    let p = compute(&[pipe(50.0)], &parse("nothing here\n"), None, Model::from_env(), TOP);
    assert!(p.lines().join("\n").contains("VICTORY_DUMP_VIEWS=top"));
}

#[test]
fn the_used_table_roundtrips_and_is_stamped() {
    let t = used_table();
    let text = crate::placement_used::render_cache(&t, (10, 20));
    assert_eq!(crate::placement_used::parse_cache(&text, Some((10, 20))).unwrap(), t);
    assert!(crate::placement_used::parse_cache(&text, Some((10, 21))).is_none(), "another archive");
    let got = crate::placement_used::lookup(&t, "compute", "fa264909039d99a6").unwrap();
    assert_eq!(got.len(), 3);
    assert!(crate::placement_used::lookup(&t, "compute", "0000000000000000").is_none());
    assert!(crate::placement_used::measure(b"not a container").is_empty());
}

#[test]
fn the_runtime_counters_become_per_frame_lines() {
    let f = |k: &str, v: u64| (k.to_owned(), v);
    let c = Counters {
        fields: vec![
            f("placement.frames", 4),
            f("placement.every", 16),
            f("placement.write.host.mixed_bytes", 40_000_000),
            f("placement.write.host.gpu_written_bytes", 8_000_000),
            f("placement.write.tile_bytes", 4_000_000),
            f("placement.read.host.not_promoted_bytes", 400_000_000),
            f("placement.read.pool_bytes", 40_000_000),
            f("placement.write.host.mixed_views", 9),
            f("placement.stamp.tile_stamps", 7),
            f("placement.stamp.host_stamps", 70),
            f("placement.np.read.pending_bytes", 300_000_000),
            f("placement.np.read.unasked_bytes", 100_000_000),
            f("placement.np.write.quiet_bytes", 20_000_000),
            f("placement.np.read.pending_views", 5),
            f("placement.skipped.read.host.banned_bytes", 80_000_000),
            f("placement.skipped.write.tile_bytes", 80_000_000),
        ],
    };
    let rt = Runtime::from_counters(&c).unwrap();
    assert_eq!(rt.frames, 4);
    let text = rt.lines().join("\n");
    assert!(text.contains("4 census frames (1 in 16)"), "{text}");
    assert!(text.contains("host (PCIe) read 100.0 MB, written 12.0 MB"), "{text}");
    assert!(text.contains("VRAM read 10.0 MB, written 1.0 MB"), "{text}");
    assert!(text.contains("host write per frame by reason: mixed 10.0 MB, gpu_written 2.0 MB"), "{text}");
    assert!(text.contains("host read per frame by reason: not_promoted 100.0 MB"), "{text}");
    assert!(text.contains("not_promoted read per frame by queue state (pending = waiting for the promoter): pending 75.0 MB, unasked 25.0 MB"), "{text}");
    assert!(text.contains("not_promoted write per frame by queue state (pending = waiting for the promoter): quiet 5.0 MB"), "{text}");
    assert!(!text.contains("VRAM read 110"), "np cells are not VRAM: {text}");
    assert!(text.contains("dropped by policy (the GPU never runs them; not in the figures above): host read 20.0 MB, written 0.0 MB"), "{text}");
    assert!(!text.contains("known size"), "a run from before the counter does not claim its totals are clean: {text}");
    let mut c = c;
    c.fields.push(f("placement.unsized.read.host_bytes", 360_000_000));
    c.fields.push(f("placement.unsized.write.host_bytes", 0));
    let text = Runtime::from_counters(&c).unwrap().lines().join("\n");
    assert!(text.contains("host (PCIe) read 100.0 MB, written 12.0 MB"), "the totals stay: {text}");
    assert!(text.contains("host bytes of known size: read 10.0 MB, written 12.0 MB"), "{text}");
    assert!(Runtime::from_counters(&Counters { fields: vec![f("placement.frames", 0)] }).is_none(), "no census frame, no line");
}

#[test]
fn the_dump_is_found_directly_or_under_at_dirs() {
    let dir = std::env::temp_dir().join(format!("placement-dump-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("at-60")).unwrap();
    std::fs::create_dir_all(dir.join("at-75")).unwrap();
    assert_eq!(fmt::dump_file(&dir), None);
    std::fs::write(dir.join("at-60/frame-dump.txt"), "a").unwrap();
    std::fs::write(dir.join("at-75/frame-dump.txt"), "b").unwrap();
    assert_eq!(fmt::dump_file(&dir), Some(dir.join("at-75/frame-dump.txt")));
    std::fs::write(dir.join("frame-dump.txt"), "c").unwrap();
    assert_eq!(fmt::dump_file(&dir), Some(dir.join("frame-dump.txt")));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The whole archive decoded (minutes, 1-2 GB): `cargo nextest run -p victory-harness --run-ignored all
/// real_archive`. Names the three slots `victory shader-info --disasm` printed for fa264909.
#[test]
#[ignore = "scans shaders.rpf"]
fn real_archive_names_the_slots_of_fa264909() {
    let rpf = std::path::PathBuf::from(std::env::var("VICTORY_RPF").unwrap_or_else(|_| {
        format!("{}/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/shaders.rpf", std::env::var("HOME").unwrap_or_default())
    }));
    if !rpf.exists() {
        return;
    }
    let t = crate::tax_native::scan_with(&rpf, crate::placement_used::measure).unwrap();
    eprintln!("decoded {} containers from {}", t.len(), rpf.display());
    eprintln!("decoded {} containers from {}", t.len(), rpf.display());
    let got = crate::placement_used::lookup(&t, "compute", "fa264909039d99a6").unwrap();
    for want in used_table()["fa264909039d99a6"][0].1.iter() {
        assert!(got.contains(want), "{want:?} in {got:?}");
    }
}
