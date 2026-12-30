use super::*;
use crate::pipeline::record::Recording;
use smallvec::smallvec;
use std::time::Instant;

fn rec(key: &str, shaders: &[(u8, u8)]) -> Recording {
    Recording {
        key: key.to_owned(),
        shaders: shaders
            .iter()
            .map(|&(stage, id)| (stage, [id; 32]))
            .collect(),
        state: None,
    }
}

#[test]
fn fast_switch_parses_1_on_true_and_defaults_off() {
    assert!(!enabled_from(None));
    assert!(!enabled_from(Some("")));
    assert!(!enabled_from(Some("0")));
    assert!(!enabled_from(Some("off")));
    assert!(!enabled_from(Some("false")));
    assert!(!enabled_from(Some("yes")));
    assert!(enabled_from(Some("1")));
    assert!(enabled_from(Some(" on ")));
    assert!(enabled_from(Some("TRUE")));
    assert!(enabled_from(Some("True")));

    assert_eq!(rt_max_bytes_from(None), 32 * 1024);
    assert_eq!(rt_max_bytes_from(Some("")), 32 * 1024);
    assert_eq!(rt_max_bytes_from(Some("bogus")), 32 * 1024);
    assert_eq!(rt_max_bytes_from(Some("0")), 0);
    assert_eq!(rt_max_bytes_from(Some(" 64 ")), 64 * 1024);
}

#[test]
fn hash16_buf_and_dxbc_magic_match_expected() {
    let mut h = [0u8; 32];
    h[..8].copy_from_slice(&[0xde, 0xad, 0xbe, 0xef, 0x01, 0x23, 0x45, 0x67]);
    let buf = hash16_buf(&h);
    assert_eq!(hash16_str(&buf), "deadbeef01234567");

    assert!(has_dxbc_magic(b"DXBC\x00\x00"));
    assert!(has_dxbc_magic(b"DXBC"));
    assert!(!has_dxbc_magic(b"DXB"));
    assert!(!has_dxbc_magic(b""));
    assert!(!has_dxbc_magic(b"\x00{{{"));
}

#[test]
fn priority_ordering_places_lighting_mesh_compute_before_secondary_and_rt() {
    let h_rt = hash16_str(&hash16_buf(&[1u8; 32])).to_owned();
    let h_sec = hash16_str(&hash16_buf(&[2u8; 32])).to_owned();
    let h_cs = hash16_str(&hash16_buf(&[3u8; 32])).to_owned();
    let h_gbuf = hash16_str(&hash16_buf(&[4u8; 32])).to_owned();
    let h_light = hash16_str(&hash16_buf(&[5u8; 32])).to_owned();

    let name_of = |h: &str| -> Option<&'static str> {
        if h == h_rt {
            Some("standard_uber:CS_RaytracingResolve")
        } else if h == h_sec {
            Some("ptfx_PS_Smoke")
        } else if h == h_cs {
            Some("InstanceCulling:CS_Prop_BatchNoCull")
        } else if h == h_gbuf {
            Some("PS_DeferredTextured")
        } else if h == h_light {
            Some("TL_PS_PBR_MATERIAL_STANDARD")
        } else {
            None
        }
    };

    let mut entries = vec![
        rec("rt", &[(5, 1)]),
        rec("sec", &[(1, 2)]),
        rec("cs", &[(5, 3)]),
        rec("gbuf", &[(1, 4)]),
        rec("mesh", &[(7, 9)]),
        rec("light", &[(1, 5)]),
    ];
    entries.sort_by_cached_key(|r| classify_recording(r, name_of));
    let keys: Vec<&str> = entries.iter().map(|r| r.key.as_str()).collect();
    assert_eq!(keys, vec!["light", "gbuf", "mesh", "cs", "sec", "rt"]);
}

#[test]
fn non_dxbc_persistence_and_cached_index_round_trip() {
    let dir = std::env::temp_dir().join(format!("victory-warm-fast-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("ab")).expect("mkdir");

    let mut bad = FxHashSet::default();
    bad.insert([0x11u8; 32]);
    bad.insert([0x22u8; 32]);
    save_non_dxbc(&dir, &bad);
    let loaded = load_non_dxbc(&dir);
    assert_eq!(loaded.len(), 2);
    assert!(loaded.contains(&[0x11u8; 32]));
    assert!(loaded.contains(&[0x22u8; 32]));
    assert!(!loaded.contains(&[0x33u8; 32]));

    std::fs::write(dir.join("ab/ab00000000000001.zst"), b"z").expect("write zst");
    let mut idx = CachedIndex::scan_dir(&dir).expect("scan dir");
    assert_eq!(idx.len(), 1);
    assert!(idx.contains(b"ab00000000000001"));
    assert!(!idx.contains(b"ab00000000000002"));
    idx.insert(*b"ab00000000000002");
    assert!(idx.contains(b"ab00000000000002"));

    // Packfile present -> `scan_dir` defers to in-memory `packfile::contains`.
    std::fs::write(dir.join("shaders.pack"), b"p").expect("write pack");
    assert!(CachedIndex::scan_dir(&dir).is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn read_valid_dxbc_rejects_non_dxbc_and_large_containers() {
    let dir = std::env::temp_dir().join(format!("victory-warm-dxbc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    let h_good = [0x01u8; 32];
    let h_bad = [0x02u8; 32];
    let h_big = [0x03u8; 32];
    let mut shaders = Vec::new();
    for (hash, blob) in [
        (h_good, b"DXBCgood".as_slice()),
        (h_bad, b"\x00{{{bad".as_slice()),
        (h_big, b"DXBC0123456789abcdef".as_slice()),
    ] {
        shaders.push(5u8);
        shaders.extend_from_slice(&hash);
        shaders.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        shaders.extend_from_slice(blob);
    }
    std::fs::write(dir.join(crate::pipeline::record::SHADERS), &shaders).expect("write shaders");
    let book = Book::open(&dir);
    let mut file = book.open_shaders();

    assert_eq!(read_valid_dxbc(&book, &mut file, &h_good, 16), Ok(Some(b"DXBCgood".to_vec())));
    assert_eq!(read_valid_dxbc(&book, &mut file, &h_bad, 16), Err(true));
    assert_eq!(read_valid_dxbc(&book, &mut file, &h_big, 16), Ok(None));
    assert_eq!(read_valid_dxbc(&book, &mut file, &[0x99u8; 32], 16), Err(false));

    // `should_skip_rt_large` never skips non-compute stages or when `rt_max == 0`.
    let hex_buf = hash16_buf(&h_good);
    let hex = hash16_str(&hex_buf);
    assert!(!should_skip_rt_large(1, hex, 128 * 1024, 32 * 1024));
    assert!(!should_skip_rt_large(5, hex, 128 * 1024, 0));
    assert!(!should_skip_rt_large(5, hex, 32 * 1024, 32 * 1024));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn microbench_warm_book_fast_vs_legacy_on_synthetic_book() {
    // Deterministic CPU micro-benchmark: 2,000 cached DXBCs, 600 non-DXBC blobs,
    // 1,800 duplicate refs across 4,400 records — mirrors known-pipelines.bin.
    let dir = std::env::temp_dir().join(format!("victory-warm-bench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let cache_dir = dir.join("cache");
    std::fs::create_dir_all(&cache_dir).expect("mkdir cache");

    let mut valid_hashes = Vec::with_capacity(2000);
    let mut bad_hashes = Vec::with_capacity(600);
    let mut shader_buf = Vec::new();
    for i in 0..2000u32 {
        let mut h = [0u8; 32];
        h[..4].copy_from_slice(&i.to_le_bytes());
        let hex = hash16_buf(&h);
        let prefix = std::str::from_utf8(&hex[..2]).unwrap();
        let sub = cache_dir.join(prefix);
        let _ = std::fs::create_dir_all(&sub);
        let fname = format!("{}.zst", hash16_str(&hex));
        std::fs::write(sub.join(fname), b"z").expect("seed cache");
        valid_hashes.push(h);
    }
    for i in 0..600u32 {
        let mut h = [0u8; 32];
        h[..4].copy_from_slice(&(10_000 + i).to_le_bytes());
        let blob = [0x7bu8; 64];
        shader_buf.push(5u8);
        shader_buf.extend_from_slice(&h);
        shader_buf.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        shader_buf.extend_from_slice(&blob);
        bad_hashes.push(h);
    }
    std::fs::write(dir.join(crate::pipeline::record::SHADERS), &shader_buf).expect("write shaders");

    let mut entries = Vec::with_capacity(4400);
    for i in 0..4400usize {
        let h = if i < 2000 {
            valid_hashes[i]
        } else if i < 2600 {
            bad_hashes[i - 2000]
        } else {
            valid_hashes[i % 2000]
        };
        entries.push(Recording {
            key: format!("{i:032x}"),
            shaders: smallvec![(5u8, h)],
            state: None,
        });
    }
    let book = Book::open(&dir);

    // Baseline: per-shader String hex + stat + read + magic-fail parse.
    let t0 = Instant::now();
    let mut seen = FxHashSet::default();
    let mut legacy_cached = 0usize;
    let mut legacy_bad = 0usize;
    let mut sf = book.open_shaders();
    for rec in &entries {
        for &(_, ref hash) in &rec.shaders {
            if !seen.insert(*hash) {
                continue;
            }
            let hex = super::super::hash16_hex(hash);
            let p = cache_dir.join(&hex[..2]).join(format!("{hex}.zst"));
            if p.exists() {
                legacy_cached += 1;
                continue;
            }
            if let Some(bytes) = sf.as_mut().and_then(|f| book.read_container(f, hash))
                && !has_dxbc_magic(&bytes)
            {
                legacy_bad += 1;
            }
        }
    }
    let legacy_us = t0.elapsed().as_micros();

    // Fast path (second boot: persisted non-DXBC set + CachedIndex + zero-alloc hash16_buf).
    let bad_set: FxHashSet<[u8; 32]> = bad_hashes.iter().copied().collect();
    save_non_dxbc(&dir, &bad_set);
    let t1 = Instant::now();
    let loaded_bad = load_non_dxbc(&dir);
    let cached_idx = CachedIndex::scan_dir(&cache_dir).expect("scan cache");
    let mut seen2 = FxHashSet::default();
    let mut fast_cached = 0usize;
    let mut fast_bad = 0usize;
    for rec in &entries {
        for &(_, ref hash) in &rec.shaders {
            if !seen2.insert(*hash) {
                continue;
            }
            if loaded_bad.contains(hash) {
                fast_bad += 1;
                continue;
            }
            let hex = hash16_buf(hash);
            if cached_idx.contains(&hex) {
                fast_cached += 1;
            }
        }
    }
    let fast_us = t1.elapsed().as_micros();

    assert_eq!((legacy_cached, legacy_bad), (2000, 600));
    assert_eq!((fast_cached, fast_bad), (2000, 600));
    eprintln!(
        "warm_book microbench (4400 recs, 2000 cached, 600 non-DXBC): legacy={legacy_us} us, fast={fast_us} us ({:.2}x)",
        legacy_us as f64 / fast_us.max(1) as f64
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stage_cached_index_hits_per_stage_dirs_when_default_dir_is_empty() {
    use super::super::v3::{StageCachedIndex, stage_from_name, stage_from_record_id};
    use victory_spirv_emit::Stage;

    let base = std::env::temp_dir().join(format!("victory-warm-stage-idx-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let empty_default = base.join("default-empty");
    let vs_dir = base.join("vs-mesh");
    let ps_dir = base.join("ps");
    let cs_dir = base.join("cs");
    for d in [&empty_default, &vs_dir, &ps_dir, &cs_dir] {
        std::fs::create_dir_all(d).expect("mkdir");
    }

    let seed = |dir: &Path, hex: &str| {
        let sub = dir.join(&hex[..2]);
        std::fs::create_dir_all(&sub).expect("mkdir prefix");
        std::fs::write(sub.join(format!("{hex}.zst")), b"z").expect("write zst");
    };
    seed(&vs_dir, "1111111111111111");
    seed(&ps_dir, "2222222222222222");
    seed(&cs_dir, "3333333333333333");

    // Vertex and Mesh share `vs_dir` -> deduplicated to 3 unique directory scans.
    let idx = StageCachedIndex::from_dirs(
        [
            Some(vs_dir.clone()),
            Some(ps_dir.clone()),
            Some(cs_dir.clone()),
            Some(vs_dir.clone()),
        ],
        Some(&empty_default),
    )
    .expect("stage index");
    assert_eq!(idx.unique_dir_count(), 3);

    // Every stage hits its own directory even though `empty_default` has 0 files.
    assert!(idx.contains_stage(Stage::Vertex, b"1111111111111111"));
    assert!(idx.contains_stage(Stage::Mesh, b"1111111111111111"));
    assert!(idx.contains_stage(Stage::Pixel, b"2222222222222222"));
    assert!(idx.contains_stage(Stage::Compute, b"3333333333333333"));
    assert!(!idx.contains_stage(Stage::Pixel, b"3333333333333333"));
    assert!(idx.contains_record_stage(0, b"1111111111111111"));
    assert!(idx.contains_record_stage(1, b"2222222222222222"));
    assert!(idx.contains_record_stage(5, b"3333333333333333"));
    assert!(idx.contains_record_stage(7, b"1111111111111111"));
    assert!(idx.contains_stage_name("vertex", "1111111111111111"));
    assert!(idx.contains_stage_name("pixel", "2222222222222222"));
    assert!(idx.contains_stage_name("compute", "3333333333333333"));
    assert!(idx.contains_stage_name("mesh", "1111111111111111"));
    assert!(!idx.contains_stage_name("pixel", "short"));

    assert_eq!(stage_from_record_id(0), Stage::Vertex);
    assert_eq!(stage_from_record_id(1), Stage::Pixel);
    assert_eq!(stage_from_record_id(4), Stage::Mesh);
    assert_eq!(stage_from_record_id(5), Stage::Compute);
    assert_eq!(stage_from_record_id(7), Stage::Mesh);
    assert_eq!(stage_from_name("geometry"), Stage::Mesh);

    let _ = std::fs::remove_dir_all(&base);
}
