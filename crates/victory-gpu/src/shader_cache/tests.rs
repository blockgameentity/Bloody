//! The shader cache's tests: entries, the key's switches, and what a
//! damaged entry does. Split out of `shader_cache.rs` for the line cap.

use super::*;

fn shader() -> HostShader {
    HostShader {
        stage: HwStage::Ps,
        spirv: 0x0723_0203u32.to_le_bytes().to_vec(),
        user_data: vec![UserData {
            index: 8,
            slot: 1,
            root: RootType::Table,
            dword: 0,
        }],
        samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
        static_samplers: vec![StaticSampler::from_words([
            0x400,
            0xc0_0000,
            0x18f0_0000,
            0,
        ])],
        root_cbvs: vec![2],
        root_srvs: vec![0, 3],
        root_uavs: vec![1],
        root_indexed_views: vec![RootIndexedView {
            table_slot: 1,
            constant_slot: 2,
            constant_dword: 3,
            byte_offset: 32,
            shift: 5,
        }],
    }
}

#[test]
fn translations_come_back_from_the_cache() {
    let dir = tempfile::tempdir().unwrap();
    let cache = Cache::open(dir.path()).unwrap();
    let build = [7u8; 16];
    let container = b"a console container".as_slice();
    let runs = AtomicU64::new(0);
    let translate = |_: &[u8]| {
        runs.fetch_add(1, Ordering::Relaxed);
        Ok(shader())
    };
    assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
    assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
    assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

    // Another build translates again.
    assert_eq!(cached(&cache, &[8; 16], container, translate), Ok(shader()));
    assert_eq!(runs.load(Ordering::Relaxed), 2);

    // A damaged entry is a miss, translated and stored again.
    for e in walk(dir.path()) {
        std::fs::write(e, b"VSH1 broken").unwrap();
    }
    assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
    assert_eq!(runs.load(Ordering::Relaxed), 3);
    assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
    assert_eq!(runs.load(Ordering::Relaxed), 3);

    // Failures are not stored.
    let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
    assert!(cached(&cache, &build, b"other", fail).is_err());
}

fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        if e.path().is_dir() {
            files.extend(walk(&e.path()));
        } else {
            files.push(e.path());
        }
    }
    files
}

#[test]
fn entries_round_trip_and_reject_damage() {
    let bytes = encode(&shader());
    assert_eq!(decode(&bytes), Some(shader()));
    assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
    assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
    assert_eq!(decode(b"VSH0"), None);
}

/// Toggling `VICTORY_BVH_NO_HIT`, `VICTORY_BVH_BUILDER` or
/// `VICTORY_BVH_RAY_QUERY` separates the shader cache key so no-hit and
/// ray-query translations never collide with full BVH traversal
/// translations, nor with each other.
#[test]
fn bvh_no_hit_changes_the_shader_cache_key() {
    const CHILD: &str = "VICTORY_CACHE_BVH_NO_HIT_KEY_CHILD";
    if std::env::var_os(CHILD).is_some() {
        println!("\nbvh-cache-key={}", victory_core::hash::Hash::from_bytes(build()));
        return;
    }
    let key = |no_hit: Option<&str>, builder: Option<&str>, ray_query: Option<&str>| {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([
            "bvh_no_hit_changes_the_shader_cache_key",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .env_remove("VICTORY_BVH_NO_HIT")
        .env_remove("VICTORY_BVH_BUILDER")
        .env_remove("VICTORY_BVH_RAY_QUERY");
        if let Some(v) = no_hit {
            cmd.env("VICTORY_BVH_NO_HIT", v);
        }
        if let Some(v) = builder {
            cmd.env("VICTORY_BVH_BUILDER", v);
        }
        if let Some(v) = ray_query {
            cmd.env("VICTORY_BVH_RAY_QUERY", v);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .find_map(|line| line.split_once("bvh-cache-key=").map(|(_, k)| k.to_owned()))
            .expect("child printed its cache key")
    };
    let default_key = key(None, None, None);
    let disabled = key(Some("0"), None, None);
    let builder_on = key(None, Some("1"), None);
    let builder_overrides_no_hit = key(Some("1"), Some("1"), None);
    let opt_in_on = key(Some("1"), None, None);
    let opt_in_builder_off = key(Some("1"), Some("0"), None);
    assert_eq!(default_key, disabled, "default is off and matches VICTORY_BVH_NO_HIT=0");
    assert_eq!(default_key, builder_on, "default shares key with VICTORY_BVH_BUILDER=1");
    assert_eq!(
        default_key, builder_overrides_no_hit,
        "VICTORY_BVH_BUILDER=1 disables VICTORY_BVH_NO_HIT=1"
    );
    assert_eq!(opt_in_on, opt_in_builder_off, "opt-in no-hit shares one key");
    assert_ne!(default_key, opt_in_on, "VICTORY_BVH_NO_HIT=1 must use a distinct key");

    // `VICTORY_BVH_RAY_QUERY`: off by default, keyed apart only while on,
    // and never sharing a key with the no-hit mode it replaces.
    let ray_query_off = key(None, None, Some("0"));
    let ray_query_on = key(None, None, Some("1"));
    let ray_query_builder = key(None, Some("1"), Some("1"));
    let both = key(Some("1"), None, Some("1"));
    assert_eq!(default_key, ray_query_off, "default is off and matches VICTORY_BVH_RAY_QUERY=0");
    assert_ne!(default_key, ray_query_on, "VICTORY_BVH_RAY_QUERY=1 must use a distinct key");
    assert_eq!(
        ray_query_on, ray_query_builder,
        "VICTORY_BVH_RAY_QUERY=1 is keyed on its own value"
    );
    assert_ne!(opt_in_on, both, "a ray query beside no-hit is a third key");
}

/// Every switch the translator reads (`victory_shader::emit::SWITCHES`,
/// gathered from its sources at build time) is in the key by name
/// ([`KEYED`]), in it another way, or changes no translation. A new one
/// that is none of these fails here instead of being served translations
/// made without it.
#[test]
fn every_switch_of_the_translator_is_in_the_key() {
    // `loop_limit`, `group_sync`, `early_depth`, `shader_opt`, `bvh_no_hit` (which reads
    // `VICTORY_BVH_BUILDER` too), `bvh_ray_query`, and `host_settings` (`host_rdna`).
    const ELSEWHERE: &[&str] = &[
        "VICTORY_SHADER_LOOP_LIMIT",
        "VICTORY_GROUP_SYNC",
        "VICTORY_EARLY_DEPTH",
        "VICTORY_SHADER_OPT",
        "VICTORY_BVH_NO_HIT",
        "VICTORY_BVH_BUILDER",
        "VICTORY_BVH_RAY_QUERY",
        "VICTORY_RDNA_FLOAT",
        "VICTORY_MESH_FALLBACK",
        "VICTORY_F16",
    ];
    // What it says or writes out beside a translation, the host it is told
    // of (`host_settings` holds what it learns of it), where its tools are,
    // and its tests'.
    const NOT_TRANSLATION: &[&str] = &[
        "VICTORY_WAVE_WHY",
        "VICTORY_DESC_WHY",
        "VICTORY_EMIT_DUMP",
        "VICTORY_SHADER_CENSUS",
        "VICTORY_ADAPTER",
        "VICTORY_WARP",
        "VICTORY_D3D12_DEBUG",
        "VICTORY_DXIL",
        "VICTORY_PC_DXC",
        "VICTORY_CONSOLE_DXC",
        "VICTORY_DIFF_ONLY",
        "VICTORY_PROBE",
        "VICTORY_REF_VS",
        "VICTORY_REF_PS",
        "VICTORY_SHADER_SOURCE_HASH",
        "VICTORY_SHADER_SWITCHES",
        "VICTORY_REQUIRE_HW_GPU",
    ];
    let read: Vec<&str> = victory_shader::emit::SWITCHES.split(',').filter(|s| !s.is_empty()).collect();
    assert!(read.contains(&"VICTORY_WAVE_WIDE"), "the translator's switches are listed: {read:?}");
    let unkeyed: Vec<&str> = read
        .iter()
        .copied()
        .filter(|s| !KEYED.contains(s) && !ELSEWHERE.contains(s) && !NOT_TRANSLATION.contains(s))
        .collect();
    assert!(unkeyed.is_empty(), "switches the translator reads that the shader cache's key leaves out: {unkeyed:?}");
    // And no name above is one the translator no longer reads.
    for name in KEYED.iter().chain(ELSEWHERE).chain(NOT_TRANSLATION) {
        assert!(read.contains(name), "{name} is not read by the translator any more");
    }
}
