//! Unit tests for content-addressed `xxh3_128` pipeline keying (`content_key.rs`).

use super::*;

fn sample_device() -> DeviceIdentity {
    DeviceIdentity {
        driver_uuid: [0x11; 16],
        pipeline_cache_uuid: [0x22; 16],
        vendor_id: 0x10de,
        device_id: 0x2684,
        driver_version: 0x0010_2030,
    }
}

fn sample_state(device: DeviceIdentity) -> PipelineStateKey<'static> {
    PipelineStateKey {
        is_compute: true,
        color: &[],
        depth: None,
        topology: 0,
        int_inputs: 0,
        element_count: 0,
        dual: false,
        heap_form: false,
        dynamic_state_flags: dynamic_state_flags_from(32, |_| None),
        layout_version: LAYOUT_VERSION,
        warm_state_version: "warm-state-7",
        device,
    }
}

#[test]
fn identical_spirv_under_different_translator_hashes_produces_exact_same_key() {
    let spirv = b"\x03\x02\x23\x07\x00\x05\x01\x00\x00\x00\x00\x00dummy-compute-spirv";
    let stages = [StageInput { stage: "compute", entry_point: "main", spirv }];

    // Simulate two translator builds with distinct TRANSLATOR_HASH and cache folders.
    let flags_build_a = dynamic_state_flags_from(32, |k| match k {
        "VICTORY_TRANSLATOR_HASH" => Some("aaaa1111bbbb2222".to_owned()),
        "VICTORY_SPIRV_CACHE_DIR" => Some("/tmp/cache-build-a/spirv-aaaa".to_owned()),
        _ => None,
    });
    let flags_build_b = dynamic_state_flags_from(32, |k| match k {
        "VICTORY_TRANSLATOR_HASH" => Some("cccc3333dddd4444".to_owned()),
        "VICTORY_SPIRV_CACHE_DIR" => Some("/tmp/cache-build-b/spirv-cccc".to_owned()),
        _ => None,
    });
    assert_eq!(flags_build_a, flags_build_b, "translator hash and cache folder must not enter dynamic flags");

    let mut state_a = sample_state(sample_device());
    state_a.dynamic_state_flags = flags_build_a;
    let mut state_b = sample_state(sample_device());
    state_b.dynamic_state_flags = flags_build_b;

    let key_a = compute_content_key(&stages, &state_a);
    let key_b = compute_content_key(&stages, &state_b);
    assert_eq!(key_a, key_b);
    assert_eq!(format_key(key_a), format_key(key_b));
    assert_eq!(format_key(key_a).len(), 32);

    // Confirm stage digest matches `xxhash_rust::xxh3::xxh3_128` directly across short, mid, and long paths.
    assert_ne!(key_a, 0);
    assert_eq!(hash_spirv_128(spirv), xxhash_rust::xxh3::xxh3_128(spirv));
    for len in [128usize, 129, 240, 241, 4096] {
        let buf: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8).collect();
        assert_eq!(hash_spirv_128(&buf), xxhash_rust::xxh3::xxh3_128(&buf), "len={len}");
    }
}

#[test]
fn single_bit_flip_in_spirv_changes_key() {
    let base_spirv = vec![0x03, 0x02, 0x23, 0x07, 0xaa, 0x55, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60];
    let base_stages = [StageInput { stage: "compute", entry_point: "main", spirv: &base_spirv }];
    let state = sample_state(sample_device());
    let base_key = compute_content_key(&base_stages, &state);

    for byte_idx in 0..base_spirv.len() {
        for bit in 0..8 {
            let mut flipped = base_spirv.clone();
            flipped[byte_idx] ^= 1 << bit;
            let stages = [StageInput { stage: "compute", entry_point: "main", spirv: &flipped }];
            assert_ne!(
                base_key,
                compute_content_key(&stages, &state),
                "bit flip at byte {byte_idx} bit {bit} must change key"
            );
        }
    }
}

#[test]
fn driver_uuid_cache_uuid_and_pipeline_state_changes_invalidate_key() {
    let vs = b"vs-spirv-bytes-0123";
    let ps = b"ps-spirv-bytes-4567";
    let stages = [
        StageInput { stage: "vertex", entry_point: "main", spirv: vs },
        StageInput { stage: "pixel", entry_point: "main", spirv: ps },
    ];
    let dev = sample_device();
    let colors = [97i32, 37i32];
    let base_state = PipelineStateKey {
        is_compute: false,
        color: &colors,
        depth: Some(40),
        topology: 4,
        int_inputs: 0b01,
        element_count: 3,
        dual: false,
        heap_form: false,
        dynamic_state_flags: dynamic_state_flags_from(32, |_| None),
        layout_version: LAYOUT_VERSION,
        warm_state_version: "warm-state-7",
        device: dev,
    };
    let base = compute_content_key(&stages, &base_state);

    // Driver UUID flip.
    let mut d = dev;
    d.driver_uuid[0] ^= 1;
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { device: d, ..base_state }));

    // Pipeline cache UUID flip.
    let mut d = dev;
    d.pipeline_cache_uuid[15] ^= 1;
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { device: d, ..base_state }));

    // Vendor / device / driver version changes.
    let mut d = dev;
    d.driver_version += 1;
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { device: d, ..base_state }));
    let mut d = dev;
    d.device_id += 1;
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { device: d, ..base_state }));

    // warm-state-* version change.
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { warm_state_version: "warm-state-8", ..base_state }));

    // Layout version change.
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { layout_version: LAYOUT_VERSION + 1, ..base_state }));

    // Dynamic state flags change.
    assert_ne!(
        base,
        compute_content_key(
            &stages,
            &PipelineStateKey { dynamic_state_flags: base_state.dynamic_state_flags ^ 1, ..base_state }
        )
    );

    // Pipeline state changes (color, depth, topology, int_inputs, element_count, dual, heap_form, is_compute).
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { color: &[97, 38], ..base_state }));
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { depth: None, ..base_state }));
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { topology: 3, ..base_state }));
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { int_inputs: 0b11, ..base_state }));
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { element_count: 4, ..base_state }));
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { dual: true, ..base_state }));
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { heap_form: true, ..base_state }));
    assert_ne!(base, compute_content_key(&stages, &PipelineStateKey { is_compute: true, ..base_state }));

    // Entry point and stage tag changes.
    let other_entry = [
        StageInput { stage: "vertex", entry_point: "vs_main", spirv: vs },
        StageInput { stage: "pixel", entry_point: "main", spirv: ps },
    ];
    assert_ne!(base, compute_content_key(&other_entry, &base_state));

    // Reversed two-stage (pixel, vertex) pair canonicalizes to (vertex, pixel).
    let reversed = [stages[1], stages[0]];
    assert_eq!(base, compute_content_key(&reversed, &base_state));
}

#[test]
fn escape_hatch_disables_content_key() {
    assert!(enabled_from(None), "default must be ON");
    assert!(enabled_from(Some("1")));
    assert!(enabled_from(Some("on")));
    assert!(enabled_from(Some("true")));
    assert!(enabled_from(Some("yes")));
    assert!(!enabled_from(Some("0")));
    assert!(!enabled_from(Some("off")));
    assert!(!enabled_from(Some("false")));
    assert!(!enabled_from(Some(" FALSE ")));
    assert!(!enabled_from(Some(" Off ")));
}

#[test]
fn disk_index_round_trips_and_invalidates_on_header_mismatch() {
    let dev = sample_device();
    let header = index_header(dev, "warm-state-7", LAYOUT_VERSION, 0x10005);
    let key_a = compute_content_key(
        &[StageInput { stage: "compute", entry_point: "main", spirv: b"abc" }],
        &sample_state(dev),
    );
    let text = format!("{header}\n{key_a:032x} 1024 420\n");

    let parsed = parse_index(&text, &header);
    assert_eq!(parsed.get(&key_a), Some(&(1024, 420)));

    // Header change (driver/warm-state/layout/dynamic flags) invalidates the index cleanly.
    let other_header = index_header(dev, "warm-state-8", LAYOUT_VERSION, 0x10005);
    assert!(parse_index(&text, &other_header).is_empty());

    // Header must not depend on TRANSLATOR_HASH or SPIR-V directory.
    assert!(!header.contains(victory_shaders::fast_cache::TRANSLATOR_HASH));
}

#[test]
fn dynamic_state_flags_track_layout_switches_and_wave_width() {
    let base = dynamic_state_flags_from(32, |_| None);
    assert_eq!(base, dynamic_state_flags_from(32, |k| (k == "VICTORY_SAMPLER_STATE").then(|| "1".to_owned())));
    assert_ne!(base, dynamic_state_flags_from(64, |_| None));
    assert_ne!(base, dynamic_state_flags_from(32, |k| (k == "VICTORY_SAMPLER_STATE").then(|| "0".to_owned())));
    assert_ne!(base, dynamic_state_flags_from(32, |k| (k == "VICTORY_QUAD_MASK_DYNAMIC").then(|| "1".to_owned())));
    assert_ne!(base, dynamic_state_flags_from(32, |k| (k == "VICTORY_WG_FOLD").then(|| "0".to_owned())));
    assert_ne!(base, dynamic_state_flags_from(32, |k| (k == "VICTORY_DRAW_STATS").then(|| "1".to_owned())));
    assert_ne!(base, dynamic_state_flags_from(32, |k| (k == "VICTORY_PTR_CHECK").then(|| "1".to_owned())));
    assert_ne!(base, dynamic_state_flags_from(32, |k| (k == "VICTORY_SHADER_STATS").then(|| "1".to_owned())));
    assert_ne!(base, dynamic_state_flags_from(32, |k| (k == "VICTORY_SASS_DUMP").then(|| "/tmp/a".to_owned())));
    assert_eq!(
        dynamic_state_flags_from(32, |k| (k == "VICTORY_SASS_DUMP").then(|| "/tmp/a".to_owned())),
        dynamic_state_flags_from(32, |k| (k == "VICTORY_SASS_DUMP").then(|| "/tmp/b".to_owned())),
    );
    assert_ne!(base, dynamic_state_flags_from(32, |k| (k == "VICTORY_GPL").then(|| "0".to_owned())));
    assert_ne!(base, dynamic_state_flags_from(32, |k| (k == "VICTORY_MESH_SHADERS").then(|| "0".to_owned())));
}

#[test]
fn counter_provider_exports_expected_names() {
    let mut out = Vec::new();
    push_counters(&mut out);
    let names: Vec<&str> = out.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        names,
        [
            "pipeline.content_key.hit",
            "pipeline.content_key.miss",
            "pipeline.content_key.saved_compile_ms",
            "pipeline.content_key.bytes_reused",
        ]
    );
}
