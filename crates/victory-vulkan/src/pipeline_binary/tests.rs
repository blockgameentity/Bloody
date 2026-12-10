use super::export::{capture_flags, publish_with_bytes};
use super::*;

#[test]
fn the_switch_is_explicitly_opt_in() {
    for off in [None, Some(""), Some("0"), Some("false"), Some("yes")] {
        assert!(!enabled(off), "{off:?}");
    }
    assert!(enabled(Some("1")));
}

#[test]
fn keys_change_with_the_translation_and_description() {
    let one = key_for("5983e7a1cb6cacb2", b"one pipeline");
    assert_eq!(one.len(), 32);
    assert!(one.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(one, key_for("5983e7a1cb6cacb2", b"one pipeline"));
    assert_ne!(one, key_for("0123456789abcdef", b"one pipeline"));
    assert_ne!(one, key_for("5983e7a1cb6cacb2", b"another pipeline"));
}

#[test]
fn a_miss_creates_normally_and_a_rejected_binary_retries() {
    let original = 0x1234usize as *const c_void;
    let imported = 0x5678usize as *const c_void;
    for (bytes, calls) in [(None, 1), (Some(&b""[..]), 1), (Some(&b"bad"[..]), 2)] {
        let mut seen = Vec::new();
        let mut create = |next| {
            seen.push(next);
            if next == imported {
                Err("bad import".to_owned())
            } else {
                Ok(42)
            }
        };
        let result = create_with_bytes(bytes, original, &mut create, |_, create| {
            assert_eq!(create(imported), Err("bad import".to_owned()));
            Err("rejected".to_owned())
        });
        assert_eq!(result, Ok(42));
        assert_eq!(
            seen,
            if calls == 1 {
                vec![original]
            } else {
                vec![imported, original]
            }
        );
    }
}

#[test]
fn every_part_input_changes_the_description() {
    let base = Description {
        layout: b"layout".to_vec(),
        parts: vec![PartDescription {
            kind: "pre-rasterization",
            stages: vec![StageDescription {
                stage: 1,
                spirv: b"spirv".to_vec(),
                spec: vec![],
            }],
            ..PartDescription::default()
        }],
        optimized: None,
    };
    let same = base.clone();
    assert_eq!(base.bytes(), same.bytes());
    assert_eq!(base.translation().len(), 16);
    for changed in [
        PartDescription {
            kind: "fragment",
            ..base.parts[0].clone()
        },
        PartDescription {
            integer_inputs: vec![(0, 4)],
            ..base.parts[0].clone()
        },
        PartDescription {
            topology: Some(4),
            ..base.parts[0].clone()
        },
        PartDescription {
            rectangles: true,
            ..base.parts[0].clone()
        },
        PartDescription {
            color: vec![37],
            ..base.parts[0].clone()
        },
        PartDescription {
            depth: Some(126),
            ..base.parts[0].clone()
        },
    ] {
        let other = Description {
            parts: vec![changed],
            ..base.clone()
        };
        assert_ne!(base.bytes(), other.bytes());
    }
    let two_stages = Description {
        parts: vec![PartDescription {
            stages: vec![
                StageDescription {
                    stage: 1,
                    spirv: b"vertex".to_vec(),
                    spec: vec![],
                },
                StageDescription {
                    stage: 16,
                    spirv: b"fragment".to_vec(),
                    spec: vec![],
                },
            ],
            ..base.parts[0].clone()
        }],
        ..base
    };
    assert_eq!(two_stages.translation().len(), 32);
}

#[test]
fn a_stored_binary_is_found_only_under_its_full_key() {
    let tmp = tempfile::tempdir().expect("a temp dir");
    let store = BinaryStore::open(tmp.path().join("binaries")).expect("a store");
    let driver = Driver::from_bytes([0x42; 16]);
    let description = b"final SPIR-V and fixed state";
    let name = key_for("5983e7a1cb6cacb2", description);
    store
        .publish(&driver, &name, description, b"driver bytes")
        .expect("published");
    assert_eq!(
        store.read(&driver, &name, description).as_deref(),
        Some(&b"driver bytes"[..])
    );
    assert!(store.read(&driver, &name, b"other state").is_none());
    assert!(
        store
            .read(&Driver::from_bytes([0x43; 16]), &name, description)
            .is_none()
    );
}

#[test]
fn capture_flags_preserves_base_flags_and_sets_capture_data() {
    let base = vk::PipelineCreateFlags::ALLOW_DERIVATIVES | vk::PipelineCreateFlags::from_raw(0x0000_0800);
    let flags2 = capture_flags(base);
    assert!(flags2.contains(vk::PipelineCreateFlags2::CAPTURE_DATA_KHR));
    assert!(flags2.contains(vk::PipelineCreateFlags2::ALLOW_DERIVATIVES));
    assert!(flags2.contains(vk::PipelineCreateFlags2::LIBRARY_KHR));
}

#[test]
fn publish_with_bytes_handles_cache_hit_errors_empty_and_round_trip() {
    let tmp = tempfile::tempdir().expect("a temp dir");
    let store = BinaryStore::open(tmp.path().join("binaries")).expect("a store");
    let driver = Driver::from_bytes([0x77; 16]);
    let desc = Description {
        layout: b"layout".to_vec(),
        parts: vec![PartDescription {
            kind: "compute",
            stages: vec![StageDescription {
                stage: vk::ShaderStageFlags::COMPUTE.as_raw(),
                spirv: b"compute spirv".to_vec(),
                spec: vec![],
            }],
            ..PartDescription::default()
        }],
        optimized: None,
    };
    let translation = desc.translation();
    let desc_bytes = desc.bytes();
    let name = key_for(&translation, &desc_bytes);

    // Export succeeds -> written to store, release called, readable via `create_with_bytes`.
    let mut released = 0;
    let published = publish_with_bytes(
        store.contains(&driver, &name, &desc_bytes),
        || Ok(b"compiled binary".to_vec()),
        |bytes| store.publish(&driver, &name, &desc_bytes, bytes).map(|_| ()).map_err(|e| format!("{e}")),
        || released += 1,
    );
    assert_eq!(published, Ok(true));
    assert_eq!(released, 1);

    let read_back = store.read(&driver, &name, &desc_bytes);
    assert_eq!(read_back.as_deref(), Some(&b"compiled binary"[..]));
    let mut imported_payload = Vec::new();
    let reused = create_with_bytes(
        read_back.as_deref(),
        std::ptr::null(),
        &mut |_| Err("should not fall back".to_owned()),
        |bytes, _| {
            imported_payload.extend_from_slice(bytes);
            Ok(99)
        },
    );
    assert_eq!(reused, Ok(99));
    assert_eq!(imported_payload, b"compiled binary");

    // Already stored -> export skipped, release still called.
    let mut exported = false;
    let skipped = publish_with_bytes(
        store.contains(&driver, &name, &desc_bytes),
        || {
            exported = true;
            Ok(b"new".to_vec())
        },
        |_| panic!("should not publish when already stored"),
        || released += 1,
    );
    assert_eq!(skipped, Ok(false));
    assert!(!exported);
    assert_eq!(released, 2);

    // Empty export -> error, release still called, store untouched.
    let empty_err = publish_with_bytes(
        false,
        || Ok(Vec::new()),
        |_| panic!("must not publish empty bytes"),
        || released += 1,
    );
    assert!(empty_err.is_err());
    assert_eq!(released, 3);

    // Export failure -> error, release still called.
    let fail_err = publish_with_bytes(
        false,
        || Err("driver refused".to_owned()),
        |_| panic!("must not publish on failure"),
        || released += 1,
    );
    assert_eq!(fail_err, Err("driver refused".to_owned()));
    assert_eq!(released, 4);
}

/// Same SPIR-V, other literal-S# dense indices: another pipeline.
#[test]
fn specialization_values_change_the_description() {
    let mk = |spec: Vec<u32>| Description {
        layout: b"layout".to_vec(),
        parts: vec![PartDescription {
            kind: "graphics",
            stages: vec![StageDescription { stage: 1, spirv: b"spirv".to_vec(), spec }],
            ..PartDescription::default()
        }],
        optimized: None,
    };
    let (none, a, b) = (mk(vec![]), mk(vec![0, 16384]), mk(vec![0, 16385]));
    assert_ne!(none.bytes(), a.bytes());
    assert_ne!(a.bytes(), b.bytes());
    assert_eq!(a.bytes(), mk(vec![0, 16384]).bytes());
}
