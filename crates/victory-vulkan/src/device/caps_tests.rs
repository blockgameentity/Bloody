//! Unit tests for `caps.rs`, split out for the line cap.
//!
//! Every case is a table over the mask *text*: nothing here needs a device.

use super::*;

/// A device that offers every fast path §2.1 names.
fn everything() -> Caps {
    Caps {
        descriptor_heap: true,
        pipeline_binary: true,
        host_image_copy: true,
        graphics_pipeline_library: true,
        gpl_fast_linking: true,
        gpl_independent_interpolation_decoration: true,
        extras: super::super::extras::Extras {
            memory_budget: true,
            memory_priority: true,
            pageable_device_local_memory: true,
            device_fault: true,
            device_fault_khr: true,
            ..Default::default()
        },
        ray_tracing: super::super::ray_tracing::RayTracing {
            acceleration_structure: true,
            acceleration_structure_capture_replay: true,
            acceleration_structure_indirect_build: true,
            acceleration_structure_host_commands: true,
            descriptor_binding_acceleration_structure_update_after_bind: true,
            ray_query: true,
            ray_tracing_pipeline: true,
            position_fetch: true,
        },
        ..Default::default()
    }
}

/// The preset hides every row of the 2.1 table that this build records.
#[test]
fn the_pascal_preset_hides_the_whole_table() {
    let caps = apply("pascal", everything()).expect("pascal is a valid mask");
    assert!(!caps.descriptor_heap, "P1's fast path is in the preset");
    assert!(!caps.host_image_copy);
    assert!(!caps.graphics_pipeline_library);
    assert!(!caps.gpl_fast_linking);
    assert!(!caps.gpl_independent_interpolation_decoration);
    assert!(!caps.extras.memory_budget);
    assert!(!caps.extras.memory_priority);
    assert!(!caps.extras.pageable_device_local_memory);
    assert!(!caps.extras.device_fault);
    assert!(!caps.extras.device_fault_khr);
    assert!(!caps.ray_tracing.acceleration_structure);
    assert!(!caps.ray_tracing.ray_tracing_pipeline);
    assert!(!caps.ray_tracing.ray_query);
    // Everything but the query alone is in the preset, and it says so.
    let mask = CapsMask::parse("pascal").expect("pascal");
    assert_eq!(mask.count(), 15);
    assert!(!mask.hides(Feature::RayQuery));
    assert_eq!(mask.names()[0], "descriptor_heap");
    // And the mask on its own hides it without touching the fallback.
    let named = apply("descriptor_heap", everything()).expect("a known name");
    assert!(!named.descriptor_heap);
    assert!(
        named.host_image_copy,
        "one feature hidden, the rest untouched"
    );
    // The banner states the preset by its name rather than by 14 tokens, and a
    // preset plus one more is spelled out.
    assert_eq!(mask.describe(), "pascal");
    assert!(
        CapsMask::parse("pascal,ray_query")
            .expect("preset plus one")
            .describe()
            .ends_with(",ray_query")
    );
    // The preset is made of names, not a magic number: every feature but the
    // query alone, and nothing else.
    let table: Vec<&str> = Feature::ALL
        .iter()
        .filter(|f| **f != Feature::RayQuery)
        .map(|f| f.name())
        .collect();
    assert_eq!(mask.names(), table);
}

/// One name hides one thing.
#[test]
fn one_feature_hides_only_itself() {
    let caps = apply("host_image_copy", everything()).expect("a valid name");
    assert!(!caps.host_image_copy);
    assert!(caps.graphics_pipeline_library);
    assert!(caps.extras.memory_priority);
    assert!(caps.ray_tracing.acceleration_structure);
    // A mask may name several, and the query alone keeps the structure.
    let caps = apply("graphics_pipeline_library,ray_query", everything()).expect("valid");
    assert!(!caps.graphics_pipeline_library);
    assert!(!caps.ray_tracing.ray_query);
    assert!(caps.ray_tracing.acceleration_structure);
    assert!(caps.ray_tracing.ray_tracing_pipeline);
}

/// An empty mask is a plain run: nothing is hidden and nothing is said.
#[test]
fn an_empty_mask_hides_nothing() {
    for text in ["", " ", "\t\n"] {
        let mask = CapsMask::parse(text).expect("empty is valid");
        assert!(mask.is_empty(), "{text:?}");
        assert_eq!(mask.describe(), "none");
        assert_eq!(apply(text, everything()).expect("empty"), everything());
    }
}

/// A name the device does not have is not an error: the mask still states
/// it, and the caps come back unchanged.
#[test]
fn a_name_the_device_does_not_have_is_a_no_op() {
    // A Pascal-shaped device: none of these are offered.
    let pascal = Caps::default();
    let caps = apply("descriptor_heap,mesh_shader", pascal).expect("valid names");
    assert_eq!(caps, pascal);
    assert_eq!(
        CapsMask::parse("mesh_shader").expect("valid").names(),
        vec!["mesh_shader"]
    );
    // ... and the same on a device that does have it: only the field goes.
    let budget = apply("VK_EXT_memory_budget", everything()).expect("valid");
    assert!(!budget.extras.memory_budget);
    assert!(budget.extras.memory_priority);
    let caps = apply("memory_priority", everything()).expect("valid");
    assert!(!caps.extras.memory_priority);
    assert_eq!(caps, {
        let mut expected = everything();
        expected.extras.memory_priority = false;
        CapsMask::none().hide_caps(expected)
    });
}

/// A malformed string is refused, and says it is not a separator problem
/// left over from an unknown name.
#[test]
fn a_malformed_mask_is_refused() {
    for text in [
        "pascal ray_query",
        "pascal,",
        ",pascal",
        "pascal,,x",
        "rebar=1",
    ] {
        match CapsMask::parse(text) {
            Err(MaskError::Malformed { .. }) => {}
            other => panic!("{text:?} should be malformed, got {other:?}"),
        }
    }
    assert!(apply("pascal;ray_query", everything()).is_err());
}

/// An unknown name is loud and lists every name that would have worked.
#[test]
fn an_unknown_name_lists_the_valid_names() {
    let err = CapsMask::parse("whatever,rebar").expect_err("whatever is not a feature");
    assert!(matches!(err, MaskError::Unknown { .. }));
    assert_eq!(err.name(), "whatever");
    let text = err.to_string();
    for feature in Feature::ALL {
        assert!(
            text.contains(feature.name()),
            "{} missing from {text}",
            feature.name()
        );
    }
    assert!(text.contains("pascal"), "{text}");
    assert!(apply("descriptor_heaps", everything()).is_err());
}

/// The spelling a run uses is the extension's own name as often as the
/// mask's, and case does not matter.
#[test]
fn extension_names_and_case_are_accepted() {
    let caps = apply("VK_EXT_host_image_copy", everything()).expect("an extension name");
    assert!(!caps.host_image_copy);
    let caps = apply(" VK_KHR_device_fault , RAY_QUERY ", everything()).expect("case");
    assert!(!caps.extras.device_fault);
    assert!(!caps.ray_tracing.ray_query);
    assert!(caps.ray_tracing.acceleration_structure);
    let both = apply("pascal,ray_query", everything()).expect("preset plus one");
    assert!(!both.ray_tracing.ray_query);
    assert!(!both.ray_tracing.acceleration_structure);
    assert_eq!(
        CapsMask::parse("pascal,ray_query")
            .expect("preset plus one")
            .count(),
        16
    );
}
