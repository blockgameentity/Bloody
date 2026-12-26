//! Tests of `compute_fold.rs`: when a folded sibling is built, and where its compile queues.

use super::*;

#[test]
fn only_a_pipeline_the_title_dispatches_defers_its_sibling() {
    assert!(Siblings::AsSet.deferred(true));
    assert!(!Siblings::AsSet.deferred(false), "the switch is off by default: built with the base");
    assert!(!Siblings::Eager.deferred(true), "a warm has no dispatch that would build it later");
    assert!(!Siblings::Eager.deferred(false));
}

/// The offline warms (`warm_build`, `compute_warm`) build through `compute::warm`, which must not follow the switch.
#[test]
fn the_offline_warm_builds_siblings_eagerly() {
    let src = include_str!("compute.rs");
    let body = src.split_once("pub(super) fn warm(").unwrap().1;
    let body = &body[..body.find("\n}\n").unwrap()];
    assert!(body.contains("Siblings::Eager") && !body.contains("Siblings::AsSet"), "{body}");
    assert_eq!(src.matches("Siblings::Eager").count(), 1, "a run's binds follow the switch");
}

#[test]
fn a_deferred_sibling_queues_in_the_normal_tier_behind_every_core_pass() {
    use crate::pipeline::compute::{GIANT_SPIRV, NORMAL_TIER};
    assert_eq!(sibling_priority(4096), NORMAL_TIER + 4096);
    // A core pass queues with its bare size.
    assert!(sibling_priority(1) > GIANT_SPIRV);
    assert!(sibling_priority(1024) < sibling_priority(2048), "shortest first");
}

/// The base's own save may be over by the time a deferred sibling is compiled.
#[test]
fn a_deferred_sibling_is_saved_to_the_pipeline_cache() {
    let src = include_str!("compute_fold.rs");
    let job = src.split_once("submit_prioritized(").unwrap().1;
    let made = job.find("build_sibling(").unwrap();
    assert!(job[made..].contains("save_compute_soon()"));
}
