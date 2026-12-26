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
