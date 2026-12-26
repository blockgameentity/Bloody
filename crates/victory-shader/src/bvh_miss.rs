//! Whether the console's ray-tracing node test (`image_bvh*_intersect_ray`) is translated as a
//! miss, and the one place that decision is read, so a run, `victory translate --warm` and both
//! cache keys (`victory_shaders::emitter::key_of`, `fast_cache::probe_suffix`) agree.
//!
//! The node test reads a node of the console's own BVH. That structure is built by the
//! `XboxBvhBuilder.dll` compute programs, which are bound only with `VICTORY_BINARY_SHADERS=1`
//! or `VICTORY_BVH_BUILDER=1` (off by default: they corrupted title heaps). With them off no BVH
//! exists: the bytes a traversal walks are whatever the title's pool held, zero or stale. On
//! those the real node test can enter a self-referencing "node" again and again, and the
//! title's traversal loops stop only at an iteration cap from a constant buffer (655,359 on
//! `0f82c70098f4c4df`, `archdiff::tests_rt_loops`), which froze the GPU timeline once
//! `sr_tracing:*` was issued (b8). So the honest answer is the default: **no BVH built by us,
//! every node test misses** (traversal ends within two trips).
//!
//! * `VICTORY_BVH_MISS=1`: always the miss.
//! * `VICTORY_BVH_MISS=0`: never the miss (the real node test, `VICTORY_BVH_NODE_TEST`, or the
//!   refusal with that off): the old default.
//! * unset (or any other value): the miss unless the builder is on.

use crate::code_patch::{pyramid_4x3, taa_width};

/// The builder's switches: either set to `1` binds the BVH builder's programs
/// (`victory_gpu::pipeline::binary_shaders_enabled`).
pub const BUILDER_VARS: [&str; 2] = ["VICTORY_BINARY_SHADERS", "VICTORY_BVH_BUILDER"];

/// The switch that forces the answer either way.
pub const MISS_VAR: &str = "VICTORY_BVH_MISS";

/// Whether the BVH builder's programs are bound, by `get` (an env lookup).
pub fn builder_on_in(get: impl Fn(&str) -> Option<String>) -> bool {
    BUILDER_VARS
        .iter()
        .any(|name| get(name).is_some_and(|v| v.trim() == "1"))
}

/// Whether a node test is the miss, by `get` (an env lookup): see the module comment.
pub fn miss_in(get: impl Fn(&str) -> Option<String>) -> bool {
    match get(MISS_VAR).as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => !builder_on_in(get),
    }
}

/// How a cache key reads `name` (`get` an env lookup): the builder switches and
/// [`MISS_VAR`] change a translation only through [`miss_in`], so a key names that answer
/// instead of their raw values: `None` (as if unset) for the builder switches and for the
/// default miss, `Some("0")` when the node test is real. Every other switch reads as it is.
/// Same answer => same key: a `VICTORY_BVH_MISS=1` side shares the plain folder and warm.
/// `VICTORY_OUTPUT` likewise reads as the number it puts into the TAA resolve
/// (`code_patch::taa_width::key_in`): `None` in every run whose translations it does not change.
pub fn key_value(name: &str, get: impl Fn(&str) -> Option<String>) -> Option<String> {
    if BUILDER_VARS.contains(&name) {
        return None;
    }
    if name == MISS_VAR {
        return (!miss_in(get)).then(|| "0".to_owned());
    }
    if name == taa_width::OUTPUT {
        return taa_width::key_in(get);
    }
    if name == taa_width::SWITCH {
        return None; // Its effect is in the value above.
    }
    if name == pyramid_4x3::SWITCH {
        return pyramid_4x3::key_in(get);
    }
    get(name)
}

/// [`builder_on_in`] of this process's environment.
pub fn builder_on() -> bool {
    builder_on_in(|n| std::env::var(n).ok())
}

/// [`miss_in`] of this process's environment. Read every time (one env lookup per node-test
/// instruction translated), so a test can change it between modules.
pub fn miss() -> bool {
    miss_in(|n| std::env::var(n).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |n| pairs.iter().find(|(k, _)| *k == n).map(|(_, v)| (*v).to_owned())
    }

    #[test]
    fn no_builder_means_the_miss() {
        assert!(miss_in(env(&[])), "plain run: nothing builds a BVH");
        assert!(miss_in(env(&[("VICTORY_BVH_BUILDER", "0")])));
        assert!(miss_in(env(&[("VICTORY_BVH_MISS", "")])), "empty is unset");
    }

    #[test]
    fn a_builder_means_the_node_test() {
        assert!(!miss_in(env(&[("VICTORY_BVH_BUILDER", "1")])));
        assert!(!miss_in(env(&[("VICTORY_BINARY_SHADERS", "1")])));
    }

    #[test]
    fn the_switch_wins_either_way() {
        assert!(!miss_in(env(&[("VICTORY_BVH_MISS", "0")])), "=0 is the old default");
        assert!(miss_in(env(&[("VICTORY_BVH_MISS", "1"), ("VICTORY_BVH_BUILDER", "1")])));
        assert!(!miss_in(env(&[("VICTORY_BVH_MISS", "0"), ("VICTORY_BVH_BUILDER", "1")])));
    }

    #[test]
    fn a_key_names_the_answer_not_the_switches() {
        let key = |pairs: &[(&str, &str)]| {
            ["VICTORY_BVH_MISS", "VICTORY_BVH_BUILDER", "VICTORY_BINARY_SHADERS", "VICTORY_GVN_ROOT"]
                .map(|n| key_value(n, env(pairs)))
        };
        let plain = key(&[]);
        assert_eq!(plain, [None, None, None, None], "a plain run keys nothing");
        assert_eq!(key(&[("VICTORY_BVH_MISS", "1")]), plain, "=1 is the default answer");
        let real = key(&[("VICTORY_BVH_MISS", "0")]);
        assert_eq!(real[0].as_deref(), Some("0"));
        assert_eq!(key(&[("VICTORY_BVH_BUILDER", "1")]), real, "the builder means the real test");
        assert_eq!(key(&[("VICTORY_BINARY_SHADERS", "1")]), real);
        assert_eq!(key(&[("VICTORY_BVH_BUILDER", "1"), ("VICTORY_BVH_MISS", "1")]), plain);
        assert_eq!(key(&[("VICTORY_GVN_ROOT", "7")])[3].as_deref(), Some("7"), "others pass through");
    }
}
