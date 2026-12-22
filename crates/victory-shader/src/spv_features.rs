//! SPIR-V features a device offers beyond the base profile, as bits the translator reads:
//! `MaximallyReconvergesKHR` (`VK_KHR_shader_maximal_reconvergence`), `QuadDerivativesKHR` /
//! `RequireFullQuadsKHR` (`VK_KHR_shader_quad_control`) and the compute derivative groups
//! (`VK_KHR_compute_shader_derivatives`).
//!
//! What they fix, console against host:
//! - a cross-lane op after divergent code must see the lanes the console wave would; without
//!   maximal reconvergence the host may leave lanes split after the `if` (the console's EXEC
//!   mask is reconverged by construction);
//! - console derivatives are always on a full quad, helper lanes included: `RequireFullQuads`
//!   and `QuadDerivatives` say so for pixel programs that sample with implicit LOD;
//! - a console compute program may `image_sample` with an implicit LOD (gradient across a quad
//!   of consecutive lanes); the host has it only with a derivative group (linear: four
//!   consecutive `LocalInvocationIndex`, which is how a wave's lanes are packed).
//!
//! The bits are part of every shader cache key (`key_suffix`): a module made under one device's
//! answer is never served to another's. Switches (all keyed): `VICTORY_SPV_FEATURES=0` none,
//! `=<hex>` states bits with no device, `VICTORY_MAX_RECONV=0`, `VICTORY_QUAD_CONTROL=0`,
//! `VICTORY_COMPUTE_DERIV=0` each turn one family off.

use std::sync::atomic::{AtomicU32, Ordering};

/// What the device offers, as bits.
pub mod support {
    pub const MAXIMAL_RECONVERGENCE: u32 = 1 << 0;
    /// Needs [`MAXIMAL_RECONVERGENCE`] (the extension depends on it).
    pub const QUAD_CONTROL: u32 = 1 << 1;
    /// `computeDerivativeGroupLinear`.
    pub const DERIVATIVES_LINEAR: u32 = 1 << 2;
    /// `computeDerivativeGroupQuads`.
    pub const DERIVATIVES_QUADS: u32 = 1 << 3;
    /// Core Vulkan shaderResourceMinLod for the MIMG _cl operand.
    pub const MIN_LOD: u32 = 1 << 4;
    /// Physical storage buffers accept byte and halfword writes.
    pub const NARROW_STORES: u32 = 1 << 5;
    /// `VK_KHR_ray_query` with `VK_KHR_acceleration_structure`; counted only
    /// under `VICTORY_BVH_RAY_QUERY`, so without it no cache key changes.
    pub const RAY_QUERY: u32 = 1 << 6;
    /// Set whenever a backend stated the support ("stated: nothing" differs from "never stated").
    pub const STATED: u32 = 1 << 31;
    /// RTX 4090, device features (`vulkaninfo`, 2026-12-16): everything.
    pub const NVIDIA_4090: u32 =
        STATED | MAXIMAL_RECONVERGENCE | QUAD_CONTROL | DERIVATIVES_LINEAR | DERIVATIVES_QUADS | MIN_LOD | NARROW_STORES;
}

static DEVICE: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

fn off(var: &str) -> bool {
    std::env::var(var).is_ok_and(|v| v.trim() == "0")
}

/// The device's bits, as its backend queried them.
pub fn set_device(bits: u32) {
    DEVICE.store(bits | support::STATED, Ordering::Relaxed);
}

/// Whether a backend (or the environment) stated the features yet.
pub fn stated() -> bool {
    off("VICTORY_SPV_FEATURES") || features() & support::STATED != 0
}

/// The features translations are made for: this thread's override, else the device's, else
/// `VICTORY_SPV_FEATURES=<hex>`, else none; each family can be switched off by env.
pub fn features() -> u32 {
    if off("VICTORY_SPV_FEATURES") {
        return 0;
    }
    let raw = HERE.with(std::cell::Cell::get).unwrap_or_else(|| match DEVICE.load(Ordering::Relaxed) {
        0 => std::env::var("VICTORY_SPV_FEATURES")
            .ok()
            .and_then(|v| u32::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok())
            .map_or(0, |b| if b == 0 { 0 } else { b | support::STATED }),
        bits => bits,
    });
    let raw = if off("VICTORY_TYPED_STORE_NARROW") { raw & !support::NARROW_STORES } else { raw };
    let raw = if crate::emit::bvh_ray_query() { raw } else { raw & !support::RAY_QUERY };
    mask(raw, off("VICTORY_MAX_RECONV"), off("VICTORY_QUAD_CONTROL"), off("VICTORY_COMPUTE_DERIV"))
}

fn mask(mut bits: u32, no_reconv: bool, no_quad: bool, no_deriv: bool) -> u32 {
    use support::*;
    if no_reconv {
        bits &= !MAXIMAL_RECONVERGENCE;
    }
    // The quad-control extension depends on maximal reconvergence.
    if no_quad || bits & MAXIMAL_RECONVERGENCE == 0 {
        bits &= !QUAD_CONTROL;
    }
    if no_deriv {
        bits &= !(DERIVATIVES_LINEAR | DERIVATIVES_QUADS);
    }
    bits
}

/// `f` with this thread's features stated as `bits`.
pub fn with_features<T>(bits: u32, f: impl FnOnce() -> T) -> T {
    let before = HERE.with(|c| c.replace(Some(bits)));
    let out = f();
    HERE.with(|c| c.set(before));
    out
}

/// The cache-key part: empty when nothing can be declared, else `-sf<hex>`.
pub fn key_suffix() -> String {
    let bits = features() & !support::STATED;
    if bits == 0 { String::new() } else { format!("-sf{bits:x}") }
}

#[cfg(test)]
mod tests {
    use super::support::*;
    use super::*;

    #[test]
    fn nothing_stated_is_the_old_key() {
        assert_eq!(with_features(0, key_suffix), "");
        assert_eq!(with_features(STATED, key_suffix), "");
    }

    #[test]
    fn the_key_names_the_bits() {
        assert_eq!(with_features(NVIDIA_4090, key_suffix), "-sf3f");
        assert_eq!(with_features(STATED | MIN_LOD, key_suffix), "-sf10");
        assert_ne!(
            with_features(NVIDIA_4090, key_suffix),
            with_features(STATED | MAXIMAL_RECONVERGENCE, key_suffix)
        );
    }

    #[test]
    fn quad_control_needs_maximal_reconvergence() {
        assert_eq!(mask(STATED | QUAD_CONTROL, false, false, false) & QUAD_CONTROL, 0);
        assert_eq!(mask(NVIDIA_4090, true, false, false) & (MAXIMAL_RECONVERGENCE | QUAD_CONTROL), 0);
        assert_eq!(mask(NVIDIA_4090, false, true, false) & QUAD_CONTROL, 0);
        assert_eq!(mask(NVIDIA_4090, false, false, true) & (DERIVATIVES_LINEAR | DERIVATIVES_QUADS), 0);
    }
}
