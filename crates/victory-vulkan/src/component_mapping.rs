//! A D3D12 SRV description's `Shader4ComponentMapping` (word 2) as a
//! `VkComponentMapping`.
//!
//! The console's image descriptor carries the same choice as `DST_SEL_X..W`,
//! and a D3D12-hosted layer gets it for free by passing the description on
//! (`skuza-oss/vodka`, `crates/larp-gpu/src/byteviews.rs`, reads
//! `desc.Shader4ComponentMapping` and hands it to the host view). Views made
//! here take the identity, so a single-channel texture the title views as
//! `(R, R, R, 1)` reads `(r, 0, 0, 1)`: only red survives a multiply by it.
//! This module is the decode; [`note_srv`] counts the views that ask for
//! anything but the identity, so one run says whether the title does, and
//! `apply` carries the mapping to the view under `VICTORY_SRV_SWIZZLE=1`.
//!
//! Encoding (`D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING`): 3 bits per output
//! component, R at bits 0-2 ... A at bits 9-11, and bit 12 always set
//! (`D3D12_SHADER_COMPONENT_MAPPING_ALWAYS_SET_BIT_AVOIDING_ZEROMEM_MISTAKES`).
//! A field is 0-3 for memory component R/G/B/A, 4 for zero, 5 for one.

use ash::vk;

mod apply;
pub use apply::{
    DEPTH_BASE, STENCIL_BASE, code, code_of, compose, counts, enabled, enabled_from, from_code, note_shape,
    note_view,
};

/// `D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING`: R, G, B, A.
pub const DEFAULT: u32 = 0x1688;

/// One output component of an encoded mapping (`component` 0 = R .. 3 = A).
fn field(mapping: u32, component: u32) -> vk::ComponentSwizzle {
    match (mapping >> (3 * component)) & 7 {
        0 => vk::ComponentSwizzle::R,
        1 => vk::ComponentSwizzle::G,
        2 => vk::ComponentSwizzle::B,
        3 => vk::ComponentSwizzle::A,
        4 => vk::ComponentSwizzle::ZERO,
        5 => vk::ComponentSwizzle::ONE,
        // 6 and 7 are not defined; the identity for that component.
        _ => [
            vk::ComponentSwizzle::R,
            vk::ComponentSwizzle::G,
            vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::A,
        ][component as usize],
    }
}

/// The mapping `mapping` asks for, with each identity component written as
/// `IDENTITY` (so an identity mapping compares equal to the default
/// `vk::ComponentMapping`). A word of 0 (a description the title left
/// zeroed, without the always-set bit) is the identity.
pub fn decode(mapping: u32) -> vk::ComponentMapping {
    if mapping & 0x1000 == 0 {
        return vk::ComponentMapping::default();
    }
    let own = [
        vk::ComponentSwizzle::R,
        vk::ComponentSwizzle::G,
        vk::ComponentSwizzle::B,
        vk::ComponentSwizzle::A,
    ];
    let pick = |c: u32| {
        let f = field(mapping, c);
        if f == own[c as usize] { vk::ComponentSwizzle::IDENTITY } else { f }
    };
    vk::ComponentMapping { r: pick(0), g: pick(1), b: pick(2), a: pick(3) }
}

/// The four swizzles of `m` (`vk::ComponentMapping` has no `PartialEq`).
pub fn parts(m: vk::ComponentMapping) -> [vk::ComponentSwizzle; 4] {
    [m.r, m.g, m.b, m.a]
}

/// Whether `mapping` is the identity (R, G, B, A).
#[inline]
pub fn is_identity(mapping: u32) -> bool {
    if mapping == DEFAULT || mapping & 0x1000 == 0 {
        return true;
    }
    let r = mapping & 7;
    let g = (mapping >> 3) & 7;
    let b = (mapping >> 6) & 7;
    let a = (mapping >> 9) & 7;
    (r == 0 || r >= 6) && (g == 1 || g >= 6) && (b == 2 || b >= 6) && (a == 3 || a >= 6)
}

static NOT_IDENTITY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts an SRV description (`format`, `dimension`, `mapping` = words 0-2)
/// whose mapping is not the identity, and logs the first ones and every
/// power of two after: the mapping is applied to the view only under
/// `VICTORY_SRV_SWIZZLE=1` ([`enabled`]).
pub fn note_srv(format: u32, dimension: u32, mapping: u32) {
    if is_identity(mapping) {
        return;
    }
    let n = NOT_IDENTITY.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if (n <= 16 || n.is_power_of_two()) && enabled() {
        tracing::info!(
            n,
            format,
            dimension,
            mapping = format_args!("{mapping:#x}"),
            swizzle = ?decode(mapping),
            "an SRV asks for a component mapping: applied (VICTORY_SRV_SWIZZLE=1)"
        );
    } else if n <= 16 || n.is_power_of_two() {
        tracing::info!(
            n,
            format,
            dimension,
            mapping = format_args!("{mapping:#x}"),
            swizzle = ?decode(mapping),
            "an SRV asks for a component mapping the view does not apply"
        );
    }
}

/// How many SRVs [`note_srv`] has seen with a mapping that is not the identity.
pub fn not_identity_count() -> u64 {
    NOT_IDENTITY.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::ComponentSwizzle as S;

    /// `D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(r, g, b, a)`.
    fn encode(r: u32, g: u32, b: u32, a: u32) -> u32 {
        r | g << 3 | b << 6 | a << 9 | 0x1000
    }

    #[test]
    fn the_default_is_the_identity() {
        assert_eq!(encode(0, 1, 2, 3), DEFAULT);
        assert!(is_identity(DEFAULT));
        assert!(is_identity(0));
        assert_eq!(parts(decode(DEFAULT)), parts(vk::ComponentMapping::default()));
    }

    #[test]
    fn broadcasts_and_forced_values_decode() {
        // (R, R, R, 1): a single-channel texture shown as grey.
        let grey = decode(encode(0, 0, 0, 5));
        assert_eq!((grey.r, grey.g, grey.b, grey.a), (S::IDENTITY, S::R, S::R, S::ONE));
        assert!(!is_identity(encode(0, 0, 0, 5)));
        // (B, G, R, A) and (0, 0, 0, A).
        let bgra = decode(encode(2, 1, 0, 3));
        assert_eq!((bgra.r, bgra.g, bgra.b, bgra.a), (S::B, S::IDENTITY, S::R, S::IDENTITY));
        let alpha = decode(encode(4, 4, 4, 3));
        assert_eq!((alpha.r, alpha.g, alpha.b, alpha.a), (S::ZERO, S::ZERO, S::ZERO, S::IDENTITY));
    }

    #[test]
    fn undefined_fields_stay_their_own_component() {
        let m = decode(encode(6, 7, 2, 3));
        assert_eq!(parts(m), parts(vk::ComponentMapping::default()));
    }

    #[test]
    fn every_encoding_round_trips_through_the_fields() {
        for r in 0..6 {
            for g in 0..6 {
                for b in 0..6 {
                    for a in 0..6 {
                        let m = decode(encode(r, g, b, a));
                        let want = |f: u32, own: u32| match f {
                            4 => S::ZERO,
                            5 => S::ONE,
                            f if f == own => S::IDENTITY,
                            f => [S::R, S::G, S::B, S::A][f as usize],
                        };
                        assert_eq!((m.r, m.g, m.b, m.a), (want(r, 0), want(g, 1), want(b, 2), want(a, 3)));
                    }
                }
            }
        }
    }
}
