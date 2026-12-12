//! Applying an SRV's `Shader4ComponentMapping` to the sampled `VkImageView`
//! (`VICTORY_SRV_SWIZZLE=1`, off by default).
//!
//! The mapping travels with the view's shape (`view_shape::ViewShape::swizzle`)
//! as a 12-bit [`code`]: 3 bits per output component, `0` = the component's
//! own (identity), `1..=4` = memory R/G/B/A, `5` = zero, `6` = one. The
//! identity mapping is code `0`, so every cache key of an identity view is
//! what it was before, and two SRVs of one image that ask for different
//! mappings key apart (`ViewShape::key`).
//!
//! A view that already needs a swizzle of its own (stencil read as D3D12's
//! `.r`/`.g`, a depth plane) gets the two [`compose`]d: the SRV picks from what
//! the view would show without it, as D3D12 picks from the format's memory
//! components. vodka (`skuza-oss/vodka`, GPL-3.0, D3D12-hosted, same title)
//! gets the same effect by handing `desc.Shader4ComponentMapping` to the host
//! (`crates/larp-gpu/src/byteviews.rs`, `descriptor/host.rs`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;
use vk::ComponentSwizzle as S;

use super::decode;

/// Whether a run applies SRV component mappings (`VICTORY_SRV_SWIZZLE=1`).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| enabled_from(std::env::var("VICTORY_SRV_SWIZZLE").ok().as_deref()))
}

/// [`enabled`] for a given value of the variable: on only for `1`.
pub fn enabled_from(var: Option<&str>) -> bool {
    var == Some("1")
}

fn swizzle_code(s: S) -> u16 {
    match s {
        S::R => 1,
        S::G => 2,
        S::B => 3,
        S::A => 4,
        S::ZERO => 5,
        S::ONE => 6,
        _ => 0,
    }
}

fn code_swizzle(c: u16) -> S {
    match c & 7 {
        1 => S::R,
        2 => S::G,
        3 => S::B,
        4 => S::A,
        5 => S::ZERO,
        6 => S::ONE,
        _ => S::IDENTITY,
    }
}

/// The compact code of a `VkComponentMapping` (identity components = `0`;
/// an explicit `R` in the R slot is written as identity, so equal mappings
/// have equal codes).
pub fn code_of(m: vk::ComponentMapping) -> u16 {
    let own = [S::R, S::G, S::B, S::A];
    let mut code = 0u16;
    for (i, s) in [m.r, m.g, m.b, m.a].into_iter().enumerate() {
        let s = if s == own[i] { S::IDENTITY } else { s };
        code |= swizzle_code(s) << (3 * i);
    }
    code
}

/// The compact code of a D3D12 `Shader4ComponentMapping` word; `0` for the
/// identity (and for a zeroed word, as [`decode`] reads it).
pub fn code(mapping: u32) -> u16 {
    code_of(decode(mapping))
}

/// The `VkComponentMapping` of a [`code`].
pub fn from_code(code: u16) -> vk::ComponentMapping {
    vk::ComponentMapping {
        r: code_swizzle(code),
        g: code_swizzle(code >> 3),
        b: code_swizzle(code >> 6),
        a: code_swizzle(code >> 9),
    }
}

/// The swizzle a stencil view already has (`ImageView::stencil_only`): D3D12's
/// stencil SRV formats show stencil in `.g`, and `.r` reads it here too.
pub const STENCIL_BASE: vk::ComponentMapping =
    vk::ComponentMapping { r: S::R, g: S::R, b: S::ZERO, a: S::ONE };

/// What a depth SRV shows in D3D12 (`R32_FLOAT_X8X24_TYPELESS`,
/// `R24_UNORM_X8_TYPELESS`, `R16_UNORM`): `(d, 0, 0, 1)`. Spelled out for a
/// swizzled depth view rather than left to the driver's fill of G/B/A.
pub const DEPTH_BASE: vk::ComponentMapping =
    vk::ComponentMapping { r: S::R, g: S::ZERO, b: S::ZERO, a: S::ONE };

/// `requested` applied on top of `base`: output component `i` shows what
/// `base` shows in the component `requested` names (`base`'s own `i` for
/// identity), or the constant `requested` forces.
pub fn compose(base: vk::ComponentMapping, requested: vk::ComponentMapping) -> vk::ComponentMapping {
    let own = [S::R, S::G, S::B, S::A];
    let base = [base.r, base.g, base.b, base.a];
    let resolved = |i: usize| if base[i] == S::IDENTITY { own[i] } else { base[i] };
    let pick = |i: usize, s: S| match s {
        S::IDENTITY => resolved(i),
        S::R => resolved(0),
        S::G => resolved(1),
        S::B => resolved(2),
        S::A => resolved(3),
        other => other,
    };
    let out = vk::ComponentMapping {
        r: pick(0, requested.r),
        g: pick(1, requested.g),
        b: pick(2, requested.b),
        a: pick(3, requested.a),
    };
    // Back to the canonical form (identity components as `IDENTITY`).
    from_code(code_of(out))
}

/// Distinct codes seen (a 4096-bit set) and swizzled views made.
static SEEN: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
static VIEWS: AtomicU64 = AtomicU64::new(0);
static SHAPES: AtomicU64 = AtomicU64::new(0);

/// Counts a resolved SRV shape carrying a non-identity `code`.
pub fn note_shape(code: u16) {
    if code == 0 {
        return;
    }
    SHAPES.fetch_add(1, Relaxed);
    let c = usize::from(code & 0xfff);
    SEEN[c / 64].fetch_or(1 << (c % 64), Relaxed);
}

/// Counts a `VkImageView` made with a non-identity SRV mapping applied.
pub fn note_view() {
    VIEWS.fetch_add(1, Relaxed);
}

/// `(name, value)` of the `srv_swizzle.*` counters: shapes stamped with a
/// mapping, distinct mappings, views made (one per image, mip, plane, format,
/// layers and mapping: the growth to watch).
pub fn counts() -> [(&'static str, u64); 3] {
    let distinct = SEEN.iter().map(|w| u64::from(w.load(Relaxed).count_ones())).sum();
    [("shapes", SHAPES.load(Relaxed)), ("distinct", distinct), ("views", VIEWS.load(Relaxed))]
}

#[cfg(test)]
mod tests {
    use super::super::{DEFAULT, parts};
    use super::*;

    fn encode(r: u32, g: u32, b: u32, a: u32) -> u32 {
        r | g << 3 | b << 6 | a << 9 | 0x1000
    }

    #[test]
    fn only_one_turns_it_on() {
        assert!(!enabled_from(None));
        assert!(!enabled_from(Some("0")));
        assert!(!enabled_from(Some("true")));
        assert!(enabled_from(Some("1")));
    }

    #[test]
    fn identity_is_code_zero_and_codes_round_trip() {
        assert_eq!(code(DEFAULT), 0);
        assert_eq!(code(0), 0);
        assert_eq!(code(encode(6, 7, 2, 3)), 0, "undefined fields are identity");
        let mut seen = std::collections::HashSet::new();
        for r in 0..6 {
            for g in 0..6 {
                for b in 0..6 {
                    for a in 0..6 {
                        let m = encode(r, g, b, a);
                        let c = code(m);
                        assert!(c < 1 << 12);
                        assert_eq!(parts(from_code(c)), parts(decode(m)));
                        assert!(seen.insert(c), "two mappings share code {c:#x}");
                    }
                }
            }
        }
        assert_eq!(seen.len(), 1296);
    }

    #[test]
    fn forced_values_become_zero_and_one() {
        let m = from_code(code(encode(4, 5, 0, 5)));
        assert_eq!(parts(m), [S::ZERO, S::ONE, S::R, S::ONE]);
    }

    #[test]
    fn composing_with_identity_changes_nothing() {
        let grey = from_code(code(encode(0, 0, 0, 5)));
        let id = vk::ComponentMapping::default();
        assert_eq!(parts(compose(id, grey)), parts(grey));
        assert_eq!(parts(compose(grey, id)), parts(grey));
        assert_eq!(parts(compose(STENCIL_BASE, id)), [S::IDENTITY, S::R, S::ZERO, S::ONE]);
    }

    #[test]
    fn a_stencil_view_keeps_stencil_where_the_srv_reads_g() {
        // (G, G, G, G) of `X24_TYPELESS_G8_UINT`: stencil in every component.
        let all_g = from_code(code(encode(1, 1, 1, 1)));
        assert_eq!(parts(compose(STENCIL_BASE, all_g)), [S::IDENTITY, S::R, S::R, S::R]);
        // (B, A, 0, 1) picks the base's zero and one.
        let ba = from_code(code(encode(2, 3, 4, 5)));
        assert_eq!(parts(compose(STENCIL_BASE, ba)), [S::ZERO, S::ONE, S::ZERO, S::ONE]);
    }

    #[test]
    fn a_depth_view_broadcasts_depth_and_fills_zero_one() {
        let grey = from_code(code(encode(0, 0, 0, 5)));
        assert_eq!(parts(compose(DEPTH_BASE, grey)), [S::IDENTITY, S::R, S::R, S::ONE]);
        let gba = from_code(code(encode(1, 2, 3, 0)));
        assert_eq!(parts(compose(DEPTH_BASE, gba)), [S::ZERO, S::ZERO, S::ONE, S::R]);
    }

    #[test]
    fn composing_is_selecting_twice() {
        // Brute force over every pair of codes on a 4-texel model.
        let texel = [10u32, 20, 30, 40];
        let apply = |m: vk::ComponentMapping, t: [u32; 4]| -> [u32; 4] {
            let pick = |i: usize, s: S| match s {
                S::IDENTITY => t[i],
                S::R => t[0],
                S::G => t[1],
                S::B => t[2],
                S::A => t[3],
                S::ZERO => 0,
                S::ONE => 1,
                _ => unreachable!(),
            };
            [pick(0, m.r), pick(1, m.g), pick(2, m.b), pick(3, m.a)]
        };
        let bases = [vk::ComponentMapping::default(), STENCIL_BASE, DEPTH_BASE, from_code(code(encode(2, 1, 0, 3)))];
        for base in bases {
            for r in 0..6 {
                for a in 0..6 {
                    let req = from_code(code(encode(r, 1, (r + a) % 6, a)));
                    let want = apply(req, apply(base, texel));
                    assert_eq!(apply(compose(base, req), texel), want);
                }
            }
        }
    }

    #[test]
    fn counters_count_distinct_codes() {
        let before = counts();
        note_shape(0);
        assert_eq!(counts()[0].1, before[0].1, "identity is not counted");
        note_shape(code(encode(0, 0, 0, 5)));
        note_shape(code(encode(0, 0, 0, 5)));
        let after = counts();
        assert_eq!(after[0].1, before[0].1 + 2);
        assert!(after[1].1 >= 1 && after[1].1 <= before[1].1 + 1);
    }
}
