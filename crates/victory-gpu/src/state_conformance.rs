//! Conformance of the state translation a title's words go through, checked
//! against the console's own tables rather than against a frame.
//!
//! A comparison function reaches this host in two numberings: the hardware's
//! three-bit field (0 `NEVER` .. 7 `ALWAYS`) in a shader's sampler words, and
//! D3D12's one-based `D3D12_COMPARISON_FUNC` (1 `NEVER` .. 8 `ALWAYS`) in a
//! pipeline description. Both arrive at Vulkan's `CompareOp` through separate
//! tables, and the two have to agree. A shadow atlas is where a disagreement
//! shows: it samples with a comparison filter and covers what falls outside
//! the map with a border colour, so a function off by one compares against the
//! wrong side of the stored depth, and a border of the wrong colour lights the
//! edge of every shadow.
//!
//! The blend state goes through two tables as well (a stream's `D3D12_BLEND`
//! numbers into the hardware's, then into Vulkan's), and [`blend`] holds the
//! two to each other.
//!
//! Tests only: this module has no code of its own.

mod blend;
mod depth;
mod stencil;
use victory_shader::binding::StaticSampler;
use victory_vulkan::depth_stencil::DepthStencil;
use victory_vulkan::dynamic::DynamicState;
use victory_vulkan::translate;

/// The depth compare a `DB_DEPTH_CONTROL` word states, as the dynamic state a
/// list sends for it: `depth_stencil`'s zfunc field (bits 4-6), read in the
/// hardware's own 0-7 numbering.
fn console_compare(code: u32) -> DynamicState {
    let states = DepthStencil::from_words([code << 4, 0, 0]).dynamic_states();
    states[2].clone()
}

/// A comparison sampler compares with the function its words name.
///
/// The wrong behaviour: reading the three-bit field as D3D12's one-based
/// `D3D12_COMPARISON_FUNC`, which turns a shadow test of `NEVER` (`0`) into
/// `LESS_OR_EQUAL` and leaves the whole atlas comparing against the far plane
/// instead of ignoring it — every fragment that should be unshadowed is
/// shadowed, and the debug layer sees a comparison filter with the wrong
/// function.
#[test]
fn a_comparison_function_is_read_in_the_numbering_its_own_table_uses() {
    let _serial = crate::test_serial::lock();
    for code in 0..=7u32 {
        let mut words = [0u32; 4];
        // `SQ_IMG_SAMP_WORD0` bits 12-14: the hardware's function field.
        words[0] = code << 12;
        let sampler = StaticSampler::from_words(words);
        assert_eq!(sampler.comparison, code + 1, "function {code}, as D3D12 names it");
        let translated = DynamicState::DepthCompare(
            translate::compare(sampler.comparison).expect("1..=8 is every D3D12 function"),
        );
        assert_eq!(
            translated,
            console_compare(code),
            "function {code}: the sampler's translation against the state block's"
        );
    }
    // Zero in a pipeline description is D3D12's "not stated", which is
    // less-or-equal — not the hardware's `NEVER`, which is what a comparison
    // sampler's words spell as `0`.
    let unstated = DynamicState::DepthCompare(translate::compare(0).expect("the default"));
    assert_eq!(unstated, console_compare(3), "zero is less or equal");
    assert_ne!(unstated, console_compare(0), "zero is not never");

    // An unknown function is refused by name rather than defaulted to one that
    // would quietly pass or fail every comparison.
    assert!(translate::compare(9).is_err());
}

/// A shadow atlas's border is the colour its words name, and the clamp that
/// reaches it is D3D12's border clamp.
///
/// The wrong behaviour: a border colour type reaching `D3D12_STATIC_BORDER_COLOR`
/// unchanged, so a custom border (`3`, a table entry this backend has no
/// form for) is a value D3D12 does not have and the root signature is refused —
/// or, worse, taking the custom case for `OPAQUE_WHITE` and drawing a lit
/// border around every shadow.
#[test]
fn a_shadow_atlas_border_keeps_its_colour_and_its_clamp() {
    let _serial = crate::test_serial::lock();
    // 0 transparent black, 1 opaque black, 2 opaque white, 3 custom; the last
    // has no D3D12 form and falls back to transparent black.
    for (colour, want) in [(0u32, 0u32), (1, 1), (2, 2), (3, 0)] {
        let mut words = [0u32; 4];
        // Address U is the hardware's 6, clamp to border, so the border colour
        // is what a texel outside the atlas reads.
        words[0] = 6;
        // `SQ_IMG_SAMP_WORD3` bits 30-31: the border colour type.
        words[3] = colour << 30;
        let sampler = StaticSampler::from_words(words);
        assert_eq!(sampler.border, want, "border colour type {colour}");
        assert!(
            sampler.border <= 2,
            "a value D3D12_STATIC_BORDER_COLOR does not have"
        );
        // D3D12_TEXTURE_ADDRESS_MODE_BORDER is 4, and the hardware's clamp
        // (3) is D3D12's CLAMP (3); U is the axis these words set, so the two
        // unstated axes stay WRAP (1) rather than being borrowed from U.
        assert_eq!(
            sampler.address,
            [4, 1, 1],
            "clamp to border is D3D12's BORDER, and an unstated axis wraps"
        );
    }

    // Opaque white and opaque black are two colours, whatever an off-by-one
    // between the two tables would say.
    let mut white = [0u32; 4];
    white[3] = 2 << 30;
    let mut black = [0u32; 4];
    black[3] = 1 << 30;
    assert_ne!(
        StaticSampler::from_words(white).border,
        StaticSampler::from_words(black).border
    );
}
