//! Which binds are the dual-source variant, the equations a device without
//! `dualSrcBlend` gets, and that every other pipeline key is what it was.

use super::*;
use ash::vk;

/// The title's transmission blend (`bs3` capture: `[1, 15, 0, 1, 17, 0]` in
/// Vulkan's numbers): colour `ONE + dst * SRC1_COLOR`, alpha `ONE + dst * SRC1_ALPHA`.
const TRANSMISSION: u32 = 1 | 15 << 8 | 1 << 16 | 17 << 24 | 1 << 29 | 1 << 30;
/// Scaleform's text: `SRC_ALPHA, ONE_MINUS_SRC_ALPHA`.
const ALPHA: u32 = 0xe501_0504;

fn with_blend(blend: Option<u32>) -> State {
    State { blend, ..State::default() }
}

#[test]
fn only_a_target_zero_blend_reading_src1_is_dual_source() {
    let _serial = crate::test_serial::lock();
    assert!(reads_src1(&with_blend(Some(TRANSMISSION))));
    assert!(!reads_src1(&with_blend(Some(ALPHA))));
    assert!(!reads_src1(&with_blend(Some(0x8000_0000))), "blending off");
    assert!(!reads_src1(&with_blend(None)));
    // Targets 1..7 never make the variant: `maxFragmentDualSrcAttachments` is 1.
    let rest = State { blend_rest: std::sync::Arc::from([TRANSMISSION]), ..with_blend(Some(ALPHA)) };
    assert!(!reads_src1(&rest));
    assert_eq!(wanted(&with_blend(Some(TRANSMISSION))), supported());
}

#[test]
fn src1_stays_only_on_target_zero_of_a_device_that_has_it() {
    let _serial = crate::test_serial::lock();
    let eq = victory_vulkan::translate::gfx10_blend(TRANSMISSION).unwrap().equation();
    assert_eq!(equation_with(0, eq, true), eq);
    let fallback = equation_with(0, eq, false);
    assert!(!fallback.reads_src1());
    assert_eq!((fallback.dst_color, fallback.dst_alpha), (vk::BlendFactor::SRC_COLOR, vk::BlendFactor::SRC_ALPHA));
    assert!(!equation_with(1, eq, true).reads_src1());
    let plain = victory_vulkan::translate::gfx10_blend(ALPHA).unwrap().equation();
    for (at, on) in [(0, true), (0, false), (3, true)] {
        assert_eq!(equation_with(at, plain, on), plain);
    }
}

/// What `key_with_vertex` streamed before this change, for a bind with no
/// shaders: a non-dual key must still be exactly this digest.
fn key_before(color: &[i32], depth: Option<i32>, topology: u32, draw: &State) -> u128 {
    let mut h = xxhash_rust::xxh3::Xxh3::new();
    for w in [0u32, color.len() as u32] {
        h.update(&w.to_le_bytes());
    }
    for &c in color {
        h.update(&(c as u32).to_le_bytes());
    }
    for w in [u32::from(depth.is_some()), depth.unwrap_or(0) as u32, topology, draw.int_inputs, 0] {
        h.update(&w.to_le_bytes());
    }
    h.digest128()
}

#[test]
fn the_variant_has_its_own_key_and_every_other_key_is_unchanged() {
    let _serial = crate::test_serial::lock();
    let key = |d: &State| super::super::vulkan::key_with_vertex(&[], &[97], Some(40), 4, d);
    for plain in [with_blend(None), with_blend(Some(ALPHA)), with_blend(Some(0x8000_0000))] {
        assert_eq!(key(&plain), key_before(&[97], Some(40), 4, &plain));
    }
    let dual = with_blend(Some(TRANSMISSION));
    if supported() {
        assert_ne!(key(&dual), key(&with_blend(Some(ALPHA))));
    } else {
        assert_eq!(key(&dual), key_before(&[97], Some(40), 4, &dual));
    }
}

/// A pixel module with outputs at `Location 0` and `1` is rewritten; one with
/// only `Location 0` is used as it is.
#[test]
fn the_pixel_module_is_rewritten_only_when_it_has_a_second_output() {
    let _serial = crate::test_serial::lock();
    let module = super::super::dual_source_spirv::tests::pixel;
    let two = module(&[0, 1]);
    let dual = pixel("0123456789abcdef", &two).expect("rewritten");
    assert_ne!(dual, two);
    assert_eq!(pixel("0123456789abcdef", &module(&[0])), None);
}

/// A dual-source bind writes target 0 only, and keeps `SRC1_*` there (with the feature).
#[test]
fn a_dual_source_block_writes_target_zero_only() {
    let _serial = crate::test_serial::lock();
    use victory_vulkan::dynamic::DynamicState;
    let bind = Some((victory_vulkan::stream::Command::Barrier(Vec::new()), std::sync::Arc::from([])));
    let state = State { bind, ..with_blend(Some(TRANSMISSION)) };
    let block = super::super::dynamic::block_in(&state, 2, false).expect("a bound list");
    let masks = block.iter().find_map(|c| match c { DynamicState::ColorWriteMask { masks, .. } => Some(masks.clone()), _ => None }).unwrap();
    let eqs = block.iter().find_map(|c| match c { DynamicState::ColorBlendEquation { equations, .. } => Some(equations.clone()), _ => None }).unwrap();
    assert_eq!(eqs[0].reads_src1(), supported());
    if supported() {
        assert_eq!(masks[1], vk::ColorComponentFlags::empty());
    }
    assert_ne!(masks[0], vk::ColorComponentFlags::empty());
    let plain = State { blend: Some(ALPHA), ..state };
    let block = super::super::dynamic::block_in(&plain, 2, false).unwrap();
    let masks = block.iter().find_map(|c| match c { DynamicState::ColorWriteMask { masks, .. } => Some(masks.clone()), _ => None }).unwrap();
    assert!(masks.iter().all(|m| *m == vk::ColorComponentFlags::RGBA));
}

/// The bind's variant (its key, `wanted`) and the block a list sends for the same state agree on
/// every `CB_BLEND0_CONTROL` word: a pipeline without `Location 0 Index 1` is never drawn with an
/// `SRC1_*` factor on target 0, and the dual variant never without one (b4/b5 hang audit).
#[test]
fn the_variant_and_the_dynamic_equation_agree_for_every_blend_word() {
    let _serial = crate::test_serial::lock();
    use victory_vulkan::dynamic::DynamicState;
    let bind = || Some((victory_vulkan::stream::Command::Barrier(Vec::new()), std::sync::Arc::from([])));
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut duals = 0;
    for k in 0..20_000u32 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        // Factors 0..31 in each field, blending on, separate alpha on half the time.
        let word = if k < 32 { 1 | k << 8 | 1 << 30 } else { (x as u32) | 1 << 30 };
        for colors in [1usize, 3] {
            let state = State { bind: bind(), blend_rest: std::sync::Arc::from([word, word]), ..with_blend(Some(word)) };
            let Some(block) = super::super::dynamic::block_in(&state, colors, false) else { continue };
            let eqs = block
                .iter()
                .find_map(|c| match c { DynamicState::ColorBlendEquation { equations, .. } => Some(equations.clone()), _ => None })
                .unwrap();
            assert_eq!(eqs[0].reads_src1(), wanted(&state), "word {word:#x}");
            assert!(eqs[1..].iter().all(|e| !e.reads_src1()), "word {word:#x}: SRC1 on a target past 0");
            duals += usize::from(wanted(&state));
        }
    }
    assert!(duals > 0 || !supported(), "the sweep reached dual-source words");
}
