//! Blend state conformance: the console's `D3D12_BLEND_DESC` and the register
//! words a description carries, read three ways and held to each other.
//!
//! A blend reaches this host in two numberings (D3D12's `D3D12_BLEND`, one
//! based, and GFX10's hardware field, zero based), and both end at Vulkan's
//! `BlendFactor`. A table off by one between them is not a subtle picture: a
//! target 1 whose mask is read from target 0's byte paints a channel of an
//! entire G-buffer, and a frame that blends `SRC1_COLOR` where the title asked
//! for the constant colour reads the second fragment output instead of
//! `OMSetBlendFactor`'s value.
//!
//! Tests only: this module has no code of its own. Writing them found the two
//! bugs the module doc describes, both now fixed:
//!
//! - `translate::blend_factor` read D3D12's 14 and 15 as `SRC1_COLOR` and
//!   `ONE_MINUS_SRC1_COLOR`. They are the constant colour `OMSetBlendFactor`
//!   sets; the second fragment output's factors are 16..19, and 20/21 are the
//!   constant's own alpha. It also accepted 12 and 13, which no `D3D12_BLEND`
//!   value occupies. A title blending against its constant colour therefore got
//!   a second-output read, and a dual-source blend was refused.
//! - The per-target `RenderTargetWriteMask` was never read out of the blend
//!   description: every pipeline was described with `0xf` for all eight targets
//!   (`pipeline::writes_of` now carries the description's own). A pipeline that
//!   masks a channel off painted it anyway.

use std::sync::Arc;

use ash::vk;
use victory_vulkan::dynamic::DynamicState;
use victory_vulkan::stream::Command;
use victory_vulkan::translate;

use crate::pipeline::draw_state::State;
use crate::pipeline::dynamic::block_in;
use crate::pipeline::stream_state;

/// A list with a pipeline bound, which is all a state block needs to exist.
fn bound() -> State {
    State { bind: Some((Command::Barrier(Vec::new()), Arc::from([]))), ..State::default() }
}

/// The `CB_BLEND0_CONTROL` word a hardware colour factor `factor` makes.
fn control(factor: u32) -> u32 {
    0x8000_0000 // DISABLE_ROP3, which every control the title sends carries
        | 1 << 30 // ENABLE
        | factor // colour source [4:0]
        | 1 << 8 // colour destination: ONE
        | 1 << 16 // alpha source: ONE
        | 1 << 24 // alpha destination: ONE
}

/// The hardware's number for a `D3D12_BLEND`, as `stream_state::factor` maps
/// it: D3D12's 1-11 are the hardware's 0-10, its 16-21 are 15-20, and the two
/// constant-colour factors sit at 13 and 14 (12 is unused by both).
fn hardware(d3d: u32) -> u32 {
    match d3d {
        14 => 13,
        15 => 14,
        _ => d3d - 1,
    }
}

/// `D3D12_BLEND` is read in D3D12's own numbering all the way to Vulkan.
///
/// The wrong behaviour: taking 14 and 15 for the second fragment output
/// (`SRC1_COLOR`, `ONE_MINUS_SRC1_COLOR`) as D3D12 numbers them, when 14 and 15
/// are the constant colour `OMSetBlendFactor` sets. A dual-source lerp then
/// reads the second output where the title meant a constant, and the
/// second-output factors at 16-19 are refused outright (the pipeline is lost,
/// or the target is left opaque).
#[test]
fn every_d3d12_blend_factor_is_the_same_vulkan_factor_by_both_tables() {
    let _serial = crate::test_serial::lock();
    let mut seen = Vec::new();
    for d3d in 1..=21u32 {
        let direct = translate::blend_factor(d3d);
        let stream = stream_state::factor(d3d);
        assert_eq!(
            direct.is_ok(),
            stream.is_some(),
            "card {d3d}: the two tables disagree about whether it is a factor"
        );
        let Ok(direct) = direct else { continue };
        assert_eq!(stream, Some(hardware(d3d)), "card {d3d}");
        let word = control(hardware(d3d));
        let blend = translate::gfx10_blend(word).expect("an enabled control");
        assert_eq!(blend.src, direct, "card {d3d}: the register word against the number");
        assert_eq!(blend.dst, vk::BlendFactor::ONE);
        seen.push((d3d, direct));
    }
    // Each card is a different factor, so no two cases collapse into one.
    let mut names: Vec<_> = seen.iter().map(|&(_, f)| format!("{f:?}")).collect();
    names.sort();
    names.dedup();
    assert_eq!(names.len(), seen.len(), "{seen:?}");

    // D3D12's own names, spelled out: the four inverse forms, the saturated
    // source alpha, the constant colour and the second output.
    let want = [
        (3, vk::BlendFactor::SRC_COLOR),
        (4, vk::BlendFactor::ONE_MINUS_SRC_COLOR),
        (8, vk::BlendFactor::ONE_MINUS_DST_ALPHA),
        (10, vk::BlendFactor::ONE_MINUS_DST_COLOR),
        (11, vk::BlendFactor::SRC_ALPHA_SATURATE),
        (14, vk::BlendFactor::CONSTANT_COLOR),
        (15, vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR),
        (16, vk::BlendFactor::SRC1_COLOR),
        (19, vk::BlendFactor::ONE_MINUS_SRC1_ALPHA),
        (20, vk::BlendFactor::CONSTANT_ALPHA),
        (21, vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA),
    ];
    for (d3d, factor) in want {
        assert_eq!(translate::blend_factor(d3d).unwrap(), factor, "card {d3d}");
    }
}

/// A number D3D12 does not have is refused by name, never defaulted.
///
/// The wrong behaviour: an `_ => ONE` arm in either table, which turns an
/// unreadable byte of the title's description into a target that draws its own
/// colour at full strength over the scene instead of being refused.
#[test]
fn a_number_d3d12_does_not_have_is_refused() {
    let _serial = crate::test_serial::lock();
    for bad in [0, 12, 13, 22, 32, 64] {
        assert!(translate::blend_factor(bad).is_err(), "D3D12 blend {bad}");
        assert_eq!(stream_state::factor(bad), None, "D3D12 blend {bad}");
    }
    // Zero is the hole the console's own blocks carry: a factor the title never
    // wrote, which must not be read as `ZERO`.
    assert!(translate::blend_factor(0).is_err());
}

/// The blend operation is the hardware's function, not D3D12's number.
///
/// The wrong behaviour: passing `D3D12_BLEND_OP`'s 2-5 through as GFX10's
/// 1,4,2,3, which swaps subtract with reverse-subtract and minimum with
/// maximum — a shadow's `MIN` blend becomes `MAX` and darkens everything the
/// pass touches.
#[test]
fn every_d3d12_blend_op_is_the_hardware_function() {
    let _serial = crate::test_serial::lock();
    let want = [
        (1u32, 0u32, vk::BlendOp::ADD),
        (2, 1, vk::BlendOp::SUBTRACT),
        (3, 4, vk::BlendOp::REVERSE_SUBTRACT),
        (4, 2, vk::BlendOp::MIN),
        (5, 3, vk::BlendOp::MAX),
    ];
    for (d3d, hardware_op, op) in want {
        assert_eq!(stream_state::combine(d3d), Some(hardware_op), "operation {d3d}");
        assert_eq!(translate::blend_op(d3d).unwrap(), op, "operation {d3d}");
        let word = control(1) | hardware_op << 5;
        let blend = translate::gfx10_blend(word).expect("an enabled control");
        // The control's factors are ONE on both sides: only the function moves
        // with the operation's number.
        assert_eq!(
            (blend.op, blend.src, blend.dst),
            (op, vk::BlendFactor::ONE, vk::BlendFactor::ONE)
        );
    }
    for bad in [0, 6, 7, 8] {
        assert!(translate::blend_op(bad).is_err(), "operation {bad}");
        assert_eq!(stream_state::combine(bad), None, "operation {bad}");
    }
}

/// A target that names separate alpha factors keeps them, and one that does not
/// blends alpha as colour.
///
/// The wrong behaviour: dropping the separate-alpha bit, so a target that
/// blends `ONE, ONE_MINUS_SRC_ALPHA` in colour and `ONE, ZERO` in alpha — the
/// premultiplied blit the title's own words carry — writes colour into the
/// alpha of every glyph it draws, which is the mask the next pass reads.
#[test]
fn separate_alpha_factors_are_their_own_and_the_rest_follows_the_colour() {
    let _serial = crate::test_serial::lock();
    // Colour: SRC_ALPHA over ONE_MINUS_SRC_ALPHA (4, 5); alpha: ONE and ZERO
    // (1, 0), which is the premultiplied blit's own word.
    let word = 0x8000_0000 | 1 << 30 | 1 << 29 | 4 | 5 << 8 | 1 << 16;
    let blend = victory_vulkan::translate::gfx10_blend(word).expect("enabled");
    let equation = blend.equation();
    assert_eq!(equation.src_color, vk::BlendFactor::SRC_ALPHA);
    assert_eq!(equation.dst_color, vk::BlendFactor::ONE_MINUS_SRC_ALPHA);
    assert_eq!(equation.src_alpha, vk::BlendFactor::ONE);
    assert_eq!(equation.dst_alpha, vk::BlendFactor::ZERO);

    let ours = victory_vulkan::pipeline::Blend {
        src: vk::BlendFactor::SRC_ALPHA,
        dst: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        op: vk::BlendOp::ADD,
        alpha: None,
    };
    let equation = ours.equation();
    assert_eq!(
        (equation.src_alpha, equation.dst_alpha, equation.alpha_op),
        (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE_MINUS_SRC_ALPHA, vk::BlendOp::ADD),
        "with no separate alpha, alpha is the colour's"
    );
}

/// A pass writes each target with its own mask, target 1's not target 0's.
///
/// The wrong behaviour: one `RenderTargetWriteMask` for the whole pass, or a
/// list read one target early — a pass that writes RGB to target 0 and only
/// alpha to target 1 then paints target 1's red, green and blue with its
/// shader's output, which is a whole channel of a G-buffer and is not visible
/// as an error anywhere in the frame.
#[test]
fn a_pass_writes_each_target_with_its_own_mask() {
    let _serial = crate::test_serial::lock();
    let state = State { writes: Arc::from([0x7u8, 0x8, 0xf]), ..bound() };
    let block = block_in(&state, 3, false).expect("a bound list");
    let masks = block
        .iter()
        .find_map(|call| match call {
            DynamicState::ColorWriteMask { first, masks } => Some((*first, masks.clone())),
            _ => None,
        })
        .expect("a block sets every target's mask");
    assert_eq!(masks.0, 0, "the masks start at target 0");
    assert_eq!(
        masks.1,
        [
            vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B,
            vk::ColorComponentFlags::A,
            vk::ColorComponentFlags::RGBA,
        ]
    );
    assert_eq!(block.len(), crate::pipeline::dynamic::BLOCK, "the mask call is one, before depth and stencil");
    // Two lists' states do not share the masks.
    let plain = block_in(&bound(), 3, false).unwrap();
    let plain = plain.iter().find_map(|call| match call {
        DynamicState::ColorWriteMask { masks, .. } => Some(masks.clone()),
        _ => None,
    });
    assert_eq!(plain, Some(vec![vk::ColorComponentFlags::RGBA; 3]), "nothing described, every channel");
}

/// A mask byte's four bits are red, green, blue and alpha, in that order.
///
/// The wrong behaviour: reading D3D12's mask byte as Vulkan's flags wholesale
/// (`ColorComponentFlags::from_bits_truncate`), which drops alpha on a four-bit
/// mask the header spells `0xf` — or, with the low nibble shifted, writing blue
/// into green on every target of the frame.
#[test]
fn a_mask_byte_is_read_bit_by_bit() {
    let _serial = crate::test_serial::lock();
    use ash::vk::ColorComponentFlags as F;
    let want = [
        (0x0u8, F::empty()),
        (0x1, F::R),
        (0x2, F::G),
        (0x4, F::B),
        (0x8, F::A),
        (0x3, F::R | F::G),
        (0x7, F::R | F::G | F::B),
        (0x8, F::A),
        (0xf, F::RGBA),
    ];
    for (mask, flags) in want {
        assert_eq!(victory_vulkan::dynamic::color_write_mask(mask), flags, "mask {mask:#x}");
    }
    // Every other bit of the byte is nothing, not an unknown flag.
    assert_eq!(victory_vulkan::dynamic::color_write_mask(0xf0), F::empty());
}

/// A stream's `D3D12_BLEND_DESC` gives every target's own mask, in order.
///
/// The wrong behaviour: one target stride for the description and another for
/// the mask, so target 1's mask is read out of target 0's description (40 bytes
/// each, the mask at byte 36) — a pass with eight targets then repeats one
/// target's channels across the whole G-buffer.
#[test]
fn a_streams_masks_are_each_targets_own_byte() {
    let _serial = crate::test_serial::lock();
    let mut desc = vec![0u8; 8 + 8 * 40];
    // IndependentBlendEnable, so the targets may differ.
    desc[4] = 1;
    let masks = [0x7u8, 0x8, 0x1, 0x2, 0x4, 0xf, 0x0, 0x3];
    for (target, mask) in masks.iter().enumerate() {
        desc[8 + target * 40 + 36] = *mask;
    }
    // SAFETY: a whole description of eight targets.
    let read = unsafe { stream_state::writes(desc.as_ptr()) };
    assert_eq!(read, masks);
    let mut block = [0u32; 82];
    block[2..12].copy_from_slice(&[1, 0, 5, 6, 1, 2, 6, 1, 0, 0xf]);
    // SAFETY: a whole `D3D12_BLEND_DESC`, whose target 0 is words 2..12.
    let word = unsafe { stream_state::blend(block.as_ptr().cast()) };
    assert_eq!(word, Some(0xe501_0504), "the blend is the same target 0 the mask is");
}

/// Alpha-to-coverage is not a blend factor, and a mask is not a blend value.
///
/// The wrong behaviour: mapping `D3D12_BLEND_ALPHA_TO_COVERAGE` (which is not a
/// `D3D12_BLEND` at all) onto a factor, so a pipeline created with the
/// alpha-to-coverage switch in the blend slot blends its target instead of
/// covering it — or, with the write mask left in the pipeline, a stream's
/// per-target byte silently ignored (`COLOR_WRITE_MASK_EXT` dynamic).
#[test]
fn alpha_to_coverage_is_its_own_bit_and_not_a_factor() {
    let _serial = crate::test_serial::lock();
    // `AlphaToCoverageEnable` is word 0 of a `D3D12_BLEND_DESC`, and setting it
    // leaves the targets' blend controls exactly as they were: it is coverage,
    // not a factor, and a table that read it as one would blend the target.
    let mut desc = [0u32; 82];
    desc[2..12].copy_from_slice(&[1, 1, 5, 6, 1, 2, 6, 1, 0, 0xf]);
    // SAFETY: a whole `D3D12_BLEND_DESC`.
    let off = unsafe { stream_state::blend(desc.as_ptr().cast()) };
    desc[0] = 1;
    // SAFETY: as above.
    let on = unsafe { stream_state::blend(desc.as_ptr().cast()) };
    assert_eq!(on, off, "alpha to coverage is not a blend value");
    assert_eq!(on, Some(0xe501_0504));

    // And no factor number means it: both tables are closed over D3D12_BLEND's
    // own members, and coverage is not one of them.
    assert_eq!(translate::blend_factor(11).unwrap(), vk::BlendFactor::SRC_ALPHA_SATURATE);
    for n in [22u32, 23, 24, 25, 32] {
        assert!(translate::blend_factor(n).is_err(), "factor {n}");
        assert_eq!(stream_state::factor(n), None, "factor {n}");
    }
}

/// `0xe1000504` (the ped overlay `PS_DeferredPedTexturedNC` 703c0f712b48e338): colour
/// `SRC_ALPHA, INV_SRC_ALPHA, ADD`, alpha `ZERO, ONE, ADD` (separate-alpha bit set) keeps the
/// target's alpha (the material id of RT0.a). The alpha factors must reach Vulkan unchanged
/// through the dynamic block a draw is sent (`block_in`), the register decode and the static
/// pipeline attachment (the non-dynamic fallback).
#[test]
fn a_separate_alpha_blend_that_keeps_the_destination_alpha_reaches_every_path() {
    let _serial = crate::test_serial::lock();
    const PED_OVERLAY: u32 = 0xe100_0504;
    let want = (vk::BlendFactor::ZERO, vk::BlendFactor::ONE, vk::BlendOp::ADD);
    let blend = translate::gfx10_blend(PED_OVERLAY).expect("enabled");
    assert_eq!((blend.src, blend.dst), (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE_MINUS_SRC_ALPHA));
    assert_eq!(blend.alpha, Some(want));
    let a = blend.attachment();
    assert_eq!((a.src_alpha_blend_factor, a.dst_alpha_blend_factor, a.alpha_blend_op), want);
    let state = State { blend: Some(PED_OVERLAY), ..bound() };
    let block = block_in(&state, 6, true).expect("a bound list");
    let eqs = block
        .iter()
        .find_map(|c| match c {
            DynamicState::ColorBlendEquation { equations, .. } => Some(equations.clone()),
            _ => None,
        })
        .expect("a blend equation call");
    assert_eq!(eqs.len(), 6);
    assert_eq!((eqs[0].src_alpha, eqs[0].dst_alpha, eqs[0].alpha_op), want);
    assert_eq!((eqs[0].src_color, eqs[0].dst_color), (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE_MINUS_SRC_ALPHA));
}

#[test]
fn all_four_src1_factors_are_detected_and_rewritten_to_src_twins() {
    let _serial = crate::test_serial::lock();
    use victory_vulkan::dynamic::BlendEquation;
    use vk::BlendFactor as F;
    let pairs = [
        (F::SRC1_COLOR, F::SRC_COLOR),
        (F::ONE_MINUS_SRC1_COLOR, F::ONE_MINUS_SRC_COLOR),
        (F::SRC1_ALPHA, F::SRC_ALPHA),
        (F::ONE_MINUS_SRC1_ALPHA, F::ONE_MINUS_SRC_ALPHA),
    ];
    let base = BlendEquation::opaque();
    assert!(!base.reads_src1());
    for (src1, twin) in pairs {
        for eq in [
            BlendEquation { src_color: src1, ..base },
            BlendEquation { dst_color: src1, ..base },
            BlendEquation { src_alpha: src1, ..base },
            BlendEquation { dst_alpha: src1, ..base },
        ] {
            assert!(eq.reads_src1(), "{eq:?}");
            let safe = eq.without_src1();
            assert!(!safe.reads_src1(), "{safe:?}");
            assert!(
                [safe.src_color, safe.dst_color, safe.src_alpha, safe.dst_alpha].contains(&twin),
                "{src1:?} -> {twin:?}: {safe:?}"
            );
        }
    }
}

#[test]
fn integer_render_targets_disable_blend_while_unorm_srgb_and_float_keep_it() {
    let _serial = crate::test_serial::lock();
    use vk::Format as F;
    let formats = vec![
        F::R8_UINT.as_raw(),
        F::R8_SINT.as_raw(),
        F::R16_UINT.as_raw(),
        F::R16G16_SINT.as_raw(),
        F::R32_UINT.as_raw(),
        F::R32G32B32A32_UINT.as_raw(),
        F::A2B10G10R10_UNORM_PACK32.as_raw(),
        F::R8G8B8A8_SRGB.as_raw(),
    ];
    let enabled = control(1);
    let state = State {
        blend: Some(enabled),
        blend_rest: Arc::from([enabled; 7]),
        formats: Some(Arc::new((formats, None))),
        ..bound()
    };
    let block = block_in(&state, 8, false).expect("a bound list");
    let flags = block
        .iter()
        .find_map(|c| match c {
            DynamicState::ColorBlendEnable { enable, .. } => Some(enable.clone()),
            _ => None,
        })
        .expect("blend enable call");
    assert_eq!(flags, [false, false, false, false, false, false, true, true]);

    let float_formats = vec![F::B10G11R11_UFLOAT_PACK32.as_raw(), F::R16G16B16A16_SFLOAT.as_raw(), F::R32G32B32A32_SFLOAT.as_raw()];
    let state = State {
        blend: Some(enabled),
        blend_rest: Arc::from([enabled; 2]),
        formats: Some(Arc::new((float_formats, None))),
        ..bound()
    };
    let block = block_in(&state, 3, false).expect("a bound list");
    let flags = block.iter().find_map(|c| match c {
        DynamicState::ColorBlendEnable { enable, .. } => Some(enable.clone()),
        _ => None,
    });
    assert_eq!(flags, Some(vec![true, true, true]));
}

#[test]
fn dual_source_blend_keeps_src1_on_target_zero_and_zeroes_other_write_masks() {
    let _serial = crate::test_serial::lock();
    if !crate::pipeline::dual_source::supported() {
        return;
    }
    // Target 0: SRC1_COLOR (hw 15) * src + ONE * dst.
    let state = State {
        blend: Some(control(15)),
        writes: Arc::from([0xfu8, 0xf, 0xf]),
        ..bound()
    };
    let block = block_in(&state, 3, false).expect("a bound list");
    let eqs = block
        .iter()
        .find_map(|c| match c {
            DynamicState::ColorBlendEquation { equations, .. } => Some(equations.clone()),
            _ => None,
        })
        .expect("blend equations");
    assert_eq!(eqs[0].src_color, vk::BlendFactor::SRC1_COLOR);
    let masks = block
        .iter()
        .find_map(|c| match c {
            DynamicState::ColorWriteMask { masks, .. } => Some(masks.clone()),
            _ => None,
        })
        .expect("color write masks");
    assert_eq!(
        masks,
        [vk::ColorComponentFlags::RGBA, vk::ColorComponentFlags::empty(), vk::ColorComponentFlags::empty()]
    );
}

#[test]
fn disabled_and_unassigned_gfx10_blend_words_return_none() {
    let _serial = crate::test_serial::lock();
    assert!(translate::gfx10_blend(0x8000_0000 | 1 | 1 << 8).is_none(), "ENABLE=0 disables blend");
    assert!(translate::gfx10_blend(control(12)).is_none(), "hw factor 12 is unassigned");
    assert!(translate::gfx10_blend(control(21)).is_none(), "hw factor 21 is unassigned");
    assert!(translate::gfx10_blend(control(1) | 5 << 5).is_none(), "hw op 5 is unassigned");
    assert!(translate::gfx10_blend(control(1) | 7 << 5).is_none(), "hw op 7 is unassigned");
}
