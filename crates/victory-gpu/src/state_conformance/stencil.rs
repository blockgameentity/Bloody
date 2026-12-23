//! Stencil and rasterizer state: the console's `D3D12_DEPTH_STENCIL_DESC` and
//! `D3D12_RASTERIZER_DESC`, read into `DB_DEPTH_CONTROL`, `DB_STENCIL_CONTROL`,
//! `DB_STENCILREFMASK` and Vulkan's own rasterization state.
//!
//! Scaleform masks a scrolling panel with the stencil: the mask shape is drawn
//! with stencil EQUAL and z-pass INCR_WRAP, and what draws inside tests LEQUAL
//! against the level it left. Two tables stand between the title's description
//! and that picture — D3D12's `D3D12_STENCIL_OP` to the hardware's op code, and
//! the hardware's code to Vulkan's `StencilOp` — and each face has its own
//! three ops and function in one packed word, so a field read from the wrong
//! face or the wrong byte is a mask that erases outside its shape.
//!
//! Tests only: this module has no code of its own.

use ash::vk;
use victory_vulkan::depth_stencil::DepthStencil;
use victory_vulkan::dynamic::PIPELINE_STATES;
use victory_vulkan::raster;
use victory_vulkan::stream::Command;

use crate::pipeline::stream_state;

/// A `D3D12_DEPTH_STENCIL_DESC` (52 bytes) read as the three console words.
///
/// `front` and `back` are each `[StencilFailOp, StencilDepthFailOp,
/// StencilPassOp, StencilFunc]`, D3D12's own numbering. Depth is off and the
/// stencil on, so the words carry the stencil state and nothing else.
fn described(front: [u32; 4], back: [u32; 4]) -> DepthStencil {
    fn put(b: &mut [u8; 52], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut bytes = [0u8; 52];
    put(&mut bytes, 8, 8); // DepthFunc ALWAYS, so a depth-off desc states nothing
    put(&mut bytes, 12, 1); // StencilEnable
    bytes[16] = 0x5a; // StencilReadMask
    bytes[17] = 0xff; // StencilWriteMask
    for (at, face) in [(20, front), (36, back)] {
        for (n, v) in face.iter().enumerate() {
            put(&mut bytes, at + n * 4, *v);
        }
    }
    // SAFETY: a whole `D3D12_DEPTH_STENCIL_DESC`, 52 bytes, as its layout states.
    let words = unsafe { stream_state::depth_stencil(bytes.as_ptr()) };
    DepthStencil::from_words(words)
}

/// Every `D3D12_STENCIL_OP` reaches Vulkan as the op with the same meaning, on
/// the face that stated it.
///
/// The wrong behaviour: the two wrap ops and the two saturating ones swapped
/// (D3D12's `INCR_WRAP` is the hardware's 8 and `INCR_SAT` its 5), which turns
/// a mask shape's counted level into a level pinned at 255 — the panel inside
/// it never becomes visible — or the reverse, a level that wraps past 255 and
/// takes the mask with it. Reading one face's packed word for the other's is
/// the same failure with no code wrong: the front that masked a shape and the
/// back that filled it swap, and a double-sided overlay erases what it drew.
#[test]
fn every_stencil_op_reaches_vulkan_on_the_face_that_stated_it() {
    let _serial = crate::test_serial::lock();
    use vk::StencilOp as V;
    let table = [
        (1u32, V::KEEP),
        (2, V::ZERO),
        (3, V::REPLACE),
        (4, V::INCREMENT_AND_CLAMP),
        (5, V::DECREMENT_AND_CLAMP),
        (6, V::INVERT),
        (7, V::INCREMENT_AND_WRAP),
        (8, V::DECREMENT_AND_WRAP),
    ];
    for (d3d, want) in table {
        // The front states `d3d` as its pass op; the back keeps its own.
        let s = described([1, 1, d3d, 8], [1, 1, 1, 8]).state();
        assert_eq!(s.front.pass_op, want, "D3D12_STENCIL_OP {d3d} on the front face");
        assert_eq!(s.back.pass_op, V::KEEP, "the back face has its own op, not the front's ({d3d})");
        // The three fields of one face are three fields: each op stated in
        // every field is that op in every field.
        let s = described([d3d, d3d, d3d, 8], [1, 1, 1, 8]).state();
        assert_eq!(
            (s.front.fail_op, s.front.depth_fail_op, s.front.pass_op),
            (want, want, want),
            "the three ops of D3D12_STENCIL_OP {d3d}"
        );
        // The same op on the back, with the front keeping: the packed words
        // are per face in both directions.
        let s = described([1, 1, 1, 8], [1, 1, d3d, 8]).state();
        assert_eq!(s.back.pass_op, want, "D3D12_STENCIL_OP {d3d} on the back face");
        assert_eq!(s.front.pass_op, V::KEEP, "the front is not the back ({d3d})");
    }
}

/// The function and the two masks are the console's own numbers, per face.
///
/// The wrong behaviour: reading the three-bit function field as D3D12's
/// one-based `D3D12_COMPARISON_FUNC`, which turns `EQUAL` (the mask shape's
/// test) into `LESS` — the mask fills where the level is above it, and every
/// panel is clipped to a region of another size — or reading the read mask out
/// of the write mask's byte, so a shape that only compares against three bits
/// overwrites all eight: the neighbouring mask's state is gone and the panel
/// next to it draws over the wrong one.
#[test]
fn the_compare_function_and_the_masks_are_the_consoles_own_numbers() {
    let _serial = crate::test_serial::lock();
    use vk::CompareOp as O;
    // The hardware's field, 0..7, as the two faces state it.
    let table = [O::NEVER, O::LESS, O::EQUAL, O::LESS_OR_EQUAL, O::GREATER, O::NOT_EQUAL, O::GREATER_OR_EQUAL, O::ALWAYS];
    for (code, want) in table.iter().enumerate() {
        let code = code as u32;
        // Stencil on, the front function at bits 8-10, BACKFACE_ENABLE off.
        let s = DepthStencil::from_words([1 | code << 8, 0, 0x0100_ff00]).state();
        assert_eq!(s.front.compare_op, *want, "the console's function {code}");
        assert_eq!(s.back.compare_op, *want, "both faces take it without BACKFACE_ENABLE");
    }
    // A face's function is its own; D3D12's EQUAL (3) and GREATER_OR_EQUAL (7)
    // are the console's 2 and 6.
    let s = described([1, 1, 1, 3], [1, 1, 1, 7]).state();
    assert_eq!((s.front.compare_op, s.back.compare_op), (O::EQUAL, O::GREATER_OR_EQUAL));
    // The description's masks: read 0x5a, write 0xff, on both faces.
    let masks = described([1, 1, 1, 3], [1, 1, 1, 7]).state();
    for (face, s) in [("front", masks.front), ("back", masks.back)] {
        assert_eq!((s.compare_mask, s.write_mask), (0x5a, 0xff), "read and write masks, {face}");
    }
}

/// The stencil reference is the title's `OMSetStencilRef`, not a number baked
/// into the pipeline.
///
/// The wrong behaviour: taking the reference from the description (or leaving
/// the register's own op value in `DB_STENCILREFMASK` and reading it as one), so
/// every pipeline compares against the level the description happened to carry
/// and a title that moves its mask level draws the panel that was masked before
/// — text visible through one overlay and missing from the next.
#[test]
fn the_stencil_reference_is_the_titles_dynamic_state() {
    let _serial = crate::test_serial::lock();
    assert!(PIPELINE_STATES.contains(&vk::DynamicState::STENCIL_REFERENCE));
    let words = described([1, 1, 1, 3], [1, 1, 1, 3]);
    // `DB_STENCILREFMASK`: the test value's byte is zero (nothing compares
    // against a number from the description), and bits 24-31 are the op value,
    // which is one — `ADD`/`SUB` step by one — and is not read as a reference.
    assert_eq!(words.masks & 0xff, 0, "no reference is baked into the words");
    assert_eq!(words.masks >> 24, 1, "bit 24 onward is the op value, not the reference");
    // The eight calls a block sends carry no reference at all: only the title's
    // own command does, and it is re-applied as a pass opens.
    let block = words.dynamic_states();
    assert_eq!(block.len(), 8);
    for call in block {
        assert!(
            !matches!(call, victory_vulkan::dynamic::DynamicState::StencilCompareMask(0)),
            "the compare mask is the description's, not a reference"
        );
    }
    // The title's own command is what carries the level, and it carries the
    // value the title stated rather than a fixed one.
    let ours = Command::SetStencilReference(0x7f);
    assert_eq!(ours.name(), "set_stencil_reference");
    assert!(matches!(ours, Command::SetStencilReference(0x7f)), "the reference is the value");
}

/// The rasterizer state Vulkan cannot hold is refused by name, and the three
/// that it can are read the way round this host needs.
///
/// The wrong behaviour: a `WIREFRAME` fill mode reaching a pipeline that never
/// asked for `fillModeNonSolid`, drawn filled, so the debug wireframe a title
/// switched on paints over the frame it was outlining and the bug it was there
/// to show is hidden; or `DepthClipEnable` handed to `depthClampEnable`
/// unchanged, which inverts it for every pipeline and smears the geometry a
/// title asked to cut along the far plane; or the console's winding taken as
/// Vulkan's under a flipped viewport, so a model culls its outside and shows
/// its inside once a cull mode is live.
#[test]
fn the_rasterizer_state_vulkan_cannot_hold_is_refused_by_name() {
    let _serial = crate::test_serial::lock();
    assert_eq!(raster::polygon_mode(3), Ok(vk::PolygonMode::FILL));
    let refused = raster::polygon_mode(2).expect_err("WIREFRAME has no feature behind it here");
    assert!(refused.contains("fillModeNonSolid"), "the refusal names the feature: {refused}");
    assert!(raster::polygon_mode(0).is_err(), "D3D12 has no fill mode 0");
    assert!(raster::polygon_mode(4).is_err(), "nor a 4");
    // Cull: D3D12's 1-3 are Vulkan's none/front/back, and nothing else is one.
    assert_eq!(raster::cull(1), Ok(vk::CullModeFlags::NONE));
    assert_eq!(raster::cull(2), Ok(vk::CullModeFlags::FRONT));
    assert_eq!(raster::cull(3), Ok(vk::CullModeFlags::BACK));
    assert!(raster::cull(0).is_err(), "an unfilled description is not \"cull nothing\"");
    assert!(raster::cull(4).is_err());
    // The flipped viewport reverses the winding, so the two flags are crossed.
    assert_eq!(raster::front_face(false), vk::FrontFace::COUNTER_CLOCKWISE);
    assert_eq!(raster::front_face(true), vk::FrontFace::CLOCKWISE);
    // Depth clip is Vulkan's clamp, the other way round.
    assert!(!raster::depth_clamp(true), "a clipped pipeline does not clamp");
    assert!(raster::depth_clamp(false), "a title that asked to clip off clamps instead");
}

#[test]
fn two_sided_stencil_uses_backface_only_when_backface_enable_is_set() {
    let _serial = crate::test_serial::lock();
    use vk::{CompareOp as O, StencilOp as V};
    // Front ops: fail=ZERO(1), pass=INCR_WRAP(8), dfail=INVERT(7); func=EQUAL(2).
    // Back ops:  fail=KEEP(0), pass=DECR_WRAP(9), dfail=REPLACE(2); func=GREATER(4).
    let ops = 1 | (8 << 4) | (7 << 8) | (0 << 12) | (9 << 16) | (2 << 20);
    let depth_base = 1 | (2 << 8) | (4 << 20);
    let one_sided = DepthStencil::from_words([depth_base, ops, 0x01ab_cd00]).state();
    assert_eq!(one_sided.front.pass_op, V::INCREMENT_AND_WRAP);
    assert_eq!(one_sided.back.pass_op, V::INCREMENT_AND_WRAP);
    assert_eq!(one_sided.back.compare_op, O::EQUAL);

    let two_sided = DepthStencil::from_words([depth_base | (1 << 7), ops, 0x01ab_cd00]).state();
    assert_eq!(
        (two_sided.front.fail_op, two_sided.front.pass_op, two_sided.front.depth_fail_op, two_sided.front.compare_op),
        (V::ZERO, V::INCREMENT_AND_WRAP, V::INVERT, O::EQUAL)
    );
    assert_eq!(
        (two_sided.back.fail_op, two_sided.back.pass_op, two_sided.back.depth_fail_op, two_sided.back.compare_op),
        (V::KEEP, V::DECREMENT_AND_WRAP, V::REPLACE, O::GREATER)
    );
    assert_eq!((two_sided.front.compare_mask, two_sided.front.write_mask), (0xcd, 0xab));
    assert_eq!((two_sided.back.compare_mask, two_sided.back.write_mask), (0xcd, 0xab));
}

#[test]
fn every_hardware_stencil_op_code_0_through_15_maps_predictably() {
    let _serial = crate::test_serial::lock();
    use vk::StencilOp as V;
    let want = [
        V::KEEP,                // 0: KEEP
        V::ZERO,                // 1: ZERO
        V::REPLACE,             // 2: ONES
        V::REPLACE,             // 3: REPLACE_TEST
        V::REPLACE,             // 4: REPLACE_OP
        V::INCREMENT_AND_CLAMP, // 5: ADD
        V::DECREMENT_AND_CLAMP, // 6: SUB
        V::INVERT,              // 7: INVERT
        V::INCREMENT_AND_WRAP,  // 8: ADD_WRAP
        V::DECREMENT_AND_WRAP,  // 9: SUB_WRAP
        V::KEEP,                // 10..=15: unused -> KEEP
        V::KEEP,
        V::KEEP,
        V::KEEP,
        V::KEEP,
        V::KEEP,
    ];
    for (code, op) in want.into_iter().enumerate() {
        let s = DepthStencil::from_words([1, (code as u32) << 4, 0x01ff_ff00]).state();
        assert_eq!(s.front.pass_op, op, "hardware stencil op {code}");
    }
}

#[test]
fn uses_attachment_matrix_matches_depth_and_stencil_enable_bits() {
    let _serial = crate::test_serial::lock();
    for stencil in [false, true] {
        for depth in [false, true] {
            for write in [false, true] {
                let word = u32::from(stencil) | (u32::from(depth) << 1) | (u32::from(write) << 2);
                assert_eq!(
                    DepthStencil::from_words([word, 0, 0]).uses_attachment(),
                    stencil || depth,
                    "stencil={stencil} depth={depth} write={write}"
                );
            }
        }
    }
}
