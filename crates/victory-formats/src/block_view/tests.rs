//! The decision's rows, one test each: what a device answers picks the card's
//! way, and every fallback row of `PLAN.md` §2.1 names itself. Split out of
//! `block_view.rs` for the line cap.

use super::*;
use crate::texture::{Swizzle, TextureDesc};

/// The console's own table for the format, so a row here cannot disagree
/// with the layout the PC detiles by.
fn desc(format: u32, width: u32, height: u32, mips: u32) -> TextureDesc {
    TextureDesc {
        dimension: Dimension::Tex2d,
        width,
        height,
        depth_or_array: 1,
        mips,
        format,
        samples: 1,
        swizzle: Swizzle::SW_4KB_S,
    }
}

fn features() -> Decider<'static> {
    Decider {
        switch: true,
        features: &G5,
    }
}

#[test]
/// Catches a table that pairs a family with the other view: a 8-byte block
/// is two words and a 16-byte block four, whatever the family is called.
fn both_block_sizes_land_on_their_own_view() {
    for dxgi in 70..=72 {
        assert_eq!(block_view(dxgi), Some(BlockView::R32G32), "BC1 {dxgi}");
        assert_eq!(texture::format(dxgi).unwrap().bytes, 8);
    }
    for dxgi in 79..=81 {
        assert_eq!(block_view(dxgi), Some(BlockView::R32G32), "BC4 {dxgi}");
        assert_eq!(texture::format(dxgi).unwrap().bytes, 8);
    }
    for dxgi in [73, 74, 75, 76, 77, 78, 82, 83, 84, 94, 95, 98, 99] {
        assert_eq!(block_view(dxgi), Some(BlockView::R32G32B32A32), "{dxgi}");
        assert_eq!(texture::format(dxgi).unwrap().bytes, 16);
    }
    // The two words of a BC1 block are one R32G32 texel: 103 is
    // VK_FORMAT_R32G32_UINT and 109 VK_FORMAT_R32G32B32A32_UINT.
    assert_eq!(BlockView::R32G32.vulkan_format(), 103);
    assert_eq!(BlockView::R32G32B32A32.vulkan_format(), 109);
    assert_eq!(BlockView::R32G32.words(), 2);
    assert_eq!(BlockView::R32G32B32A32.words(), 4);
}

#[test]
/// The other row: an uncompressed console format, and one the table does
/// not place, have no block to view and are the PC's.
fn an_uncompressed_format_is_the_pcs() {
    // Every one of these is in `texture::format`'s table; none is BC.
    for dxgi in [
        1, 2, 9, 10, 23, 24, 27, 28, 29, 41, 44, 45, 46, 47, 49, 60, 61, 67, 87, 88, 91, 115, 116,
        117, 118, 119, 120, 189, 190, 191,
    ] {
        assert!(texture::format(dxgi).is_some(), "{dxgi} is console");
        assert_eq!(block_view(dxgi), None, "{dxgi} is not block-compressed");
        assert_eq!(
            features().decide(&desc(dxgi, 512, 512, 1)),
            Place::Cpu(Reason::Format),
            "{dxgi}"
        );
    }
    // A number neither table knows is the same refusal, not a panic.
    assert_eq!(block_view(0), None);
    assert_eq!(block_view(200), None);
}

/// The layout the decision reads, built as [`Decider::decide`] builds it.
fn layout_of(desc: &TextureDesc, view: BlockView) -> Layout {
    Layout::new(&crate::texture::Desc {
        dimension: desc.dimension,
        width: desc.width,
        height: desc.height,
        depth: desc.depth_or_array,
        mips: resolved_mips(desc),
        element_bytes: view.block_bytes(),
        block: 4,
        samples: desc.samples,
        swizzle: desc.swizzle,
    })
    .unwrap()
}

#[test]
/// Every block family the console table can produce takes the card's way
/// at a size where it is worth it, and says which view it takes.
fn every_block_family_takes_the_views_it_can_be_written_through() {
    let cases = [
        (70, BlockView::R32G32),
        (71, BlockView::R32G32),
        (72, BlockView::R32G32),
        (73, BlockView::R32G32B32A32),
        (76, BlockView::R32G32B32A32),
        (79, BlockView::R32G32),
        (82, BlockView::R32G32B32A32),
        (94, BlockView::R32G32B32A32),
        (98, BlockView::R32G32B32A32),
    ];
    for (dxgi, view) in cases {
        assert_eq!(
            features().decide(&desc(dxgi, 256, 256, 1)),
            Place::Gpu(view),
            "{dxgi}"
        );
        // A block is the smallest element of a tail, so one mip is never
        // shared with another level and the card takes it.
        assert_eq!(
            features().decide(&desc(dxgi, 4096, 4096, 1)),
            Place::Gpu(view),
            "{dxgi} single mip"
        );
    }
}

#[test]
/// The switch's row: off is [`Reason::SwitchOff`] for every format and
/// every size, so the decision can never take the card's way while the
/// path is off -- which is what makes off byte-for-byte today's.
fn off_answers_the_cpu_for_everything() {
    let off = Decider {
        switch: false,
        features: &G5,
    };
    let mut formats: Vec<u32> = (1..=200).collect();
    formats.extend([189, 190, 191]);
    for dxgi in formats {
        for (w, h, mips) in [(1, 1, 1), (8, 8, 4), (256, 256, 0), (4096, 16, 1)] {
            assert_eq!(
                off.decide(&desc(dxgi, w, h, mips)),
                Place::Cpu(Reason::SwitchOff),
                "{dxgi} {w}x{h} {mips}"
            );
        }
    }
    // Even a device that has nothing is not asked, and even one that has
    // everything answers the same.
    let nothing = Decider {
        switch: false,
        features: &NONE,
    };
    assert_eq!(
        nothing.decide(&desc(98, 256, 256, 1)),
        Place::Cpu(Reason::SwitchOff)
    );
    assert_eq!(Reason::SwitchOff.name(), "switch_off");
}

#[test]
/// The device's row: a format the device does not answer for -- no
/// `EXTENDED_USAGE`, or nothing at all -- is the PC's, and the caps mask
/// that hides those features is how that card is tested on this one.
fn a_device_without_the_features_is_the_pcs() {
    for absent in [NONE, NO_EXTENDED_USAGE] {
        let decider = Decider {
            switch: true,
            features: &absent,
        };
        for dxgi in [70, 73, 79, 82, 94, 98] {
            assert_eq!(
                decider.decide(&desc(dxgi, 256, 256, 0)),
                Place::Cpu(Reason::Features),
                "{dxgi} {absent:?}"
            );
        }
    }
    // Every flag matters on its own: one missing is the whole row.
    for missing in [
        SAMPLED_IMAGE,
        STORAGE_IMAGE,
        BLOCK_TEXEL_VIEW_COMPATIBLE,
        EXTENDED_USAGE,
    ] {
        let one_short = FormatFeatures {
            linear_tiling: u32::MAX,
            optimal_tiling: u32::MAX & !missing,
            buffer: u32::MAX,
        };
        assert!(!one_short.serves_a_block_view(), "{missing:#x}");
    }
    assert!(G5.serves_a_block_view());
    assert_eq!(Reason::Features.name(), "features");
}

#[test]
/// The size's rows: smaller than a block cannot be viewed at all, and
/// smaller than [`MIN_SIDE`] is below the floor the card's way is worth.
fn a_too_small_texture_is_the_pcs() {
    // 2x2 is inside one 4x4 block, whatever the block's size.
    for dxgi in [70, 73, 79, 82, 94, 98] {
        assert_eq!(
            features().decide(&desc(dxgi, 2, 2, 1)),
            Place::Cpu(Reason::Small),
            "{dxgi}"
        );
        assert_eq!(
            features().decide(&desc(dxgi, 4, 4, 1)),
            Place::Cpu(Reason::Small),
            "{dxgi}"
        );
        assert_eq!(
            features().decide(&desc(dxgi, 63, 64, 1)),
            Place::Cpu(Reason::Small),
            "{dxgi}"
        );
        // The floor itself is the card's.
        assert_eq!(
            features().decide(&desc(dxgi, 64, 64, 1)),
            Place::Gpu(block_view(dxgi).unwrap()),
            "{dxgi}"
        );
    }
    assert_eq!(Reason::Small.name(), "small");
}

#[test]
/// An uncompressed, a multisampled and a 1D description each name their
/// own row, and in that order: a multisampled BC texture is not a format
/// problem and a 1D one is.
fn each_other_row_names_itself() {
    let mut multisampled = desc(98, 256, 256, 1);
    multisampled.samples = 4;
    assert_eq!(
        features().decide(&multisampled),
        Place::Cpu(Reason::Multisampled)
    );
    // Uncompressed wins over multisampled: there is no view either way.
    let mut plain = desc(28, 256, 256, 1);
    plain.samples = 4;
    assert_eq!(features().decide(&plain), Place::Cpu(Reason::Format));
    for dxgi in [70, 98] {
        let mut one_d = desc(dxgi, 512, 1, 0);
        one_d.dimension = Dimension::Tex1d;
        assert_eq!(
            features().decide(&one_d),
            Place::Cpu(Reason::Format),
            "{dxgi}"
        );
    }
    // A zero size is `Layout`'s refusal, not a panic.
    assert_eq!(
        features().decide(&desc(98, 0, 256, 1)),
        Place::Cpu(Reason::Small)
    );
    assert_eq!(
        features().decide(&desc(98, 256, 0, 1)),
        Place::Cpu(Reason::Small)
    );
}

#[test]
/// The pipe-address row: the `_T` and `_X` modes need the console's pipe
/// configuration before the PC can walk a texel, so they are today's
/// path, and `_S`/`_D` are not.
fn a_mode_needing_the_pipe_config_is_the_pcs() {
    let mut xor = desc(98, 256, 256, 1);
    xor.swizzle = Swizzle::SW_64KB_S_X;
    assert_eq!(features().decide(&xor), Place::Cpu(Reason::Unaddressable));
    let mut thin = desc(98, 256, 256, 1);
    thin.swizzle = Swizzle::SW_64KB_S_T;
    assert_eq!(features().decide(&thin), Place::Cpu(Reason::Unaddressable));
    let mut standard = desc(98, 256, 256, 1);
    standard.swizzle = Swizzle::SW_64KB_D;
    assert_eq!(
        features().decide(&standard),
        Place::Gpu(BlockView::R32G32B32A32)
    );
    // Linear memory is no detile at all: the PC's linear copy is right.
    let mut linear = desc(98, 256, 256, 1);
    linear.swizzle = Swizzle::LINEAR;
    assert_eq!(
        features().decide(&linear),
        Place::Gpu(BlockView::R32G32B32A32)
    );
    assert_eq!(Reason::Unaddressable.name(), "unaddressable");
}

#[test]
/// The odd mip chain's row, and it is exactly the layout's own answer:
/// `Gpu` while the tail holds at most one level, `MipTail` once two levels
/// share a tail block. Read from the layout, so the two cannot drift.
fn a_chain_that_shares_a_tail_block_is_the_pcs() {
    for (side, mips) in [
        (64, 1),
        (64, 2),
        (128, 1),
        (256, 1),
        (256, 2),
        (256, 3),
        (512, 4),
        (1024, 6),
    ] {
        let d = desc(98, side, side, mips);
        let layout = layout_of(&d, BlockView::R32G32B32A32);
        let tail = (layout.mips.len() as u32).saturating_sub(layout.first_tail_mip);
        let want = if tail > 1 {
            Place::Cpu(Reason::MipTail)
        } else {
            Place::Gpu(BlockView::R32G32B32A32)
        };
        assert_eq!(
            features().decide(&d),
            want,
            "{side} {mips} mips, {tail} in the tail"
        );
    }
    // The absolute rows: a 256-texel BC7 chain shares a tail block between
    // its last three levels, and a single mip of the same size is the
    // card's.
    assert_eq!(
        features().decide(&desc(98, 256, 256, 0)),
        Place::Cpu(Reason::MipTail)
    );
    assert_eq!(
        features().decide(&desc(98, 256, 256, 1)),
        Place::Gpu(BlockView::R32G32B32A32)
    );
    // A 4 KiB mode's block of 16-byte elements is 16x32 elements, so a
    // 256-texel BC1 chain packs six levels into its tail while a single
    // mip of the same size is the card's.
    assert_eq!(
        features().decide(&desc(70, 256, 256, 0)),
        Place::Cpu(Reason::MipTail)
    );
    assert_eq!(
        features().decide(&desc(70, 256, 256, 1)),
        Place::Gpu(BlockView::R32G32)
    );
    assert_eq!(Reason::MipTail.name(), "mip_tail");
    assert_eq!(Reason::Unsupported.name(), "unsupported");
    assert_eq!(Reason::Format.name(), "format");
    assert_eq!(Reason::Multisampled.name(), "multisampled");
}
