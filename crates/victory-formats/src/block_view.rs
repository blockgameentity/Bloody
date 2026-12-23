//! Where a block-compressed console texture can be detiled: on the card,
//! through a block-texel-compatible Vulkan view, or on the PC as it is today
//! (`PLAN.md` §11 P5(b), §2.1's fallback rule).
//!
//! The card's fast path is an image made with
//! `BLOCK_TEXEL_VIEW_COMPATIBLE | EXTENDED_USAGE` whose compressed view is
//! sampled and whose integer view a compute shader writes: a block is two
//! 32-bit words for the 8-byte families and four for the 16-byte ones, so
//! `R32G32_UINT` and `R32G32B32A32_UINT` are the views gate G5 proved
//! byte-exact. A view of another size is not a view at all, which is why the
//! pairing below is a formula and not a preference, and why it is the one
//! thing that cannot be decided by the device.
//!
//! Everything else -- an uncompressed format, a multisampled texture, one
//! smaller than a block, a device without the features, the switch off -- is
//! [`Place::Cpu`], which is today's path unchanged (`victory-gpu`'s
//! `made::linear_mip0` and the host copy). Nothing here decides anything on
//! its own: the answer is a value, and the caller reads it behind
//! `VICTORY_TEX_GPU_DETILE`.
//!
//! Pure but for one environment read ([`switch`]), so every row of the table
//! is a unit test on a machine with no GPU at all.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use crate::texture::{self, Dimension, Layout};

/// A texture's view through which a shader writes its final block bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockView {
    /// Two 32-bit words a block: the 8-byte families (BC1, BC4) as
    /// `R32G32_UINT`.
    R32G32,
    /// Four 32-bit words a block: the 16-byte families (BC2, BC3, BC5, BC6H,
    /// BC7) as `R32G32B32A32_UINT`.
    R32G32B32A32,
}

impl BlockView {
    /// The view's `VkFormat` number.
    ///
    /// Written down rather than taken from `ash`, which this crate does not
    /// depend on. Vulkan's numbering is fixed, and `victory-vulkan`'s G5 gate
    /// names the same two numbers through `ash`: a test there would have to
    /// compare them, one here only pins them.
    #[inline]
    pub fn vulkan_format(self) -> i32 {
        match self {
            BlockView::R32G32 => 103,
            BlockView::R32G32B32A32 => 109,
        }
    }

    /// 32-bit words one block takes through the view.
    #[inline]
    pub fn words(self) -> u32 {
        match self {
            BlockView::R32G32 => 2,
            BlockView::R32G32B32A32 => 4,
        }
    }

    /// The console block size this view is one texel of.
    #[inline]
    pub fn block_bytes(self) -> u32 {
        4 * self.words()
    }
}

/// `VkFormatProperties` bits, by their numbering rather than `ash`'s names
/// (see [`BlockView::vulkan_format`]).
pub const SAMPLED_IMAGE: u32 = 1 << 0;
pub const STORAGE_IMAGE: u32 = 1 << 1;
pub const SAMPLED_IMAGE_FILTER_LINEAR: u32 = 1 << 2;
pub const BLOCK_TEXEL_VIEW_COMPATIBLE: u32 = 1 << 17;
pub const EXTENDED_USAGE: u32 = 1 << 18;

/// What a device answers for a format: the three feature words of
/// `VkFormatProperties`. A feature is there when it is in all three, which is
/// how Vulkan defines a format's use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatFeatures {
    pub linear_tiling: u32,
    pub optimal_tiling: u32,
    pub buffer: u32,
}

impl FormatFeatures {
    /// The format is everywhere the view needs it: a storage image to write
    /// through, a sampled image to read the compression through, and the two
    /// create-time flags that make one image of both.
    #[inline]
    pub fn serves_a_block_view(&self) -> bool {
        let all = self.linear_tiling & self.optimal_tiling & self.buffer;
        all & (STORAGE_IMAGE | SAMPLED_IMAGE | BLOCK_TEXEL_VIEW_COMPATIBLE | EXTENDED_USAGE)
            == STORAGE_IMAGE | SAMPLED_IMAGE | BLOCK_TEXEL_VIEW_COMPATIBLE | EXTENDED_USAGE
    }
}

/// The formats gate G5 proved, on this machine and by the spec: every BC
/// family, and `R32G32_UINT`/`R32G32B32A32_UINT` beside them.
pub const G5: FormatFeatures = FormatFeatures {
    linear_tiling: u32::MAX,
    optimal_tiling: u32::MAX,
    buffer: u32::MAX,
};

/// A card of the generation before Vulkan 1.1's `EXTENDED_USAGE`: it can
/// sample and store these formats, and it cannot make one image of two.
pub const NO_EXTENDED_USAGE: FormatFeatures = FormatFeatures {
    linear_tiling: u32::MAX,
    optimal_tiling: u32::MAX & !EXTENDED_USAGE,
    buffer: u32::MAX,
};

/// A device we ask nothing about.
pub const NONE: FormatFeatures = FormatFeatures {
    linear_tiling: 0,
    optimal_tiling: 0,
    buffer: 0,
};

/// The view a console format's blocks fit, or `None` for a format that is not
/// block-compressed.
///
/// By DXGI number, for the formats `crate::texture::format` places: 70-72 BC1,
/// 73-75 BC2, 76-78 BC3, 79-81 BC4, 82-84 BC5, 94-95 BC6H, 98-99 BC7. Each
/// one's block size is `texture::format`'s `bytes`, so the two tables cannot
/// disagree about a block and be right about it.
#[inline]
pub fn block_view(dxgi: u32) -> Option<BlockView> {
    const LUT: [u8; 30] = [
        // 70..=72 BC1, 73..=78 BC2/BC3, 79..=81 BC4, 82..=84 BC5
        1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2,
        // 85..=93 uncompressed
        0, 0, 0, 0, 0, 0, 0, 0, 0,
        // 94..=99 BC6H/BC7
        2, 2, 2, 2, 2, 2,
    ];
    let idx = dxgi.wrapping_sub(70) as usize;
    match *LUT.get(idx)? {
        1 => Some(BlockView::R32G32),
        2 => Some(BlockView::R32G32B32A32),
        _ => None,
    }
}

/// Where a texture's texels are made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// The card: an image of [`BlockView`] the shader detiles into, with the
    /// compressed view taken from beside it.
    Gpu(BlockView),
    /// The PC, as today. [`Reason::Format`] names the console format.
    Cpu(Reason),
}

/// Why a texture is detiled on the PC. Each variant is a row of §2.1's
/// fallback table, and each one has a test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// `VICTORY_TEX_GPU_DETILE` is not on: the answer for every texture, so
    /// the path is byte-for-byte today's.
    SwitchOff,
    /// The format is not block-compressed (or not one the console table
    /// places), so there is no block to view.
    Format,
    /// The device lacks a format feature the view needs (§2.1 rule 3:
    /// `VICTORY_CAPS_MASK` hides them on the card that has them).
    Features,
    /// More than one sample: a block-compressed or a multisampled image has
    /// no block-texel view.
    Multisampled,
    /// Smaller than one 4x4 block, which is the smallest a block view spans.
    Small,
    /// More than one mip in the mip tail: those levels share one block, so
    /// writing all of a block would put one level's bytes on another's. The
    /// PC's copy of runs lands each level's bytes in their own gap.
    MipTail,
    /// `Layout::new` refuses the description, so the PC has nothing to detile
    /// either; the upload of the bytes as they are is all there is.
    Unsupported,
    /// The console layout cannot be addressed without its pipe configuration
    /// (the `_T` and `_X` modes, `Layout::configure_xor`): the PC's detile
    /// cannot walk it either today.
    Unaddressable,
}

impl Reason {
    /// The word a log, a counter or a report prints it as.
    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            Reason::SwitchOff => "switch_off",
            Reason::Format => "format",
            Reason::Features => "features",
            Reason::Multisampled => "multisampled",
            Reason::Small => "small",
            Reason::MipTail => "mip_tail",
            Reason::Unsupported => "unsupported",
            Reason::Unaddressable => "unaddressable",
        }
    }
}

/// A side below which the card's detile is not worth a dispatch: an image of
/// 64x64 texels is 16x16 blocks, where the list that follows costs more than
/// the copy it saves. Ours, not the device's.
pub const MIN_SIDE: u32 = 64;

/// Whether the card's way is asked for at all (`VICTORY_TEX_GPU_DETILE`):
/// unset or `0` is off, any other value on. Read once, so a run keeps the
/// answer it started with, and off is today's path for every texture.
#[inline]
pub fn switch() -> bool {
    static SWITCH: AtomicU8 = AtomicU8::new(0);
    match SWITCH.load(Relaxed) {
        2 => true,
        1 => false,
        _ => switch_init(&SWITCH),
    }
}

#[cold]
fn switch_init(state: &AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_TEX_GPU_DETILE").is_some_and(|v| v != "0");
    state.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// The mip count a description asks for: `0` is the full chain, as
/// `Texture::new` reads it.
#[inline]
pub fn resolved_mips(desc: &texture::TextureDesc) -> u32 {
    if desc.mips != 0 {
        return desc.mips;
    }
    let deep = if desc.dimension == Dimension::Tex3d {
        desc.depth_or_array
    } else {
        1
    };
    32 - desc.width.max(desc.height).max(deep).max(1).leading_zeros()
}

/// Decides [`Place`] for a description: the console's format and size, and
/// what this device answers about the view.
#[derive(Debug, Clone, Copy)]
pub struct Decider<'a> {
    /// [`switch`]: off answers [`Place::Cpu`] before anything is looked at.
    pub switch: bool,
    /// The format features of the view [`block_view`] names, for the format
    /// the description is in.
    pub features: &'a FormatFeatures,
}

impl Decider<'static> {
    /// The decider a run uses: the switch as it is set, and G5's features
    /// when the switch is on (the device's own answer is the caller's to
    /// fill in).
    pub fn from_env() -> Self {
        Decider {
            switch: switch(),
            features: &G5,
        }
    }
}

impl Decider<'_> {
    /// Where the texels of `desc` are made.
    pub fn decide(&self, desc: &texture::TextureDesc) -> Place {
        if !self.switch {
            return Place::Cpu(Reason::SwitchOff);
        }
        let Some(view) = block_view(desc.format) else {
            return Place::Cpu(Reason::Format);
        };
        if desc.samples > 1 {
            return Place::Cpu(Reason::Multisampled);
        }
        // A 1D texture's mips halve past a block's side, and its rows are the
        // image: the view has nothing to be.
        if desc.dimension == Dimension::Tex1d {
            return Place::Cpu(Reason::Format);
        }
        // Smaller than one 4x4 block: the smallest a block view spans.
        if desc.width < 4 || desc.height < 4 || desc.width < MIN_SIDE || desc.height < MIN_SIDE {
            return Place::Cpu(Reason::Small);
        }
        if !self.features.serves_a_block_view() {
            return Place::Cpu(Reason::Features);
        }
        let Ok(layout) = Layout::new(&texture::Desc {
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth: desc.depth_or_array,
            mips: resolved_mips(desc),
            // A block format's element is its block, by the console's table.
            element_bytes: view.block_bytes(),
            block: 4,
            samples: desc.samples,
            swizzle: desc.swizzle,
        }) else {
            return Place::Cpu(Reason::Unsupported);
        };
        // The tail holds the levels too small for a block of their own; two of
        // them are one block between them.
        if (layout.mips.len() as u32).saturating_sub(layout.first_tail_mip) > 1 {
            return Place::Cpu(Reason::MipTail);
        }
        if !layout.addressable() {
            return Place::Cpu(Reason::Unaddressable);
        }
        Place::Gpu(view)
    }
}

#[cfg(test)]
#[path = "block_view/tests.rs"]
mod tests;
