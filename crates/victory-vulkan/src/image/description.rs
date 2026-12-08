//! What to create: the fields a committed resource carries, and the
//! translation of a console format's flags into what a `VkImageCreateInfo`
//! may ask for.

use ash::vk;

/// What to create: the fields a committed resource carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Description {
    /// The format of the texels.
    pub format: vk::Format,
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Mip levels, at least one. A title's textures are usually mipmapped.
    pub mips: u32,
    /// Array layers, at least one.
    pub layers: u32,
    /// What the image is for. The default is what a sampled texture needs.
    pub usage: vk::ImageUsageFlags,
    /// An allocation of its own instead of a range of a shared block.
    ///
    /// `PLAN.md` §10: an image above 64 MiB, or one whose driver requirements
    /// say so, is dedicated whatever this says.
    pub prefers_dedicated: bool,
    /// P5(b): create a block-compressed image with
    /// `BLOCK_TEXEL_VIEW_COMPATIBLE | MUTABLE_FORMAT | EXTENDED_USAGE` and
    /// `STORAGE` usage so a compute shader can detile directly into its
    /// `R32G32_UINT` / `R32G32B32A32_UINT` block-texel view.
    pub block_view_compatible: bool,
    /// Set `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` for typeless color resources
    /// (e.g. `R32_TYPELESS` viewed as `R32_UINT` / `R32_SFLOAT`).
    pub mutable_format: bool,
}

impl Description {
    /// A sampled, two-dimensional texture with one mip and one layer.
    ///
    /// The common case, and the one where a wrong `usage` is silent: a
    /// texture that is only sampled must still be a transfer destination,
    /// because that is how its bytes arrive.
    pub fn sampled_2d(format: vk::Format, width: u32, height: u32) -> Description {
        Description {
            format,
            width,
            height,
            mips: 1,
            layers: 1,
            usage: default_usage(),
            prefers_dedicated: false,
            block_view_compatible: false,
            mutable_format: false,
        }
    }

    /// Enables P5(b) block-texel storage views when the format is BC1..BC7
    /// and the adapter supports `STORAGE_IMAGE` on the uncompressed view.
    pub fn with_block_view(mut self) -> Description {
        self.block_view_compatible = true;
        self
    }

    /// The same image, asking for an allocation of its own (`PLAN.md` §10).
    ///
    /// A render target that must own its memory, or a texture whose driver
    /// requirements demand it, says so here.
    pub fn dedicated(mut self) -> Description {
        self.prefers_dedicated = true;
        self
    }

    /// The mip levels, with the zero the caller may not mean to say.
    pub fn mip_levels(&self) -> u32 {
        self.mips.max(1)
    }

    /// The array layers, likewise.
    pub fn array_layers(&self) -> u32 {
        self.layers.max(1)
    }

    /// Whether this description can be created at all.
    ///
    /// Checked before any Vulkan call, so a zero-sized texture is a clear
    /// error at the call site rather than `vkCreateImage` refusing
    /// `extent` with a validation message.
    pub fn validate(&self) -> Result<(), String> {
        if self.width == 0 || self.height == 0 {
            return Err(format!(
                "a {}x{} image has no texels",
                self.width, self.height
            ));
        }
        if self.format == vk::Format::UNDEFINED {
            return Err("an image needs a format".to_owned());
        }
        Ok(())
    }

    /// The `VkImageCreateInfo` this description states.
    pub fn create_info(&self) -> vk::ImageCreateInfo<'static> {
        let flags = if self.block_view_compatible {
            vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE
                | vk::ImageCreateFlags::MUTABLE_FORMAT
                | vk::ImageCreateFlags::EXTENDED_USAGE
        } else if self.mutable_format {
            vk::ImageCreateFlags::MUTABLE_FORMAT
        } else {
            vk::ImageCreateFlags::empty()
        };
        vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(self.format)
            .extent(vk::Extent3D {
                width: self.width,
                height: self.height,
                depth: 1,
            })
            // A mip chain cannot be longer than the extent allows: level N is
            // at most one texel wide, so a 4096x64 image has 13 levels and
            // asking for 14 is `VUID-VkImageCreateInfo-imageCreateMaxMipLevels-02251`.
            .mip_levels(clamp_mips(self.mip_levels(), self.width.max(self.height)))
            .array_layers(self.array_layers())
            .samples(vk::SampleCountFlags::TYPE_1)
            // `OPTIMAL` is the only tiling a sampled texture may use; a
            // linear image cannot be sampled, which is the one Vulkan rule a
            // committed-resource mapping has to respect.
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(self.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
    }
}

/// The uncompressed integer view format paired with a BC1..BC7 image for
/// P5(b) GPU detile (`R32G32_UINT` for 8-byte blocks, `R32G32B32A32_UINT` for
/// 16-byte blocks), or `None` for non-BC formats.
pub fn block_view_format(format: vk::Format) -> Option<vk::Format> {
    use vk::Format as F;
    match format {
        F::BC1_RGB_UNORM_BLOCK
        | F::BC1_RGB_SRGB_BLOCK
        | F::BC1_RGBA_UNORM_BLOCK
        | F::BC1_RGBA_SRGB_BLOCK
        | F::BC4_UNORM_BLOCK
        | F::BC4_SNORM_BLOCK => Some(F::R32G32_UINT),
        F::BC2_UNORM_BLOCK
        | F::BC2_SRGB_BLOCK
        | F::BC3_UNORM_BLOCK
        | F::BC3_SRGB_BLOCK
        | F::BC5_UNORM_BLOCK
        | F::BC5_SNORM_BLOCK
        | F::BC6H_UFLOAT_BLOCK
        | F::BC6H_SFLOAT_BLOCK
        | F::BC7_UNORM_BLOCK
        | F::BC7_SRGB_BLOCK => Some(F::R32G32B32A32_UINT),
        _ => None,
    }
}

/// `mips`, cut to the levels an `extent` allows.
///
/// A chain of `n + 1` levels ends at one texel when the largest dimension is
/// `2^n`, so a texture's level count is bounded by its own size. A title that
/// states more is refused by `vkCreateImage` rather than silently corrected,
/// so the correction happens here, once, and is named.
pub(super) fn clamp_mips(mips: u32, extent: u32) -> u32 {
    let levels = 32 - extent.max(1).leading_zeros();
    mips.clamp(1, levels)
}

/// `usage` without the attachment and storage bits `features` does not
/// carry: a title texture is asked for as a possible target and a compute
/// output, and a block-compressed, 5:6:5, 4:4:4:4 or `A8_UNORM` texture is
/// neither on most adapters -- `vkCreateImage` refuses the image outright
/// (`VUID-VkImageCreateInfo-usage-00964`-family) rather than dropping the bit.
pub(super) fn supported_usage(
    usage: vk::ImageUsageFlags,
    features: vk::FormatFeatureFlags2,
) -> vk::ImageUsageFlags {
    use vk::{FormatFeatureFlags2 as F, ImageUsageFlags as U};
    let mut usage = usage;
    for (bit, needs) in [
        (U::COLOR_ATTACHMENT, F::COLOR_ATTACHMENT),
        (U::DEPTH_STENCIL_ATTACHMENT, F::DEPTH_STENCIL_ATTACHMENT),
        (U::STORAGE, F::STORAGE_IMAGE),
    ] {
        if !features.contains(needs) {
            usage &= !bit;
        }
    }
    usage
}

/// What a sampled texture is used for, and what an upload needs.
pub fn default_usage() -> vk::ImageUsageFlags {
    vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::TRANSFER_SRC
}

/// Computes the unique queue family indices for `VK_SHARING_MODE_CONCURRENT`
/// image creation across graphics, optional dedicated transfer, and optional
/// dedicated compute families. Returns `(families, count, transfer_concurrent)`.
///
/// When `count > 1`, the image is created with `SHARING_MODE_CONCURRENT` across
/// `&families[..count]` so zero queue-family ownership transfer barriers are
/// ever needed across graphics, async compute, and async transfer queues.
pub(crate) fn image_sharing_families(
    graphics_family: u32,
    dedicated_transfer: Option<u32>,
    dedicated_compute: Option<u32>,
    usage: vk::ImageUsageFlags,
) -> ([u32; 3], usize, bool) {
    let share_transfer = dedicated_transfer.is_some()
        && usage.contains(vk::ImageUsageFlags::TRANSFER_DST)
        && !usage.intersects(
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::HOST_TRANSFER,
        );
    let share_compute = dedicated_compute.is_some()
        && usage.intersects(
            vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
        );
    let mut families = [graphics_family, 0, 0];
    let mut count = 1usize;
    if share_transfer
        && let Some(tf) = dedicated_transfer
        && !families[..count].contains(&tf)
    {
        families[count] = tf;
        count += 1;
    }
    if share_compute
        && let Some(cf) = dedicated_compute
        && !families[..count].contains(&cf)
    {
        families[count] = cf;
        count += 1;
    }
    let transfer_concurrent = dedicated_transfer.is_none() || share_transfer;
    (families, count, transfer_concurrent)
}
