//! The console's resource *content*, in Vulkan's terms.
//!
//! This is the last piece of the port: not how a command is recorded
//! ([`crate::stream`]) and not where its handles come from
//! ([`crate::command`]), but what a title's descriptors *mean*. A title
//! describes a texture with one `ResourceDesc` of plain integers — dimension,
//! format number, mip count, sample count — and a pipeline state with more of
//! the same. Every one of those numbers is in the console's own numbering, and
//! the translation to Vulkan is this module.
//!
//! Three rules hold throughout, and they are why this is a module rather than
//! a `match` at each call site:
//!
//! - **A number that has no Vulkan form is refused, with the number.** The
//!   console's XR-bias layout, a format Vulkan does not have, a sample count
//!   Vulkan does not offer: a silently wrong guess is a texture that samples
//!   as garbage, and a bug report that says "format 24" is actionable.
//! - **Nothing here needs a driver.** Every function is a pure mapping from
//!   integers to descriptions, so the whole table is testable on a machine
//!   with no Vulkan at all — which is what makes it possible to check the
//!   translation against the console's own table instead of against a frame.
//! - **The shapes are the backend's own.** A texture becomes
//!   [`image::Description`], a buffer becomes [`buffer::Usage`]; nothing about
//!   the console leaks into what `vkCreateImage` is called with.

use ash::vk;

use crate::buffer::Usage;
use crate::format;
use crate::image::Description;

mod uav_cast;

/// The console's resource dimension numbers (`D3D12_RESOURCE_DIMENSION`):
/// 1 buffer, 2 texture 1D, 3 texture 2D, 4 texture 3D.
pub const DIMENSION_BUFFER: u32 = 1;
pub const DIMENSION_TEXTURE_1D: u32 = 2;
pub const DIMENSION_TEXTURE_2D: u32 = 3;
pub const DIMENSION_TEXTURE_3D: u32 = 4;

/// The console's `ResourceDesc`, as the fields the translation needs.
///
/// Not the whole 64-byte structure: what a title puts in its padding is not
/// this module's business, and a caller that has the structure only has to
/// copy the fields it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Content {
    /// `D3D12_RESOURCE_DIMENSION`: 1 buffer, 2 texture 1D, 3 texture 2D,
    /// 4 texture 3D.
    pub dimension: u32,
    /// Width in texels, or in bytes for a buffer.
    pub width: u64,
    /// Height in texels: 1 for a buffer or a 1D texture.
    pub height: u32,
    /// Depth or array size: 1 for a plain texture.
    pub depth_or_array_size: u16,
    /// Mip levels, 1 for an unmipped texture.
    pub mips: u16,
    /// The format number, in the console's (DXGI's) numbering.
    pub format: u32,
    /// Samples per pixel; 1 for a non-multisampled texture.
    pub samples: u32,
    /// The layout number: 0 is "unknown", which is what a plain texture
    /// says, and 1 is the row-major (linear) layout a console buffer holds.
    pub layout: u32,
}

impl Content {
    /// A plain committed texture, which is most of what a title makes.
    pub fn texture(format: u32, width: u64, height: u32) -> Content {
        Content {
            dimension: 3,
            width,
            height,
            depth_or_array_size: 1,
            mips: 1,
            format,
            samples: 1,
            layout: 0,
        }
    }

    /// A buffer of `bytes` bytes.
    pub fn buffer(bytes: u64) -> Content {
        Content {
            dimension: DIMENSION_BUFFER,
            width: bytes,
            height: 1,
            depth_or_array_size: 1,
            mips: 1,
            format: 0,
            samples: 1,
            layout: 1,
        }
    }

    /// Whether this is a buffer, which is the one dimension whose translation
    /// is a usage set rather than a texture description.
    pub fn is_buffer(&self) -> bool {
        self.dimension == DIMENSION_BUFFER
    }

    /// What a shader may do with this buffer, in Vulkan's terms.
    ///
    /// The console's `flags` field says which of the eight uses a title
    /// declared; without it, this is the conservative set every console
    /// buffer in this backend's recordings needs: storage, transfer and
    /// indirect. A caller that knows better narrows it.
    pub fn buffer_usage(&self) -> Usage {
        Usage {
            storage: true,
            transfer: true,
            indirect: true,
            ..Usage::default()
        }
    }

    /// The texture this describes, or why Vulkan cannot have it.
    pub fn image(&self) -> Result<Description, String> {
        self.image_with(format::from_console)
    }

    /// [`image`](Self::image), resolving typeless formats (`R32_TYPELESS`)
    /// using the console resource `flags` (`ALLOW_DEPTH_STENCIL = 0x2`).
    /// An integer UAV texture (`ALLOW_UNORDERED_ACCESS = 0x4`) is `MUTABLE_FORMAT` (`uav_cast`).
    /// With `VICTORY_RT_NO_STORAGE=1` (default off; `=0` old path), colour render
    /// targets without `ALLOW_UNORDERED_ACCESS` omit `VK_IMAGE_USAGE_STORAGE_BIT`
    /// so NVIDIA drivers can retain lossless colour compression (DCC / fast clear).
    pub fn image_with_flags(&self, flags: u32) -> Result<Description, String> {
        self.image_with_flags_mode(flags, rt_no_storage_enabled())
    }

    pub(crate) fn image_with_flags_mode(
        &self,
        flags: u32,
        rt_no_storage: bool,
    ) -> Result<Description, String> {
        let mut description = self.image_with(|f| format::from_console_for_flags(f, flags))?;
        if rt_no_storage && (flags & 0x1) != 0 && (flags & 0x4) == 0 {
            description.usage &= !vk::ImageUsageFlags::STORAGE;
        }
        if flags & 0x4 != 0
            && (uav_cast::packs_through_uav(description.format) || description.linear_uav_dxgi().is_some())
        {
            description.mutable_format = true;
        }
        // D3D12/Xbox allows UNORM <-> SRGB render-target views and SRVs on sRGB
        // attachments (e.g. Bink writing sRGB bytes via an R8G8B8A8_UNORM RTV
        // onto an R8G8B8A8_SRGB target, then sampling it as R8G8B8A8_SRGB).
        if flags & 0x1 != 0 && description.linear_uav_dxgi().is_some() {
            description.mutable_format = true;
        }
        Ok(description)
    }

    fn image_with(
        &self,
        format_of: impl FnOnce(u32) -> Option<vk::Format>,
    ) -> Result<Description, String> {
        if self.is_buffer() {
            return Err(format!("a buffer of {} bytes is not an image", self.width));
        }
        let (image_type, height, depth, layers) = match self.dimension {
            DIMENSION_TEXTURE_1D => (
                vk::ImageType::TYPE_1D,
                1,
                1,
                u32::from(self.depth_or_array_size),
            ),
            DIMENSION_TEXTURE_2D => (
                vk::ImageType::TYPE_2D,
                self.height,
                1,
                u32::from(self.depth_or_array_size),
            ),
            DIMENSION_TEXTURE_3D => (
                vk::ImageType::TYPE_3D,
                self.height,
                u32::from(self.depth_or_array_size),
                1,
            ),
            other => {
                return Err(format!(
                    "resource dimension {other} has no image description here \
                     (expected 2 for 1D, 3 for 2D, or 4 for 3D)"
                ));
            }
        };
        if self.samples > 1 {
            return Err(format!(
                "{} samples per pixel: this backend's images are single-sampled \
                 (a multisampled target resolves through its own pass)",
                self.samples
            ));
        }
        let Some(format) = format_of(self.format) else {
            return Err(format!(
                "console format {} has no Vulkan format (see `format::from_console` for the \
                 set this backend knows)",
                self.format
            ));
        };
        let width = u32::try_from(self.width).map_err(|_| {
            format!(
                "a {} texel wide texture is wider than Vulkan's limit of {}",
                self.width,
                u32::MAX
            )
        })?;
        let description = Description {
            image_type,
            format,
            width,
            height,
            depth,
            mips: u32::from(self.mips),
            layers,
            usage: image_usage(format, image_type),
            prefers_dedicated: false,
            block_view_compatible: false,
            mutable_format: format::is_typeless_color(self.format)
                && !format::aspect(format).contains(vk::ImageAspectFlags::DEPTH),
        };
        // A zero-sized or undefined-format texture is refused here, by the
        // same check `vkCreateImage` would make, so the error names the
        // texture rather than the driver call.
        description.validate()?;
        let mut description = description;
        description.mips = description.mip_levels();
        description.layers = description.array_layers();
        Ok(description)
    }

    /// How many bytes the texture's texels occupy, when that is computable.
    ///
    /// Only the uncompressed formats [`format::byte_size`] knows: a
    /// block-compressed texture's size is a property of the blocks, and a
    /// wrong number here is an upload that copies the wrong bytes, so it is
    /// `None` rather than an estimate.
    pub fn image_bytes(&self) -> Option<u64> {
        let description = self.image().ok()?;
        let mut total = 0u64;
        for level in 0..description.mips {
            let width = (description.width >> level).max(1);
            let height = (description.height >> level).max(1);
            let depth = description.mip_depth(level);
            let level_bytes = format::byte_size(description.format, width, height)?
                .checked_mul(u64::from(depth))?;
            total = total.checked_add(level_bytes)?;
        }
        total.checked_mul(u64::from(description.layers))
    }
}

/// What an image in `format` is used for: sampled, copied into, and a
/// transfer source. A depth format is also a depth attachment, because a
/// title's depth target is the same object a shader reads.
fn image_usage(format: vk::Format, image_type: vk::ImageType) -> vk::ImageUsageFlags {
    let mut usage = crate::image::default_usage();
    let is_depth = crate::format::aspect(format).contains(vk::ImageAspectFlags::DEPTH);
    if image_type != vk::ImageType::TYPE_3D {
        if is_depth {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
    }
    // A *depth* image is not a storage image on any driver: no depth format
    // has `VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT`, so asking for it makes every
    // view of the title's depth target `VUID-VkImageViewCreateInfo-usage-02275`
    // and leaves the image in a usage the driver cannot honour. Colour images
    // keep it -- a title's compute pass writes into one (including 3D UAVs).
    if is_depth {
        usage
    } else {
        usage | vk::ImageUsageFlags::STORAGE
    }
}

/// `VICTORY_RT_NO_STORAGE=1` (default off; `=0` old path): omit
/// `VK_IMAGE_USAGE_STORAGE_BIT` on colour render targets (`ALLOW_RENDER_TARGET`
/// without `ALLOW_UNORDERED_ACCESS`).
fn rt_no_storage_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("VICTORY_RT_NO_STORAGE").is_some_and(|v| v == "1");
            ON.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            on
        }
    }
}

/// A console primitive topology, as Vulkan's.
///
/// The console's numbering is D3D12's: 1 point list, 2 line list, 3 line
/// strip, 4 triangle list, 5 triangle strip. Patch lists and the adjacency
/// forms are refused by name rather than defaulted to a triangle list, which
/// would draw the wrong geometry instead of failing.
pub fn topology(console: u32) -> Result<vk::PrimitiveTopology, String> {
    Ok(match console {
        1 => vk::PrimitiveTopology::POINT_LIST,
        2 => vk::PrimitiveTopology::LINE_LIST,
        3 => vk::PrimitiveTopology::LINE_STRIP,
        4 => vk::PrimitiveTopology::TRIANGLE_LIST,
        5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
        other => {
            return Err(format!(
                "console primitive topology {other} has no plain Vulkan form \
                 (1-5 are point, line, line strip, triangle and triangle strip; \
                 adjacency and patch lists need a tessellation pipeline)"
            ));
        }
    })
}

/// A console comparison function, as Vulkan's.
///
/// D3D12's numbering: 1 never, 2 less, 3 equal, 4 less or equal, 5 greater,
/// 6 not equal, 7 greater or equal, 8 always. Zero is "use the default",
/// which for a depth test is less-or-equal — the console's own default — and
/// is spelled out here so a state block that leaves it zero reads correctly.
pub fn compare(console: u32) -> Result<vk::CompareOp, String> {
    Ok(match console {
        0 => vk::CompareOp::LESS_OR_EQUAL,
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        8 => vk::CompareOp::ALWAYS,
        other => return Err(format!("comparison function {other} is not one of 0-8")),
    })
}

/// A console blend factor, as Vulkan's.
///
/// D3D12's numbering: 1 zero, 2 one, 3 source colour, 4 one-minus-source
/// colour, 5 source alpha, 6 one-minus-source alpha, 7 destination alpha,
/// 8 one-minus-destination alpha, 9 destination colour, 10 one-minus-
/// destination colour, 11 source alpha saturated, 14/15 the blend factor's
/// constant colour, 16..19 the second fragment output's colour and alpha,
/// 20/21 the constant's own alpha.
/// 12 and 13 are not `D3D12_BLEND` values. `SAMPLE_ALPHA_TO_COVERAGE` is not a
/// blend factor and is refused.
pub fn blend_factor(console: u32) -> Result<vk::BlendFactor, String> {
    Ok(match console {
        1 => vk::BlendFactor::ZERO,
        2 => vk::BlendFactor::ONE,
        3 => vk::BlendFactor::SRC_COLOR,
        4 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        5 => vk::BlendFactor::SRC_ALPHA,
        6 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        7 => vk::BlendFactor::DST_ALPHA,
        8 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        9 => vk::BlendFactor::DST_COLOR,
        10 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        11 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        // 14 and 15 are the constant colour `OMSetBlendFactor` sets (the
        // recorder sends it as `DynamicState::BlendConstants`), and 16..19 the
        // second fragment output's own colour and alpha.
        14 => vk::BlendFactor::CONSTANT_COLOR,
        15 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        16 => vk::BlendFactor::SRC1_COLOR,
        17 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        18 => vk::BlendFactor::SRC1_ALPHA,
        19 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        20 => vk::BlendFactor::CONSTANT_ALPHA,
        21 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        other => {
            return Err(format!(
                "blend factor {other} is not a D3D12_BLEND value \
                 (1-11, then 14-21: 12 and 13 are unassigned)"
            ));
        }
    })
}

/// A console blend operation, as Vulkan's: 1 add, 2 subtract, 3
/// reverse-subtract, 4 minimum, 5 maximum.
pub fn blend_op(console: u32) -> Result<vk::BlendOp, String> {
    Ok(match console {
        1 => vk::BlendOp::ADD,
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        other => return Err(format!("blend operation {other} is not one of 1-5")),
    })
}

/// A console cull mode, as [`crate::pipeline::Cull`]: 1 none, 2 front, 3 back.
pub fn cull(console: u32) -> Result<crate::pipeline::Cull, String> {
    use crate::pipeline::Cull;
    Ok(match console {
        1 => Cull::None,
        2 => Cull::Front,
        3 => Cull::Back,
        other => return Err(format!("cull mode {other} is not one of 1-3")),
    })
}

/// Whether a console blend description blends at all.
///
/// D3D12's `RenderTargetBlendDesc` has no "enabled" bit: a target is opaque
/// when its source factor is one and its destination factor is zero, which is
/// what this says. A translation that keyed on a bit that does not exist
/// would blend every target.
pub fn blends(src: u32, dst: u32) -> bool {
    !(src == 2 && dst == 1)
}

/// A GFX10 `CB_BLENDn_CONTROL` register, as a console pipeline description
/// carries it: `None` when its `ENABLE` bit is clear (the target is opaque).
///
/// The fields are the hardware's: colour source `[4:0]`, function `[7:5]`,
/// destination `[12:8]`; alpha source `[20:16]`, function `[23:21]`,
/// destination `[28:24]`; separate alpha `[29]`; enable `[30]`. The factor
/// and function numbers are the hardware's own, not D3D12's (`0` is ZERO,
/// `4` SRC_ALPHA; `0` is add), which is why [`blend_factor`] does not apply.
pub fn gfx10_blend(control: u32) -> Option<crate::pipeline::Blend> {
    fn factor(n: u32) -> Option<vk::BlendFactor> {
        use vk::BlendFactor as F;
        Some(match n {
            0 => F::ZERO,
            1 => F::ONE,
            2 => F::SRC_COLOR,
            3 => F::ONE_MINUS_SRC_COLOR,
            4 => F::SRC_ALPHA,
            5 => F::ONE_MINUS_SRC_ALPHA,
            6 => F::DST_ALPHA,
            7 => F::ONE_MINUS_DST_ALPHA,
            8 => F::DST_COLOR,
            9 => F::ONE_MINUS_DST_COLOR,
            10 => F::SRC_ALPHA_SATURATE,
            13 => F::CONSTANT_COLOR,
            14 => F::ONE_MINUS_CONSTANT_COLOR,
            15 => F::SRC1_COLOR,
            16 => F::ONE_MINUS_SRC1_COLOR,
            17 => F::SRC1_ALPHA,
            18 => F::ONE_MINUS_SRC1_ALPHA,
            19 => F::CONSTANT_ALPHA,
            20 => F::ONE_MINUS_CONSTANT_ALPHA,
            _ => return None,
        })
    }
    fn op(n: u32) -> Option<vk::BlendOp> {
        Some(match n {
            0 => vk::BlendOp::ADD,
            1 => vk::BlendOp::SUBTRACT,
            2 => vk::BlendOp::MIN,
            3 => vk::BlendOp::MAX,
            4 => vk::BlendOp::REVERSE_SUBTRACT,
            _ => return None,
        })
    }
    if control >> 30 & 1 == 0 {
        return None;
    }
    let field = |at: u32, bits: u32| control >> at & ((1 << bits) - 1);
    let colour = (factor(field(0, 5))?, factor(field(8, 5))?, op(field(5, 3))?);
    let alpha = (
        factor(field(16, 5))?,
        factor(field(24, 5))?,
        op(field(21, 3))?,
    );
    Some(crate::pipeline::Blend {
        src: colour.0,
        dst: colour.1,
        op: colour.2,
        alpha: (control >> 29 & 1 == 1).then_some(alpha),
    })
}

#[cfg(test)]
mod gfx10_tests {
    use super::*;

    /// The values the title's descriptions carry: Scaleform's text and
    /// shapes (`0xe5010504`), its premultiplied blit (`0xe5010501`) and a
    /// target with blending off (`0x80000000`).
    #[test]
    fn a_blend_control_is_the_hardware_fields() {
        let text = gfx10_blend(0xe501_0504).expect("enabled");
        assert_eq!(
            (text.src, text.dst, text.op),
            (
                vk::BlendFactor::SRC_ALPHA,
                vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
                vk::BlendOp::ADD
            )
        );
        assert_eq!(
            text.alpha,
            Some((
                vk::BlendFactor::ONE,
                vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
                vk::BlendOp::ADD
            ))
        );
        let blit = gfx10_blend(0xe501_0501).expect("enabled");
        assert_eq!(blit.src, vk::BlendFactor::ONE);
        assert!(gfx10_blend(0x8000_0000).is_none(), "opaque");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The console's most common texture translates exactly, and its usage
    /// includes the transfer destination an upload needs.
    #[test]
    fn a_plain_texture_translates() {
        let image = Content::texture(28, 256, 128)
            .image()
            .expect("rgba8 256x128");
        assert_eq!(image.format, vk::Format::R8G8B8A8_UNORM);
        assert_eq!((image.width, image.height), (256, 128));
        assert_eq!((image.mips, image.layers), (1, 1));
        assert!(image.usage.contains(vk::ImageUsageFlags::SAMPLED));
        assert!(image.usage.contains(vk::ImageUsageFlags::TRANSFER_DST));
        assert!(image.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
    }

    /// A depth texture is a depth attachment and not a colour one, which is
    /// the difference that makes a depth pass legal.
    #[test]
    fn a_depth_texture_is_a_depth_attachment() {
        let image = Content::texture(40, 64, 64).image().expect("d32");
        assert_eq!(image.format, vk::Format::D32_SFLOAT);
        assert!(
            image
                .usage
                .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        );
        assert!(!image.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
    }

    /// Mipmapped and arrayed textures keep both counts, and a zero in either
    /// field means one rather than zero.
    #[test]
    fn mips_and_layers_are_kept_and_zero_means_one() {
        let mut content = Content::texture(28, 512, 512);
        content.mips = 10;
        content.depth_or_array_size = 6;
        let image = content.image().expect("a cubemap");
        assert_eq!(image.mips, 10);
        assert_eq!(image.layers, 6);

        content.mips = 0;
        content.depth_or_array_size = 0;
        let image = content.image().expect("a plain texture");
        assert_eq!(image.mips, 1);
        assert_eq!(image.layers, 1);
    }

    /// A buffer is not an image, and a buffer's usage is the indirect set.
    #[test]
    fn a_buffer_is_not_an_image_and_carries_the_indirect_usage() {
        let content = Content::buffer(4096);
        assert!(content.is_buffer());
        assert!(content.image().is_err());
        let usage = content.buffer_usage();
        assert!(usage.storage && usage.transfer && usage.indirect);
        assert!(!usage.vertex && !usage.index);
        assert_eq!(
            usage.flags() & vk::BufferUsageFlags::VERTEX_BUFFER,
            vk::BufferUsageFlags::empty()
        );
    }

    /// Every refusal names the number it refused, because a bug report that
    /// says "format 89" is the whole point.
    #[test]
    fn an_untranslatable_resource_names_its_number() {
        let unknown_format = Content::texture(89, 64, 64).image().expect_err("XR bias");
        assert!(unknown_format.contains("89"), "{unknown_format}");

        let mut sampled = Content::texture(28, 64, 64);
        sampled.samples = 4;
        let multisampled = sampled.image().expect_err("4 samples");
        assert!(multisampled.contains('4'), "{multisampled}");

        let mut unknown_dim = Content::texture(28, 64, 64);
        unknown_dim.dimension = 5;
        let dim_err = unknown_dim.image().expect_err("unknown dimension 5");
        assert!(dim_err.contains('5'), "{dim_err}");

        let r32_color = Content::texture(39, 2560, 1440)
            .image_with_flags(0)
            .expect("R32_TYPELESS without depth flag");
        assert_eq!(r32_color.format, vk::Format::R32_SFLOAT);

        let r32_depth = Content::texture(39, 2560, 1440)
            .image_with_flags(0x8030_0002)
            .expect("R32_TYPELESS with depth flag");
        assert_eq!(r32_depth.format, vk::Format::D32_SFLOAT);

        let empty = Content::texture(28, 0, 64).image().expect_err("no texels");
        assert!(empty.contains('0'), "{empty}");
    }

    /// The texel count is the sum over the mips of one layer, times the
    /// layers, and a block-compressed format has no computable size.
    #[test]
    fn the_texel_bytes_follow_the_mips_and_layers() {
        // RGBA8 is four bytes a texel, so 4x4 is 64 bytes, 2x2 is 16 and 1x1
        // is 4: three levels are 84 bytes a layer, and two layers 168.
        let mut content = Content::texture(28, 4, 4);
        content.mips = 3;
        content.depth_or_array_size = 2;
        assert_eq!(content.image_bytes(), Some((64 + 16 + 4) * 2));

        // One level of two layers is just the texels twice.
        let mut flat = Content::texture(28, 4, 4);
        flat.depth_or_array_size = 2;
        assert_eq!(flat.image_bytes(), Some(64 * 2));

        // A BC1 texture's size depends on its blocks, and this backend says
        // so rather than estimating.
        assert_eq!(Content::texture(71, 4, 4).image_bytes(), None);
    }

    /// 1D (`dimension = 2`) and 3D (`dimension = 4`, e.g. 33x33x33 color LUT)
    /// resources translate with exact Vulkan types, layers, depth, and bytes.
    #[test]
    fn one_d_and_three_d_textures_translate_with_depth_and_bytes() {
        // 1D texture array (dimension = 2): height forced to 1, depth = 1, layers kept.
        let one_d = Content {
            dimension: DIMENSION_TEXTURE_1D,
            width: 256,
            height: 0,
            depth_or_array_size: 4,
            mips: 2,
            format: 28,
            samples: 1,
            layout: 0,
        };
        let d1 = one_d.image().expect("1D RGBA8");
        assert_eq!(d1.image_type, vk::ImageType::TYPE_1D);
        assert_eq!(d1.view_type(), vk::ImageViewType::TYPE_1D);
        assert_eq!((d1.width, d1.height, d1.depth, d1.layers, d1.mips), (256, 1, 1, 4, 2));
        assert_eq!(one_d.image_bytes(), Some((256 * 4 + 128 * 4) * 4));

        // 33x33x33 color-grading 3D LUT (dimension = 4): array_layers = 1, depth = 33.
        let lut = Content {
            dimension: DIMENSION_TEXTURE_3D,
            width: 33,
            height: 33,
            depth_or_array_size: 33,
            mips: 1,
            format: 28,
            samples: 1,
            layout: 0,
        };
        let d3 = lut.image().expect("33x33x33 RGBA8 LUT");
        assert_eq!(d3.image_type, vk::ImageType::TYPE_3D);
        assert_eq!(d3.view_type(), vk::ImageViewType::TYPE_3D);
        assert_eq!((d3.width, d3.height, d3.depth, d3.layers, d3.mips), (33, 33, 33, 1, 1));
        assert!(d3.usage.contains(vk::ImageUsageFlags::SAMPLED));
        assert!(d3.usage.contains(vk::ImageUsageFlags::TRANSFER_DST));
        assert!(d3.usage.contains(vk::ImageUsageFlags::STORAGE));
        assert!(!d3.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
        assert_eq!(lut.image_bytes(), Some(33 * 33 * 33 * 4));

        // VICTORY_RT_NO_STORAGE omits STORAGE only on colour render targets without UAV flag (0x4).
        let rt_only = Content::texture(28, 1280, 720);
        assert!(rt_only.image_with_flags_mode(0x1, false).unwrap().usage.contains(vk::ImageUsageFlags::STORAGE));
        let rt_no_stor = rt_only.image_with_flags_mode(0x1, true).unwrap();
        assert!(rt_no_stor.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
        assert!(!rt_no_stor.usage.contains(vk::ImageUsageFlags::STORAGE));
        let rt_uav = rt_only.image_with_flags_mode(0x1 | 0x4, true).unwrap();
        assert!(rt_uav.usage.contains(vk::ImageUsageFlags::STORAGE));
        let srv_only = rt_only.image_with_flags_mode(0x0, true).unwrap();
        assert!(srv_only.usage.contains(vk::ImageUsageFlags::STORAGE));

        // Multi-mip 3D texture halves depth at each mip level: 4x4x4 -> 2x2x2 -> 1x1x1.
        let vol = Content {
            dimension: DIMENSION_TEXTURE_3D,
            width: 4,
            height: 4,
            depth_or_array_size: 4,
            mips: 3,
            format: 28,
            samples: 1,
            layout: 0,
        };
        assert_eq!(vol.image_bytes(), Some((4 * 4 * 4 + 2 * 2 * 2 + 1) * 4));

        // 3D texture with zero depth is refused.
        let empty_3d = Content {
            depth_or_array_size: 0,
            ..lut
        };
        assert!(empty_3d.image().is_err());
    }

    /// The topology table is the console's five and nothing else.
    #[test]
    fn the_topologies_translate_or_are_refused() {
        assert_eq!(topology(4).unwrap(), vk::PrimitiveTopology::TRIANGLE_LIST);
        assert_eq!(topology(5).unwrap(), vk::PrimitiveTopology::TRIANGLE_STRIP);
        assert_eq!(topology(1).unwrap(), vk::PrimitiveTopology::POINT_LIST);
        assert_eq!(topology(2).unwrap(), vk::PrimitiveTopology::LINE_LIST);
        assert_eq!(topology(3).unwrap(), vk::PrimitiveTopology::LINE_STRIP);
        for refused in [0, 6, 7, 8, 9, 10, 0xff] {
            let error = topology(refused).expect_err("not a plain topology");
            assert!(error.contains(&refused.to_string()), "{error}");
        }
    }

    /// The comparison table covers 0-8, and zero is the depth default rather
    /// than "no comparison".
    #[test]
    fn the_comparisons_translate_with_a_real_default() {
        assert_eq!(compare(0).unwrap(), vk::CompareOp::LESS_OR_EQUAL);
        assert_eq!(compare(2).unwrap(), vk::CompareOp::LESS);
        assert_eq!(compare(8).unwrap(), vk::CompareOp::ALWAYS);
        assert_eq!(compare(1).unwrap(), vk::CompareOp::NEVER);
        assert!(compare(9).is_err());
    }

    /// A target is opaque exactly when it does not blend, which is the
    /// console's own encoding of "blend disabled".
    #[test]
    fn a_target_is_opaque_when_it_does_not_blend() {
        assert!(!blends(2, 1), "one and zero is opaque");
        assert!(blends(5, 6), "source alpha over one-minus is blending");
        assert!(blends(1, 2), "zero to one is blending, oddly but legally");
        assert_eq!(blend_factor(3).unwrap(), vk::BlendFactor::SRC_COLOR);
        assert_eq!(blend_op(2).unwrap(), vk::BlendOp::SUBTRACT);
        // The constant's colour is a factor like any other: the constant
        // itself is a dynamic state, not a reason to refuse the pipeline.
        assert_eq!(blend_factor(14).unwrap(), vk::BlendFactor::CONSTANT_COLOR);
        assert_eq!(
            blend_factor(15).unwrap(),
            vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR
        );
        assert_eq!(blend_factor(18).unwrap(), vk::BlendFactor::SRC1_ALPHA);
        assert!(blend_factor(12).is_err(), "12 is not a D3D12 blend factor");
        assert!(blend_op(6).is_err());
    }

    /// The cull modes map one for one, and the default draws both faces.
    #[test]
    fn the_cull_modes_translate() {
        assert_eq!(cull(1).unwrap(), crate::pipeline::Cull::None);
        assert_eq!(cull(2).unwrap(), crate::pipeline::Cull::Front);
        assert_eq!(cull(3).unwrap(), crate::pipeline::Cull::Back);
        assert_eq!(
            crate::pipeline::Cull::default(),
            crate::pipeline::Cull::None,
            "a pipeline with no cull state draws both faces"
        );
        assert!(cull(0).is_err());
        assert!(cull(4).is_err());
    }
}
