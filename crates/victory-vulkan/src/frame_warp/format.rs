//! Storage format selection, bounds checking, and reuse barrier state helpers
//! for NVIDIA Reflex 2 Frame Warp.

use ash::vk;

use crate::device::Device;

/// Push-constant flag bit set when `frame_warp.comp` runs with `rgba16f`
/// HDR10 / 10-bit / FP16 storage instead of 8-bit `rgba8`.
pub(super) const FLAG_HDR_HIGH_PRECISION: u32 = 1 << 0;

/// Intermediate storage image and shader variant selected for Frame Warp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarpFormat {
    /// 8-bit normalized storage (`R8G8B8A8_UNORM`, SPIR-V `rgba8`).
    Rgba8Unorm,
    /// 16-bit floating-point storage (`R16G16B16A16_SFLOAT`, SPIR-V `rgba16f`).
    Rgba16Float,
}

impl WarpFormat {
    #[inline]
    pub(super) const fn index(self) -> usize {
        match self {
            Self::Rgba8Unorm => 0,
            Self::Rgba16Float => 1,
        }
    }

    #[inline]
    pub const fn vk_format(self) -> vk::Format {
        match self {
            Self::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
            Self::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        }
    }

    #[inline]
    pub const fn is_hdr_high_precision(self) -> bool {
        matches!(self, Self::Rgba16Float)
    }

    #[inline]
    pub const fn flags(self) -> u32 {
        match self {
            Self::Rgba8Unorm => 0,
            Self::Rgba16Float => FLAG_HDR_HIGH_PRECISION,
        }
    }

    #[inline]
    pub(super) fn spirv(self) -> &'static [u32] {
        match self {
            Self::Rgba8Unorm => super::spv::COMP_SPV_RGBA8,
            Self::Rgba16Float => super::spv_hdr::COMP_SPV_RGBA16F,
        }
    }
}

/// Returns `true` when `format` carries >8 bits per color channel (HDR10
/// 10-bit packed, FP16/UNORM16, 11-11-10 float, or FP32) and would suffer
/// gradient quantization or dark-crush through an `R8G8B8A8_UNORM` pass.
#[inline]
pub const fn is_high_precision_swapchain_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::A2B10G10R10_UNORM_PACK32
            | vk::Format::A2R10G10B10_UNORM_PACK32
            | vk::Format::A2B10G10R10_UINT_PACK32
            | vk::Format::A2R10G10B10_UINT_PACK32
            | vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::R16G16B16A16_UNORM
            | vk::Format::B10G11R11_UFLOAT_PACK32
            | vk::Format::E5B9G9R9_UFLOAT_PACK32
            | vk::Format::R32G32B32A32_SFLOAT
    )
}

/// Selects the matching storage-capable Frame Warp format for `target_format`.
///
/// Uses `R16G16B16A16_SFLOAT` (`rgba16f`) for HDR10 / 10-bit / FP16 swapchains
/// when supported by the device, avoiding 8-bit quantization and dark-crush;
/// otherwise selects `R8G8B8A8_UNORM` (`rgba8`) for 8-bit UNORM/sRGB or when
/// FP16 storage is unavailable.
#[inline]
pub const fn select_warp_format(
    target_format: vk::Format,
    fp16_storage_supported: bool,
) -> WarpFormat {
    if fp16_storage_supported && is_high_precision_swapchain_format(target_format) {
        WarpFormat::Rgba16Float
    } else {
        WarpFormat::Rgba8Unorm
    }
}

/// Queries whether the physical device supports optimal-tiled
/// `R16G16B16A16_SFLOAT` with all usages required by [`FrameWarpPass`].
pub(super) fn supports_fp16_warp(device: &Device) -> bool {
    let required = vk::FormatFeatureFlags2::STORAGE_IMAGE
        | vk::FormatFeatureFlags2::SAMPLED_IMAGE
        | vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR
        | vk::FormatFeatureFlags2::BLIT_DST
        | vk::FormatFeatureFlags2::BLIT_SRC;
    device
        .optimal_format_features(vk::Format::R16G16B16A16_SFLOAT)
        .contains(required)
}

/// Infers the default target format when the caller did not specify the
/// swapchain format explicitly.
pub(super) fn default_target_format() -> vk::Format {
    if crate::hdr::active_hdr_luminance().is_some() {
        vk::Format::A2B10G10R10_UNORM_PACK32
    } else {
        vk::Format::R8G8B8A8_UNORM
    }
}

/// Validates and converts `(x, y, w, h)` to checked Vulkan `Offset3D` bounds,
/// returning `None` for empty rects or `i32` overflow.
#[inline]
pub(super) fn checked_dst_offsets(dst_rect: (u32, u32, u32, u32)) -> Option<[vk::Offset3D; 2]> {
    let (x, y, w, h) = dst_rect;
    if w == 0 || h == 0 {
        return None;
    }
    let x0 = i32::try_from(x).ok()?;
    let y0 = i32::try_from(y).ok()?;
    let x1 = i32::try_from(x.checked_add(w)?).ok()?;
    let y1 = i32::try_from(y.checked_add(h)?).ok()?;
    Some([
        vk::Offset3D { x: x0, y: y0, z: 0 },
        vk::Offset3D { x: x1, y: y1, z: 1 },
    ])
}

/// Source-image pre-blit barrier state: first use discards `UNDEFINED`, reused
/// targets synchronize against the previous frame's `COMPUTE_SHADER` read to
/// prevent cross-frame write-after-read tearing/flicker.
#[inline]
pub(super) fn src_pre_blit_barrier(
    ever_used: bool,
) -> (vk::PipelineStageFlags, vk::ImageLayout, vk::AccessFlags) {
    if ever_used {
        (
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::SHADER_READ,
        )
    } else {
        (
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::ImageLayout::UNDEFINED,
            vk::AccessFlags::empty(),
        )
    }
}

/// Destination-image pre-compute WAR barrier state: first use discards
/// `UNDEFINED`, reused targets synchronize against the previous frame's
/// `TRANSFER_READ` blit into the swapchain before compute overwrites it.
#[inline]
pub(super) fn dst_pre_compute_barrier(ever_used: bool) -> (vk::ImageLayout, vk::AccessFlags) {
    if ever_used {
        (
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::AccessFlags::TRANSFER_READ,
        )
    } else {
        (vk::ImageLayout::UNDEFINED, vk::AccessFlags::empty())
    }
}
