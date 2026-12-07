//!
//! Creating a swapchain needs four decisions the API refuses to make —
//! format, present mode, image count, composite alpha and extent — and all
//! four are pure functions of what the surface reports. They live here,
//! separate from the `VkSwapchainKHR` itself, because a test can then check
//! the policy on a machine with no driver at all, and because the window
//! layer re-runs them on every resize.

use ash::vk;

/// The surface format to use, in order of preference: sRGB on BGRA (what
/// the console's render targets are, and what a Linux compositor hands out
/// most often), then sRGB on RGBA, then whatever the surface listed first.
///
/// A surface reporting a single `FORMAT_UNDEFINED` entry means "any
/// format is fine", so the preferred one is returned directly.
pub fn choose_format(available: &[vk::SurfaceFormatKHR]) -> vk::SurfaceFormatKHR {
    let wanted = [
        (vk::Format::B8G8R8A8_SRGB, vk::ColorSpaceKHR::SRGB_NONLINEAR),
        (vk::Format::R8G8B8A8_SRGB, vk::ColorSpaceKHR::SRGB_NONLINEAR),
    ];
    if available.is_empty() || available.iter().any(|f| f.format == vk::Format::UNDEFINED) {
        return vk::SurfaceFormatKHR {
            format: wanted[0].0,
            color_space: wanted[0].1,
        };
    }
    for &(format, color_space) in &wanted {
        if let Some(found) = available
            .iter()
            .find(|f| f.format == format && f.color_space == color_space)
        {
            return *found;
        }
    }
    available[0]
}

/// The presentation mode to create the swapchain with.
///
/// By default uncapped (`IMMEDIATE`, then `MAILBOX`, falling back to `FIFO`),
/// aligned with `PLAN_UX.md` (`V-Sync / present mode`). Set `VICTORY_VSYNC=1`
/// or `VICTORY_PRESENT=fifo` / `VICTORY_PRESENT_MODE=fifo` to cap at display
/// refresh (`FIFO`).
pub fn choose_present_mode(available: &[vk::PresentModeKHR]) -> vk::PresentModeKHR {
    let asked = std::env::var("VICTORY_PRESENT")
        .or_else(|_| std::env::var("VICTORY_PRESENT_MODE"))
        .ok();
    let vsync = std::env::var("VICTORY_VSYNC").as_deref() == Ok("1");
    choose_present_mode_with(available, asked.as_deref(), vsync)
}

fn choose_present_mode_with(
    available: &[vk::PresentModeKHR],
    asked: Option<&str>,
    vsync: bool,
) -> vk::PresentModeKHR {
    let preference: &[vk::PresentModeKHR] = match asked {
        None if vsync => &[
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::IMMEDIATE,
        ],
        None | Some("vsync-off") | Some("off") => &[
            vk::PresentModeKHR::IMMEDIATE,
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::FIFO,
        ],
        Some("fifo") | Some("vsync") | Some("on") => &[
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::IMMEDIATE,
        ],
        Some("mailbox") => &[vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE],
        // FIFO that drops a stale queued image for the newest (VK_KHR_present_mode_
        // fifo_latest_ready); plain FIFO when the surface does not list it.
        Some("latest") => &[
            vk::PresentModeKHR::FIFO_LATEST_READY,
            vk::PresentModeKHR::FIFO,
        ],
        Some("immediate") => &[vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX],
        // An unknown value is not a reason to guess a mode the surface may
        // not have; v-sync is the safe answer.
        Some(_) => &[vk::PresentModeKHR::FIFO],
    };
    for mode in preference {
        if available.contains(mode) {
            return *mode;
        }
    }
    vk::PresentModeKHR::FIFO
}

/// One image more than the driver's minimum, so the compositor can hold one
/// while the title renders the next, bounded by the driver's maximum and
/// never below two (a swapchain of one image cannot present without
/// stalling).
pub fn image_count(min: u32, max: u32) -> u32 {
    let wanted = min.saturating_add(1).max(2);
    match max {
        0 => wanted,
        max => wanted.min(max).max(2.min(max)),
    }
}

/// `OPAQUE` unless the surface refuses it, in which case the first mode it
/// does support. A single bit is required: Vulkan rejects a mask with more
/// than one bit set.
pub fn composite_alpha(available: vk::CompositeAlphaFlagsKHR) -> vk::CompositeAlphaFlagsKHR {
    if available.contains(vk::CompositeAlphaFlagsKHR::OPAQUE) {
        return vk::CompositeAlphaFlagsKHR::OPAQUE;
    }
    let bits = available.as_raw();
    for candidate in [
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::INHERIT,
    ] {
        if bits & candidate.as_raw() != 0 {
            return candidate;
        }
    }
    vk::CompositeAlphaFlagsKHR::OPAQUE
}

/// The swapchain extent for a window of `width` x `height`.
///
/// A minimised window reports zero, and Vulkan rejects an extent of zero,
/// so that case keeps the surface's minimum instead.
pub fn enclosing_extent(
    width: u32,
    height: u32,
    min: vk::Extent2D,
    max: vk::Extent2D,
) -> vk::Extent2D {
    if width == 0 || height == 0 {
        return min;
    }
    let clamp = |value: u32, low: u32, high: u32| {
        let high = if high == 0 { u32::MAX } else { high };
        value.max(low).min(high)
    };
    vk::Extent2D {
        width: clamp(width, min.width, max.width),
        height: clamp(height, min.height, max.height),
    }
}

/// The surface format for a swapchain a frame is blitted into: `UNORM`, not
/// `SRGB`, because the title's frames are already display-encoded and an
/// `_SRGB` destination would encode them a second time (a blit converts
/// through the format's transfer function). Falls back to [`choose_format`].
pub fn choose_blit_format(available: &[vk::SurfaceFormatKHR]) -> vk::SurfaceFormatKHR {
    for wanted in [vk::Format::B8G8R8A8_UNORM, vk::Format::R8G8B8A8_UNORM] {
        if let Some(found) = available
            .iter()
            .find(|f| f.format == wanted && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
        {
            return *found;
        }
    }
    if available.is_empty() || available.iter().any(|f| f.format == vk::Format::UNDEFINED) {
        return vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
    }
    choose_format(available)
}

/// The HDR10 surface format when offered: 10-bit `A2B10G10R10_UNORM_PACK32`
/// paired with `HDR10_ST2084_EXT`.
pub fn choose_hdr10_format(available: &[vk::SurfaceFormatKHR]) -> Option<vk::SurfaceFormatKHR> {
    available
        .iter()
        .find(|f| {
            f.format == vk::Format::A2B10G10R10_UNORM_PACK32
                && f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT
        })
        .copied()
}

/// Chooses the HDR10 format when `hdr` is true and supported, otherwise falls back
/// to [`choose_blit_format`].
pub fn choose_blit_format_for(
    available: &[vk::SurfaceFormatKHR],
    hdr: bool,
) -> vk::SurfaceFormatKHR {
    if hdr && let Some(hdr10) = choose_hdr10_format(available) {
        return hdr10;
    }
    choose_blit_format(available)
}

/// A present mode by the name `VICTORY_PRESENT` and `VICTORY_PRESENT_SWITCH` use.
pub fn parse_mode(name: &str) -> Option<vk::PresentModeKHR> {
    match name.trim() {
        "fifo" | "vsync" | "on" => Some(vk::PresentModeKHR::FIFO),
        "mailbox" => Some(vk::PresentModeKHR::MAILBOX),
        "immediate" => Some(vk::PresentModeKHR::IMMEDIATE),
        "latest" => Some(vk::PresentModeKHR::FIFO_LATEST_READY),
        _ => None,
    }
}

#[cfg(test)]
mod mode_tests {
    use super::*;

    #[test]
    fn modes_are_named_the_way_the_switches_spell_them() {
        assert_eq!(parse_mode("fifo"), Some(vk::PresentModeKHR::FIFO));
        assert_eq!(parse_mode(" mailbox"), Some(vk::PresentModeKHR::MAILBOX));
        assert_eq!(
            parse_mode("latest"),
            Some(vk::PresentModeKHR::FIFO_LATEST_READY)
        );
        assert_eq!(parse_mode("nope"), None);
    }

    #[test]
    fn default_present_mode_is_uncapped_unless_vsync_or_fifo_asked() {
        let all = [
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::IMMEDIATE,
        ];
        assert_eq!(
            choose_present_mode_with(&all, None, false),
            vk::PresentModeKHR::IMMEDIATE
        );
        assert_eq!(
            choose_present_mode_with(&[vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX], None, false),
            vk::PresentModeKHR::MAILBOX
        );
        assert_eq!(
            choose_present_mode_with(&[vk::PresentModeKHR::FIFO], None, false),
            vk::PresentModeKHR::FIFO
        );
        assert_eq!(
            choose_present_mode_with(&all, None, true),
            vk::PresentModeKHR::FIFO
        );
        assert_eq!(
            choose_present_mode_with(&all, Some("fifo"), false),
            vk::PresentModeKHR::FIFO
        );
    }

    #[test]
    fn hdr10_format_is_chosen_only_when_offered_and_requested() {
        let sdr = vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let hdr10 = vk::SurfaceFormatKHR {
            format: vk::Format::A2B10G10R10_UNORM_PACK32,
            color_space: vk::ColorSpaceKHR::HDR10_ST2084_EXT,
        };
        assert_eq!(choose_hdr10_format(&[sdr]), None);
        assert_eq!(choose_hdr10_format(&[sdr, hdr10]), Some(hdr10));
        assert_eq!(choose_blit_format_for(&[sdr, hdr10], false), sdr);
        assert_eq!(choose_blit_format_for(&[sdr, hdr10], true), hdr10);
        assert_eq!(choose_blit_format_for(&[sdr], true), sdr);
    }
}
