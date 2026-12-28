//! Formats the console writes from compute and the host does not.
//!
//! The title asks for unordered access to a full-screen B5G5R5A1 (86) target in every run. NVIDIA has
//! no storage images of that format, so `Image::new` drops the usage bit and the view is refused:
//! whatever compute writes there is lost. `VICTORY_FORMAT_STAND_IN` (runtime, default on; `=0|off|false`
//! disables) makes such a texture in a wider format with the same channels in the same order.
//! The table is vodka's (`larp-gpu/src/resource.rs`, `target_format`, GPL-3.0); its rule asks the
//! host for both uses, so does this.
//!
//! Only a texture object with the unordered-access flag gets one, and only when the device refuses
//! its own format. Its texels are not laid out as the title's: it is never filled from title memory
//! (it starts as zeros). A copy to or from a 16-bit texture is refused:
//! `copy_placed` by `size_compatible`, `copy_images` by `copy_image_formats_compatible`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;
use victory_vulkan::device::Device;
use victory_vulkan::image::Description;

use crate::resource::ResourceDesc;

const ALLOW_UNORDERED_ACCESS: u32 = 0x4;

/// B5G5R5A1 and B4G4R4A4 -> 8-bit RGBA, R9G9B9E5 -> 16-bit float RGBA.
fn of(format: u32) -> Option<vk::Format> {
    match format {
        86 | 115 => Some(vk::Format::R8G8B8A8_UNORM),
        67 => Some(vk::Format::R16G16B16A16_SFLOAT),
        _ => None,
    }
}

fn enabled_with(val: Option<&str>) -> bool {
    !matches!(val.map(str::trim), Some("0" | "off" | "false"))
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| enabled_with(std::env::var("VICTORY_FORMAT_STAND_IN").ok().as_deref()))
}

/// The format to make a texture of `format` and `flags` in, when `features` says the device cannot
/// both draw into and store to `own`, and can do both to the stand-in.
fn choose(
    format: u32,
    flags: u32,
    own: vk::Format,
    features: impl Fn(vk::Format) -> vk::FormatFeatureFlags2,
) -> Option<vk::Format> {
    use vk::FormatFeatureFlags2 as F;
    let both = F::COLOR_ATTACHMENT | F::STORAGE_IMAGE;
    let wide = of(format).filter(|_| flags & ALLOW_UNORDERED_ACCESS != 0)?;
    (!features(own).contains(both) && features(wide).contains(both)).then_some(wide)
}

/// Names the stand-in in `made`, if the switch is on and `desc` needs one.
pub(super) fn apply(device: &Device, desc: &ResourceDesc, made: &mut Description) {
    let (format, flags) = (desc.console_format(), desc.console_flags());
    if of(format).is_none() || flags & ALLOW_UNORDERED_ACCESS == 0 {
        return;
    }
    let Some(wide) = choose(format, flags, made.format, |f| device.optimal_format_features(f)) else {
        return;
    };
    static SAID: AtomicU64 = AtomicU64::new(0);
    let on = enabled();
    if SAID.fetch_add(1, Relaxed) < 8 {
        if on {
            tracing::info!(
                console_format = format, flags = format_args!("{flags:#x}"), width = made.width, height = made.height,
                own = ?made.format, stand_in = ?wide, used = on,
                "using wider stand-in format so unordered-access compute writes are preserved"
            );
        } else {
            tracing::warn!(
                console_format = format, flags = format_args!("{flags:#x}"), width = made.width, height = made.height,
                own = ?made.format, stand_in = ?wide, used = on,
                "the device cannot store to this unordered-access format: compute writes to it are lost unless \
                 VICTORY_FORMAT_STAND_IN=1"
            );
        }
    }
    if on {
        made.format = wide;
        made.mutable_format = false;
    }
}

/// Whether an image of format `made` stands in for a texture of console format `format`.
pub(super) fn stands_in(format: u32, made: vk::Format) -> bool {
    of(format) == Some(made)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::FormatFeatureFlags2 as F;

    const BOTH: F = F::from_raw(F::COLOR_ATTACHMENT.as_raw() | F::STORAGE_IMAGE.as_raw());

    /// NVIDIA's answer: 16-bit packed targets are drawn into, not stored to.
    fn nvidia(format: vk::Format) -> F {
        match format {
            vk::Format::R8G8B8A8_UNORM | vk::Format::R16G16B16A16_SFLOAT => BOTH,
            vk::Format::E5B9G9R9_UFLOAT_PACK32 => F::SAMPLED_IMAGE,
            _ => F::COLOR_ATTACHMENT,
        }
    }

    fn own(format: u32) -> vk::Format {
        victory_vulkan::format::from_console(format).expect("a known format")
    }

    #[test]
    fn a_refused_unordered_access_format_gets_the_wider_one() {
        assert_eq!(choose(86, 0x30_0005, own(86), nvidia), Some(vk::Format::R8G8B8A8_UNORM));
        assert_eq!(choose(67, 0x4, own(67), nvidia), Some(vk::Format::R16G16B16A16_SFLOAT));
        assert_eq!(of(115), Some(vk::Format::R8G8B8A8_UNORM));
    }

    #[test]
    fn a_format_the_device_takes_or_the_title_only_samples_is_left_alone() {
        assert_eq!(choose(86, 0x5, own(86), |_| BOTH), None, "the device can");
        assert_eq!(choose(86, 0x1, own(86), nvidia), None, "a render target only");
        assert_eq!(choose(28, 0x5, own(28), nvidia), None, "no such format");
        assert_eq!(choose(86, 0x5, own(86), |_| F::COLOR_ATTACHMENT), None, "nothing better to offer");
    }

    #[test]
    fn defaults_on_and_respects_opt_out_values() {
        assert!(enabled_with(None));
        assert!(enabled_with(Some("1")));
        assert!(enabled_with(Some("on")));
        assert!(!enabled_with(Some("0")));
        assert!(!enabled_with(Some("off")));
        assert!(!enabled_with(Some("false")));
        assert!(!enabled_with(Some(" 0 ")));
    }

    #[test]
    fn only_the_wider_format_counts_as_a_stand_in() {
        assert!(stands_in(86, vk::Format::R8G8B8A8_UNORM));
        assert!(stands_in(115, vk::Format::R8G8B8A8_UNORM));
        assert!(stands_in(67, vk::Format::R16G16B16A16_SFLOAT));
        assert_ne!(own(86), vk::Format::R8G8B8A8_UNORM);
        assert_ne!(own(67), vk::Format::R16G16B16A16_SFLOAT);
        assert!(!stands_in(86, own(86)));
        assert!(!stands_in(28, vk::Format::R8G8B8A8_UNORM), "its own format");
    }
}
