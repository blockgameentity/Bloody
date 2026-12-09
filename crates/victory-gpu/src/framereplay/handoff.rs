//! What a replay checks before it touches the device, so that a capture it
//! cannot honour is refused with a reason instead of replayed wrongly.

use victory_vulkan::capture::model::ImageRec;

use super::reloc::Moves;

/// The layout an uploaded image is left in for the frame's first command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Handoff {
    /// Attachments, storage images, transfer targets: a pass loads from `GENERAL`.
    General,
    /// A texture the title only sampled stays read-only.
    ReadOnly,
}

const UNDEFINED: i32 = 0;
const GENERAL: i32 = 1;
const COLOR_ATTACHMENT: i32 = 2;
const SHADER_READ_ONLY: i32 = 5;
const TRANSFER_SRC: i32 = 6;
const TRANSFER_DST: i32 = 7;
const PRESENT_SRC: i32 = 1_000_001_002;

/// The handoff for the layout the title's tracker had `image` in; a layout the
/// replay has no rule for (depth/stencil, video, ...) is an error naming it.
pub(crate) fn handoff(image: &ImageRec) -> Result<Handoff, String> {
    match image.layout {
        SHADER_READ_ONLY => Ok(Handoff::ReadOnly),
        UNDEFINED | GENERAL | COLOR_ATTACHMENT | TRANSFER_SRC | TRANSFER_DST | PRESENT_SRC => Ok(Handoff::General),
        other => Err(format!(
            "image {:#x} ({}) was in VkImageLayout {other} when captured; a replay hands images over in GENERAL or SHADER_READ_ONLY only",
            image.handle, image.label
        )),
    }
}

/// Every image that has contents must have a handoff; the first that does not is named.
pub(crate) fn check_images(images: &[ImageRec]) -> Result<(), String> {
    images.iter().filter(|i| i.content.is_some()).try_for_each(|i| handoff(i).map(|_| ()))
}

/// Captured device ranges must not overlap: relocation looks a word up in one range only.
pub(crate) fn check_disjoint(moves: &Moves) -> Result<(), String> {
    let mut sorted = moves.clone();
    sorted.sort_unstable();
    for pair in sorted.windows(2) {
        let ((a, alen, _), (b, _, _)) = (pair[0], pair[1]);
        if a + alen > b {
            return Err(format!("captured device ranges {a:#x}+{alen:#x} and {b:#x} overlap; relocation would be ambiguous"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(layout: i32, content: bool) -> ImageRec {
        ImageRec { handle: 0x10, layout, label: "rt".into(), content: content.then(|| "blob".into()), ..Default::default() }
    }

    #[test]
    fn layouts_map_to_a_handoff_or_a_named_refusal() {
        assert_eq!(handoff(&image(5, true)), Ok(Handoff::ReadOnly));
        for l in [0, 1, 2, 6, 7, 1_000_001_002] {
            assert_eq!(handoff(&image(l, true)), Ok(Handoff::General), "layout {l}");
        }
        let e = handoff(&image(3, true)).unwrap_err();
        assert!(e.contains("0x10") && e.contains("VkImageLayout 3"), "{e}");
        assert!(check_images(&[image(3, false), image(1, true)]).is_ok(), "no contents: nothing to hand over");
        assert!(check_images(&[image(1, true), image(4, true)]).is_err());
    }

    #[test]
    fn overlapping_device_ranges_are_refused() {
        assert!(check_disjoint(&vec![(0x1000, 0x100, 1), (0x1100, 0x10, 2)]).is_ok(), "touching is fine");
        let e = check_disjoint(&vec![(0x1000, 0x101, 1), (0x1100, 0x10, 2)]).unwrap_err();
        assert!(e.contains("overlap"), "{e}");
    }
}
