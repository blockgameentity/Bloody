//! What a replay checks before it touches the device, so that a capture it
//! cannot honour is refused with a reason instead of replayed wrongly.

use victory_vulkan::capture::model::{ImageRec, MemRec};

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

/// Whether an import of `rec` is usable: it starts its buffer and `left` bytes
/// of the buffer (from `address`) cover the range. `covers` is `import_covers`:
/// `Some((into, left))` when the range reaches past the import.
pub(crate) fn check_import(rec: &MemRec, offset: u64, short: Option<(u64, u64)>) -> Result<(), String> {
    if offset != 0 {
        return Err(format!(
            "the replay's import of {:#x} starts {offset:#x} bytes into its buffer; captured offsets would be wrong",
            rec.base
        ));
    }
    if let Some((into, left)) = short {
        return Err(format!(
            "the replay's import of {:#x}+{:#x} is cut short: {left:#x} bytes remain {into:#x} into its import (the captured range straddles two imports)",
            rec.base, rec.len
        ));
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

    #[test]
    fn an_import_must_start_its_buffer_and_cover_the_range() {
        let rec = MemRec { base: 0x7000, len: 0x2000, ..Default::default() };
        assert!(check_import(&rec, 0, None).is_ok());
        assert!(check_import(&rec, 0x40, None).unwrap_err().contains("0x40"));
        assert!(check_import(&rec, 0, Some((0, 0x1000))).unwrap_err().contains("cut short"));
    }
}
