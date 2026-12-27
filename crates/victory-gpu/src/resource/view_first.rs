//! The level an SRV starts at (`MostDetailedMip`).
//!
//! A streamed texture's view starts past the levels it has no memory for yet. Plain 2D views honoured that; array and
//! cube views showed the image from level 0 on, so a shader that reads such a view up close got levels the title says
//! are not there (`VICTORY_VIEW_MIP_ARRAY`, default on, `=0` = old). Runtime, no warm.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// D3D12 SRV dimensions with layers whose union starts with `MostDetailedMip`, `MipLevels`, as a plain 2D view's does.
const TEXTURE_2D: u32 = 4;
const LAYERED: [u32; 4] = [3, 5, 9, 10];

static LAYERED_LATE: AtomicU64 = AtomicU64::new(0);

/// Whether array and cube views keep their first and last level.
pub(crate) fn arrays_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_MIP_ARRAY").is_none_or(|v| v != "0"))
}

/// The first level the SRV description `view` shows.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    let first = first_mip_with(view, true);
    if first == 0 || view[1] == TEXTURE_2D {
        return first;
    }
    // Counted with the switch off too: 0 for a whole run = the title makes no such view.
    let n = LAYERED_LATE.fetch_add(1, Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        tracing::info!(n, first, view = format_args!("{view:x?}"), "an array or cube view starts past level 0");
    }
    if arrays_on() { first } else { 0 }
}

fn first_mip_with(view: &[u32], arrays: bool) -> u32 {
    match *view {
        [_, dimension, _, _, first, ..] if dimension == TEXTURE_2D || (arrays && LAYERED.contains(&dimension)) => first.min(15),
        _ => 0,
    }
}

/// Stamps of array and cube views that start past level 0 (`imgview.layered_late`).
pub(crate) fn layered_late() -> u64 {
    LAYERED_LATE.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn array_and_cube_views_start_at_their_most_detailed_mip() {
        for dimension in [3, 4, 5, 9, 10] {
            assert_eq!(first_mip(&[98, dimension, 0x1688, 0, 2, 5, 0, 3]), 2, "dimension {dimension}");
        }
        // The old rule, a buffer, a 3D view (its image is filled whole) and a view too short to say.
        assert_eq!(first_mip_with(&[98, 5, 0x1688, 0, 2, 5, 0, 3], false), 0);
        assert_eq!(first_mip(&[98, 1, 0x1688, 0, 2, 5]), 0);
        assert_eq!(first_mip(&[98, 8, 0x1688, 0, 2, 5]), 0);
        assert_eq!(first_mip(&[98, 5]), 0);
    }

    /// The image is filled whole (its slices lie one after another, each with all its levels) and the view starts late.
    #[test]
    fn a_late_array_view_keeps_its_first_level_over_a_whole_image() {
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        let desc = Desc {
            dimension: Dimension::Tex2d,
            width: 1024,
            height: 1024,
            depth: 3,
            mips: 9,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        };
        let layout = Layout::new(&desc).expect("layout");
        assert_eq!(layout.slices, 3);
        assert_eq!(super::super::read_from(&layout, 2), 0, "a slice in the middle ends with its large levels");
    }
}
