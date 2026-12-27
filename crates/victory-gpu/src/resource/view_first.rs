//! The level an SRV starts at (`MostDetailedMip`).
//!
//! A streamed texture's view starts past the levels it has no memory for yet. Plain 2D views honoured that; 1D, 3D,
//! array and cube views showed the image from level 0 on, so a shader that reads such a view up close got levels the
//! title says are not there (`VICTORY_VIEW_MIP_ARRAY`, default on, `=0` = old). Runtime, no warm.
//!
//! `view_first.{d1,d3,cube,array}` (and `imgview.layered_late` for the total) count the stamps of such views that
//! start past level 0, with the switch off too: all zero means the title makes no such view and the switch changes
//! nothing.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_vulkan::view_shape::has_mips;

const TEXTURE_2D: u32 = 4;
const NAMES: [&str; 4] = ["d1", "d3", "cube", "array"];

static LAYERED_LATE: AtomicU64 = AtomicU64::new(0);
static SEEN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether 1D, 3D, array and cube views keep their first and last level (`VICTORY_VIEW_MIP_ARRAY`).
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
    let kind = match view[1] {
        2 => 0,
        8 => 1,
        9 | 10 => 2,
        _ => 3,
    };
    // Counted with the switch off too: 0 for a whole run = the title makes no such view.
    SEEN[kind].fetch_add(1, Relaxed);
    let n = LAYERED_LATE.fetch_add(1, Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        tracing::info!(n, kind = NAMES[kind], first, view = format_args!("{view:x?}"), "a 1D, 3D, array or cube view starts past level 0");
    }
    if arrays_on() { first } else { 0 }
}

fn first_mip_with(view: &[u32], all: bool) -> u32 {
    match *view {
        [_, dimension, _, _, first, ..] if dimension == TEXTURE_2D || (all && has_mips(dimension)) => first.min(15),
        _ => 0,
    }
}

/// Stamps of non-2D mipped views that start past level 0 (`imgview.layered_late`).
pub(crate) fn layered_late() -> u64 {
    LAYERED_LATE.load(Relaxed)
}

/// `(name, value)` for `view_first.{d1,d3,cube,array}`.
pub(crate) fn counters() -> impl Iterator<Item = (&'static str, u64)> {
    NAMES.iter().zip(&SEEN).map(|(name, n)| (*name, n.load(Relaxed)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_vulkan::view_shape::requested_mips;

    fn srv(dimension: u32) -> [u32; 10] {
        [98, dimension, 0x1688, 0, 3, 2, 0, 6, 0, 0]
    }

    #[test]
    fn every_mipped_view_carries_its_levels_with_the_switch() {
        for dimension in [2, 3, 4, 5, 8, 9, 10] {
            let v = srv(dimension);
            let two_d = dimension == TEXTURE_2D;
            assert_eq!(first_mip(&v), 3, "dimension {dimension}");
            assert_eq!(requested_mips(false, &v, 8, true), 2, "dimension {dimension}");
            assert_eq!(first_mip_with(&v, false), if two_d { 3 } else { 0 }, "dimension {dimension}");
            assert_eq!(requested_mips(false, &v, 8, false), if two_d { 2 } else { 0 }, "dimension {dimension}");
        }
        // Short view cannot say.
        assert_eq!(first_mip(&[98, 5]), 0);
    }

    #[test]
    fn buffers_and_multisampled_views_have_no_levels() {
        for dimension in [0, 1, 6, 7, 11] {
            assert_eq!(first_mip_with(&srv(dimension), true), 0);
            assert_eq!(requested_mips(false, &srv(dimension), 8, true), 0);
        }
    }

    /// The image is filled whole (its slices lie one after another, or it is a 3D volume) and the view starts late.
    #[test]
    fn a_late_array_or_3d_view_keeps_its_first_level_over_a_whole_image() {
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        let array = Desc {
            dimension: Dimension::Tex2d, width: 1024, height: 1024, depth: 3, mips: 9,
            element_bytes: 16, block: 4, samples: 1, swizzle: Swizzle::SW_4KB_S,
        };
        let layout = Layout::new(&array).expect("array layout");
        assert_eq!(layout.slices, 3);
        assert_eq!(super::super::read_from(&layout, 2), 0, "a slice in the middle ends with its large levels");
        let volume = Desc {
            dimension: Dimension::Tex3d, width: 128, height: 128, depth: 128, mips: 8,
            element_bytes: 16, block: 4, samples: 1, swizzle: Swizzle::SW_4KB_S,
        };
        let vol_layout = Layout::new(&volume).expect("3d layout");
        assert_eq!(super::super::read_from(&vol_layout, 2), 0, "a 3D volume is always filled whole");
    }
}
