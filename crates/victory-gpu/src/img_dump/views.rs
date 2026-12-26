//! Image view descriptors, decoded (`VICTORY_DUMP_VIEWS` and `VICTORY_DUMP_IMAGES` share this).
//!
//! A tagged 32-byte slot (`stamp`) holds `[tag, _, _, len, dev_lo, dev_hi, enc, _]`. For a buffer
//! view word 6 is the element stride (plus typed-format bits); for an *image* view it is the
//! sampled-slot encoding the shaders read (`victory_vulkan::pipeline`): bits 0..18 the slot, bit 27
//! the depth flag, bits 28..=30 the dimension tag, bit 31 the UINT flag. Printed as a stride it is
//! garbage like `1392508932`.

use std::fmt::Write as _;

use victory_vulkan::pipeline::{DEPTH_IMAGE_BIT, IMAGE_DIM_MASK, IMAGE_DIM_SHIFT, SAMPLED_COUNT, UINT_IMAGE_BIT};

use crate::descriptor::View;
use crate::target::ImageInfo;

/// Word 6 of an image view's slot, split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Enc {
    pub slot: u32,
    /// `0` 2D, `1` 1D, `2` 3D, `3` 2D array, `4` 1D array, `5` 2D MS, `6` 2D MS array.
    pub dim: u32,
    pub uint: bool,
    pub depth: bool,
}

pub(crate) fn decode_enc(w6: u32) -> Enc {
    Enc {
        slot: w6 & (SAMPLED_COUNT - 1),
        dim: (w6 & IMAGE_DIM_MASK) >> IMAGE_DIM_SHIFT,
        uint: w6 & UINT_IMAGE_BIT != 0,
        depth: w6 & DEPTH_IMAGE_BIT != 0,
    }
}

pub(crate) fn dim_name(dim: u32) -> &'static str {
    ["2d", "1d", "3d", "2d-array", "1d-array", "2d-ms", "2d-ms-array", "?7"][(dim & 7) as usize]
}

/// A texture view found in a root table.
#[derive(Clone, Debug)]
pub(crate) struct ImageView {
    pub uav: bool,
    /// A view of memory with no resource object (`View::Placed`).
    pub placed: bool,
    /// D3D12 resource dimension (2 = 1D, 3 = 2D, 4 = 3D), DXGI format, size, mips, flags.
    pub dim: u32,
    pub fmt: u32,
    pub width: u64,
    pub height: u32,
    pub mips: u16,
    pub flags: u32,
    /// The DXGI format the view itself says (0 = the resource's).
    pub view_fmt: u32,
    /// Title memory the view shows (placed) or the resource's memory.
    pub mem: u64,
    /// The key the GPU image is kept under: the placed owner (an alias of another image when it
    /// differs from `mem`), or the resource.
    pub key: usize,
    pub aliased: bool,
    /// The image was written through a storage bind (`hazard::gpu_written`).
    pub gpu_written: bool,
    pub image: Option<ImageInfo>,
    pub enc: Enc,
}

/// Depth formats (`VkFormat` numbers) whose compute UAVs go through a storage twin.
fn is_depth_format(bits: i32) -> bool {
    matches!(bits, 124..=130)
}

/// A UAV of a depth image's depth or stencil plane writes into a storage twin
/// (`target::depth_twin`), and the depth image itself holds the *previous* sync until the barrier
/// after the dispatch: a dump taken right after the dispatch of the depth image shows the old
/// frame. So the dump follows the twin (`VICTORY_DUMP_IMAGES_TWIN=0` = the depth image, old).
fn uav_twin_or(uav: bool, key: usize, view_dxgi: u32, own: Option<ImageInfo>) -> Option<ImageInfo> {
    // With `VICTORY_STENCIL_LAZY` a stencil view shows the twin too.
    let stencil = matches!(view_dxgi, 22 | 47 | 62 | 120);
    if !(uav || stencil && crate::target::twin_stencil::on()) || std::env::var_os("VICTORY_DUMP_IMAGES_TWIN").is_some_and(|v| v == "0") {
        return own;
    }
    match &own {
        Some(i) if is_depth_format(i.bits) => {
            crate::target::twin_info_of_key(key, stencil).or(own)
        }
        _ => own,
    }
}

/// The texture view at `at` (a 32-byte table slot), or `None` for anything else.
pub(crate) fn image_view(at: u64) -> Option<ImageView> {
    let (view, texture) = crate::descriptor::live::view_and_texture(at)?;
    let w6 = super::record_words(at).map_or(0, |w| w[6]);
    let enc = decode_enc(w6);
    match view {
        View::Placed(uav, res, d) => {
            let desc = crate::resource::ResourceDesc::from_words(res);
            let (dim, fmt, width, height, mips, flags) = desc.shape_summary();
            if dim == 1 || res[0] == 1 {
                return None;
            }
            let mem = u64::from(d[10]) | (u64::from(d[11]) << 32);
            let (key, written) = crate::hazard::placed_owner_written(mem, &desc);
            Some(ImageView {
                uav,
                placed: true,
                dim,
                fmt,
                width,
                height,
                mips,
                flags,
                view_fmt: d[0],
                mem,
                key,
                aliased: key as u64 != mem,
                // An alias owner is selected only from written images.
                gpu_written: written || key as u64 != mem,
                image: crate::target::info_of_key(key),
                enc,
            })
        }
        View::Shader(r, d) | View::Unordered(r, _, d) => {
            // `None`: a buffer.
            let (mem, desc) = texture?;
            let (dim, fmt, width, height, mips, flags) = desc.shape_summary();
            let uav = matches!(view, View::Unordered(..));
            Some(ImageView {
                uav,
                placed: false,
                dim,
                fmt,
                width,
                height,
                mips,
                flags,
                view_fmt: d.map_or(0, |d| d[0]),
                mem,
                key: r,
                aliased: false,
                gpu_written: crate::hazard::gpu_written(r),
                image: uav_twin_or(uav, r, d.map_or(0, |d| d[0]), crate::target::info_of_key(r)),
                enc,
            })
        }
        _ => None,
    }
}

impl ImageView {
    /// One line for `[VIEWS]` and the dump index.
    pub(crate) fn describe(&self) -> String {
        let mut s = format!(
            "IMAGE {}{} dim={} dxgi={} {}x{} mips={} flags={:#x} view_dxgi={} mem={:#x}",
            if self.uav { "uav" } else { "srv" },
            if self.placed { " placed" } else { "" },
            self.dim,
            self.fmt,
            self.width,
            self.height,
            self.mips,
            self.flags,
            self.view_fmt,
            self.mem
        );
        let _ = write!(
            s,
            " key={:#x}{} gpu_written={} enc[slot={} dim={} uint={} depth={}]",
            self.key,
            if self.aliased { " (alias owner)" } else { "" },
            self.gpu_written,
            self.enc.slot,
            dim_name(self.enc.dim),
            self.enc.uint,
            self.enc.depth
        );
        match &self.image {
            Some(i) => {
                let _ = write!(s, " vk_image={:#x} vkfmt={} {}x{} mips={} layers={}", i.raw, i.bits, i.width, i.height, i.mips, i.layers);
                super::writers::describe(i.raw, &mut s);
            }
            None => s.push_str(" vk_image=none"),
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_six_of_an_image_view_splits_into_slot_dimension_and_flags() {
        let _serial = crate::test_serial::lock();
        // The garbage a stride print gave: 1392508932 = 0x5300_0004.
        let e = decode_enc(1_392_508_932);
        assert_eq!(e.slot, 4);
        assert_eq!(e.dim, 5);
        assert!(!e.uint);
        assert!(!e.depth);
        assert!(decode_enc(DEPTH_IMAGE_BIT).depth);
        let e = decode_enc(UINT_IMAGE_BIT | (3 << IMAGE_DIM_SHIFT) | 77);
        assert_eq!((e.slot, e.dim, e.uint, e.depth), (77, 3, true, false));
        assert_eq!(dim_name(e.dim), "2d-array");
        let e = decode_enc(262_143);
        assert_eq!((e.slot, e.dim), (262_143, 0));
    }

    #[test]
    fn a_described_view_names_shape_owner_and_image() {
        let _serial = crate::test_serial::lock();
        let v = ImageView {
            uav: true,
            placed: true,
            dim: 3,
            fmt: 98,
            width: 160,
            height: 90,
            mips: 1,
            flags: 0x8,
            view_fmt: 0,
            mem: 0x1000,
            key: 0x2000,
            aliased: true,
            gpu_written: true,
            image: Some(ImageInfo { raw: 0xabc, bits: 98, width: 160, height: 90, mips: 1, layers: 1, depth: 1 }),
            enc: decode_enc(UINT_IMAGE_BIT | 5),
        };
        let line = v.describe();
        assert!(line.contains("IMAGE uav placed dim=3 dxgi=98 160x90"), "{line}");
        assert!(line.contains("key=0x2000 (alias owner) gpu_written=true"), "{line}");
        assert!(line.contains("enc[slot=5 dim=2d uint=true depth=false]"), "{line}");
        assert!(line.contains("vk_image=0xabc vkfmt=98 160x90 mips=1 layers=1"), "{line}");
    }

    #[test]
    fn a_depth_uav_without_a_twin_and_any_srv_keep_their_own_image() {
        let own = Some(ImageInfo { raw: 7, bits: 129, width: 4, height: 4, mips: 1, layers: 1, depth: 1 });
        assert_eq!(uav_twin_or(false, 1, 56, own.clone()).map(|i| i.raw), Some(7));
        assert_eq!(uav_twin_or(true, 0xdead, 56, own).map(|i| i.raw), Some(7), "no twin registered: the depth image");
        let colour = Some(ImageInfo { raw: 9, bits: 13, width: 4, height: 4, mips: 1, layers: 1, depth: 1 });
        assert_eq!(uav_twin_or(true, 1, 62, colour).map(|i| i.raw), Some(9));
        assert!(is_depth_format(129) && !is_depth_format(97));
    }
}
