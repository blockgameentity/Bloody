//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

impl ResourceDesc {
    /// `(dimension, format, width, height, mips, flags)`, for logs.
    pub(crate) fn shape_summary(&self) -> (u32, u32, u64, u32, u16, u32) {
        (self.dimension, self.format, self.width, self.height, self.mip_levels, self.flags)
    }

    /// A 2D, single-mip texture description, for tests that only need the
    /// fields an upload reads.
    #[cfg(test)]
    pub(crate) fn sampled(format: u32, width: u64, height: u32) -> Self {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        }
    }

    /// The description with layout field `layout` (`0x100 | swizzle mode`).
    #[cfg(test)]
    pub(crate) fn with_layout(mut self, layout: u32) -> Self {
        self.layout = layout;
        self
    }

    /// The description with `n` array slices (3D: depth).
    #[cfg(test)]
    pub(crate) fn with_depth_or_array(mut self, n: u16) -> Self {
        self.depth_or_array_size = n;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_mips_and_flags(mut self, mips: u16, flags: u32) -> Self {
        self.mip_levels = mips;
        self.flags = flags;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_alignment(mut self, alignment: u64) -> Self {
        self.alignment = alignment;
        self
    }

    /// Subresource `index` as `(mip, layer, width, height)` in texels, for a
    /// 2D texture: D3D12 numbers them `mip + mips * layer`.
    pub(crate) fn subresource(&self, index: u32) -> Option<(u32, u32, u32, u32)> {
        let mips = u32::from(self.mip_levels).max(1);
        let layers = u32::from(self.depth_or_array_size).max(1);
        let (mip, layer) = (index % mips, index / mips);
        (self.dimension == 3 && layer < layers).then(|| {
            let width = u32::try_from(self.width).unwrap_or(u32::MAX);
            (
                mip,
                layer,
                (width >> mip).max(1),
                (self.height >> mip).max(1),
            )
        })
    }

    /// Whether the GPU may write it (render target, depth or unordered
    /// access): its image's content is then the GPU's, not its memory's.
    pub(crate) fn gpu_writable(&self) -> bool {
        self.flags & (1 | 2 | 4) != 0
    }

    /// D3D12 resource dimension (`1` = buffer, `2` = 1D, `3` = 2D, `4` = 3D).
    pub(crate) fn dimension(&self) -> u32 {
        self.dimension
    }

    /// Mip levels the description names (`1` when unset).
    pub(crate) fn mip_count(&self) -> u32 {
        u32::from(self.mip_levels).max(1)
    }

    /// Array layers of the image this becomes (`1` for 3D and buffers).
    pub(crate) fn array_layers(&self) -> u32 {
        if self.dimension == 4 { 1 } else { u32::from(self.depth_or_array_size).max(1) }
    }

    #[cfg(test)]
    pub(crate) fn set_array_size_for_test(&mut self, n: u16) {
        self.depth_or_array_size = n;
    }

    #[cfg(test)]
    pub(crate) fn with_dimension(mut self, dimension: u32) -> Self {
        self.dimension = dimension;
        self
    }

    /// Canonical image-shaping signature for physical-backing deduplication,
    /// ignoring `alignment`, `sample_quality`, and console metadata flags that
    /// do not affect `vulkan_image` or `texture_layout`.
    pub(crate) fn phys_signature(&self) -> (u32, u64, u32, u16, u16, u32, u32, u32, u32) {
        (
            self.dimension,
            self.width,
            self.height,
            self.depth_or_array_size,
            self.mip_levels,
            self.format,
            self.sample_count,
            self.layout,
            self.flags & (1 | 2 | 4),
        )
    }

    /// O14: Returns whether this read-only 2D texture is eligible for mip-clamped
    /// initial load (`>= 1024` in width or height with at least 3 mips).
    pub(crate) fn mip_clamp_eligible(&self) -> bool {
        self.dimension == 3
            && !self.gpu_writable()
            && self.mip_levels >= 3
            && (self.width >= 1024 || self.height >= 1024)
    }

    /// Returns a copy of this description shifted down by `shift` mip levels.
    pub(crate) fn mip_shifted(&self, shift: u32) -> Self {
        if shift == 0 {
            return *self;
        }
        Self {
            width: (self.width >> shift).max(1),
            height: if self.dimension == 2 {
                1
            } else {
                (self.height >> shift).max(1)
            },
            depth_or_array_size: if self.dimension == TEXTURE_3D {
                (u32::from(self.depth_or_array_size) >> shift).max(1) as u16
            } else {
                self.depth_or_array_size
            },
            mip_levels: (u32::from(self.mip_levels).saturating_sub(shift)).max(1) as u16,
            ..*self
        }
    }

    /// This description as the backend's translation sees it.
    ///
    /// The console's fields are plain numbers in the console's numbering, and
    /// `victory_vulkan::translate` is the one place they become Vulkan's. Not
    /// gated: a description can be translated on a machine with no GPU at
    /// all, which is what makes the table testable here.
    pub(crate) fn content(&self) -> victory_vulkan::translate::Content {
        victory_vulkan::translate::Content {
            dimension: self.dimension,
            width: self.width,
            height: self.height,
            // The console's field is an array size for a texture and a mip
            // count of one for everything else; a zero is the "unset" a
            // stream may carry, and the translation reads it as one.
            depth_or_array_size: self.depth_or_array_size,
            mips: self.mip_levels,
            format: self.format,
            samples: self.sample_count,
            layout: self.layout,
        }
    }

    /// The Vulkan texture this describes, or why there is none.
    pub(crate) fn vulkan_image(&self) -> Result<victory_vulkan::image::Description, String> {
        self.content().image_with_flags(self.flags)
    }

    /// Reconstructs a `ResourceDesc` from the 14 raw `u32` words stored in
    /// `View::Placed`.
    pub(crate) fn from_words(words: [u32; 14]) -> Self {
        // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`),
        // matching the exact D3D12_RESOURCE_DESC layout copied into `View::Placed`.
        unsafe { std::mem::transmute::<[u32; 14], ResourceDesc>(words) }
    }

    /// Byte length for a buffer (`dimension == BUFFER`), or `0` for textures.
    pub(crate) fn buffer_byte_size(&self) -> u32 {
        if self.dimension == BUFFER {
            self.width.min(u64::from(u32::MAX)) as u32
        } else {
            0
        }
    }
}


#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

mod snapshot;
#[path = "resource/import_cache.rs"]
mod import_cache;
#[path = "resource/range_blood.rs"]
pub(crate) mod range_blood;
mod room;
#[path = "resource/room_cache.rs"]
mod room_cache;
#[path = "resource/span_cache.rs"]
mod span_cache;
#[path = "resource/span_memo.rs"]
mod span_memo;
#[cfg(test)]
#[path = "resource/covered_bench.rs"]
mod covered_bench;
#[path = "resource/span_fail.rs"]
mod span_fail;
#[path = "resource/span_pool.rs"]
mod span_pool;
#[path = "resource/stamp_fill.rs"]
mod stamp_fill;
#[path = "resource/stamp_fill_window.rs"]
mod stamp_fill_window;
#[path = "resource/reimport.rs"]
mod reimport;
#[path = "resource/pin.rs"]
pub(crate) mod pin;
#[path = "resource/window_check.rs"]
pub(crate) mod window_check;
#[path = "resource/window_hold.rs"]
pub(crate) mod window_hold;
#[path = "resource/window_restore.rs"]
mod window_restore;
#[cfg(test)]
#[path = "resource/reimport_r2_tests.rs"]
mod reimport_r2_tests;
pub(crate) use import_cache::{HostSpan, covered_device_address, host_span, resolve_roots_into, root_device_address, tables_generation};

pub(crate) fn stamp_device_address(address: u64, byte_size: u64) -> u64 {
    let dev = match crate::phys::vram_tiles::stamp_device_address(address, byte_size) {
        Some(dev_va) => {
            crate::placement::note_stamp(true, byte_size);
            dev_va
        }
        None => {
            crate::placement::note_stamp(false, byte_size);
            import_cache::stamp_device_address(address, byte_size)
        }
    };
    if crate::phys::vram_tiles::coherent::observing() {
        crate::phys::vram_tiles::coherent::observe_stamp(address, byte_size, dev);
    }
    dev
}
#[cfg(test)]
pub(crate) use import_cache::ROOT_FAST;
#[cfg(test)]
pub(crate) use import_cache::root_memo;
mod overlay;
#[path = "resource/title_stamp.rs"]
pub(crate) mod title_stamp;
#[path = "resource/import_heal.rs"]
mod import_heal;
pub(crate) use snapshot::{ImportRange, import_ranges, imported_spans, read_mirror, stamped_span};

#[cfg(test)]
mod translation_tests {
    use super::*;

    /// The console's texture description becomes a Vulkan one through the
    /// backend's table, with no device involved.
    #[test]
    fn a_texture_description_translates() {
        let _serial = crate::test_serial::lock();
        let description = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 4,
        };
        let image = description.vulkan_image().expect("rgba8 256x256");
        assert_eq!(image.width, 256);
        assert_eq!(
            image.format,
            victory_vulkan::format::from_console(28).expect("DXGI 28 is R8G8B8A8_UNORM")
        );
    }

    /// A buffer is not a texture, and the refusal names the size rather than
    /// creating an image of the buffer's byte count.
    #[test]
    fn a_buffer_description_is_not_an_image() {
        let _serial = crate::test_serial::lock();
        let description = ResourceDesc {
            dimension: 1,
            alignment: 0,
            width: 65536,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        };
        let error = description.vulkan_image().expect_err("a buffer");
        assert!(error.contains("65536"), "{error}");
    }

    #[test]
    fn r32_typeless_resolves_from_resource_flags() {
        let _serial = crate::test_serial::lock();
        let mut desc = ResourceDesc::sampled(39, 2560, 1440);
        assert_eq!(
            desc.vulkan_image().expect("colour r32").format,
            victory_vulkan::format::from_console(41).expect("R32_SFLOAT")
        );
        desc.flags = 0x8030_0002;
        assert_eq!(
            desc.vulkan_image().expect("depth d32").format,
            victory_vulkan::format::from_console(40).expect("D32_SFLOAT")
        );
    }

    #[test]
    fn three_d_and_one_d_resource_descs_translate_and_shift_depth() {
        let _serial = crate::test_serial::lock();
        let lut = ResourceDesc {
            dimension: TEXTURE_3D,
            alignment: 0,
            width: 33,
            height: 33,
            depth_or_array_size: 33,
            mip_levels: 4,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        let vk = lut.vulkan_image().expect("33x33x33 LUT");
        assert!(vk.is_3d());
        assert_eq!((vk.width, vk.height, vk.depth, vk.layers), (33, 33, 33, 1));
        assert!(!lut.mip_clamp_eligible());
        let shifted = lut.mip_shifted(1);
        assert_eq!((shifted.width, shifted.height, shifted.depth_or_array_size, shifted.mip_levels), (16, 16, 16, 3));

        let ramp = ResourceDesc {
            dimension: 2,
            width: 2048,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 4,
            ..lut
        };
        let vk1 = ramp.vulkan_image().expect("1D ramp");
        assert!(vk1.is_1d());
        assert_eq!((vk1.width, vk1.height, vk1.depth, vk1.layers), (2048, 1, 1, 1));
        assert!(!ramp.mip_clamp_eligible());
    }
}

#[cfg(test)]
pub(crate) fn readback_test_descriptions() -> (HeapProperties, ResourceDesc) {
    (
        HeapProperties {
            kind: 1,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 0,
            visible_nodes: 0,
        },
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 41,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 4,
        },
    )
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
// normal_placed (descriptor.rs) clears the padding words on either side of these spans.
const _: () = assert!(std::mem::offset_of!(ResourceDesc, alignment) == 8);
const _: () = assert!(std::mem::offset_of!(ResourceDesc, flags) == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's dimension and swizzle mode as the console's layout library
/// reads its description (`victory-hle`'s `xg` serves the same): the
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
/// `None` for a buffer or a layout field of another shape.
pub(crate) fn texture_mode(desc: &ResourceDesc) -> Option<(texture::Dimension, texture::Swizzle)> {
    use texture::{Dimension, Swizzle};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    Some((dimension, swizzle))
}

/// A texture's layout in console memory, as the console's layout library
/// gives it, in the mode of [`texture_mode`].
///
/// Memoised per (description, console): the layout (mip chain, pattern tables,
/// XOR configuration) was rebuilt by every caller, ~100k times in a 150 s load
/// (`VICTORY_LAYOUT_CACHE=0` = rebuild each time, the old behaviour; counters
/// `layout_cache.{hit,miss}`).
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<std::sync::Arc<texture::Texture>> {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, OnceLock};
    type Key = (ResourceDesc, bool);
    type Cache = parking_lot::RwLock<HashMap<Key, Option<Arc<texture::Texture>>>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    static ON: AtomicU8 = AtomicU8::new(0);
    static HIT: AtomicU64 = AtomicU64::new(0);
    static MISS: AtomicU64 = AtomicU64::new(0);
    const MAX_ENTRIES: usize = 16_384;
    let enabled = match ON.load(Relaxed) {
        0 => {
            let v = !std::env::var_os("VICTORY_LAYOUT_CACHE").is_some_and(|v| v == "0");
            ON.store(if v { 2 } else { 1 }, Relaxed);
            v
        }
        2 => true,
        _ => false,
    };
    if !enabled {
        return build_texture_layout(desc).map(Arc::new);
    }
    let key = (*desc, crate::console::current() == crate::console::Console::SeriesS);
    let cache = CACHE.get_or_init(|| {
        crate::counters::register_provider(|out| {
            out.push(("layout_cache.hit".to_owned(), HIT.load(Relaxed)));
            out.push(("layout_cache.miss".to_owned(), MISS.load(Relaxed)));
        });
        Default::default()
    });
    if let Some(hit) = cache.read().get(&key) {
        HIT.fetch_add(1, Relaxed);
        return hit.clone();
    }
    let built = build_texture_layout(desc).map(Arc::new);
    let mut w = cache.write();
    if w.len() >= MAX_ENTRIES {
        w.clear();
    }
    w.insert(key, built.clone());
    MISS.fetch_add(1, Relaxed);
    built
}

fn build_texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    let (dimension, swizzle) = texture_mode(desc)?;
    let mut t = texture::Texture::new(&texture::TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()?;
    // The pipe/bank XOR modes (`_X`, `_T`) are addressed with the console's
    // pipes and packers, exactly as `victory-hle`'s `xg` texture computer
    // lays them out for the title (its CPU tiling and the sizes it streams
    // by): offsets from the texture's start, no per-surface pipe-bank XOR.
    // Without it every XOR texture was refused by the detile and uploaded as
    // its raw tiled bytes. Other modes are left as they are.
    let pipes = crate::console::current().pipes();
    for plane in &mut t.planes {
        plane.layout.configure_xor(pipes);
    }
    Some(t)
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    format
}


/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];












/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// Views made in another format than their typed host texture's, since the
/// start ([`note_cast`]).
pub(crate) static CAST_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);



/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    //
    // On a target with no host copy there is no typeless resource to name a
    // format for, so there is nothing to return: the caller asks for a typed
    // view, which is what a Vulkan image is anyway.
    // On a target with no host copy there is no typeless resource whose
    // format would need naming, and every image is typed: `None`.
    {
        let _ = this;
        None
    }
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    #[cfg(test)]
    pub(crate) fn test_new(offset: u64, format: u32, width: u32, height: u32, depth: u32, row_pitch: u32) -> Self {
        Self { offset, format, width, height, depth, row_pitch }
    }
    /// `(format, width, height, depth, row pitch)`, in the console's numbering.
    pub(crate) fn parts(&self) -> (u32, u32, u32, u32, u32) {
        (
            self.format,
            self.width,
            self.height,
            self.depth,
            self.row_pitch,
        )
    }

    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block) = element(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries in an upload buffer.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "win64" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "win64" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "win64" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Every mirrored heap, by its console range: `(base, size, buffer,
/// device address)`.
///
/// A title names memory the way the console does -- by the pointer it holds --
/// and a command needs the `VkBuffer` those bytes live in. This is the one
/// table that answers the second from the first.
static MIRRORS: std::sync::LazyLock<parking_lot::RwLock<rangemap::RangeMap<u64, (u64, u64)>>> =
    std::sync::LazyLock::new(|| parking_lot::RwLock::new(rangemap::RangeMap::new()));

/// One step on write acquire (odd: write in flight) and one step on release (even: settled).
/// Callers validating lock-free snapshots check `(gen & 1) == 0` and equality across reads.
static MIRRORS_GEN: crate::padded::Padded<std::sync::atomic::AtomicU64> = crate::padded::Padded(std::sync::atomic::AtomicU64::new(0));

/// The guard and the title range its holder changes.
struct MirrorsWriteGuard(parking_lot::RwLockWriteGuard<'static, rangemap::RangeMap<u64, (u64, u64)>>, (u64, u64));

impl std::ops::Deref for MirrorsWriteGuard {
    type Target = rangemap::RangeMap<u64, (u64, u64)>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for MirrorsWriteGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for MirrorsWriteGuard {
    fn drop(&mut self) {
        // Descriptor stamps over the range are looked up again; those elsewhere hold (`stamp_memo_retired.rs`).
        crate::list::stamp_memo::retired::note_ranges(&[self.1]);
        // Bump back to even before releasing the write lock so no writer overlaps an odd gen.
        MIRRORS_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// To change what the table says of `start..end`, and of nothing else.
fn mirrors_write(start: u64, end: u64) -> MirrorsWriteGuard {
    let guard = MIRRORS.write();
    MIRRORS_GEN.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    MirrorsWriteGuard(guard, (start, end))
}

/// Counts a view whose address is in no mirrored heap, and names the first
/// few: a bind dropped here is a draw that reads nothing, so the address is
/// the whole diagnosis.
pub(crate) fn unmirrored(address: u64) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let n = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        tracing::warn!(
            address = format_args!("{address:#x}"),
            seen = n,
            "a buffer view names memory no mirrored heap covers"
        );
    }
}

/// Every page range the title allocated and we imported, by its host range:
/// `(base, size, buffer)`.
///
/// A title's `VirtualAlloc` memory is not one of our allocations at all -- the
/// bytes are inside the host's address space already -- so it cannot be found
/// by [`MIRRORS`]. Importing the range as device memory
/// (`victory_vulkan::mirror::import`) gives a buffer over those same pages, and
/// this is where a view's address finds it again.
/// `base..end -> (buffer, device address of base, offset of base in the buffer)` per imported
/// range, `O(log n)` lookup. The offset is 0 for a host-pointer import of the range itself and
/// the place in a chunk for a [`crate::phys`] one.
static IMPORTS: std::sync::LazyLock<crate::held::TrackedRw<rangemap::RangeMap<u64, (u64, u64, u64)>>> =
    std::sync::LazyLock::new(|| crate::held::TrackedRw::new(rangemap::RangeMap::new(), apply_deferred_retracts));

/// Retracts a service thread could not apply because the faulting thread held `IMPORTS`.
static DEFERRED_RETRACTS: parking_lot::Mutex<Vec<(u64, u64)>> = parking_lot::Mutex::new(Vec::new());
static DEFERRED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Applies the deferred retracts that the table can take now (after any `IMPORTS` guard drops).
pub(crate) fn apply_deferred_retracts() {
    use std::sync::atomic::Ordering::Acquire;
    if DEFERRED_COUNT.load(Acquire) == 0 {
        return;
    }
    let Some(mut all) = IMPORTS.try_write() else { return };
    let list = {
        let mut q = DEFERRED_RETRACTS.lock();
        DEFERRED_COUNT.store(0, std::sync::atomic::Ordering::Release);
        std::mem::take(&mut *q)
    };
    for &(va, len) in &list {
        import_heal::note_cut(&all, va, va + len);
        overlay::remove(&mut all, va, va + len);
    }
    drop(all);
    // A slot restamped between the retract and now took the old window's address.
    for (va, len) in list {
        crate::list::heap_roots::on_import_retired(va, va + len);
    }
}

/// What each import in [`IMPORTS`] is made of, by the base of its range.
/// Wrapped in `Arc` so async GPU detile dispatches can pin the imported
/// `VkDeviceMemory` across `remap::retire_imports` until their own timeline
/// semaphore completes.
static IMPORT_HELD: std::sync::LazyLock<
    parking_lot::RwLock<std::collections::HashMap<u64, std::sync::Arc<victory_vulkan::mirror::Held>>>,
> = std::sync::LazyLock::new(Default::default);

/// Single-flight deduplication for concurrent `import_at` callers targeting
/// overlapping 64 MiB VMA windows. Never held across `(IMPORTS, IMPORT_HELD)`.
static IN_FLIGHT_IMPORTS: std::sync::LazyLock<crate::import_dedup::SingleFlight<(u64, u64), u64>> =
    std::sync::LazyLock::new(crate::import_dedup::SingleFlight::new);

/// Lock-free bounding box of all ranges currently in [`IMPORTS`]: lets the
/// 65,536+ `XMemMapPhysicalPages` remaps at boot skip the lock when outside.
static IMPORT_MIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
static IMPORT_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Partially-mapped multi-VMA buffer spans `(base, capped_want_end)` whose tail
/// was not yet readable at import time. When `XMemMapPhysicalPages` later maps
/// pages into `[base..capped_want_end)`, [`retire_imports`] retires the partial
/// import at `base` so the next descriptor bind imports the grown contiguous span.
static GROWABLE_SPANS: std::sync::LazyLock<parking_lot::Mutex<Vec<(u64, u64)>>> =
    std::sync::LazyLock::new(Default::default);

fn note_growable_span(base: u64, want_end: u64) {
    if want_end <= base {
        return;
    }
    let mut spans = GROWABLE_SPANS.lock();
    if let Some(entry) = spans.iter_mut().find(|(b, _)| *b == base) {
        entry.1 = entry.1.max(want_end);
    } else if spans.len() < 256 {
        spans.push((base, want_end));
    }
    IMPORT_MIN.fetch_min(base, std::sync::atomic::Ordering::Release);
    IMPORT_MAX.fetch_max(want_end, std::sync::atomic::Ordering::Release);
}

/// Forgets every import overlapping `start..end` (its pages are other pages
/// now) and hands what it was made of to `crate::remap`, to be freed once the
/// GPU is past it. The next view of those bytes imports them again. Answers
/// how many were retired.
pub(crate) fn retire_imports(start: u64, end: u64) -> u64 {
    crate::devmem::on_remap(start, end);
    if end <= start {
        return 0;
    }
    window_restore::invalidate(start, end);
    if end <= IMPORT_MIN.load(std::sync::atomic::Ordering::Acquire)
        || start >= IMPORT_MAX.load(std::sync::atomic::Ordering::Acquire)
    {
        return 0;
    }
    // Check if any partially-mapped multi-VMA buffer span grew/changed in its
    // tail `[base..want_end)`; if so, widen the retirement range to cover its
    // existing partial import at `base`.
    let mut retire_start = start;
    let mut retire_end = end;
    {
        let mut spans = GROWABLE_SPANS.lock();
        if !spans.is_empty() {
            spans.retain(|&(g_base, g_end)| {
                if g_base < end && g_end > start {
                    retire_start = retire_start.min(g_base);
                    retire_end = retire_end.max(g_base.saturating_add(4096));
                    false
                } else {
                    true
                }
            });
        }
    }
    // Hold `IMPORTS` and `IMPORT_HELD` together (matching `device_address_covered`'s
    // lock order) so a concurrent `import_at` cannot insert a new import between
    // `IMPORTS.remove` and `IMPORT_HELD.remove`.
    let mut all = IMPORTS.write();
    let mut held = IMPORT_HELD.write();
    import_heal::register();
    let heal = import_heal::enabled();
    // `VICTORY_IMPORT_PARTIAL_RETIRE`: a remap that widened nothing retires its own window, not the whole import.
    let partial = reimport::partial_retire_on() && retire_start == start && retire_end == end;
    let (ranges, retired) = if partial {
        retire_window(&mut all, &mut held, start, end, heal)
    } else {
        import_heal::retire_range_tracked(&mut all, &mut held, retire_start, retire_end, |h| h.buffer_id(), heal)
    };
    if ranges.is_empty() {
        return 0;
    }
    for r in &ranges {
        window_hold::gone(r.start, r.end);
        reimport::retired(r.start, r.end, r.end.min(end).saturating_sub(r.start.max(start)));
    }
    let retired_held = retired.len() as u64;
    let mut dead_bufs = Vec::new();
    for r in retired {
        let len = r.range.end - r.range.start;
        if r.found.survivors == 0 {
            dead_bufs.push(r.buffer);
        }
        import_heal::note((r.range.start, r.range.end), r.device, r.buffer, r.found, heal);
        crate::counters::import_gone(len);
        crate::remap::retire_unlisted(r.owner, len);
    }
    reimport::forget_buffers(&dead_bufs);
    drop(held);
    drop(all);
    if retired_held > 0 || retire_start < start || retire_end > end || partial {
        crate::list::table_cache::bump_generation();
    }
    // Each removed import's whole range changed its device address, not only the
    // remapped pages: a slot stamped from anywhere in it is stale (`stamp_index`).
    for r in &ranges {
        crate::list::heap_roots::on_import_retired(r.start, r.end);
    }
    ranges.len() as u64
}

/// [`import_heal::retire_range`] for the window `lo..hi` only: the ranges cut out of `all` (their parts outside the window
/// stay, naming the same memory) and the owners nothing names any more.
fn retire_window(
    all: &mut overlay::Map,
    held: &mut std::collections::HashMap<u64, std::sync::Arc<victory_vulkan::mirror::Held>>,
    lo: u64,
    hi: u64,
    heal: bool,
) -> (Vec<std::ops::Range<u64>>, Vec<import_heal::Retired<std::sync::Arc<victory_vulkan::mirror::Held>>>) {
    let before: Vec<(std::ops::Range<u64>, u64, u64)> =
        all.overlapping(&(lo..hi)).map(|(r, &(b, d, _))| (r.clone(), d, b)).collect();
    for (r, _, b) in &before {
        if r.start < lo || r.end > hi {
            import_heal::mark_split(*b);
        }
    }
    let kept: u64 = before
        .iter()
        .map(|(r, _, _)| (r.end - r.start).saturating_sub(r.end.min(hi).saturating_sub(r.start.max(lo))))
        .sum();
    let (moved, orphans) = overlay::cut(all, held, lo, hi);
    let mut gone = Vec::new();
    for (owner, _len) in orphans {
        let buffer = owner.buffer_id();
        let Some((range, device, _)) = before.iter().find(|(_, _, b)| *b == buffer).cloned() else { continue };
        let found = if !import_heal::is_split(buffer) {
            import_heal::Found { survivors: 0, added: 0 }
        } else {
            let f = import_heal::rekey_survivors(all, held, buffer, &owner, heal);
            if f.survivors == 0 {
                import_heal::clear_split(buffer);
            }
            f
        };
        gone.push(import_heal::Retired { owner, range, device, buffer, found });
    }
    if kept > 0 {
        reimport::count_partial(kept);
    }
    (moved.into_iter().filter(|m| !m.2).map(|(a, b, _)| a..b).collect(), gone)
}

/// Atomically registers an import and its `Held` owner under `(IMPORTS, IMPORT_HELD)`,
/// preserving `IMPORT_HELD` start-key invariants across overlapping/split ranges and
/// retiring any displaced `Held` instead of dropping it synchronously.
/// Returns `true` if any existing `IMPORTS` entry was displaced or split.
fn register_import(
    cause: reimport::Cause,
    base: u64,
    bytes: u64,
    buffer: u64,
    device: u64,
    held_owner: std::sync::Arc<victory_vulkan::mirror::Held>,
) -> bool {
    if bytes == 0 {
        return false;
    }
    let end = base.saturating_add(bytes);
    let mut retired = Vec::new();
    let displaced;
    let (gaps, hit): (Vec<(u64, u64)>, Vec<(u64, u64)>);
    // Live device-local windows under the import: they go back in before the lock is dropped (`window_hold`).
    let kept: Vec<window_hold::Kept>;
    let again: Vec<overlay::Moved>;
    {
        let mut all = IMPORTS.write();
        let mut held = IMPORT_HELD.write();
        let overlaps: Vec<(std::ops::Range<u64>, (u64, u64, u64))> = all
            .overlapping(&(base..end))
            .map(|(r, &v)| (r.clone(), v))
            .collect();
        displaced = !overlaps.is_empty();
        gaps = overlay::uncovered(overlaps.iter().map(|(r, _)| r.clone()), base, end);
        hit = overlaps.iter().map(|(r, _)| (r.start.max(base), r.end.min(end))).collect();
        crate::import_phases::reimported(hit.iter().map(|&(a, b): &(u64, u64)| b.saturating_sub(a)).sum());
        let over: Vec<(u64, u64)> = overlaps
            .iter()
            .map(|(r, v)| (v.0, r.end.min(end).saturating_sub(r.start.max(base))))
            .collect();
        reimport::made(cause, base, end, buffer, &over);
        kept = window_hold::over(&all, base, end);
        let mut suffix: Option<(std::ops::Range<u64>, (u64, u64, u64))> = None;
        for (r, (old_buf, old_dev, old_into)) in overlaps {
            if r.start < base || r.end > end {
                import_heal::mark_split(old_buf);
            }
            if r.end > end {
                let delta = end - r.start;
                suffix = Some((end..r.end, (old_buf, old_dev + delta, old_into + delta)));
            }
            if r.start == base {
                if r.end <= end && held.contains_key(&base) {
                    crate::counters::import_gone(r.end - r.start);
                }
                // The old import at `base` is replaced below (`held.insert(base, ..)`), but a
                // tail of it past `end` stays in the table as the suffix: it keeps the memory
                // alive, or that suffix names freed memory once the old one is released.
                if r.end > end
                    && let Some(old_h) = held.get(&base).cloned()
                {
                    held.insert(end, old_h);
                }
                continue;
            }
            if r.start > base {
                if let Some(old_h) = held.remove(&r.start) {
                    if r.end <= end {
                        crate::counters::import_gone(r.end - r.start);
                    }
                    if r.end > end {
                        held.insert(end, std::sync::Arc::clone(&old_h));
                    }
                    retired.push(old_h);
                }
            } else if r.end > end
                && let Some(old_h) = held.get(&r.start).cloned()
            {
                held.insert(end, old_h);
            }
        }
        title_stamp::changing(base..end);
        all.insert(base..end, (buffer, device, 0));
        if let Some((sr, sv)) = suffix {
            all.insert(sr, sv);
        }
        IMPORT_MIN.fetch_min(base, std::sync::atomic::Ordering::Release);
        IMPORT_MAX.fetch_max(end, std::sync::atomic::Ordering::Release);
        if let Some(old) = held.insert(base, held_owner) {
            retired.push(old);
        }
        let (moved, orphans) = window_hold::reenter(&mut all, &mut *held, &kept);
        again = moved;
        retired.extend(orphans);
    }
    for old in retired {
        crate::remap::retire_unlisted(old, 0);
    }
    overlay::report(window_hold::spared(hit.into_iter().map(|(lo, hi)| (lo, hi, false)).collect(), &kept));
    overlay::report(again);
    // Where no import was, a stamp wrote the title's own pointer
    // (`device_address_of`'s answer then), which the guard refuses: those slots
    // are stamped again too (`bs3`: 38 slots held such a pointer).
    for (lo, hi) in gaps {
        crate::list::heap_roots::on_import_covered(lo, hi);
    }
    displaced
}

/// Registers `bytes` at `base` as a range a shader can read, and keeps the
/// `VkDeviceMemory` and buffer alive for the run.
pub(crate) fn hold_import(base: u64, bytes: u64, buffer: u64, device: u64) {
    hold_import_at(base, bytes, buffer, device, 0);
}

/// Registers `bytes` at `base` as `into` bytes into `buffer`, whose device address there is
/// `device` (a replay's device-local copy of captured memory). Slots stamped from what
/// changed device address (an import displaced, or no import at all) are stamped again.
pub(crate) fn hold_import_at(base: u64, bytes: u64, buffer: u64, device: u64, into: u64) {
    if bytes == 0 {
        return;
    }
    let end = base.saturating_add(bytes);
    let (moved, _) = {
        let mut all = IMPORTS.write();
        import_heal::note_cut(&all, base, end);
        overlay::insert::<()>(&mut all, None, base, end, (buffer, device, into))
    };
    IMPORT_MIN.fetch_min(base, std::sync::atomic::Ordering::Release);
    IMPORT_MAX.fetch_max(end, std::sync::atomic::Ordering::Release);
    overlay::report(moved);
}

/// Removes every import window that names `buffer` (a retired chunk) and restamps descriptors
/// that pointed into it; returns the title ranges dropped.
pub(crate) fn drop_windows_of_buffer(buffer: u64) -> Vec<(u64, u64)> {
    let mut gone = Vec::new();
    {
        let mut all = IMPORTS.write();
        let ranges: Vec<_> = all.iter().filter(|(_, v)| v.0 == buffer).map(|(r, _)| r.clone()).collect();
        for r in ranges {
            title_stamp::changing(r.clone());
            all.remove(r.clone());
            gone.push((r.start, r.end));
        }
    }
    for &(s, e) in &gone {
        crate::list::heap_roots::on_import_retired(s, e);
    }
    gone
}

/// Registers a window of a chunk import ([`crate::phys`]): the title addresses
/// `va_lo..va_hi` are at `into` in the chunk's buffer. Nothing is held here: the
/// chunk outlives every remap, and a remap only removes this entry.
pub(crate) fn hold_chunk(place: &crate::phys::Place) {
    if crate::phys::vram_tiles::window_buffer(place.buffer) {
        return;
    }
    // A window over part of another import keeps that import's tail right and its
    // memory held; slots stamped from what the window moved are stamped again.
    let (moved, orphans) = {
        let mut all = IMPORTS.write();
        let mut held = IMPORT_HELD.write();
        let value = (place.buffer, place.device, place.into);
        import_heal::note_cut(&all, place.va_lo, place.va_hi);
        let kept = window_hold::over(&all, place.va_lo, place.va_hi);
        let (moved, mut orphans) = overlay::insert(&mut all, Some(&mut *held), place.va_lo, place.va_hi, value);
        let (again, more) = window_hold::reenter(&mut all, &mut *held, &kept);
        orphans.extend(more);
        let mut moved = window_hold::spared(moved, &kept);
        moved.extend(again);
        (moved, orphans)
    };
    IMPORT_MIN.fetch_min(place.va_lo, std::sync::atomic::Ordering::Release);
    IMPORT_MAX.fetch_max(place.va_hi, std::sync::atomic::Ordering::Release);
    for h in orphans {
        crate::remap::retire_unlisted(h, 0);
    }
    overlay::report(moved);
}

/// The base of the imported range `address` sits in, for its offset.
pub(crate) fn imported_base(address: u64) -> Option<u64> {
    if let Some((_, off)) = crate::phys::vram_tiles::sparse_place(address) {
        return address.checked_sub(off);
    }
    IMPORTS
        .read()
        .get_key_value(&address)
        .map(|(range, &(_, _, into))| range.start - into)
}

/// The start of the first import that begins at or after `from` and before `limit` (`u64::MAX`: none).
pub(crate) fn next_import_start(from: u64, limit: u64) -> u64 {
    IMPORTS
        .read()
        .overlapping(&(from..limit.max(from + 1)))
        .map(|(r, _)| r.start.max(from))
        .min()
        .unwrap_or(u64::MAX)
}

/// The ranges of `IMPORTS` over `base..end`, sorted, clipped to it: `(start, end)`.
pub(super) fn imported_overlaps(base: u64, end: u64) -> Vec<(u64, u64)> {
    IMPORTS.read().overlapping(&(base..end)).map(|(r, _)| (r.start.max(base), r.end.min(end))).collect()
}

/// The `IMPORTS` range holding `address`, as `(start, end)`.
pub(crate) fn import_range(address: u64) -> Option<(u64, u64)> {
    IMPORTS.read().get_key_value(&address).map(|(r, _)| (r.start, r.end))
}

/// Runs `f` with a single read guard over `IMPORTS`.
pub(super) fn with_imports<R>(f: impl FnOnce(&overlay::Map) -> R) -> R {
    f(&IMPORTS.read())
}

/// Bytes from `address` to the end of the mirror or import that [`device_address_of`] answers it
/// from (the same order), `None` when neither holds it (the title's raw pointer stands).
pub(crate) fn device_room(address: u64) -> Option<u64> {
    if let Some((range, _)) = MIRRORS.read().get_key_value(&address) {
        return Some(range.end - address);
    }
    let tiles = crate::phys::vram_tiles::snapshot();
    room::contiguous(address, &IMPORTS.read(), tiles.as_deref().map(|map| map.as_ref()))
}

/// Contiguous GPU-accessible room from `address` for the specific backing `dev_addr`
/// chosen by `stamp_device_address`. Under `GPU_WRITTEN=0`, promoted tiles are read-only
/// copies of host RAM, so a host-import view is not truncated at an interior promoted tile.
pub(crate) fn device_room_for(address: u64, dev_addr: u64) -> Option<u64> {
    room_cache::device_room_for(address, dev_addr)
}

/// The title address the cached device-contiguous run holding `address` ends at, when the room cache holds one
/// that is valid now (`list::stamp_cbv`).
pub(crate) fn device_room_end(address: u64, dev_addr: u64) -> Option<u64> {
    room_cache::cached_end(address, dev_addr)
}

/// [`device_room_for`] from the tables.
fn device_room_for_tables(address: u64, dev_addr: u64) -> Option<u64> {
    if let Some((range, _)) = MIRRORS.read().get_key_value(&address) {
        return Some(range.end - address);
    }
    let tiles = crate::phys::vram_tiles::snapshot();
    let tiles_ref = tiles.as_deref().map(|map| map.as_ref());
    if !crate::phys::vram_tiles::written::allowed()
        && tiles_ref.is_some_and(|map| map.device_address(address) != Some(dev_addr))
    {
        return room::contiguous(address, &IMPORTS.read(), None);
    }
    room::walk(address, &IMPORTS.read(), tiles_ref, walks_host(dev_addr)).0
}

/// Whether the room of `dev_addr` is that of a host copy which may go on over tiles (`VICTORY_MIXED_HOST_VIEW`).
#[inline]
fn walks_host(dev_addr: u64) -> bool {
    crate::phys::vram_tiles::hostview::walks_host(dev_addr)
}

/// Bytes from `address` the host imports hold as one device range, whatever tiles lie over them; `None` when it is not imported, its import
/// is the tile window's, or a mirrored heap answers there.
pub(crate) fn host_view_room(address: u64) -> Option<u64> {
    if MIRRORS.read().contains_key(&address) {
        return None;
    }
    let all = IMPORTS.read();
    let (range, &(_, device, _)) = all.get_key_value(&address)?;
    if crate::phys::vram_tiles::is_window_bda(device + (address - range.start)) {
        return None;
    }
    room::contiguous(address, &all, None)
}

/// The import buffer of a mixed view read through the host copy of its tiles (`vram_tiles::hostview`), made whole when a window went since
/// the grant; `None`: no such view, the caller goes on as before.
fn mixed_host_view(address: u64, size: u64, single_buffer: bool) -> Option<u64> {
    use crate::phys::vram_tiles::{hostview, owns};
    if !hostview::active() || !owns(address, size) || !hostview::covered(address, size) {
        return None;
    }
    let (buffer, _, room) = same_buffer_import(address)?;
    (!single_buffer || room >= size).then_some(buffer)
}

/// What lies at the end of a view's device-contiguous room ([`room_end`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoomEnd {
    /// Nothing holds the next title address: unmapped, a hole, or not imported yet.
    Gap,
    /// Another window starts there at a device address that does not continue, in another buffer
    /// (scattered chunks / separate imports).
    OtherBuffer,
    /// Another window of the same buffer starts there, elsewhere in it (scattered backing pages).
    SameBuffer,
}

/// What follows the device-contiguous room of `address`, for the log of a cut view.
pub(crate) fn room_end(address: u64) -> Option<RoomEnd> {
    let end = address + device_room(address)?;
    if MIRRORS.read().contains_key(&end) {
        return Some(RoomEnd::OtherBuffer);
    }
    if crate::phys::vram_tiles::device_room(end).is_some() {
        return Some(RoomEnd::OtherBuffer);
    }
    let all = IMPORTS.read();
    let Some(&(next, _, _)) = all.get(&end) else { return Some(RoomEnd::Gap) };
    let same = all.get(&(end - 1)).is_some_and(|&(b, _, _)| b == next);
    Some(if same { RoomEnd::SameBuffer } else { RoomEnd::OtherBuffer })
}

/// The *device* address a console address names.
///
/// A console root argument is a GPU address the title computed, and it is a
/// CPU address here: the memory it points into is mapped host memory. A
/// translated shader does not read it as a CPU address -- it does
/// `OpConvertUToPtr`, which requires a *device* address -- so writing the title's
/// pointer into the parameters block unchanged gives the shader a number the
/// device has never heard of.
///
/// Falls back to `address` itself for an imported range, whose device memory is
/// the title's own pages and whose address therefore is the title's.
pub(crate) fn device_address_of(address: u64) -> u64 {
    if let Some((range, &(_, device))) = MIRRORS.read().get_key_value(&address) {
        return device + (address - range.start);
    }
    let tiles_ro = crate::phys::vram_tiles::enabled() && !crate::phys::vram_tiles::written::allowed();
    if !tiles_ro
        && let Some(device) = crate::phys::vram_tiles::device_address_of(address)
    {
        return device;
    }
    // An imported range is the title's own pages behind a `VkBuffer` the driver
    // gave an address of its own -- `mirror::import` asks for
    // `SHADER_DEVICE_ADDRESS` precisely so it can -- and that address is not
    // the pointer: writing the pointer into the parameters block hands the
    // shader a host address, which `OpConvertUToPtr` dereferences as device
    // memory. A run that does it loses the device on frame 3.
    if let Some((range, &(_, device, _))) = IMPORTS.read().get_key_value(&address) {
        return device + (address - range.start);
    }
    if tiles_ro
        && let Some(device) = crate::phys::vram_tiles::device_address_of(address)
    {
        return device;
    }
    // Not one of our heaps, so the title's own pointer stands. Importing the
    // range here would give a device address, but doing it from this call site
    // crashed the title at 1.6 s (the import allocates, and the caller may be
    // the title's own thread mid-call), so the import stays where it already
    // happens: `list::views`, when a vertex buffer names the range.
    address
}

/// Device address of `address` from mirrored heaps or existing host imports only (bypassing
/// `vram_tiles`). Under `GPU_WRITTEN=0`, promoted tiles are read-only copies of the same host RAM,
/// so unsized root pointers stay contiguous across tile/host seams by preferring existing imports.
pub(crate) fn host_device_address_of(address: u64) -> Option<u64> {
    if let Some((range, &(_, device))) = MIRRORS.read().get_key_value(&address) {
        return Some(device + (address - range.start));
    }
    IMPORTS
        .read()
        .get_key_value(&address)
        .map(|(range, &(_, device, _))| device + (address - range.start))
}

/// Device address of `[address, address + byte_size)`, using `vram_tiles` only when tiles cover
/// the full requested span.
pub(crate) fn device_address_for(address: u64, byte_size: u64) -> u64 {
    if let Some((range, &(_, device))) = MIRRORS.read().get_key_value(&address) {
        return device + (address - range.start);
    }
    if let Some(device) = crate::phys::vram_tiles::device_address_for(address, byte_size) {
        return device;
    }
    if let Some((range, &(_, device, _))) = IMPORTS.read().get_key_value(&address) {
        return device + (address - range.start);
    }
    address
}

/// Returns the 64-bit GPU device address of `address` (plus an optional `Arc`
/// pinning any imported `VkDeviceMemory` across concurrent `remap` retirements)
/// ONLY when the entire byte range `address .. address + size` lies inside a
/// mirrored heap or an imported memory range (P3). Used by P5(b) GPU detile so
/// the compute shader never dereferences an unimported or freed host address.
pub(crate) fn device_address_covered(
    address: u64,
    size: u64,
) -> Option<(u64, Option<std::sync::Arc<victory_vulkan::mirror::Held>>)> {
    if size == 0 {
        return None;
    }
    if let Some((range, &(_, device))) = MIRRORS.read().get_key_value(&address) {
        if range.end.saturating_sub(address) >= size {
            return Some((device + (address - range.start), None));
        }
    }
    if let Some(device) = crate::phys::vram_tiles::device_address_for(address, size) {
        return Some((device, None));
    }
    let imports = IMPORTS.read();
    if let Some((range, &(_, device, _))) = imports.get_key_value(&address) {
        if range.end.saturating_sub(address) >= size {
            let held = IMPORT_HELD.read().get(&range.start).cloned();
            return Some((device + (address - range.start), held));
        }
    }
    None
}

/// Like [`device_address_pinned`], also returning how many contiguous bytes
/// remain from `address` to the end of the covering mirror or import range
/// (`avail_bytes >= min_size`).
pub(crate) fn device_address_pinned_span(
    address: u64,
    min_size: u64,
) -> Option<(u64, u64, Option<std::sync::Arc<victory_vulkan::mirror::Held>>)> {
    if min_size == 0 {
        return None;
    }
    if let Some((range, &(_, device))) = MIRRORS.read().get_key_value(&address) {
        let avail = range.end.saturating_sub(address);
        if avail >= min_size {
            return Some((device + (address - range.start), avail, None));
        }
    }
    let imports = IMPORTS.read();
    if let Some((range, &(_, device, _))) = imports.get_key_value(&address) {
        let avail = range.end.saturating_sub(address);
        if avail >= min_size {
            let held = IMPORT_HELD.read().get(&range.start).cloned();
            return Some((device + (address - range.start), avail, held));
        }
    }
    None
}

/// Like [`device_address_covered`], but excludes transient unpinned `vram_tiles` sparse-window
/// mappings so asynchronous GPU detile dispatches always hold an `Arc<Held>` pin (or mirror).
pub(crate) fn device_address_pinned(
    address: u64,
    size: u64,
) -> Option<(u64, Option<std::sync::Arc<victory_vulkan::mirror::Held>>)> {
    device_address_pinned_span(address, size).map(|(bda, _, pin)| (bda, pin))
}

/// Whether an imported range covers `address .. address + size`, and by how
/// much it misses when it does not.
///
/// A `VkBuffer` is bound at an offset into the range it was imported for, and
/// a shader's fetch adds to that: a range that ends before the bytes the fetch
/// reaches is a read of unmapped device memory, which is a GPU fault and a lost
/// device with nothing in the validation layers to name it. Asking the question
/// where the bind is made is what turns "the device was lost" into "this bind
/// reaches past its import".
pub(crate) fn import_covers(address: u64, size: u64) -> Option<(u64, u64)> {
    if let Some((_, off)) = crate::phys::vram_tiles::sparse_place(address) {
        let left = device_room(address).unwrap_or(0);
        return (left < size).then_some((off, left));
    }
    let all = IMPORTS.read();
    let (range, _) = all.get_key_value(&address)?;
    let into = address - range.start;
    let left = range.end - address;
    (left < size).then_some((into, left))
}

/// Says, once per slot, whether the address a shader is about to dereference
/// is one this process can back: a mirrored heap, an imported range, or
/// neither. A slot in neither is the shape that loses the device, so the line
/// names it rather than leaving the fault to a later frame.
pub(crate) fn note_published(slot: u32, host: u64, imported: Option<u64>) {
    use std::collections::HashSet;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    // Root slots are below 128: a bit each, read without a lock (this is asked for every slot of
    // every publish on every recording thread, and says something once per slot).
    static SAID_BITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static SAID: OnceLock<parking_lot::Mutex<HashSet<u32>>> = OnceLock::new();
    if let Some(word) = SAID_BITS.get(slot as usize / 64) {
        let bit = 1u64 << (slot % 64);
        if word.load(Ordering::Relaxed) & bit != 0 || word.fetch_or(bit, Ordering::Relaxed) & bit != 0 {
            return;
        }
    } else if !SAID.get_or_init(|| parking_lot::Mutex::new(HashSet::new())).lock().insert(slot) {
        return;
    }
    let mirrored = MIRRORS.read().contains_key(&host);
    // The bytes at the host address: a console resource descriptor holds a
    // base address in its first two dwords, so they say whether a shader that
    // reads them gets the title's memory or something else entirely.
    let words: Vec<String> = if host == 0 {
        Vec::new()
    } else {
        if host >= 0x10000 {
            crate::phys::vram_tiles::prepare_cpu_read(host, 32);
        }
        // SAFETY: the address is one the title stated this frame and it lives
        // as long as the title's own allocation does.
        let raw = unsafe { std::slice::from_raw_parts(host as *const u32, 8) };
        raw.iter().map(|w| format!("{w:08x}")).collect()
    };
    tracing::warn!(
        slot,
        host = format_args!("{host:#x}"),
        device = format_args!("{:#x}", device_address_of(host)),
        imported = imported.is_some(),
        mirrored,
        words = ?words,
        "a root argument is published"
    );
}

/// The buffer and offset `address` names in an imported range.
fn imported_place(address: u64) -> Option<(u64, u64)> {
    IMPORTS
        .read()
        .get_key_value(&address)
        .map(|(range, &(buffer, _, into))| (buffer, address - range.start + into))
}

#[cfg(test)]
thread_local! {
    /// Tests: no import is made on this thread (what a stamp sees when nothing
    /// can be imported), and no Vulkan device is opened for one.
    pub(crate) static NO_IMPORT_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Imports the page range starting at `address` -- the title's own memory --
/// and answers the buffer a bind can name.
///
/// The import is done for a generous span (2 MiB, the largest a page range can
/// grow by without another call) and remembered, so a view into the middle of
/// the same allocation costs nothing. `None` when the device cannot import
/// host memory at all, which is the state every frame was in before this
/// existed.
pub(crate) fn import_at(address: u64) -> Option<u64> {
    crate::phys::census_use::note(address, 1, crate::phys::census_use::ASKED);
    #[cfg(test)]
    if NO_IMPORT_TEST.with(std::cell::Cell::get) {
        return None;
    }
    if crate::phys::clip::excluded_va(address) {
        return None;
    }
    if let Some((buffer, _)) = imported_place(address) {
        crate::counters::import_hit();
        return Some(buffer);
    }
    if let Some(buffer) = crate::phys::vram_tiles::import_address(address) {
        return Some(buffer);
    }
    // The title's physical pages, imported in chunks (`VICTORY_PHYS_IMPORT`): a
    // window of the run that shows `address` is entered as a range of the
    // chunk's buffer. `None` -- off, no run, a card that cannot -- is the
    // per-mapping import below.
    if let Some(place) = crate::phys::place(address) {
        hold_chunk(&place);
        return Some(place.buffer);
    }
    let _import = crate::counters::time(crate::counters::Stage::Import);
    const ALIGN: u64 = 4096;
    const CHUNK: u64 = 64 << 20;
    let maps = crate::counters::time(crate::counters::Stage::ImportMaps);
    let (map_start, map_end) = mapped_range(address).unwrap_or((address & !(ALIGN - 1), 0));
    maps.done();
    let rel = address.saturating_sub(map_start);
    let mut base = (map_start + (rel / CHUNK) * CHUNK) & !(ALIGN - 1);
    let mut end = base.saturating_add(CHUNK).min(map_end) & !(ALIGN - 1);
    if victory_vulkan::sparse_window::requested()
        && address < victory_shader::emit::SPARSE_WINDOW_BYTES
    {
        let lo64 = (base & !65535).max(map_start.next_multiple_of(ALIGN));
        let hi64 = (end.saturating_add(65535) & !65535).min(map_end & !(ALIGN - 1));
        if lo64 <= address && address < hi64 {
            base = lo64;
            end = hi64;
        }
    }
    if let Some((gap_lo, gap_hi)) = crate::phys::vram_tiles::host_gap_for(address, base, end) {
        base = gap_lo;
        end = gap_hi;
    } else {
        return crate::phys::vram_tiles::sparse_place(address).map(|(buf, _)| buf);
    }
    let (base, end) = if base <= address && address < end { reimport::clip(base, end, address) } else { (base, end) };
    let span = end.saturating_sub(base);
    if span < ALIGN || address < base || address >= base.saturating_add(span) {
        return None;
    }
    let queue = crate::record::shared()?;
    let guard = match IN_FLIGHT_IMPORTS.acquire_range(address, (base, span)) {
        crate::import_dedup::Flight::Joined(joined) => {
            if let Some((buffer, _)) = imported_place(address) {
                crate::counters::import_hit();
                return Some(buffer);
            }
            if joined.is_some() {
                if let Some((buffer, _)) = imported_place(address) {
                    crate::counters::import_hit();
                    return Some(buffer);
                }
            }
            return None;
        }
        crate::import_dedup::Flight::Leader(guard) => guard,
    };
    // Re-check after acquiring leadership in case another leader finished right
    // before we inserted into `IN_FLIGHT_IMPORTS`.
    if let Some((buffer, _)) = imported_place(address) {
        guard.finish(Some(buffer));
        crate::counters::import_hit();
        return Some(buffer);
    }
    let vulkan = crate::counters::time(crate::counters::Stage::ImportVulkan);
    let imported = import_host_memory(queue.device(), base, span);
    vulkan.done();
    let (import, memory, buffer) = match imported {
        Ok(imported) => imported,
        Err(why) => {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 3 {
                tracing::warn!(
                    base = format_args!("{base:#x}"),
                    why,
                    "a title range could not be imported"
                );
            }
            guard.finish(None);
            return None;
        }
    };
    let device_va = victory_vulkan::sparse_window::bind_host(
        queue.device(),
        base,
        span,
        memory,
        Some(base as usize),
        0,
    )
    .unwrap_or_else(|| {
        if victory_vulkan::sparse_window::direct_requested()
            && base < victory_shader::emit::SPARSE_WINDOW_BYTES
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static UNCOVERED: AtomicU64 = AtomicU64::new(0);
            if UNCOVERED.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(
                    base = format_args!("{base:#x}"),
                    span = format_args!("{span:#x}"),
                    "VICTORY_SPARSE_DIRECT: host import range < 512 GiB not bound in sparse window"
                );
            }
        }
        import.device_address
    });
    if register_import(
        reimport::Cause::Chunk,
        base,
        span,
        import.buffer,
        device_va,
        std::sync::Arc::new(victory_vulkan::mirror::Held::new(
            queue.device(),
            memory,
            buffer,
            import.device_address,
        )),
    ) {
        crate::list::table_cache::bump_generation();
    }
    guard.finish(Some(import.buffer));
    crate::counters::import_made(span);
    import_heal::made(base, span, import.device_address);
    tracing::debug!(
        base = format_args!("{base:#x}"),
        buffer = format_args!("{:#x}", import.buffer),
        "a title page range is imported"
    );
    Some(import.buffer)
}

/// Minimum buffer size that qualifies for contiguous multi-VMA host import
/// (4 MiB). Small streaming buffers stay on the zero-churn `phys::place` /
/// `import_at` path so tiny adjacent buffers never coalesce and retire
/// in-flight `VkBuffer`s mid-frame.
const MIN_SPAN_IMPORT: u64 = 4 << 20;

/// Maximum contiguous multi-VMA host import span (512 MiB).
const MAX_SPAN_IMPORT: u64 = 512 << 20;

/// Pure span-coalescing planner for [`import_span`]: merges `[base..target_end)`
/// with any overlapping existing `IMPORT_HELD` spans into one union range so
/// overlapping or shared-page buffers (e.g., `0xf4700000..0xf6d00000` and
/// `0xf5200000..0x100000000`, or adjacent sub-allocated buffers sharing a 4 KiB
/// boundary page) converge to ONE import instead of displacing each other in an
/// infinite ping-pong loop.
///
/// Returns `Some((merged_base, merged_end))` when the union fits within
/// `max_span` and is continuously readable (`readable(merged_base) >= merged_end`),
/// or `None` when coalescing cannot safely absorb the overlapping held ranges
/// (caller must NOT overwrite existing held ranges).
fn coalesce_span_plan(
    base: u64,
    target_end: u64,
    max_span: u64,
    held_ranges: &[std::ops::Range<u64>],
    readable: impl Fn(u64) -> Option<u64>,
) -> Option<(u64, u64)> {
    let mut lo = base;
    let mut hi = target_end;
    let mut touched_held = false;
    for _ in 0..8 {
        let mut grew = false;
        for r in held_ranges {
            if r.start < hi && r.end > lo {
                touched_held = true;
                if r.start < lo {
                    lo = r.start;
                    grew = true;
                }
                if r.end > hi {
                    hi = r.end;
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    if hi <= lo {
        return None;
    }
    if hi - lo > max_span {
        return None;
    }
    if touched_held && lo < base {
        let avail = readable(lo)? & !4095;
        if avail < hi {
            return None;
        }
    } else if hi > target_end {
        let avail = readable(lo)? & !4095;
        if avail < hi {
            return None;
        }
    }
    Some((lo, hi))
}

fn coalesce_with_imports(base: u64, target_end: u64) -> Option<(u64, u64)> {
    let held_ranges: Vec<std::ops::Range<u64>> = {
        let imports = IMPORTS.read();
        let held = IMPORT_HELD.read();
        if held.is_empty() {
            return Some((base, target_end));
        }
        // Scan a generous window around `base..target_end` (up to `MAX_SPAN_IMPORT`
        // in either direction) so transitive overlaps are captured in one lock.
        let win_lo = base.saturating_sub(MAX_SPAN_IMPORT);
        let win_hi = target_end.saturating_add(MAX_SPAN_IMPORT);
        imports
            .overlapping(&(win_lo..win_hi))
            .filter(|(r, _)| held.contains_key(&r.start))
            .map(|(r, _)| r.clone())
            .collect()
    };
    if held_ranges.is_empty() {
        return Some((base, target_end));
    }
    coalesce_span_plan(base, target_end, MAX_SPAN_IMPORT, &held_ranges, readable_end)
}
fn import_host_memory(
    device: &victory_vulkan::Device,
    base: u64,
    span: u64,
) -> Result<(victory_vulkan::mirror::Import, ash::vk::DeviceMemory, ash::vk::Buffer), String> {
    import_host_memory_with_pin(device, base, span, false)
}

fn import_host_memory_with_pin(
    device: &victory_vulkan::Device,
    base: u64,
    span: u64,
    already_pinned: bool,
) -> Result<(victory_vulkan::mirror::Import, ash::vk::DeviceMemory, ash::vk::Buffer), String> {
    use victory_core::mmap_census::{Op, enter};
    let _pin = if already_pinned {
        None
    } else {
        let clock = crate::import_phases::start();
        let tag = enter(Op::ImportPin);
        let p = crate::phys::vram_tiles::pin_host_import(base, span);
        if p.is_some() {
            let _ = crate::phys::vram_tiles::demote_overlapping(base, span);
        }
        drop(tag);
        crate::import_phases::pinned(clock);
        p
    };
    let pinned = already_pinned || _pin.is_some();
    let clock = crate::import_phases::start();
    let tag = enter(Op::ImportPrefault);
    crate::prefault::before_import(base as usize, span);
    drop(tag);
    crate::import_phases::prefaulted(clock);
    let clock = crate::import_phases::start();
    let tag = enter(Op::ImportAlloc);
    let first = victory_vulkan::mirror::import(device, base as usize, span);
    drop(tag);
    crate::import_phases::allocated(clock, span);
    if first.is_ok() || !pinned {
        return first;
    }
    // A concurrent `promote_batch` or `demote_key_waited` may have been inside `REG.lock()`
    // when the pin was acquired. Calling `demote_overlapping` acquires `REG.lock()`, drains any
    // in-flight protection/unprotection in `[base, base + span)`, and the pin blocks new ones.
    let _ = crate::phys::vram_tiles::demote_overlapping(base, span);
    let _tag = enter(Op::ImportAlloc);
    crate::prefault::before_import(base as usize, span);
    victory_vulkan::mirror::import(device, base as usize, span)
}

/// Imports a contiguous GPU range covering `address .. address + byte_size`
/// even when the title mapped that virtual buffer via multiple non-contiguous
/// `XMemMapPhysicalPages` runs (separate `memfd` VMAs).
///
/// Small/single-run views stay on the zero-overhead `phys::place` path; only
/// views whose readable host memory extends past a single physical run create
/// a contiguous `VK_EXT_external_memory_host` import across adjacent VMAs.
pub(crate) fn import_span(address: u64, byte_size: u64) -> Option<u64> {
    import_span_impl(address, byte_size, false)
}

/// Like [`import_span`], ensuring a single contiguous `VkBuffer` covers `address .. address + byte_size`
/// (required for `IASetVertexBuffers` / `IASetIndexBuffer`).
pub(crate) fn import_span_single(address: u64, byte_size: u64) -> Option<u64> {
    import_span_impl(address, byte_size, true)
}

fn import_span_impl(address: u64, byte_size: u64, single_buffer: bool) -> Option<u64> {
    crate::phys::vram_tiles::keep_whole(address, byte_size);
    if byte_size > 0 {
        let covered = if single_buffer {
            device_place_for(address, byte_size).map(|(buffer, _)| buffer)
        } else {
            device_room(address)
                .is_some_and(|r| r >= byte_size)
                .then(|| device_place(address).map(|(buffer, _)| buffer))
                .flatten()
        };
        if let Some(buffer) = covered.or_else(|| mixed_host_view(address, byte_size, single_buffer)) {
            return Some(buffer);
        }
    }
    let mut fill = None;
    let mut recheck_covered = false;
    if byte_size < MIN_SPAN_IMPORT {
        recheck_covered = true;
        match stamp_fill::wants(address, byte_size) {
            stamp_fill::Fill::Done(buffer) => return Some(buffer),
            stamp_fill::Fill::Span(lo, hi) => fill = Some((lo, hi)),
            stamp_fill::Fill::No => {}
        }
    }
    let got = import_span_in(address, byte_size, fill, single_buffer, recheck_covered);
    if fill.is_some() {
        stamp_fill::after(address, byte_size);
    }
    got
}

fn import_span_in(
    address: u64,
    byte_size: u64,
    fill: Option<(u64, u64)>,
    single_buffer: bool,
    recheck_covered: bool,
) -> Option<u64> {
    crate::phys::census_use::note(address, byte_size, crate::phys::census_use::ASKED);
    #[cfg(test)]
    if NO_IMPORT_TEST.with(std::cell::Cell::get) {
        return None;
    }
    if crate::phys::clip::excluded_va(address) {
        return None;
    }
    if recheck_covered {
        let covered = if single_buffer {
            device_place_for(address, byte_size).map(|(buffer, _)| buffer)
        } else {
            device_room(address)
                .is_some_and(|r| r >= byte_size)
                .then(|| device_place(address).map(|(buffer, _)| buffer))
                .flatten()
        };
        if let Some(buffer) = covered {
            return Some(buffer);
        }
    }
    if !single_buffer
        && let Some(tile_room) = crate::phys::vram_tiles::device_room(address)
        && tile_room > 0
        && tile_room < byte_size
    {
        let gap = address.saturating_add(tile_room);
        if !crate::phys::vram_tiles::owns(gap, 1) {
            let _ = import_span_in(gap, byte_size - tile_room, None, false, true);
            if device_room(address).is_some_and(|r| r >= byte_size) {
                return device_place(address).map(|(buffer, _)| buffer);
            }
        }
    }
    // A VRAM pool view over several title runs: every run entered, so it is one device range.
    if let Some(buffer) = crate::phys::vram_grow::ensure(address, byte_size) {
        return Some(buffer);
    }
    if byte_size < MIN_SPAN_IMPORT && fill.is_none() {
        return import_at(address);
    }
    if let Some((range, &(buffer, _))) = MIRRORS.read().get_key_value(&address)
        && range.end.saturating_sub(address) >= byte_size
    {
        return Some(buffer);
    }
    const ALIGN: u64 = 4096;
    let mut base = fill.map_or(address & !(ALIGN - 1), |(lo, _)| lo);
    let max_end = base.saturating_add(MAX_SPAN_IMPORT);
    let mut want_end = fill.map_or(
        address.saturating_add(byte_size).saturating_add(ALIGN - 1) & !(ALIGN - 1),
        |(_, hi)| hi,
    );
    if fill.is_none()
        && victory_vulkan::sparse_window::requested()
        && address < victory_shader::emit::SPARSE_WINDOW_BYTES
    {
        let lo64 = base & !65535;
        let hi64 = (want_end.saturating_add(65535) & !65535).min(lo64.saturating_add(MAX_SPAN_IMPORT));
        if let Some(rend) = readable_end(lo64) {
            let rend_aligned = rend & !(ALIGN - 1);
            if rend_aligned >= want_end && lo64 <= address {
                base = lo64;
                want_end = hi64.min(rend_aligned);
            }
        }
    }
    let capped_want = want_end.min(max_end);

    // Fast path: an existing import already covers the full requested span.
    let existing = IMPORTS
        .read()
        .get_key_value(&address)
        .map(|(r, &(buf, _, _))| (r.start, r.end, buf));
    if let Some((_, ex_end, ex_buf)) = existing
        && ex_end >= capped_want
    {
        crate::counters::import_hit();
        return Some(ex_buf);
    }

    // Pin the requested view against concurrent background tile promotion (e.g. `vram-promote`)
    // and drain any live or pending tiles overlapping it before `readable_end` and `host_gap_for`
    // run, so speculative padding outside the view may trim at tile boundaries without slicing
    // inside `[address, address + byte_size)`.
    let _view_pin = (byte_size > 0)
        .then(|| crate::phys::vram_tiles::pin_host_import(address, byte_size))
        .flatten();
    if _view_pin.is_some() {
        let _ = crate::phys::vram_tiles::demote_overlapping(address, byte_size);
    }

    let avail_end = readable_end(address)
        .map(|e| e & !(ALIGN - 1))
        .unwrap_or(0);
    let target_end = capped_want.min(avail_end);

    if let Some((_, ex_end, ex_buf)) = existing {
        if target_end <= ex_end {
            if capped_want > ex_end {
                note_growable_span(base, capped_want);
            }
            crate::counters::import_hit();
            return Some(ex_buf);
        }
    } else {
        // Common case 1: a single physical run already covers `target_end`.
        let first = crate::phys::place(address);
        if let Some(place) = first
            && place.va_hi >= target_end
        {
            hold_chunk(&place);
            if capped_want > place.va_hi {
                note_growable_span(base, capped_want);
            }
            return Some(place.buffer);
        }
        // `VICTORY_VRAM_SPARSE`: a view of the VRAM pool that runs past its first placement (scattered
        // backing pages) cannot be a host import (the pages are protected, their bytes in VRAM): the
        // placements that follow are bound into the sparse window next to it, device-contiguous.
        if let Some(place) = first
            && crate::phys::vram_sparse::on()
            && crate::devmem::pool::contains(address)
        {
            hold_chunk(&place);
            crate::phys::vram_sparse::extend(&place, target_end, hold_chunk);
            return Some(place.buffer);
        }
        // Common case 2: not a physical-page run (regular VirtualAlloc arena)
        // and the requested span fits inside `import_at`'s normal 64 MiB chunk.
        // Delegate to `import_at` so thousands of small buffers share one chunk
        // instead of fragmenting `IMPORTS` into tiny per-buffer allocations.
        const CHUNK: u64 = 64 << 20;
        if let Some((map_start, map_end)) = mapped_range(address).filter(|_| fill.is_none()) {
            let rel = address.saturating_sub(map_start);
            let chunk_base = (map_start + (rel / CHUNK) * CHUNK) & !(ALIGN - 1);
            let chunk_end = map_end.min(chunk_base.saturating_add(CHUNK)) & !(ALIGN - 1);
            if chunk_end >= target_end && address >= chunk_base {
                return import_at(address);
            }
        }
    }

    // An import that extends another one is made longer than the view needs (`reimport::grow`): the next
    // step of a buffer read further each frame finds it covered instead of pinning the whole union again.
    let pre_grow_end = target_end;
    let target_end = if fill.is_none() {
        reimport::grow(address, existing.map(|(s, e, _)| (s, e)), target_end, avail_end)
    } else {
        target_end
    };
    let (base, target_end) = if base < target_end && address >= base && address < target_end {
        match crate::phys::vram_tiles::host_gap_for(address, base, target_end) {
            Some((lo, hi)) => (lo, hi),
            None => return crate::phys::vram_tiles::sparse_place(address).map(|(b, _)| b),
        }
    } else {
        (base, target_end)
    };

    if target_end.saturating_sub(base) < ALIGN || address < base || address >= target_end {
        return import_at(address);
    }

    let queue = crate::record::shared()?;
    let mut attempt = 0u32;
    let mut failed_joins = 0u32;
    let (guard, import_base, import_end) = loop {
        let Some((ib, ie)) = coalesce_with_imports(base, target_end) else {
            return existing.map(|(_, _, b)| b).or_else(|| import_at(address));
        };
        let Some((ib, ie)) = crate::phys::vram_tiles::host_gap_for(address, ib, ie) else {
            return crate::phys::vram_tiles::sparse_place(address).map(|(b, _)| b);
        };
        let sp = ie.saturating_sub(ib);
        if sp < ALIGN || address < ib || address >= ie {
            return existing.map(|(_, _, b)| b).or_else(|| import_at(address));
        }
        match IN_FLIGHT_IMPORTS.acquire_range(address, (ib, sp)) {
            crate::import_dedup::Flight::Joined(joined) => {
                if let Some((r_end, ex_buf)) = IMPORTS
                    .read()
                    .get_key_value(&address)
                    .map(|(r, &(buf, _, _))| (r.end, buf))
                    && r_end >= target_end
                {
                    crate::counters::import_hit();
                    return Some(ex_buf);
                }
                if joined.is_some() {
                    attempt += 1;
                    if attempt >= 32 {
                        return imported_place(address).map(|(b, _)| b).or_else(|| import_at(address));
                    }
                } else {
                    failed_joins += 1;
                    if failed_joins >= 4 {
                        return imported_place(address).map(|(b, _)| b).or_else(|| import_at(address));
                    }
                }
            }
            crate::import_dedup::Flight::Leader(guard) => {
                // Re-check coverage and re-coalesce under leadership.
                if let Some((r_end, ex_buf)) = IMPORTS
                    .read()
                    .get_key_value(&address)
                    .map(|(r, &(buf, _, _))| (r.end, buf))
                    && r_end >= target_end
                {
                    guard.finish(Some(ex_buf));
                    crate::counters::import_hit();
                    return Some(ex_buf);
                }
                let Some((ib2, ie2)) = coalesce_with_imports(base, target_end) else {
                    guard.finish(None);
                    return existing.map(|(_, _, b)| b).or_else(|| import_at(address));
                };
                let Some((ib2, ie2)) = crate::phys::vram_tiles::host_gap_for(address, ib2, ie2) else {
                    let b = crate::phys::vram_tiles::sparse_place(address).map(|(b, _)| b);
                    guard.finish(b);
                    return b;
                };
                if ie2.saturating_sub(ib2) < ALIGN || address < ib2 || address >= ie2 {
                    guard.finish(None);
                    return existing.map(|(_, _, b)| b).or_else(|| import_at(address));
                }
                break (guard, ib2, ie2);
            }
        }
    };
    let span = import_end.saturating_sub(import_base);
    // A span the driver refused is not asked again at once (`span_fail`): every retry is three to
    // six kernel `Cannot map memory` lines and, now and then, an NVRM VA-space insert failure.
    if span_fail::skip(import_base, import_end) {
        guard.finish(None);
        return import_at(address);
    }
    // Pool pages are protected views while their bytes live in VRAM: the driver cannot pin them, so
    // the first attempt is not made either (`span_pool`).
    if span_pool::skip(address, import_base, import_end) {
        guard.finish(None);
        return existing.map(|(_, _, b)| b).or_else(|| import_at(address));
    }

    let vulkan = crate::counters::time(crate::counters::Stage::ImportVulkan);
    let already_pinned = _view_pin.is_some() && import_base == address && span == byte_size;
    let imported = import_host_memory_with_pin(queue.device(), import_base, span, already_pinned);
    vulkan.done();
    let (import, memory, buffer) = match imported {
        Ok(imported) => imported,
        Err(why) => {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    base = format_args!("{import_base:#x}"),
                    span = format_args!("{span:#x}"),
                    byte_size = format_args!("{byte_size:#x}"),
                    why,
                    "multi-VMA span import failed; falling back to single-run import"
                );
            }
            if !crate::phys::vram_tiles::owns(import_base, span) {
                span_fail::refused(import_base, import_end);
            }
            guard.finish(None);
            return import_at(address);
        }
    };
    span_fail::made(import_base, import_end);
    tracing::info!(
        base = format_args!("{import_base:#x}"),
        span = format_args!("{span:#x}"),
        requested = format_args!("{byte_size:#x}"),
        device_address = format_args!("{:#x}", import.device_address),
        "imported contiguous buffer span across VMAs"
    );
    // `VICTORY_SPARSE_WINDOW`: like `import_at`, the span's address is the window's, or a view
    // across this span and a chunk window would mix two address schemes.
    let device_va = victory_vulkan::sparse_window::bind_host(
        queue.device(),
        import_base,
        span,
        memory,
        Some(import_base as usize),
        0,
    )
    .unwrap_or_else(|| {
        if victory_vulkan::sparse_window::direct_requested()
            && import_base < victory_shader::emit::SPARSE_WINDOW_BYTES
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static UNCOVERED: AtomicU64 = AtomicU64::new(0);
            if UNCOVERED.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(
                    base = format_args!("{import_base:#x}"),
                    span = format_args!("{span:#x}"),
                    "VICTORY_SPARSE_DIRECT: host span import < 512 GiB not bound in sparse window"
                );
            }
        }
        import.device_address
    });
    let cause = if fill.is_some() {
        reimport::Cause::Fill
    } else if existing.is_some() {
        reimport::Cause::SpanGrow
    } else if import_base < base || import_end > target_end {
        reimport::Cause::SpanUnion
    } else {
        reimport::Cause::SpanNew
    };
    if import_end > pre_grow_end && fill.is_none() && existing.is_some() {
        reimport::note_grown(import_base, import_end, import_end - pre_grow_end);
    }
    let displaced = register_import(
        cause,
        import_base,
        span,
        import.buffer,
        device_va,
        std::sync::Arc::new(victory_vulkan::mirror::Held::new(
            queue.device(),
            memory,
            buffer,
            import.device_address,
        )),
    );
    if displaced {
        crate::list::table_cache::bump_generation();
    }
    if capped_want > import_end {
        note_growable_span(import_base, capped_want);
    }
    guard.finish(Some(import.buffer));
    crate::counters::import_made(span);
    Some(import.buffer)
}

/// Fast O(log N) VMA lookup via Linux 6.11+ `PROCMAP_QUERY` ioctl on a cached
/// `/proc/self/maps` fd (~1-2 us vs ~4.2 ms text parsing of 27k lines).
/// Returns `Ok(Some((start, end)))` on hit, `Ok(None)` on `ENOENT` (unmapped),
/// or `Err(())` when the kernel does not support `PROCMAP_QUERY` (fallback).
#[cfg(target_os = "linux")]
fn procmap_query_range(address: u64) -> Result<Option<(u64, u64)>, ()> {
    use std::os::fd::AsRawFd;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[repr(C)]
    struct ProcmapQuery {
        size: u64,
        query_flags: u64,
        query_addr: u64,
        vma_start: u64,
        vma_end: u64,
        vma_flags: u64,
        vma_page_size: u64,
        vma_offset: u64,
        inode: u64,
        dev_major: u32,
        dev_minor: u32,
        vma_name_size: u32,
        build_id_size: u32,
        vma_name_addr: u64,
        build_id_addr: u64,
    }

    const PROCMAP_QUERY: u64 = 0xC068_6611; // _IOWR('f', 17, 104)
    static UNSUPPORTED: AtomicBool = AtomicBool::new(false);
    if UNSUPPORTED.load(Ordering::Relaxed) {
        return Err(());
    }
    static MAPS_FD: OnceLock<Option<std::fs::File>> = OnceLock::new();
    let fd = MAPS_FD
        .get_or_init(|| std::fs::File::open("/proc/self/maps").ok())
        .as_ref()
        .ok_or(())?
        .as_raw_fd();

    let mut q = ProcmapQuery {
        size: std::mem::size_of::<ProcmapQuery>() as u64,
        query_flags: 0,
        query_addr: address,
        vma_start: 0,
        vma_end: 0,
        vma_flags: 0,
        vma_page_size: 0,
        vma_offset: 0,
        inode: 0,
        dev_major: 0,
        dev_minor: 0,
        vma_name_size: 0,
        build_id_size: 0,
        vma_name_addr: 0,
        build_id_addr: 0,
    };
    unsafe extern "C" {
        fn ioctl(fd: i32, request: u64, ...) -> i32;
    }
    // SAFETY: `fd` is an open `/proc/self/maps` descriptor and `q` matches
    // Linux's `struct procmap_query` (104 bytes) with `size` initialized.
    let rc = unsafe { ioctl(fd, PROCMAP_QUERY, &mut q as *mut ProcmapQuery) };
    if rc == 0 {
        return Ok(Some((q.vma_start, q.vma_end)));
    }
    let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
    if err == 2 /* ENOENT */ {
        return Ok(None);
    }
    UNSUPPORTED.store(true, Ordering::Relaxed);
    Err(())
}

/// The host mapping that holds `address`, from `/proc/self/maps`:
/// `(start, end)` of the range the kernel has there.
pub(crate) fn mapped_range(address: u64) -> Option<(u64, u64)> {
    // Windows: the region `VirtualQuery` puts the address in (pages of one state and
    // protection, as one VMA is on Linux); memory that is not committed is no mapping
    // to import.
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: `VirtualQuery` reads no memory of ours; it fills `info`.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe { VirtualQuery(address as usize as *const _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
        if got == 0 || info.State != MEM_COMMIT {
            return None;
        }
        let start = info.BaseAddress as u64;
        Some((start, start + info.RegionSize as u64))
    }
    #[cfg(not(windows))]
    {
        mapped_range_proc(address)
    }
}

/// `mapped_range` from `/proc/self/maps` (`PROCMAP_QUERY` first where the kernel has it).
#[cfg(not(windows))]
fn mapped_range_proc(address: u64) -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    if let Ok(res) = procmap_query_range(address) {
        return res;
    }
    use std::io::BufRead;
    let file = std::fs::File::open("/proc/self/maps").ok()?;
    for line in std::io::BufReader::new(file).lines() {
        let line = line.ok()?;
        let (range, _) = line.split_once(' ')?;
        let (start, end) = range.split_once('-')?;
        let (start, end) = (
            u64::from_str_radix(start, 16).ok()?,
            u64::from_str_radix(end, 16).ok()?,
        );
        if address >= start && address < end {
            return Some((start, end));
        }
        // The maps are in address order: the first entry past the address is
        // the one that would hold it, and there is no mapping to import.
        if start > address {
            return None;
        }
    }
    None
}

/// Where the readable memory starting at `address` ends: the end of its
/// mapping, extended over every adjacent mapping that is readable too (one
/// allocation is often several `/proc/self/maps` lines). `None` when the
/// address is not in a readable mapping.
pub(crate) fn readable_end(address: u64) -> Option<u64> {
    let _t = crate::counters::time(crate::counters::Stage::Readable);
    crate::maps::readable_end(address)
}

/// The buffer and offset a console address names, or `None` when the address
/// is not in a mirrored heap.
pub(crate) fn device_place(address: u64) -> Option<(u64, u64)> {
    MIRRORS
        .read()
        .get_key_value(&address)
        .map(|(range, &(buffer, _))| (buffer, address - range.start))
        .or_else(|| crate::phys::vram_tiles::sparse_place(address))
        // A title's own pages, imported on first use: the memory its allocator
        // gave it is not one of our heaps, so it is found by its own table.
        .or_else(|| imported_place(address))
}

/// Contiguous `(buffer, offset, room)` starting at `address` within one `VkBuffer` in `IMPORTS`.
fn same_buffer_import(address: u64) -> Option<(u64, u64, u64)> {
    let all = IMPORTS.read();
    let (first, &(buffer, _, into)) = all.get_key_value(&address)?;
    let offset = address - first.start + into;
    let mut end = first.end;
    let mut expect_into = into + (first.end - first.start);
    for _ in 0..256 {
        let Some((next, &(nb, _, ni))) = all.get_key_value(&end) else {
            break;
        };
        if nb != buffer || ni + (end - next.start) != expect_into || next.end <= end {
            break;
        }
        expect_into += next.end - end;
        end = next.end;
    }
    Some((buffer, offset, end - address))
}

/// Contiguous single-buffer host import covering `[address, address + size)` when host RAM is
/// authoritative (plain mode, read-only tiles, no promoted tile overlaps the span, or every one that does is a clean copy granted a host
/// view, `vram_tiles::hostview`; a GPU write marks its range first, which leaves none in it).
fn host_import_covers(address: u64, size: u64) -> Option<(u64, u64, u64)> {
    let tile_owned_rw = crate::phys::vram_tiles::enabled()
        && crate::phys::vram_tiles::written::allowed()
        && crate::phys::vram_tiles::owns(address, size)
        && !crate::phys::vram_tiles::hostview::host_view_ok(address, size);
    if tile_owned_rw {
        return None;
    }
    same_buffer_import(address).filter(|&(_, _, room)| room >= size)
}

/// Like [`device_place`], requiring contiguous single-buffer coverage of `[address, address + size)`
/// so vertex/index binds trigger `import_span` when an existing import only covers a prefix.
pub(crate) fn device_place_for(address: u64, size: u64) -> Option<(u64, u64)> {
    let found = device_place_for_inner(address, size);
    if let Some((buffer, _)) = found
        && crate::phys::vram_tiles::coherent::observing()
    {
        crate::phys::vram_tiles::coherent::observe_span(address, size, buffer);
    }
    found
}

fn device_place_for_inner(address: u64, size: u64) -> Option<(u64, u64)> {
    if size == 0 {
        return device_place(address);
    }
    let gens = span_cache::current_gens();
    if let Some(g) = gens
        && let Some(hit) = span_cache::place_get(g, address, size)
    {
        return Some(hit);
    }
    let found = if let Some((buffer, off, room)) = span_cache::mirrors_lookup(address)
        && room >= size
    {
        Some((buffer, off))
    } else if let Some(place) = crate::phys::vram_tiles::sparse_place_for(address, size) {
        Some(place)
    } else {
        host_import_covers(address, size).map(|(buffer, offset, _)| (buffer, offset))
    };
    if let (Some(g), Some(val)) = (gens, found)
        && span_cache::current_gens() == Some(g)
    {
        span_cache::place_put(g, address, size, val);
    }
    found
}

/// [`device_place`] with the room left: the buffer a console address is in,
/// the offset into it, and how many bytes the buffer still has from there.
/// Title memory is imported on first use, as a vertex bind does. `None` when
/// the address is in neither a mirrored heap nor an importable range.
pub(crate) fn device_span(address: u64) -> Option<(u64, u64, u64)> {
    let found = device_span_inner(address);
    if let Some((buffer, _, _)) = found
        && crate::phys::vram_tiles::coherent::observing()
    {
        crate::phys::vram_tiles::coherent::observe_span(address, 1, buffer);
    }
    found
}

fn device_span_inner(address: u64) -> Option<(u64, u64, u64)> {
    if let Some(found) = span_cache::mirrors_lookup(address) {
        return Some(found);
    }
    if crate::phys::vram_tiles::sparse_place(address).is_none()
        && imported_place(address).is_none()
    {
        import_at(address)?;
    }
    if let Some((sparse_buf, off)) = crate::phys::vram_tiles::sparse_place(address) {
        let room = device_room(address).unwrap_or(0);
        if room > 0 {
            return Some((sparse_buf, off, room));
        }
    }
    same_buffer_import(address)
}

/// Like [`device_span`], preferring a backing that contiguously covers `[address, address + size)`.
pub(crate) fn device_span_for(address: u64, size: u64) -> Option<(u64, u64, u64)> {
    let found = device_span_for_inner(address, size);
    if let Some((buffer, _, _)) = found
        && crate::phys::vram_tiles::coherent::observing()
    {
        crate::phys::vram_tiles::coherent::observe_span(address, size, buffer);
    }
    found
}

/// Waits on the mirror table an indirect call's spans read (`lock.mirrors.*`; a span on the critical path when one blocked).
static MIRRORS_STAT: crate::counters::lockstat::LockStat = crate::counters::lockstat::LockStat::new("mirrors");

fn device_span_for_inner(address: u64, size: u64) -> Option<(u64, u64, u64)> {
    if span_memo::enabled() {
        return span_memo::get_or(address, size, device_span_for_lookup);
    }
    let gens = span_cache::current_gens();
    if let Some(g) = gens
        && let Some(hit) = span_cache::span_get(g, address, size)
    {
        return Some(hit);
    }
    let found = device_span_for_lookup(address, size);
    if let (Some(g), Some(val)) = (gens, found)
        && span_cache::current_gens() == Some(g)
    {
        span_cache::span_put(g, address, size, val);
    }
    found
}

fn device_span_for_lookup(address: u64, size: u64) -> Option<(u64, u64, u64)> {
    if let Some(found) = span_cache::mirrors_lookup(address) {
        return Some(found);
    }
    if let Some((sparse_buf, off)) = crate::phys::vram_tiles::sparse_place_for(address, size) {
        let room = crate::phys::vram_tiles::device_room(address).unwrap_or(0);
        if room >= size {
            return Some((sparse_buf, off, room));
        }
    }
    if let Some(found) = host_import_covers(address, size) {
        return Some(found);
    }
    if size > 0 {
        let _ = import_span(address, size);
        if let Some((sparse_buf, off)) = crate::phys::vram_tiles::sparse_place_for(address, size) {
            let room = crate::phys::vram_tiles::device_room(address).unwrap_or(0);
            if room >= size {
                return Some((sparse_buf, off, room));
            }
        }
        if let Some(found) = host_import_covers(address, size) {
            return Some(found);
        }
    }
    device_span(address)
}

#[cfg(test)]
fn device_span_for_uncached_bench(address: u64, size: u64) -> Option<(u64, u64, u64)> {
    if let Some((range, &(buffer, _))) = MIRRORS_STAT.read(&MIRRORS).get_key_value(&address) {
        return Some((buffer, address - range.start, range.end - address));
    }
    if let Some((sparse_buf, off)) = crate::phys::vram_tiles::sparse_place_for(address, size) {
        let room = crate::phys::vram_tiles::device_room(address).unwrap_or(0);
        if room >= size {
            return Some((sparse_buf, off, room));
        }
    }
    if let Some(found) = host_import_covers(address, size) {
        return Some(found);
    }
    if size > 0 {
        let _ = import_span(address, size);
        if let Some((sparse_buf, off)) = crate::phys::vram_tiles::sparse_place_for(address, size) {
            let room = crate::phys::vram_tiles::device_room(address).unwrap_or(0);
            if room >= size {
                return Some((sparse_buf, off, room));
            }
        }
        if let Some(found) = host_import_covers(address, size) {
            return Some(found);
        }
    }
    device_span(address)
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
    /// The device-side half, for a title heap: a
    /// [`victory_vulkan::mirror::Mirror`] over the same bytes, so a shader
    /// reads what the CPU wrote. `None` for the smaller allocations
    /// (descriptor heaps, staging), which no shader addresses.
    mirror: Option<victory_vulkan::mirror::Mirror>,
}

pub type AllocRoutine = extern "win64" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "win64" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

/// As a [`PageMapper`], many at once: `(to, from, len)` each, in order.
pub type ManyPageMapper = fn(&[(u64, u64, u64)]) -> bool;

static MANY_PAGE_MAPPER: std::sync::OnceLock<ManyPageMapper> = std::sync::OnceLock::new();

/// The runtime's mapper of many pages at once.
pub fn use_many_page_mapper(mapper: ManyPageMapper) {
    let _ = MANY_PAGE_MAPPER.set(mapper);
}

pub(crate) fn many_page_mapper() -> Option<ManyPageMapper> {
    MANY_PAGE_MAPPER.get().copied()
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Optional flush hook for queued async alias mappings (`VICTORY_XMEM_ALIAS_ASYNC=1`).
static ALIAS_FLUSH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn use_alias_flush(flush: fn()) {
    ALIAS_FLUSH.store(flush as *const () as usize, std::sync::atomic::Ordering::Release);
}

#[inline]
pub(crate) fn flush_aliases() {
    let f = ALIAS_FLUSH.load(std::sync::atomic::Ordering::Relaxed);
    if f != 0 {
        // SAFETY: stored exclusively by `use_alias_flush` from a `fn()`.
        let flush: fn() = unsafe { std::mem::transmute(f) };
        flush();
    }
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
            mirror: None,
        })
    }

    /// The zeroed memory of a title's descriptor heap: *cached* system memory the device can still address.
    /// The title copies its descriptors out of these heaps into every table it fills, and our stamps read
    /// them too. They were in the BAR window (`mirrored`, 2026-12-02..25): w268 sampled those copies, and
    /// each was an uncached read across the bus, ~29 % of a job thread's time.
    /// `VICTORY_DESC_HEAP_CACHED=0` = there again.
    pub(crate) fn for_descriptors(size: u64) -> Result<Memory, HRESULT> {
        let info = AllocationInfo { size, alignment: 64 };
        let cached = !std::env::var("VICTORY_DESC_HEAP_CACHED").is_ok_and(|v| v.trim() == "0");
        if cached && size > 0 && let Ok(memory) = Memory::mirrored(info, true) {
            // SAFETY: the mapping holds at least `size` bytes and nothing else knows it yet.
            unsafe { memory.ptr.as_ptr().write_bytes(0, size as usize) };
            return Ok(memory);
        }
        Memory::new(info)
    }

    /// A heap whose bytes are the device's: mapped, device-local and
    /// addressable, so the CPU pointer a title holds and the `VkBuffer` a
    /// command binds are one allocation (`victory_vulkan::mirror`).
    ///
    /// `None` when this device cannot give one (no
    /// `VK_KHR_buffer_device_address`, or no memory type that is both
    /// host-visible and device-local), and then the caller allocates plain
    /// CPU memory as before.
    fn try_mirrored(info: AllocationInfo) -> Option<Memory> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static MIRRORED: AtomicU64 = AtomicU64::new(0);
        match Memory::mirrored(info, false) {
            Ok(memory) => {
                let n = MIRRORED.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    let placement = memory.device()?;
                    tracing::info!(
                        size = info.size,
                        mirrored = n,
                        buffer = format_args!("{:#x}", placement.buffer),
                        device_address = format_args!("{:#x}", placement.device_address),
                        "a title allocation is device memory"
                    );
                }
                Some(memory)
            }
            Err(_) => None,
        }
    }

    fn mirrored(info: AllocationInfo, cached: bool) -> Result<Memory, HRESULT> {
        let Some(queue) = crate::record::shared() else {
            return Err(E_OUTOFMEMORY);
        };
        use victory_vulkan::mirror::Mirror;
        let make = if cached { Mirror::cached } else { Mirror::new };
        let mirror =
            make(queue.device(), info.size).map_err(|why| {
                use std::sync::atomic::{AtomicU64, Ordering};
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 3 {
                    tracing::warn!(size = info.size, why, "a title heap could not be mirrored");
                }
                E_OUTOFMEMORY
            })?;
        let placement = mirror.placement();
        // The mirror's own mapping is the title's memory; the heap owns it and
        // this `Memory` must not free it, which is what `attributes` being
        // `None` *and* the mirror being present says in `Drop`.
        let ptr = std::ptr::NonNull::new(placement.pointer as *mut u8).ok_or(E_OUTOFMEMORY)?;
        let layout =
            Layout::from_size_align(placement.size as usize, 4096).map_err(|_| E_INVALIDARG)?;
        let memory = Memory {
            ptr,
            layout,
            attributes: None,
            mirror: Some(mirror),
        };
        let base = ptr.as_ptr() as u64;
        if placement.size > 0 {
            let end = base.saturating_add(placement.size);
            mirrors_write(base, end).insert(
                base..end,
                (placement.buffer, placement.device_address),
            );
        }
        Ok(memory)
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    /// The device side of this memory, when it has one: the `VkBuffer` a
    /// command can bind and the bytes it spans.
    pub(crate) fn device(&self) -> Option<victory_vulkan::mirror::Placement> {
        self.mirror.as_ref().map(|mirror| mirror.placement())
    }

    fn len(&self) -> u64 {
        self.layout.size() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        // A heap the title places geometry in is the mirror's memory and
        // nothing else: the pointer it writes through *is* the buffer a shader
        // reads, which is only true if both are one allocation. A second
        // CPU allocation beside a device one would leave the title's bytes
        // invisible to every draw -- which is exactly the bug this replaces.
        if let Some(memory) = Memory::try_mirrored(info) {
            return Ok(memory);
        }
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        // Every allocation this makes is a heap a title places resources in
        // or a block it addresses, so it is mirrored: a heap is exactly the
        // memory a vertex view names. The floor keeps the small bookkeeping
        // blocks (a descriptor heap of a few pages) from spending a
        // `VkDeviceMemory` each for a reader that does not exist.
        let mirror = if info.size >= 1 << 20 {
            // A heap of the title's own memory, mirrored to the device so a
            // shader reads the bytes the CPU wrote. The cheap allocations
            // (descriptor heaps, staging) stay CPU-only: nothing addresses
            // them, and a `VkDeviceMemory` each would defeat the point of
            // the suballocator.
            crate::record::shared().and_then(|queue| {
                victory_vulkan::mirror::Mirror::new(queue.device(), info.size)
                    .map_err(|why| {
                        tracing::warn!(
                            size = info.size,
                            why,
                            "a title heap is not mirrored to the device"
                        );
                        why
                    })
                    .ok()
            })
        } else {
            None
        };
        let memory = Memory {
            ptr,
            layout,
            attributes: None,
            mirror,
        };
        if let Some(device) = memory.device()
            && info.size > 0
        {
            // Every mirrored heap is registered by its *console* range -- the
            // CPU pointer a title holds and does arithmetic on -- because that
            // is the address a title's `D3D12_VERTEX_BUFFER_VIEW` names.
            let base = ptr.as_ptr() as u64;
            let end = base.saturating_add(info.size);
            mirrors_write(base, end).insert(
                base..end,
                (device.buffer, device.device_address),
            );
        }
        Ok(memory)
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // A mirrored heap's bytes belong to its `Mirror`, which frees them
        // with the `VkDeviceMemory` they came from; freeing the pointer here
        // would be a second free of memory the driver owns.
        if self.mirror.is_some() {
            // Its range leaves the address table first: left there, a later `device_span` in it
            // (a new allocation the allocator put at the same address) named the destroyed
            // buffer, and a frame capture read unmapped memory (cap7: 15 ranges unreadable).
            let base = self.ptr.as_ptr() as u64;
            let end = base.saturating_add(self.layout.size() as u64);
            mirrors_write(base, end).remove(base..end);
            return;
        }
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "win64" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "win64" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "win64" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "win64" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    pins: pin::Pins,
}






/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After victory-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &victory_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first
        .min(layout.first_tail_mip)
        .min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size {
        first
    } else {
        0
    }
}


























/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4–6 GiB cards do not bypass the budget check early.
#[cfg(test)]
fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}





/// Why a slot that has never had a host texture was refused or admitted just
/// over the room line. The order is the order of the checks in
/// [`room_for_first_upload`], so a log can say which bound held it back.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum FirstUpload {
    Allow,
    ExplicitBudget,
    NoMemory,
    AllowanceOff,
    /// The bytes in host copies of title textures, plus this upload, reached
    /// the 72% line with the first-upload allowance (never past 80%).
    FilledCeiling,
    /// The title's whole card use, including render targets and buffer
    /// copies, plus this upload, reached the card's budget.
    WholeCard,
}


/// The decision [`room_for_first_upload`] makes, with every input passed in
/// so it can be replayed against a log line in a test.
#[cfg(test)]
fn first_upload_decision(
    memory: Option<[u64; 4]>,
    reserve: u64,
    room_ok: bool,
    explicit_limit: bool,
    allowance_mb: u64,
    filled: u64,
    _counted: u64,
    free_blocks: u64,
    widest_free: u64,
) -> FirstUpload {
    if room_ok {
        return FirstUpload::Allow;
    }
    // An explicit byte limit on texture copies stays absolute.
    if explicit_limit {
        return FirstUpload::ExplicitBudget;
    }
    let Some([budget, used, ..]) = memory else {
        return FirstUpload::NoMemory;
    };
    if allowance_mb == 0 {
        return FirstUpload::AllowanceOff;
    }
    let ceiling = room_line(budget)
        .saturating_add(allowance_mb << 20)
        .min(budget / 100 * 80);
    // The 80% ceiling is on bytes held by host copies of textures, not on
    // every byte the title has on the card. Using `used - free texture
    // blocks` here counted the title's render targets twice: at 22:41:23
    // they held 2,663 MB of the 6,016 MB weighed, and at 22:44:24 the target
    // reserve was gone but 6,156 MB was still weighed against a 5,204 MB
    // face ceiling. In both cases only 5,023 MB was in texture copies, so
    // no black slot could ever be admitted. Count the texture copies; keep
    // the whole-card guard below so a burst that would exhaust the budget
    // still shuts off.
    if filled.saturating_add(reserve) >= ceiling {
        return FirstUpload::FilledCeiling;
    }
    // A placed texture takes the free part of the texture heaps first (pool.rs
    // `texture`), so an upload that fits there commits no more card memory at
    // all. The fresh 2026-11-28 00:47:46 line had 893 MB free in those blocks
    // while `used - free + reserves` was 7,316 MB against a 7,070 MB budget:
    // charging the upload to that sum refused 60,000 faces in five seconds,
    // though nothing they needed would have grown the card's use. Only bytes
    // past the free blocks can ask for a new heap; those still have to fit
    // under the budget. `counted` is kept for diagnostics and the line, not
    // charged twice.
    //
    // `free_blocks` overstates that room, though: it counts pieces given back
    // that rest for 2.5 s (pool.rs `REST`) and free space split into ranges
    // too small for the texture. Issue #1496 had 17,043 MiB in use against a
    // 14,767 MiB budget with 16 MiB "free": each small first upload fit that
    // sum and was allowed (71,820, none refused at the whole card), though
    // one that finds no usable range makes the pool ask for a new block. So
    // over budget an upload must fit in a free range that exists now
    // (`widest_free`).
    let new_card_bytes = reserve.saturating_sub(free_blocks);
    let needs_new_block = new_card_bytes > 0 || reserve > widest_free;
    if needs_new_block && used.saturating_add(new_card_bytes) >= budget {
        return FirstUpload::WholeCard;
    }
    FirstUpload::Allow
}


/// The headroom calculation with every input passed in, so a test can replay
/// a room line from a log.
#[cfg(test)]
fn first_upload_headroom_from(
    memory: Option<[u64; 4]>,
    reserve: u64,
    allowance_mb: u64,
    filled: u64,
    _counted: u64,
    free_blocks: u64,
) -> u64 {
    let Some([budget, used, ..]) = memory else {
        return 0;
    };
    let ceiling = room_line(budget)
        .saturating_add(allowance_mb << 20)
        .min(budget / 100 * 80);
    // The whole-card room for first uploads is what fits in the free texture
    // blocks (no new card memory) plus any headroom under the budget for bytes
    // that need a new block. `counted` already had the free blocks taken out,
    // so charging `reserve` against it a second time shut the window whenever
    // a new scene made the target reserve come back.
    let whole_card = budget.saturating_sub(used).saturating_add(free_blocks);
    ceiling
        .saturating_sub(filled.saturating_add(reserve))
        .min(whole_card.saturating_sub(reserve))
}



/// [`targets_room_kept`]'s record of the targets' bytes (`last`) and of
/// when they last grew by 64 MiB (`since`, ms), with `targets` now: a fall
/// of 64 MiB lowers the record (so that growing back counts as growth), a
/// growth of 64 MiB raises it and restarts the clock.
#[cfg(test)]
fn targets_seen(last: u64, since: u64, targets: u64, now: u64) -> (u64, u64) {
    const STEP: u64 = 64 << 20;
    if targets >= last.saturating_add(STEP) {
        (targets, now)
    } else if targets.saturating_add(STEP) <= last {
        (targets, since)
    } else {
        (last, since)
    }
}

/// What [`targets_room_kept`] keeps of `most`: what the targets do not
/// hold yet, or nothing once a real set of targets has stopped growing for
/// `settle` ms (`still_ms`; `settle` 0: always kept).
///
/// The earlier half-of-the-reserve floor was wrong at the 1706x960 render
/// scale of DLSS Quality. The world's targets levelled off at 1,402 MiB,
/// just under half of the 3,072 MiB reserve, so 1,670 MiB stayed kept for
/// targets that never came. `room_for_first_upload` then refused every
/// never-before-seen texture at the whole-card budget (53,235 in five
/// seconds at 00:06:25), leaving their slots black. A quarter of the
/// reserve still proves the world made its targets; once they have stopped
/// growing, the unused reserve is returned. If a new scene grows them by
/// 64 MiB, [`targets_seen`] starts the clock and the reserve comes back.
#[cfg(test)]
fn targets_kept(most: u64, targets: u64, still_ms: u64, settle: u64) -> u64 {
    if settle > 0 && targets >= most / 4 && still_ms >= settle {
        0
    } else {
        most.saturating_sub(targets)
    }
}

/// What [`targets_room_kept`] keeps of `most` without the flat switch: half
/// as much again as the targets have held at their most (`peak`), and at
/// least 256 MiB, never more than `most`.
///
/// The flat 3,072 MB is only ever given back once the targets hold half of
/// it, which the runtime's own targets of a 720p world (the SeriesS and
/// SeriesX2 profiles) never do: measured on an 8 GB card (RTX 4060 Laptop,
/// 2026-11-27) the targets held 390 MB, so 2,675 MB stayed reserved for
/// them for the whole run, and the texture queue weighed 6,182 MB against a
/// line of 6,181 MB with the card 41 % used ("no room, new textures wait"):
/// the skin textures of passers-by and the coffee shop's waitress were never
/// uploaded (black faces, the phone's screen empty) until the reserve was
/// cut by hand. Sized by the peak, the same run keeps 195 MB, and the
/// targets of a 1440p world (peak 2.9 GB) still get what they had.
#[cfg(test)]
fn targets_kept_from_peak(most: u64, targets: u64, peak: u64) -> u64 {
    /// Room for targets to grow into while they are still being made.
    const LEAST: u64 = 256 << 20;
    peak.saturating_add(peak / 2)
        .max(LEAST)
        .min(most)
        .saturating_sub(targets)
}



/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 90 unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
///
/// Unless that switch is set the line is [`line_for`] the budget instead.
pub(crate) fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(90, |percent| percent.clamp(50, 97))
    })
}


/// The line [`room`] weighs the card's use against, in bytes of a budget
/// of `budget`: `VICTORY_TEXTURE_ROOM_PERCENT`'s share of it if set, else
/// [`line_for`] it.
// Not `cfg(windows)`: this is arithmetic on a budget, with no host API in it.
// It was gated only because its neighbours were, and the budget it computes
// decides how much texture a run may hold on any backend.
pub(crate) fn room_line(budget: u64) -> u64 {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *SET.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_ROOM_PERCENT").is_some()) {
        budget / 100 * room_percent()
    } else {
        line_for(budget)
    }
}

/// The budget less what is left free for the host's own needs that are
/// made with no room test (render target bursts, buffer copies, upload
/// buffers): 768 MiB or a twentieth of the budget, whichever is more; never
/// under 90 % of it. A flat 90 % left 1,060 MB of a 10,600 MB budget unused
/// while new textures waited (2026-11-26 16:52 run: "no room" at 9,526 to
/// 9,881 MB weighed against 9,519 to 9,583); this gives about 290 MB of it
/// to textures there, and keeps 90 % on cards of 7.5 GB or less.
fn line_for(budget: u64) -> u64 {
    budget
        .saturating_sub((768u64 << 20).max(budget / 20))
        .max(budget / 100 * 90)
}


#[cfg(test)]
fn under_line(line: u64, used: u64, len: u64) -> bool {
    used.saturating_add(len) <= line
}









// Slot eviction: memory stack by skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0),
// patches 06 and 07 and the slot eviction of their base.





/// How many bytes over `percent` of `budget` the card's `used` is.
#[allow(dead_code)]
fn excess(budget: u64, used: u64, percent: u64) -> u64 {
    used.saturating_sub(budget / 100 * percent)
}

/// What a [`slot_evict`] pass does, with the card's `used` bytes of
/// `budget`: whether eviction is on from here (`evicting`: it was on after
/// the last pass) and how many bytes to let go now. It starts once the card
/// is over `high` percent, then lets go of the excess over `low` percent,
/// at most `cap` a pass, until it is under `low`, and stops: the card does
/// not sit on one line, freeing and making copies again every second.
#[allow(dead_code)]
fn slot_plan(evicting: bool, budget: u64, used: u64, high: u64, low: u64, cap: u64) -> (bool, u64) {
    if !evicting && used <= budget / 100 * high {
        return (false, 0);
    }
    match excess(budget, used, low) {
        0 => (false, 0),
        need => (true, need.min(cap)),
    }
}

/// The latest frame of `ring` (frame, milliseconds, oldest first) at or
/// before `at_ms`; `None` if the ring does not reach back that far.
#[allow(dead_code)]
fn frame_at(ring: &std::collections::VecDeque<(u64, u64)>, at_ms: u64) -> Option<u64> {
    ring.iter()
        .rev()
        .find(|&&(_, ms)| ms <= at_ms)
        .map(|&(frame, _)| frame)
}

/// The addresses of the oldest of `copies` (address, last use, bytes),
/// sorted, whose bytes first cover `need`.
#[allow(dead_code)]
fn oldest_covering(mut copies: Vec<(usize, u64, u64)>, need: u64) -> Vec<usize> {
    copies.sort_by_key(|&(_, used, _)| used);
    let mut sum = 0u64;
    let mut out: Vec<usize> = copies
        .into_iter()
        .take_while(|&(_, _, bytes)| {
            let more = sum < need;
            sum += bytes;
            more
        })
        .map(|(at, ..)| at)
        .collect();
    out.sort_unstable();
    out
}














/// A title resource's description, for the target that has no host copy:
/// its Vulkan image is made from this rather than from a D3D12 texture.
pub(crate) fn description_of(this: This) -> Option<ResourceDesc> {
    if this.is_null() {
        return None;
    }
    // SAFETY: one of our resources, held by the caller: the title during its
    // own call, or a `pin::Pin` for one a view names.
    Some(unsafe { (*this.cast::<Resource>()).desc })
}








// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
// SAFETY: as above.


/// One line about a resource for a report: its shape, mips, format, flags.
pub(crate) fn summary(this: This) -> String {
    if this.is_null() {
        return "null".into();
    }
    let d = resource(this).desc;
    format!(
        "dim {} {}x{}x{} mips {} fmt {} flags {:#x} layout {:#x} samples {}",
        d.dimension,
        d.width,
        d.height,
        d.depth_or_array_size,
        d.mip_levels,
        d.format,
        d.flags,
        d.layout,
        d.sample_count
    )
}

/// A texture's console memory and description; `None` for buffers. Held by the caller, as [`description_of`].
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// What [`crate::list::map_readback`] asks of a resource before copying it back.
pub(crate) fn shape(this: This) -> Option<crate::list::map_readback::Shape> {
    if this.is_null() {
        return None;
    }
    let d = &resource(this).desc;
    Some(crate::list::map_readback::Shape {
        dimension: d.dimension,
        width: d.width,
        height: d.height,
        layers: d.depth_or_array_size,
        mips: d.mip_levels,
        samples: d.sample_count,
        format: d.format,
    })
}

/// Whether resource `this` lies in memory the title mapped itself (made at
/// an address): the only resource memory that can be unmapped while the
/// resource lives. A committed resource's memory and a heap's are ours,
/// allocated and zeroed whole when they were made.
pub(crate) fn at_title_address(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::Address(_))
}

/// The address a buffer's bytes live at, which is what the Vulkan stream
/// names it by (`victory_vulkan::stream::handles::buffer`).
///
/// The console's model is that this address *is* the buffer's device address:
/// a title's pointer arithmetic and a shader's agree byte for byte, which is
/// what the backend's heaps are built on. `None` for a texture, which has no
/// address to name.
pub(crate) fn buffer_address(this: This) -> Option<u64> {
    buffer_bytes(this).map(|(data, _)| data as u64)
}

/// A buffer's host memory and size; `None` for textures. `this` must be held by the caller: for a resource a view
/// names, ask `descriptor::live`.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _ = (state, clear);
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        pins: pin::Pins::new(),
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

pub(crate) extern "win64" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "win64" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: parking_lot::Mutex<Vec<Option<(u64, u32)>>> =
    parking_lot::Mutex::new(Vec::new());

fn page_pools() -> parking_lot::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock()
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "win64" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "win64" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "win64" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}











pub(crate) extern "win64" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "win64" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "win64" fn resource_release(this: This) -> u32 {
    pin::release(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "win64" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    // A texture the CPU can write: its image is checked against its memory
    // (`target::refresh_mapped`), since no call says when the title writes it.
    if resource(this).desc.dimension != BUFFER {
        crate::target::note_mapped(this as usize);
        if let Some(shape) = shape(this) {
            crate::list::map_readback::note_map(this, shape);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "win64" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "win64" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "win64" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "win64" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "win64" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
pub(crate) fn test_texture_2d(width: u64, height: u32, format: u32) -> This {
    let desc = ResourceDesc {
        dimension: 3, // TEXTURE_2D
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        sample_quality: 0,
        layout: 1, // linear
        flags: 0,
    };
    test_committed(desc)
}

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    test_committed(desc)
}

/// A committed resource of `desc` (tests: a texture object a view can name).
#[cfg(test)]
pub(crate) fn test_committed(desc: ResourceDesc) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

// These exercise the *host* copy of a resource — `made_with_view`, the
// `TARGET_TEXTURES` the host book keeps, `room_line`'s accounting — so they
// are Windows tests. The portable half's tests are the ones in `primitive`,
// `signature` and the rest, which run everywhere.

#[cfg(test)]
mod linux_tests {
    use super::*;

    #[test]
    fn dropping_resource_on_linux_retires_target_tracking() {
        let _serial = crate::test_serial::lock();
        let null = std::ptr::null();
        let desc = ResourceDesc::sampled(28, 64, 64);
        let addr = 0x7_F000_0000u64;
        let mut res = null;
        assert_eq!(
            create_at_address(
                null,
                addr,
                &desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut res,
            ),
            S_OK
        );
        crate::target::test_mark_uploaded(res as usize, addr, 0x1000, &desc);
        assert_eq!(crate::target::memory_changed(addr, addr + 0x1000), 1);
        resource_release(res);
        assert_eq!(
            crate::target::memory_changed(addr, addr + 0x1000),
            0,
            "the last release must retire target state"
        );
    }
}

#[cfg(test)]
mod import_span_tests {
    use super::*;

    #[test]
    fn overlapping_heap_and_material_pool_coalesce_without_ping_pong() {
        let _serial = crate::test_serial::lock();
        // Exact GTA6 addresses: descriptor heap 0xf4700000..0xf6d00000 and
        // 174 MiB material pool 0xf5200000..0x100000000.
        let mat = 0xf520_0000u64..0x1_0000_0000u64;
        let heap = 0xf470_0000u64..0xf6d0_0000u64;
        let union = coalesce_span_plan(
            heap.start,
            heap.end,
            MAX_SPAN_IMPORT,
            &[mat.clone()],
            |_| Some(0x1_0000_0000),
        );
        assert_eq!(union, Some((0xf470_0000, 0x1_0000_0000)));
        // Once merged, both heap and material pool fit inside the single union.
        let (u_lo, u_hi) = union.unwrap();
        assert!(u_lo <= heap.start && u_hi >= heap.end);
        assert!(u_lo <= mat.start && u_hi >= mat.end);
    }

    #[test]
    fn shared_boundary_page_chain_coalesces_transitively() {
        let _serial = crate::test_serial::lock();
        // Exact GTA6 sub-allocated buffer chain sharing 4 KiB boundary pages.
        let b1 = 0xf3_9af9_0000u64..0xf3_9ba0_e000u64;
        let b2 = 0xf3_9ba0_d000u64..0xf3_9d1f_a000u64;
        let b3 = 0xf3_9d1f_9000u64..0xf3_9d5f_a000u64;
        let merged = coalesce_span_plan(
            b2.start,
            b2.end,
            MAX_SPAN_IMPORT,
            &[b1.clone(), b3.clone()],
            |_| Some(0xf3_a000_0000),
        );
        assert_eq!(merged, Some((b1.start, b3.end)));
    }

    #[test]
    fn non_coalesceable_overlap_refuses_to_displace_held_import() {
        let _serial = crate::test_serial::lock();
        // If merging exceeds MAX_SPAN_IMPORT or hits a hole, coalesce returns
        // None so the caller never overwrites a live held range.
        let existing = 0x1_0000_0000u64..0x1_1800_0000u64; // 384 MiB
        let too_wide = coalesce_span_plan(
            0x0_f000_0000,
            0x1_0100_0000, // overlaps existing -> union is 640 MiB > 512 MiB
            MAX_SPAN_IMPORT,
            &[existing.clone()],
            |_| Some(0x2_0000_0000),
        );
        assert_eq!(too_wide, None);

        let hole = coalesce_span_plan(
            0x1_17ff_0000,
            0x1_1900_0000,
            MAX_SPAN_IMPORT,
            &[existing],
            |_| Some(0x1_1800_0000), // unreadable past 0x1_1800_0000
        );
        assert_eq!(hole, None);
    }

    #[test]
    fn device_place_for_requires_contiguous_same_buffer_coverage() {
        let _serial = crate::test_serial::lock();
        let base = 0x7200_0000_0000u64;
        // Single 64 KiB prefix import: fits <= 64 KiB, rejects 96 KiB so caller calls import_span.
        hold_import_at(base, 0x1_0000, 42, 0xd000_0000_0000, 0x2000);
        assert_eq!(device_place_for(base + 0x100, 0x400), Some((42, 0x2100)));
        assert_eq!(device_place_for(base + 0x100, 0x1_8000), None);
        // Second offset-contiguous window of the same VkBuffer completes the 96 KiB span.
        hold_import_at(base + 0x1_0000, 0x1_0000, 42, 0xd000_0001_0000, 0x1_2000);
        assert_eq!(device_place_for(base + 0x100, 0x1_8000), Some((42, 0x2100)));
        // A third entry in a *different* VkBuffer must not be joined into one VkBuffer bind.
        hold_import_at(base + 0x2_0000, 0x1_0000, 99, 0xd000_0002_0000, 0);
        assert_eq!(device_place_for(base + 0x100, 0x2_8000), None);
        retire_imports(base, base + 0x3_0000);
    }
}

/// `(title address, device address, length)` of every import window
/// (`VICTORY_DEVMEM` census decodes the GPU's write bitmap against these).
pub(crate) fn import_windows() -> Vec<(u64, u64, u64)> {
    IMPORTS
        .read()
        .iter()
        .map(|(r, &(_, device, _))| (r.start, device, r.end - r.start))
        .collect()
}

/// `VICTORY_DEVMEM`: the title addresses `va..va+len` now live in a device-local
/// heap (`buffer`, `device` address of `va`, `into` = offset of `va` in the
/// buffer). Descriptors stamped from the old window are restamped.
pub(crate) fn devmem_publish(va: u64, len: u64, buffer: u64, device: u64, into: u64) {
    title_stamp::window(va, len, true);
    if window_keeps_held() {
        // A window cut into a host import leaves its head and/or tail in the table, and the memory they name must stay
        // keyed at each surviving start (`overlay::insert`), or a remap that retires only the head frees memory the tail
        // still names (a window is a shadow now: `h3-hair`, Xid 31 at the last page of a 3.2 MB import).
        let orphans = {
            let mut all = IMPORTS.write();
            let mut held = IMPORT_HELD.write();
            window_restore::capture(&all, va, va + len);
            import_heal::note_cut(&all, va, va + len);
            window_hold::entered(va, va + len, (buffer, device, into));
            overlay::insert(&mut all, Some(&mut *held), va, va + len, (buffer, device, into)).1
        };
        for h in orphans {
            crate::remap::retire_unlisted(h, 0);
        }
    } else {
        let mut all = IMPORTS.write();
        window_restore::capture(&all, va, va + len);
        import_heal::note_cut(&all, va, va + len);
        window_hold::entered(va, va + len, (buffer, device, into));
        let _ = overlay::insert::<()>(&mut all, None, va, va + len, (buffer, device, into));
    }
    crate::list::heap_roots::on_import_retired(va, va + len);
}

/// [`devmem_publish`] for a window that is already published and was overwritten by a host import: the same entry, but
/// `window_restore` keeps the cut recorded at creation (capturing again would record the displaced state and replace the
/// good one, and a later retract would restore the host import that displaced the window).
pub(crate) fn devmem_republish(va: u64, len: u64, buffer: u64, device: u64, into: u64) {
    title_stamp::window(va, len, true);
    if window_keeps_held() {
        let orphans = {
            let mut all = IMPORTS.write();
            let mut held = IMPORT_HELD.write();
            import_heal::note_cut(&all, va, va + len);
            window_hold::entered(va, va + len, (buffer, device, into));
            overlay::insert(&mut all, Some(&mut *held), va, va + len, (buffer, device, into)).1
        };
        for h in orphans {
            crate::remap::retire_unlisted(h, 0);
        }
    } else {
        let mut all = IMPORTS.write();
        import_heal::note_cut(&all, va, va + len);
        window_hold::entered(va, va + len, (buffer, device, into));
        let _ = overlay::insert::<()>(&mut all, None, va, va + len, (buffer, device, into));
    }
    crate::list::heap_roots::on_import_retired(va, va + len);
}

/// `VICTORY_WINDOW_HELD=0`: windows over an import leave its memory keyed by the import's own start only (the old bookkeeping).
fn window_keeps_held() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_WINDOW_HELD").is_some_and(|v| v == "0"))
}

/// Forgets the window of a device-local placement; the next bind of these
/// addresses imports the host pages again.
/// `may_wait == false` (the faulting thread holds `IMPORTS`): the table change is deferred to
/// the lock's next release when the lock is busy; the cached heap address is dropped at once.
/// [`devmem_retract`] that waits for the table at most `limit`, then defers like a faulting thread does.
/// A caller that holds a lock a table reader may need (a shadow's gate: the reader can be parked on that gate
/// while holding the table, and a queued writer also holds every new reader back) must not wait for good.
pub(crate) fn devmem_retract_for(va: u64, len: u64, limit: std::time::Duration) -> bool {
    title_stamp::window(va, len, false);
    // Before the table: an import made while this waits (or after it was deferred) must not enter the window again.
    window_hold::gone(va, va + len);
    let done = if let Some(mut all) = IMPORTS.try_write_for(limit) {
        import_heal::note_cut(&all, va, va + len);
        overlay::remove(&mut all, va, va + len);
        true
    } else {
        let mut q = DEFERRED_RETRACTS.lock();
        q.push((va, len));
        DEFERRED_COUNT.store(q.len(), std::sync::atomic::Ordering::Release);
        false
    };
    crate::list::heap_roots::on_import_retired(va, va + len);
    done
}

pub(crate) fn devmem_retract(va: u64, len: u64, may_wait: bool) {
    title_stamp::window(va, len, false);
    // Before the table: an import made while this waits (or after it was deferred) must not enter the window again.
    window_hold::gone(va, va + len);
    if may_wait {
        let mut all = IMPORTS.write();
        import_heal::note_cut(&all, va, va + len);
        overlay::remove(&mut all, va, va + len);
    } else if let Some(mut all) = IMPORTS.try_write() {
        import_heal::note_cut(&all, va, va + len);
        overlay::remove(&mut all, va, va + len);
    } else {
        let mut q = DEFERRED_RETRACTS.lock();
        q.push((va, len));
        DEFERRED_COUNT.store(q.len(), std::sync::atomic::Ordering::Release);
    }
    crate::list::heap_roots::on_import_retired(va, va + len);
}

/// `VICTORY_WINDOW_RESTORE`: the window `va..va+len` of a shadow that went home was cut out of a big host import (recorded by
/// [`devmem_publish`]); the hole it left is entered again with the mapping it replaced, so the next view over the import is one
/// device range and nothing is pinned again (`resource/window_restore.rs`). `limit`: how long the table may be waited for
/// (`None`: not at all, the caller may hold it); a busy table leaves the hole, as before. Call after the pages are open again.
pub(crate) fn restore_window(va: u64, len: u64, limit: Option<std::time::Duration>) {
    if !window_restore::on() || len == 0 {
        return;
    }
    apply_deferred_retracts();
    if DEFERRED_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0 {
        // The retract has not landed: restoring now would be removed again with it.
        window_restore::busy();
        return;
    }
    let Some(cut) = window_restore::take(va, va + len) else { return };
    let all = match limit {
        Some(l) => IMPORTS.try_write_for(l),
        None => IMPORTS.try_write(),
    };
    let Some(mut all) = all else {
        window_restore::busy();
        return;
    };
    let Some(mut held) = IMPORT_HELD.try_write() else {
        window_restore::busy();
        return;
    };
    let (bytes, moved) = window_restore::apply(&mut all, &mut held, &cut);
    drop(held);
    drop(all);
    window_restore::done(bytes);
    overlay::report(moved);
}

#[cfg(test)]
pub(crate) fn devmem_deferred() -> usize {
    DEFERRED_COUNT.load(std::sync::atomic::Ordering::Acquire)
}

#[cfg(test)]
#[path = "resource/devmem_tests.rs"]
mod devmem_tests;

/// An empty import table of the table's own type (the window walk's tests build their own).
#[cfg(test)]
pub(crate) fn overlay_map_for_test() -> overlay::Map {
    overlay::Map::new()
}
