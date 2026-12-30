//! Buffer-only GPU texture detile dispatch (`VICTORY_LOWS_V4=1`).
//!
//! Routes images rejected by the storage-view path (3D volumes, 1D images,
//! `!block_view_compatible` / non-`STORAGE` images, and fixed-width `COLOR`
//! formats without an integer storage view format like `A8_UNORM`) straight to
//! [`victory_vulkan::detile::run_detile_buffered`] instead of slow WC CPU detile.
//!
//! Escape hatch: `VICTORY_GPU_DETILE_BUFFERED=0` (or `off` / `false`).

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use ash::vk;
use smallvec::SmallVec;

use super::source::{GpuSource, resolve_gpu_source};
use super::{
    GPU_SOURCE, PageBdaScratch, PushParams, keep_pin_one, keep_pins, lows_v4, ready, shaders,
};

const STATE_UNINIT: u8 = 0;
const STATE_OFF: u8 = 1;
const STATE_ON: u8 = 2;

static OVERRIDE: AtomicU8 = AtomicU8::new(STATE_UNINIT);
static BUFFERED_RUNS: AtomicU64 = AtomicU64::new(0);
static BUFFERED_BYTES: AtomicU64 = AtomicU64::new(0);
static BUFFERED_FAILURES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Parses `VICTORY_GPU_DETILE_BUFFERED`: unset/empty defaults to ON (gated by
/// `VICTORY_LOWS_V4=1`); `0|off|false` opts out explicitly.
#[inline]
pub(super) fn parse_switch(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
    }
}

#[cold]
fn init_switch() -> bool {
    let on = parse_switch(std::env::var("VICTORY_GPU_DETILE_BUFFERED").ok().as_deref());
    OVERRIDE.store(if on { STATE_ON } else { STATE_OFF }, Relaxed);
    on
}

#[inline]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on && lows_v4::enabled();
    }
    if !lows_v4::enabled() {
        return false;
    }
    match OVERRIDE.load(Relaxed) {
        STATE_ON => true,
        STATE_OFF => false,
        _ => init_switch(),
    }
}

pub(super) fn export_counters(out: &mut Vec<(String, u64)>) {
    out.push((
        "lows_v4.gpu_detile_buffered_runs".to_owned(),
        BUFFERED_RUNS.load(Relaxed),
    ));
    out.push((
        "lows_v4.gpu_detile_buffered_bytes".to_owned(),
        BUFFERED_BYTES.load(Relaxed),
    ));
    out.push((
        "lows_v4.gpu_detile_buffered_failures".to_owned(),
        BUFFERED_FAILURES.load(Relaxed),
    ));
}

/// Returns `(element_bytes, is_bc_block)` for any `COLOR`-aspect format that
/// can be safely copied via `vkCmdCopyBufferToImage` without a storage view.
///
/// Excludes depth/stencil formats, 96-bit RGB32, and multi-planar formats.
pub(super) fn buffer_format_info(format: vk::Format) -> Option<(u32, bool)> {
    if let Some(bv) = victory_vulkan::image::block_view_format(format) {
        return victory_vulkan::image::detile_view_bytes(bv).map(|b| (b, true));
    }
    if let Some(vf) = victory_vulkan::image::detile_view_format(format) {
        return victory_vulkan::image::detile_view_bytes(vf).map(|b| (b, false));
    }
    use vk::Format as F;
    let bytes = match format {
        F::A8_UNORM | F::R8_SRGB => 1,
        F::R8G8_SRGB
        | F::B5G6R5_UNORM_PACK16
        | F::R5G5B5A1_UNORM_PACK16
        | F::B5G5R5A1_UNORM_PACK16
        | F::R4G4B4A4_UNORM_PACK16
        | F::B4G4R4A4_UNORM_PACK16 => 2,
        F::A2R10G10B10_UNORM_PACK32
        | F::A2R10G10B10_SNORM_PACK32
        | F::A2R10G10B10_UINT_PACK32
        | F::A2R10G10B10_SINT_PACK32
        | F::A2B10G10R10_SNORM_PACK32
        | F::A2B10G10R10_SINT_PACK32
        | F::R4G4_UNORM_PACK8 => return (format == F::R4G4_UNORM_PACK8).then_some((1, false)),
        F::R64_UINT | F::R64_SINT | F::R64_SFLOAT => 8,
        F::R64G64_UINT | F::R64G64_SINT | F::R64G64_SFLOAT => 16,
        _ => return None,
    };
    Some((bytes, false))
}

/// Builds the per-mip/layer (or per-mip/depth-slice for 3D) dispatches for the
/// buffer-only path. Pure arithmetic, unit-tested without a Vulkan device.
pub(super) fn build_dispatches(
    layout: &victory_formats::texture::Layout,
    is_3d: bool,
    base: u32,
    orig_mips: u32,
    mip_shift: u32,
    layers: u32,
    src_bda: u64,
    tables_bda: u64,
    scattered: bool,
    first_offset: u32,
    out: &mut SmallVec<[victory_vulkan::detile::DetileDispatch; 16]>,
) -> bool {
    let tables = layout.pattern_tables();
    out.clear();
    if is_3d {
        for mip in base..orig_mips {
            let Some(p_base) = layout.detile_params(mip, 0) else {
                return false;
            };
            if p_base.width == 0 || p_base.height == 0 || p_base.depth == 0 {
                continue;
            }
            for z in 0..p_base.depth {
                let mut p = p_base;
                p.first = z;
                let push = PushParams::from_detile(
                    src_bda,
                    tables_bda,
                    &p,
                    tables,
                    scattered,
                    first_offset,
                );
                let mut push_bytes = [0u8; victory_vulkan::detile::PUSH_BYTES];
                push_bytes.copy_from_slice(bytemuck::bytes_of(&push));
                out.push(victory_vulkan::detile::DetileDispatch {
                    mip: mip - mip_shift,
                    layer: z,
                    width_blocks: p.width,
                    height_blocks: p.height,
                    push_bytes,
                });
            }
        }
    } else {
        for layer in 0..layers {
            for mip in base..orig_mips {
                let Some(p) = layout.detile_params(mip, layer) else {
                    return false;
                };
                if p.width == 0 || p.height == 0 {
                    continue;
                }
                let push = PushParams::from_detile(
                    src_bda,
                    tables_bda,
                    &p,
                    tables,
                    scattered,
                    first_offset,
                );
                let mut push_bytes = [0u8; victory_vulkan::detile::PUSH_BYTES];
                push_bytes.copy_from_slice(bytemuck::bytes_of(&push));
                out.push(victory_vulkan::detile::DetileDispatch {
                    mip: mip - mip_shift,
                    layer,
                    width_blocks: p.width,
                    height_blocks: p.height,
                    push_bytes,
                });
            }
        }
    }
    !out.is_empty()
}

/// Attempts buffer-only GPU detile for an image that cannot take a storage view.
/// Returns `true` only when the GPU compute+copy command buffer was submitted.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_detile_buffered(
    device: &victory_vulkan::device::Device,
    image: &victory_vulkan::image::Image,
    addr: u64,
    texture: &super::super::detile::TextureLayout<'_>,
    base: u32,
    mip_shift: u32,
    in_place: bool,
) -> bool {
    if !enabled() {
        return false;
    }
    let d = image.description();
    if !d.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
        return false;
    }
    let Some((elem_bytes, is_block)) = buffer_format_info(d.format) else {
        return false;
    };
    let Some(tex) = texture.get() else {
        return false;
    };
    let layout = &tex.planes[0].layout;
    if layout.desc.element_bytes != elem_bytes || layout.desc.swizzle.xor() {
        return false;
    }
    let reads = if base > 0 { layout.bytes_from(base) } else { tex.size };
    let orig_mips = d.mips + mip_shift;
    if addr < 0x10000 || reads == 0 || orig_mips <= base || !ready::ready() {
        return false;
    }
    let is_linear = layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR;
    let tables = layout.pattern_tables();
    if !is_linear {
        let bw = layout.block[0].max(1) as usize;
        let bh = layout.block[1].max(1) as usize;
        if tables[0].len() < bw || tables[1].len() < bh {
            return false;
        }
    }
    let resolving = GPU_SOURCE.time();
    let resolved = crate::phys::vram_tiles::without_promotion(|| {
        resolve_gpu_source(addr, reads, elem_bytes)
    });
    drop(resolving);
    let Some(source) = resolved else {
        return false;
    };
    let all_shaders = shaders();
    let Some(tables_bda) = super::pattern_table_bda(device, layout, all_shaders) else {
        return false;
    };
    let (src_bda, scattered, first_offset) = match &source {
        GpuSource::Contiguous { bda, .. } => (*bda, false, 0u32),
        GpuSource::Scattered { first_offset, .. } => (0u64, true, *first_offset),
    };
    let mut dispatches = SmallVec::with_capacity(orig_mips.saturating_sub(base) as usize * d.array_layers() as usize);
    if !build_dispatches(
        layout,
        d.is_3d(),
        base,
        orig_mips,
        mip_shift,
        d.array_layers(),
        src_bda,
        tables_bda,
        scattered,
        first_offset,
        &mut dispatches,
    ) {
        return false;
    }
    let (page_bdas_guard, keep_alive): (Option<PageBdaScratch>, Option<Box<dyn Send>>) = match source {
        GpuSource::Contiguous { pin, .. } => (None, pin.map(keep_pin_one)),
        GpuSource::Scattered { page_bdas, pins, .. } => {
            let keep = match pins.len() {
                0 => None,
                1 => pins.into_iter().next().map(keep_pin_one),
                _ => Some(keep_pins(pins)),
            };
            (Some(page_bdas), keep)
        }
    };
    let page_bdas: &[u64] = page_bdas_guard.as_ref().map_or(&[], |s| s.0.as_slice());
    let running = crate::counters::time(crate::counters::Stage::DetileRun);
    let res = victory_vulkan::detile::run_detile_buffered(
        device,
        image,
        elem_bytes,
        is_block,
        all_shaders,
        &dispatches,
        page_bdas,
        keep_alive,
        in_place,
    );
    running.done();
    match res {
        Ok(bytes) => {
            BUFFERED_RUNS.fetch_add(1, Relaxed);
            BUFFERED_BYTES.fetch_add(bytes, Relaxed);
            true
        }
        Err(why) => {
            let n = BUFFERED_FAILURES.fetch_add(1, Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                tracing::warn!(%why, failed = n, format = ?d.format, is_3d = d.is_3d(), "buffer-only GPU detile failed; falling back to CPU");
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

    #[test]
    fn buffered_switch_defaults_on_under_lows_v4_and_respects_opt_out() {
        assert!(parse_switch(None));
        assert!(parse_switch(Some("")));
        assert!(parse_switch(Some("1")));
        assert!(parse_switch(Some("on")));
        assert!(!parse_switch(Some("0")));
        assert!(!parse_switch(Some("off")));
        assert!(!parse_switch(Some("FALSE")));

        lows_v4::TEST_ON.with(|c| c.set(Some(false)));
        TEST_ON.with(|c| c.set(Some(true)));
        assert!(!enabled());
        lows_v4::TEST_ON.with(|c| c.set(Some(true)));
        assert!(enabled());
        TEST_ON.with(|c| c.set(Some(false)));
        assert!(!enabled());
        TEST_ON.with(|c| c.set(None));
        lows_v4::TEST_ON.with(|c| c.set(None));
    }

    #[test]
    fn buffer_format_info_accepts_color_formats_and_rejects_depth_and_rgb32() {
        assert_eq!(buffer_format_info(vk::Format::BC7_SRGB_BLOCK), Some((16, true)));
        assert_eq!(buffer_format_info(vk::Format::BC1_RGBA_UNORM_BLOCK), Some((8, true)));
        assert_eq!(buffer_format_info(vk::Format::R8G8B8A8_SRGB), Some((4, false)));
        assert_eq!(buffer_format_info(vk::Format::A8_UNORM), Some((1, false)));
        assert_eq!(buffer_format_info(vk::Format::B5G6R5_UNORM_PACK16), Some((2, false)));
        assert_eq!(buffer_format_info(vk::Format::R64_UINT), Some((8, false)));
        assert_eq!(buffer_format_info(vk::Format::R64G64_SFLOAT), Some((16, false)));
        // Excluded: depth/stencil, 96-bit RGB32.
        assert_eq!(buffer_format_info(vk::Format::D32_SFLOAT), None);
        assert_eq!(buffer_format_info(vk::Format::D24_UNORM_S8_UINT), None);
        assert_eq!(buffer_format_info(vk::Format::S8_UINT), None);
        assert_eq!(buffer_format_info(vk::Format::R32G32B32_SFLOAT), None);
    }

    #[test]
    fn build_dispatches_handles_3d_slices_with_exact_base_off_and_pz() {
        let tex = Texture::new(&TextureDesc {
            dimension: Dimension::Tex3d,
            width: 32,
            height: 16,
            depth_or_array: 8,
            mips: 2,
            format: 28, // RGBA8_UNORM
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .expect("3d layout");
        let layout = &tex.planes[0].layout;
        let tables = layout.pattern_tables();
        let mut out = SmallVec::new();
        assert!(build_dispatches(layout, true, 0, 2, 0, 1, 0x1000, 0x2000, false, 0, &mut out));
        // Mip 0: 8 slices, mip 1: 4 slices => 12 dispatches total.
        assert_eq!(out.len(), 12);
        let p0 = layout.detile_params(0, 0).unwrap();
        for z in 0..8u32 {
            let d = &out[z as usize];
            assert_eq!((d.mip, d.layer), (0, z));
            let push: PushParams = bytemuck::pod_read_unaligned(&d.push_bytes);
            let slice = z / p0.slab.max(1);
            let inner = (z % p0.slab.max(1)) as usize;
            let expected_base = slice.wrapping_mul(p0.slice_size).wrapping_add(p0.mip_offset);
            let expected_pz = tables[2].get(inner).copied().unwrap_or(0);
            assert_eq!(push.base_off, expected_base);
            assert_eq!(push.pz, expected_pz);
            assert_eq!(push.elem_bytes, 4);
        }
        assert_eq!((out[8].mip, out[8].layer), (1, 0));
        assert_eq!((out[11].mip, out[11].layer), (1, 3));
    }

    #[test]
    fn build_dispatches_handles_1d_array_and_linear_3d() {
        let tex1d = Texture::new(&TextureDesc {
            dimension: Dimension::Tex1d,
            width: 128,
            height: 1,
            depth_or_array: 2,
            mips: 3,
            format: 61, // R8_UNORM
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .expect("1d layout");
        let mut out = SmallVec::new();
        assert!(build_dispatches(&tex1d.planes[0].layout, false, 0, 3, 0, 2, 0x1000, 0x2000, false, 0, &mut out));
        assert_eq!(out.len(), 6);
        assert_eq!((out[0].mip, out[0].layer, out[0].height_blocks), (0, 0, 1));
        assert_eq!((out[3].mip, out[3].layer, out[3].width_blocks), (0, 1, 128));

        let tex3d_lin = Texture::new(&TextureDesc {
            dimension: Dimension::Tex3d,
            width: 16,
            height: 8,
            depth_or_array: 4,
            mips: 1,
            format: 28,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .expect("linear 3d");
        assert!(build_dispatches(&tex3d_lin.planes[0].layout, true, 0, 1, 0, 1, 0x4000, 0x2000, false, 0, &mut out));
        assert_eq!(out.len(), 4);
        let p_last: PushParams = bytemuck::pod_read_unaligned(&out[3].push_bytes);
        let p0 = tex3d_lin.planes[0].layout.detile_params(0, 0).unwrap();
        assert_eq!(p_last.base_off, 3 * p0.slice_size + p0.mip_offset);
    }

    #[test]
    fn counters_export_buffered_fields() {
        let mut fields = Vec::new();
        lows_v4::export_counters(&mut fields);
        for key in [
            "lows_v4.gpu_detile_buffered_runs",
            "lows_v4.gpu_detile_buffered_bytes",
            "lows_v4.gpu_detile_buffered_failures",
        ] {
            assert!(fields.iter().any(|(k, _)| k == key), "missing {key}");
        }
    }
}
