//! P5(b) GPU texture detile compute dispatcher (`VICTORY_TEX_GPU_DETILE`).
//!
//! Dispatches `victory_spirv`-built compute shaders that read tiled or linear
//! BC1..BC7 blocks and uncompressed 1/2/4/8/16-byte color texels directly from
//! P3 64-bit `PhysicalStorageBuffer` addresses — including multi-page scattered
//! `XMemMapPhysicalPagesScatter` textures via a 64 KiB page BDA table — and
//! write directly into an integer storage view (`R8_UINT`, `R16_UINT`,
//! `R32_UINT`, `R32G32_UINT`, `R32G32B32A32_UINT`).

mod shader;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};
use std::sync::{Arc, OnceLock};
use std::thread::ThreadId;

use parking_lot::{Condvar, Mutex};
use victory_formats::texture::DetileParams;

#[allow(unused_imports)]
pub(crate) use shader::{detile_spirv, retile_spirv};

const PAGE_BYTES: u64 = 64 * 1024;
const FLAG_LINEAR: u32 = 1;
const FLAG_SCATTERED: u32 = 2;

#[derive(Default)]
struct PendingState {
    by_key: Option<HashMap<usize, ThreadId>>,
    by_image: Option<HashMap<u64, ThreadId>>,
}

static PENDING_COUNT: AtomicUsize = AtomicUsize::new(0);
static PENDING: Mutex<PendingState> = Mutex::new(PendingState { by_key: None, by_image: None });
static PENDING_CV: Condvar = Condvar::new();

pub(crate) fn in_batch() -> bool {
    enabled() && victory_vulkan::detile::in_batch()
}

pub(crate) fn mark_pending_owner(key: usize, image_raw: u64) {
    let tid = std::thread::current().id();
    let mut g = PENDING.lock();
    g.by_key.get_or_insert_with(HashMap::new).insert(key, tid);
    if image_raw != 0 {
        g.by_image.get_or_insert_with(HashMap::new).insert(image_raw, tid);
    }
    let len = g.by_key.as_ref().map_or(0, HashMap::len) + g.by_image.as_ref().map_or(0, HashMap::len);
    PENDING_COUNT.store(len, Release);
}

pub(crate) fn unmark_pending_owner(key: usize, image_raw: u64) {
    if PENDING_COUNT.load(Acquire) == 0 {
        return;
    }
    let tid = std::thread::current().id();
    let mut g = PENDING.lock();
    let mut changed = g.by_key.as_mut().is_some_and(|m| m.get(&key) == Some(&tid) && m.remove(&key).is_some());
    if image_raw != 0 && g.by_image.as_mut().is_some_and(|m| m.get(&image_raw) == Some(&tid) && m.remove(&image_raw).is_some()) {
        changed = true;
    }
    if changed {
        let len = g.by_key.as_ref().map_or(0, HashMap::len) + g.by_image.as_ref().map_or(0, HashMap::len);
        PENDING_COUNT.store(len, Release);
        PENDING_CV.notify_all();
    }
}

fn clear_thread_pending(me: ThreadId) -> Vec<usize> {
    if PENDING_COUNT.load(Acquire) == 0 {
        return Vec::new();
    }
    let mut removed = Vec::new();
    let mut g = PENDING.lock();
    if let Some(m) = g.by_key.as_mut() {
        m.retain(|&k, &mut tid| if tid == me { removed.push(k); false } else { true });
    }
    if let Some(m) = g.by_image.as_mut() {
        m.retain(|_, &mut tid| tid != me);
    }
    let len = g.by_key.as_ref().map_or(0, HashMap::len) + g.by_image.as_ref().map_or(0, HashMap::len);
    PENDING_COUNT.store(len, Release);
    PENDING_CV.notify_all();
    removed
}

pub(crate) fn flush_batch_and_clear(device: &victory_vulkan::device::Device) -> Result<(), Vec<usize>> {
    let res = victory_vulkan::detile::flush_batch(device);
    let cleared = clear_thread_pending(std::thread::current().id());
    if res.is_ok() { Ok(()) } else { Err(cleared) }
}

fn wait_pending(find: impl Fn(&PendingState) -> Option<ThreadId>) {
    if PENDING_COUNT.load(Acquire) == 0 {
        return;
    }
    let me = std::thread::current().id();
    let mut g = PENDING.lock();
    while let Some(tid) = find(&g) {
        if tid == me {
            drop(g);
            if let Some(r) = crate::record::shared() {
                let _ = flush_batch_and_clear(r.device());
            } else {
                victory_vulkan::detile::abort_batch();
                clear_thread_pending(me);
            }
            return;
        }
        PENDING_CV.wait(&mut g);
    }
}

pub(crate) fn wait_if_pending_owner(key: usize) {
    wait_pending(|g| g.by_key.as_ref().and_then(|m| m.get(&key).copied()));
}

pub(crate) fn wait_if_pending_image(image_raw: u64) {
    if image_raw != 0 {
        wait_pending(|g| g.by_image.as_ref().and_then(|m| m.get(&image_raw).copied()));
    }
}

pub(crate) struct BatchScope(bool);

impl BatchScope {
    pub(crate) fn begin() -> Self { victory_vulkan::detile::begin_batch(); Self(true) }
    pub(crate) fn finish(mut self, device: Option<&victory_vulkan::device::Device>) -> Result<(), Vec<usize>> {
        self.0 = false;
        let res = match device {
            Some(dev) => victory_vulkan::detile::end_batch(dev),
            None => { victory_vulkan::detile::abort_batch(); Ok(()) }
        };
        let cleared = clear_thread_pending(std::thread::current().id());
        if res.is_ok() { Ok(()) } else { Err(cleared) }
    }
}

impl Drop for BatchScope {
    fn drop(&mut self) {
        if self.0 { victory_vulkan::detile::abort_batch(); clear_thread_pending(std::thread::current().id()); }
    }
}

/// Whether P5(b) GPU detile is enabled (default ON; `VICTORY_TEX_GPU_DETILE=0`
/// opts out). Automatically falls back to CPU detile when a texture uses an
/// unsupported format/swizzle or cannot be covered by P3 GPU imports.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_TEX_GPU_DETILE").is_some_and(|v| v == "0"))
}

fn shaders() -> victory_vulkan::detile::DetileShaders<'static> {
    static ALL: OnceLock<[Vec<u8>; 5]> = OnceLock::new();
    let s = ALL.get_or_init(|| [1, 2, 4, 8, 16].map(shader::detile_spirv_bytes));
    victory_vulkan::detile::DetileShaders { b1: &s[0], b2: &s[1], b4: &s[2], b8: &s[3], b16: &s[4] }
}

enum GpuSource {
    Contiguous {
        bda: u64,
        pin: Option<Arc<victory_vulkan::mirror::Held>>,
    },
    Scattered {
        page_bdas: Vec<u64>,
        first_offset: u32,
        pins: Vec<Arc<victory_vulkan::mirror::Held>>,
    },
}

/// Resolves `[addr, addr + reads)` into either a single contiguous GPU device
/// address or a per-64-KiB-page BDA table for `XMemMapPhysicalPagesScatter`
/// textures spanning non-contiguous physical runs.
fn resolve_gpu_source(addr: u64, reads: u64, elem_bytes: u32) -> Option<GpuSource> {
    if reads == 0 {
        return None;
    }
    // 1B/2B shaders read their enclosing 4-byte aligned word (`elem_addr & !3`).
    if elem_bytes < 4 && (addr & 3) != 0 {
        return None;
    }
    let cover_len = if elem_bytes < 4 {
        reads.next_multiple_of(4)
    } else {
        reads
    };
    if let Some((bda, pin)) = crate::resource::device_address_covered(addr, cover_len) {
        return Some(GpuSource::Contiguous { bda, pin });
    }
    crate::resource::import_at(addr);
    if let Some((bda, pin)) = crate::resource::device_address_covered(addr, cover_len) {
        return Some(GpuSource::Contiguous { bda, pin });
    }

    // Scattered fallback: resolve each 64 KiB virtual page separately.
    let first_offset = (addr & (PAGE_BYTES - 1)) as u32;
    let total_rel = u64::from(first_offset).checked_add(cover_len)?;
    if total_rel > u64::from(u32::MAX) {
        return None;
    }
    let num_pages = total_rel.div_ceil(PAGE_BYTES) as usize;
    if num_pages <= 1 || num_pages > 65_536 {
        return None;
    }
    let end_va = addr.checked_add(cover_len)?;
    let base_page_va = addr & !(PAGE_BYTES - 1);
    let mut page_bdas = Vec::with_capacity(num_pages);
    let mut pins: Vec<Arc<victory_vulkan::mirror::Held>> = Vec::new();
    for k in 0..num_pages {
        let (seg_va, seg_len) = if k == 0 {
            (addr, (PAGE_BYTES - u64::from(first_offset)).min(cover_len))
        } else {
            let va = base_page_va + (k as u64) * PAGE_BYTES;
            (va, (end_va - va).min(PAGE_BYTES))
        };
        let (seg_bda, seg_pin) = match crate::resource::device_address_covered(seg_va, seg_len) {
            Some(pair) => pair,
            None => {
                crate::resource::import_at(seg_va);
                crate::resource::device_address_covered(seg_va, seg_len)?
            }
        };
        let page_base = if k == 0 {
            seg_bda.checked_sub(u64::from(first_offset))?
        } else {
            seg_bda
        };
        page_bdas.push(page_base);
        if let Some(arc) = seg_pin
            && !pins.iter().any(|existing| Arc::ptr_eq(existing, &arc))
        {
            pins.push(arc);
        }
    }
    Some(GpuSource::Scattered {
        page_bdas,
        first_offset,
        pins,
    })
}

/// Attempts to detile every mip (`base..d.mips + mip_shift`) and layer
/// (`0..d.layers`) of `image` directly on the GPU from P3 device memory at
/// `addr`.
///
/// Returns `true` when the GPU compute dispatch was submitted (the caller
/// skips CPU detiling and staging upload); returns `false` when any
/// precondition is not met so the caller falls back cleanly to the CPU path.
pub(crate) fn try_detile_gpu(
    device: &victory_vulkan::device::Device,
    image: &victory_vulkan::image::Image,
    addr: u64,
    desc: &crate::resource::ResourceDesc,
    base: u32,
    mip_shift: u32,
) -> bool {
    try_detile_gpu_in(device, image, addr, desc, base, mip_shift, false)
}

/// [`try_detile_gpu`] into an image that already holds texels (`in_place`:
/// see `victory_vulkan::detile::run_detile_in_place`).
pub(crate) fn try_detile_gpu_in(
    device: &victory_vulkan::device::Device,
    image: &victory_vulkan::image::Image,
    addr: u64,
    desc: &crate::resource::ResourceDesc,
    base: u32,
    mip_shift: u32,
    in_place: bool,
) -> bool {
    static DONE: AtomicU64 = AtomicU64::new(0);
    static SCATTERED_DONE: AtomicU64 = AtomicU64::new(0);
    static FAILED: AtomicU64 = AtomicU64::new(0);
    static FALLBACK_NO_VIEW: AtomicU64 = AtomicU64::new(0);
    static FALLBACK_NO_LAYOUT: AtomicU64 = AtomicU64::new(0);
    static FALLBACK_UNCOVERED: AtomicU64 = AtomicU64::new(0);
    static FALLBACK_PARAMS: AtomicU64 = AtomicU64::new(0);

    if !enabled() {
        return false;
    }
    let _gpu_detile = crate::counters::time(crate::counters::Stage::GpuDetile);
    let d = image.description();
    if !d.is_2d() || !d.block_view_compatible {
        FALLBACK_NO_VIEW.fetch_add(1, Relaxed);
        return false;
    }
    let Some(view_format) = victory_vulkan::image::detile_view_format(d.format) else {
        FALLBACK_NO_VIEW.fetch_add(1, Relaxed);
        return false;
    };
    let Some(expected_elem) = victory_vulkan::image::detile_view_bytes(view_format) else {
        FALLBACK_NO_VIEW.fetch_add(1, Relaxed);
        return false;
    };
    let Some(texture) = crate::resource::texture_layout(desc).filter(|t| t.planes.len() == 1)
    else {
        FALLBACK_NO_LAYOUT.fetch_add(1, Relaxed);
        return false;
    };
    let layout = &texture.planes[0].layout;
    if layout.desc.element_bytes != expected_elem {
        FALLBACK_NO_LAYOUT.fetch_add(1, Relaxed);
        return false;
    }
    // XOR modes have no separable column/row tables: the CPU walks them
    // (`Layout::detile_params` refuses them too). Before any source import.
    if layout.desc.swizzle.xor() {
        FALLBACK_PARAMS.fetch_add(1, Relaxed);
        return false;
    }
    let reads = if base > 0 {
        layout.bytes_from(base)
    } else {
        texture.size
    };
    let Some(source) = crate::phys::vram_tiles::without_promotion(|| {
        resolve_gpu_source(addr, reads, expected_elem)
    }) else {
        FALLBACK_UNCOVERED.fetch_add(1, Relaxed);
        return false;
    };

    let tables = layout.pattern_tables();
    let is_linear = layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR;
    let table_words: smallvec::SmallVec<[u32; 128]> = if is_linear {
        smallvec::smallvec![0, 0]
    } else {
        let bw = layout.block[0].max(1) as usize;
        let bh = layout.block[1].max(1) as usize;
        if tables[0].len() < bw || tables[1].len() < bh {
            FALLBACK_PARAMS.fetch_add(1, Relaxed);
            return false;
        }
        let mut v = smallvec::SmallVec::with_capacity(bw + bh);
        v.extend_from_slice(&tables[0][..bw]);
        v.extend_from_slice(&tables[1][..bh]);
        v
    };
    let all_shaders = shaders();
    let Ok(tables_bda) =
        victory_vulkan::detile::upload_pattern_table(device, all_shaders, &table_words)
    else {
        return false;
    };

    let (src_bda, scattered, first_offset) = match &source {
        GpuSource::Contiguous { bda, .. } => (*bda, false, 0u32),
        GpuSource::Scattered { first_offset, .. } => (0u64, true, *first_offset),
    };

    let orig_mips = d.mips + mip_shift;
    let count = orig_mips.saturating_sub(base) as usize * d.layers as usize;
    let mut dispatches = smallvec::SmallVec::<[victory_vulkan::detile::DetileDispatch; 8]>::with_capacity(count);
    for layer in 0..d.layers {
        for mip in base..orig_mips {
            let Some(p) = layout.detile_params(mip, layer) else {
                FALLBACK_PARAMS.fetch_add(1, Relaxed);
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
            dispatches.push(victory_vulkan::detile::DetileDispatch {
                mip: mip - mip_shift,
                layer,
                width_blocks: p.width,
                height_blocks: p.height,
                push_bytes,
            });
        }
    }
    if dispatches.is_empty() {
        return false;
    }
    let (page_bdas, keep_alive): (&[u64], Option<Box<dyn Send>>) = match &source {
        GpuSource::Contiguous { pin, .. } => (
            &[],
            pin.as_ref().map(|arc| Box::new(Arc::clone(arc)) as Box<dyn Send>),
        ),
        GpuSource::Scattered {
            page_bdas, pins, ..
        } => (
            page_bdas.as_slice(),
            (!pins.is_empty()).then(|| Box::new(pins.clone()) as Box<dyn Send>),
        ),
    };
    let running = crate::counters::time(crate::counters::Stage::DetileRun);
    let run = if in_place {
        victory_vulkan::detile::run_detile_in_place
    } else {
        victory_vulkan::detile::run_detile
    };
    let ran = run(
        device,
        image,
        view_format,
        all_shaders,
        &dispatches,
        page_bdas,
        keep_alive,
    );
    running.done();
    match ran {
        Ok(()) => {
            let n = DONE.fetch_add(1, Relaxed) + 1;
            let scat = if scattered {
                SCATTERED_DONE.fetch_add(1, Relaxed) + 1
            } else {
                SCATTERED_DONE.load(Relaxed)
            };
            if n == 1 || n.is_power_of_two() {
                tracing::info!(
                    textures = n,
                    scattered = scat,
                    dispatches = dispatches.len(),
                    format = ?d.format,
                    fb_no_view = FALLBACK_NO_VIEW.load(Relaxed),
                    fb_no_layout = FALLBACK_NO_LAYOUT.load(Relaxed),
                    fb_uncovered = FALLBACK_UNCOVERED.load(Relaxed),
                    fb_params = FALLBACK_PARAMS.load(Relaxed),
                    batches = victory_vulkan::detile::batch_stats().0,
                    pool_wait_us = victory_vulkan::detile::batch_stats().2,
                    "P5(b) GPU detile: textures detiled directly on GPU"
                );
            }
            true
        }
        Err(why) => {
            let n = FAILED.fetch_add(1, Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                tracing::warn!(%why, failed = n, "P5(b) GPU detile failed; falling back to CPU");
            }
            false
        }
    }
}

/// Push-constant payload for one 2D mip/slice detile dispatch (72 bytes, <= 128 B).
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct PushParams {
    pub src_addr: u64,
    pub tables_addr: u64,
    pub flags: u32,       // bit 0: linear, bit 1: scattered 64 KiB page table
    pub elem_bytes: u32,  // 1, 2, 4, 8, or 16
    pub width: u32,       // in elements (BC blocks or uncompressed texels)
    pub height: u32,      // in elements
    pub base_off: u32,    // slice * slice_size + mip_offset
    pub pitch: u32,       // padded width in elements
    pub bw: u32,          // micro-tile width in elements
    pub bh: u32,          // micro-tile height in elements
    pub block_log2: u32,  // log2(tile bytes)
    pub tail_x: u32,
    pub tail_y: u32,
    pub pz: u32,          // pre-looked-up tables[2][inner]
    pub pitch_tiles: u32, // pitch / bw (precomputed on CPU)
    pub first_offset: u32, // addr & 0xFFFF when scattered, else 0
}

impl PushParams {
    pub(crate) fn from_detile(
        src_addr: u64,
        tables_addr: u64,
        p: &DetileParams,
        tables: [&[u32]; 3],
        scattered: bool,
        first_offset: u32,
    ) -> Self {
        let z = p.first;
        let slice = z / p.slab.max(1);
        let inner = (z % p.slab.max(1)) as usize;
        let base_off = slice
            .wrapping_mul(p.slice_size)
            .wrapping_add(p.mip_offset);
        let pz = tables[2].get(inner).copied().unwrap_or(0);
        let bw = p.block_w.max(1);
        let flags = (if p.linear { FLAG_LINEAR } else { 0 })
            | (if scattered { FLAG_SCATTERED } else { 0 });
        Self {
            src_addr,
            tables_addr,
            flags,
            elem_bytes: p.element_bytes,
            width: p.width,
            height: p.height,
            base_off,
            pitch: p.pitch,
            bw,
            bh: p.block_h.max(1),
            block_log2: p.block_log2,
            tail_x: p.tail_x,
            tail_y: p.tail_y,
            pz,
            pitch_tiles: p.pitch / bw,
            first_offset: if scattered { first_offset } else { 0 },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::block_view::BlockView;
    use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

    #[test]
    fn detile_spirv_all_widths_and_retile_pass_spirv_val() {
        let _serial = crate::test_serial::lock();
        assert_eq!(
            std::mem::size_of::<PushParams>(),
            victory_vulkan::detile::PUSH_BYTES
        );
        for elem_bytes in [1u32, 2, 4, 8, 16] {
            let spv = shader::detile_spirv_bytes(elem_bytes);
            assert_eq!(spv.len() % 4, 0);
            match victory_spirv_emit::validate::validate(&spv) {
                victory_spirv_emit::validate::Validity::Valid
                | victory_spirv_emit::validate::Validity::Unavailable => {}
                victory_spirv_emit::validate::Validity::Invalid(why) => {
                    panic!("P5(b) detile SPIR-V ({elem_bytes}B) failed spirv-val: {why}");
                }
            }
        }
        for view in [BlockView::R32G32, BlockView::R32G32B32A32] {
            for (kind, spv) in [("detile", detile_spirv(view)), ("retile", retile_spirv(view))] {
                assert_eq!(spv.len() % 4, 0);
                match victory_spirv_emit::validate::validate(&spv) {
                    victory_spirv_emit::validate::Validity::Valid
                    | victory_spirv_emit::validate::Validity::Unavailable => {}
                    victory_spirv_emit::validate::Validity::Invalid(why) => {
                        panic!("P5(b)/P9 {kind} SPIR-V ({view:?}) failed spirv-val: {why}");
                    }
                }
            }
        }
    }

    #[test]
    fn expanded_uncompressed_and_scattered_push_params_match_layout() {
        let _serial = crate::test_serial::lock();
        // RGBA8 (4B), R16F (2B), R8 (1B), RGBA16F (8B), RGBA32F (16B) all have
        // matching `detile_view_format` <-> `layout.desc.element_bytes`.
        let cases = [
            (61u32, 1u32, Swizzle::SW_4KB_S),  // R8_UNORM
            (54, 2, Swizzle::SW_4KB_S),        // R16_FLOAT
            (28, 4, Swizzle::SW_4KB_S),        // R8G8B8A8_UNORM
            (28, 4, Swizzle::LINEAR),          // linear RGBA8
            (10, 8, Swizzle::SW_64KB_S),       // R16G16B16A16_FLOAT
            (2, 16, Swizzle::SW_64KB_S),       // R32G32B32A32_FLOAT
            (98, 16, Swizzle::SW_4KB_S),       // BC7_UNORM
        ];
        for (dxgi, expected_bytes, swizzle) in cases {
            let vk_fmt = victory_vulkan::format::from_console(dxgi).expect("vk fmt");
            let vf = victory_vulkan::image::detile_view_format(vk_fmt).expect("detile view");
            assert_eq!(
                victory_vulkan::image::detile_view_bytes(vf),
                Some(expected_bytes),
                "dxgi={dxgi}"
            );
            let tex = Texture::new(&TextureDesc {
                dimension: Dimension::Tex2d,
                width: 256,
                height: 128,
                depth_or_array: 2,
                mips: 5,
                format: dxgi,
                samples: 1,
                swizzle,
            })
            .expect("texture layout");
            let layout = &tex.planes[0].layout;
            assert_eq!(layout.desc.element_bytes, expected_bytes);
            let tables = layout.pattern_tables();
            let p = layout.detile_params(2, 1).expect("detile params");
            let contig = PushParams::from_detile(0x1000, 0x2000, &p, tables, false, 0x400);
            assert_eq!(contig.flags & FLAG_SCATTERED, 0);
            assert_eq!(contig.first_offset, 0);
            assert_eq!(contig.elem_bytes, expected_bytes);
            let scat = PushParams::from_detile(0x3000, 0x2000, &p, tables, true, 0x400);
            assert_eq!(scat.flags & FLAG_SCATTERED, FLAG_SCATTERED);
            assert_eq!(scat.first_offset, 0x400);
            assert_eq!(scat.flags & FLAG_LINEAR, u32::from(swizzle == Swizzle::LINEAR));
        }
    }
}
