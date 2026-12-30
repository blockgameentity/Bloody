//! P5(b) GPU texture detile compute dispatcher (`VICTORY_TEX_GPU_DETILE`).
//!
//! Dispatches `victory_spirv`-built compute shaders that read tiled or linear
//! BC1..BC7 blocks and uncompressed 1/2/4/8/16-byte color texels directly from
//! P3 64-bit `PhysicalStorageBuffer` addresses — including multi-page scattered
//! `XMemMapPhysicalPagesScatter` textures via a 64 KiB page BDA table — and
//! write directly into an integer storage view (`R8_UINT`, `R16_UINT`,
//! `R32_UINT`, `R32G32_UINT`, `R32G32B32A32_UINT`).

mod buffered;
pub(crate) mod lows_v4;
mod pending;
pub(crate) mod ready;
mod shader;
mod source;

use source::{GpuSource, resolve_gpu_source};
#[cfg(test)]
use source::resolve_scattered_pages;

use std::cell::{OnceCell, RefCell};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use ash::vk::Handle;
use smallvec::SmallVec;
use victory_formats::texture::DetileParams;

pub(crate) use pending::{
    BatchScope, flush_batch_and_clear, in_batch, mark_pending_owner, take_flush_request, unmark_pending_owner,
    wait_if_pending_image, wait_if_pending_owner, wait_if_pending_owner_job,
};

#[allow(unused_imports)]
pub(crate) use shader::{detile_spirv, retile_spirv};

const PAGE_BYTES: u64 = 64 * 1024;
const FLAG_LINEAR: u32 = 1;
const FLAG_SCATTERED: u32 = 2;

type PinVec<T> = SmallVec<[Arc<T>; 4]>;

const PATTERN_CACHE_SETS: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
struct PatternKey {
    p0: usize,
    p1: usize,
    lens: u64,
}

impl PatternKey {
    const EMPTY: Self = Self { p0: 0, p1: 0, lens: 0 };

    #[inline]
    fn set(self) -> usize {
        let h = (self.p0 as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (self.p1 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ self.lens.wrapping_mul(0x94d0_49bb_1331_11eb);
        ((h ^ (h >> 32)) as usize) & (PATTERN_CACHE_SETS - 1)
    }
}

struct PatternBdaCache {
    device_raw: u64,
    // 2 ways per 64-byte set (32 total entries, 1 KiB heap-boxed).
    sets: [[(PatternKey, u64); 2]; PATTERN_CACHE_SETS],
}

impl PatternBdaCache {
    fn new(device_raw: u64) -> Self {
        Self {
            device_raw,
            sets: [[(PatternKey::EMPTY, 0); 2]; PATTERN_CACHE_SETS],
        }
    }

    #[inline]
    fn get(&mut self, device_raw: u64, key: PatternKey) -> Option<u64> {
        if self.device_raw != device_raw {
            self.device_raw = device_raw;
            self.sets = [[(PatternKey::EMPTY, 0); 2]; PATTERN_CACHE_SETS];
            return None;
        }
        let s = &mut self.sets[key.set()];
        if s[0].1 != 0 && s[0].0 == key {
            return Some(s[0].1);
        }
        if s[1].1 != 0 && s[1].0 == key {
            s.swap(0, 1);
            return Some(s[0].1);
        }
        None
    }

    #[inline]
    fn insert(&mut self, device_raw: u64, key: PatternKey, bda: u64) {
        if self.device_raw != device_raw {
            self.device_raw = device_raw;
            self.sets = [[(PatternKey::EMPTY, 0); 2]; PATTERN_CACHE_SETS];
        }
        let s = &mut self.sets[key.set()];
        if s[0].1 != 0 && s[0].0 == key {
            s[0].1 = bda;
            return;
        }
        s[1] = s[0];
        s[0] = (key, bda);
    }
}

thread_local! {
    static SCRATCH_PAGE_BDAS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    // Boxed behind OnceCell to keep ELF PT_TLS tiny (8 bytes per thread).
    static PATTERN_BDA_CACHE: OnceCell<RefCell<Box<PatternBdaCache>>> = const { OnceCell::new() };
}

/// Thread-local scratch `Vec<u64>` returned to `SCRATCH_PAGE_BDAS` on drop so
/// scattered textures reuse page-table capacity without per-texture heap allocs.
struct PageBdaScratch(Vec<u64>);

impl PageBdaScratch {
    fn take(cap: usize) -> Self {
        let mut v = SCRATCH_PAGE_BDAS.with(|c| {
            let mut v = c.take();
            v.clear();
            v
        });
        if v.capacity() < cap {
            v.reserve(cap - v.len());
        }
        Self(v)
    }
}

impl Drop for PageBdaScratch {
    fn drop(&mut self) {
        let v = std::mem::take(&mut self.0);
        SCRATCH_PAGE_BDAS.with(|c| {
            if c.borrow().capacity() < v.capacity() {
                c.replace(v);
            }
        });
    }
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_TEX_GPU_DETILE").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether P5(b) GPU detile is enabled (default ON; `VICTORY_TEX_GPU_DETILE=0`
/// opts out). Automatically falls back to CPU detile when a texture uses an
/// unsupported format/swizzle or cannot be covered by P3 GPU imports.
#[inline]
pub(crate) fn enabled() -> bool {
    // 0 = uninitialized, 1 = disabled, 2 = enabled.
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

fn shaders() -> victory_vulkan::detile::DetileShaders<'static> {
    const WIDTHS: [u32; 5] = [1, 2, 4, 8, 16];
    static ALL: OnceLock<[Vec<u8>; 5]> = OnceLock::new();
    static TO_BUFFER: OnceLock<[Vec<u8>; 5]> = OnceLock::new();
    let s = ALL.get_or_init(|| WIDTHS.map(shader::detile_spirv_bytes));
    let t = TO_BUFFER.get_or_init(|| WIDTHS.map(shader::detile_to_buffer_spirv_bytes));
    victory_vulkan::detile::DetileShaders {
        b1: &s[0],
        b2: &s[1],
        b4: &s[2],
        b8: &s[3],
        b16: &s[4],
        to_buffer: [&t[0], &t[1], &t[2], &t[3], &t[4]],
    }
}

/// `resolve_gpu_source` of every texture (`dur.gpu_detile_source.*`): tile pin/demote, the device
/// address lookup and the import of a chunk the first time it is read.
static GPU_SOURCE: victory_vulkan::waitstat::Stat = victory_vulkan::waitstat::Stat::dur_named("gpu_detile_source");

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
    try_detile_layout(device, image, addr, &super::detile::TextureLayout::new(desc), base, mip_shift, in_place)
}

static DONE: AtomicU64 = AtomicU64::new(0);
static SCATTERED_DONE: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static FALLBACK_NO_VIEW: AtomicU64 = AtomicU64::new(0);
static FALLBACK_NOT_2D: AtomicU64 = AtomicU64::new(0);
static FALLBACK_NOT_COMPAT: AtomicU64 = AtomicU64::new(0);
static FALLBACK_NO_VIEW_FMT: AtomicU64 = AtomicU64::new(0);
static VIEWLESS_ROUTE_OK: AtomicU64 = AtomicU64::new(0);
static FALLBACK_NO_LAYOUT: AtomicU64 = AtomicU64::new(0);
static FALLBACK_UNCOVERED: AtomicU64 = AtomicU64::new(0);
static FALLBACK_PARAMS: AtomicU64 = AtomicU64::new(0);

/// Exports granular `gpu_detile.*` fallback counters under `lows_v4`.
pub(super) fn export_fallback_counters(out: &mut Vec<(String, u64)>) {
    for (name, v) in [
        ("done", &DONE),
        ("failed", &FAILED),
        ("fb_no_view", &FALLBACK_NO_VIEW),
        ("fb_not_2d", &FALLBACK_NOT_2D),
        ("fb_not_compat", &FALLBACK_NOT_COMPAT),
        ("fb_no_view_fmt", &FALLBACK_NO_VIEW_FMT),
        ("viewless_route_ok", &VIEWLESS_ROUTE_OK),
        ("fb_no_layout", &FALLBACK_NO_LAYOUT),
        ("fb_uncovered", &FALLBACK_UNCOVERED),
        ("fb_params", &FALLBACK_PARAMS),
    ] {
        out.push((format!("gpu_detile.{name}"), v.load(Relaxed)));
    }
}

pub(super) fn try_detile_layout(
    device: &victory_vulkan::device::Device,
    image: &victory_vulkan::image::Image,
    addr: u64,
    texture: &super::detile::TextureLayout<'_>,
    base: u32,
    mip_shift: u32,
    in_place: bool,
) -> bool {
    if !enabled() {
        return false;
    }
    let _gpu_detile = crate::counters::time(crate::counters::Stage::GpuDetile);
    let d = image.description();
    let fallback_buf = || buffered::try_detile_buffered(device, image, addr, texture, base, mip_shift, in_place);
    if !d.is_2d() {
        if fallback_buf() { return true; }
        FALLBACK_NO_VIEW.fetch_add(1, Relaxed);
        FALLBACK_NOT_2D.fetch_add(1, Relaxed);
        return false;
    }
    let Some(view_format) = victory_vulkan::image::detile_view_format(d.format) else {
        if fallback_buf() { return true; }
        FALLBACK_NO_VIEW.fetch_add(1, Relaxed);
        FALLBACK_NO_VIEW_FMT.fetch_add(1, Relaxed);
        return false;
    };
    let Some(expected_elem) = victory_vulkan::image::detile_view_bytes(view_format) else {
        if fallback_buf() { return true; }
        FALLBACK_NO_VIEW.fetch_add(1, Relaxed);
        FALLBACK_NO_VIEW_FMT.fetch_add(1, Relaxed);
        return false;
    };
    let routed_viewless = if d.block_view_compatible {
        false
    } else if lows_v4::enabled() && lows_v4::can_view_without_block_flag(device, &d, view_format) {
        true
    } else {
        if fallback_buf() { return true; }
        FALLBACK_NO_VIEW.fetch_add(1, Relaxed);
        FALLBACK_NOT_COMPAT.fetch_add(1, Relaxed);
        return false;
    };
    let Some(texture) = texture.get() else {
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
    let orig_mips = d.mips + mip_shift;
    let count = orig_mips.saturating_sub(base) as usize * d.layers as usize;
    if addr < 0x10000 || reads == 0 || count == 0 {
        FALLBACK_UNCOVERED.fetch_add(1, Relaxed);
        return false;
    }
    if !ready::ready() {
        return false;
    }
    let tables = layout.pattern_tables();
    let is_linear = layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR;
    if !is_linear {
        let bw = layout.block[0].max(1) as usize;
        let bh = layout.block[1].max(1) as usize;
        if tables[0].len() < bw || tables[1].len() < bh {
            FALLBACK_PARAMS.fetch_add(1, Relaxed);
            return false;
        }
    }
    let resolving = GPU_SOURCE.time();
    let resolved = crate::phys::vram_tiles::without_promotion(|| {
        resolve_gpu_source(addr, reads, expected_elem)
    });
    drop(resolving);
    let Some(source) = resolved else {
        FALLBACK_UNCOVERED.fetch_add(1, Relaxed);
        return false;
    };

    let all_shaders = shaders();
    let Some(tables_bda) = pattern_table_bda(device, layout, all_shaders) else {
        return false;
    };

    let (src_bda, scattered, first_offset) = match &source {
        GpuSource::Contiguous { bda, .. } => (*bda, false, 0u32),
        GpuSource::Scattered { first_offset, .. } => (0u64, true, *first_offset),
    };

    let mut dispatches = smallvec::SmallVec::<[victory_vulkan::detile::DetileDispatch; 16]>::with_capacity(count);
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
    let (page_bdas_guard, keep_alive): (Option<PageBdaScratch>, Option<Box<dyn Send>>) = match source {
        GpuSource::Contiguous { pin, .. } => (None, pin.map(keep_pin_one)),
        GpuSource::Scattered {
            page_bdas, pins, ..
        } => {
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
            if routed_viewless {
                VIEWLESS_ROUTE_OK.fetch_add(1, Relaxed);
            }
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

/// Looks up or uploads the swizzle pattern table BDA for `layout`.
pub(super) fn pattern_table_bda(
    device: &victory_vulkan::device::Device,
    layout: &victory_formats::texture::Layout,
    all_shaders: victory_vulkan::detile::DetileShaders<'_>,
) -> Option<u64> {
    let tables = layout.pattern_tables();
    let is_linear = layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR;
    let key = if is_linear {
        PatternKey { p0: 0, p1: 0, lens: u64::MAX }
    } else {
        let bw = layout.block[0].max(1) as usize;
        let bh = layout.block[1].max(1) as usize;
        if tables[0].len() < bw || tables[1].len() < bh { return None; }
        PatternKey { p0: tables[0].as_ptr() as usize, p1: tables[1].as_ptr() as usize, lens: (bw as u64) | ((bh as u64) << 32) }
    };
    let raw = device.device().handle().as_raw();
    let hit = PATTERN_BDA_CACHE.with(|c| c.get_or_init(|| RefCell::new(Box::new(PatternBdaCache::new(raw)))).borrow_mut().get(raw, key));
    if let Some(bda) = hit { return Some(bda); }
    let words: SmallVec<[u32; 128]> = if is_linear {
        smallvec::smallvec![0, 0]
    } else {
        let (bw, bh) = (layout.block[0].max(1) as usize, layout.block[1].max(1) as usize);
        let mut v = SmallVec::with_capacity(bw + bh);
        v.extend_from_slice(&tables[0][..bw]);
        v.extend_from_slice(&tables[1][..bh]);
        v
    };
    let bda = victory_vulkan::detile::upload_pattern_table(device, all_shaders, &words).ok()?;
    PATTERN_BDA_CACHE.with(|c| c.get_or_init(|| RefCell::new(Box::new(PatternBdaCache::new(raw)))).borrow_mut().insert(raw, key, bda));
    Some(bda)
}

#[cfg(test)]
mod device_tests;
#[cfg(test)]
mod tests;

/// The imports a detile reads, kept until its submission completes. When the last of them is dropped by the detile
/// the import may already be retired (its retire entry found a live owner and went), and `Held::drop` frees at once,
/// with the guard table that admits it on the GPU and the submissions since the retire still running. Given back to
/// the retired list instead, the last owner leaves the table and is freed after the same waits as any retire
/// (`VICTORY_RETIRE_GROUP=0` = dropped here).
fn keep_pin_one(pin: Arc<victory_vulkan::mirror::Held>) -> Box<dyn Send> {
    struct SinglePin(Option<Arc<victory_vulkan::mirror::Held>>);
    impl Drop for SinglePin {
        fn drop(&mut self) {
            if let Some(pin) = self.0.take() {
                crate::remap::retire_unlisted(pin, 0);
            }
        }
    }
    if crate::remap::group_enabled() {
        Box::new(SinglePin(Some(pin)))
    } else {
        Box::new(pin)
    }
}

fn keep_pins(pins: PinVec<victory_vulkan::mirror::Held>) -> Box<dyn Send> {
    struct Pins(PinVec<victory_vulkan::mirror::Held>);
    impl Drop for Pins {
        fn drop(&mut self) {
            for pin in self.0.drain(..) {
                crate::remap::retire_unlisted(pin, 0);
            }
        }
    }
    if crate::remap::group_enabled() { Box::new(Pins(pins)) } else { Box::new(pins) }
}
