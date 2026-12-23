//! P5(b) GPU texture detile compute dispatcher (`VICTORY_TEX_GPU_DETILE`).
//!
//! Dispatches `victory_spirv`-built compute shaders that read tiled or linear
//! BC1..BC7 blocks and uncompressed 1/2/4/8/16-byte color texels directly from
//! P3 64-bit `PhysicalStorageBuffer` addresses — including multi-page scattered
//! `XMemMapPhysicalPagesScatter` textures via a 64 KiB page BDA table — and
//! write directly into an integer storage view (`R8_UINT`, `R16_UINT`,
//! `R32_UINT`, `R32G32_UINT`, `R32G32B32A32_UINT`).

mod pending;
mod shader;

use std::cell::{OnceCell, RefCell};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use ash::vk::Handle;
use rustc_hash::FxHashSet;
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
        page_bdas: PageBdaScratch,
        first_offset: u32,
        pins: PinVec<victory_vulkan::mirror::Held>,
    },
}

/// Steps across `[addr, addr + cover_len)` in 64 KiB pages, advancing over
/// every consecutive page covered by a single `resolve_span` result with zero
/// extra lock acquisitions or `Arc::clone`s.
fn resolve_scattered_pages<T>(
    addr: u64,
    cover_len: u64,
    page_bdas: &mut Vec<u64>,
    pins: &mut PinVec<T>,
    mut resolve_span: impl FnMut(u64, u64) -> Option<(u64, u64, Option<Arc<T>>)>,
) -> Option<u32> {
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
    page_bdas.clear();
    if page_bdas.capacity() < num_pages {
        page_bdas.reserve(num_pages - page_bdas.len());
    }
    pins.clear();
    let mut last_pin_ptr: usize = 0;
    let mut pin_set: Option<FxHashSet<usize>> = None;
    let mut k = 0usize;
    while k < num_pages {
        let (seg_va, seg_len) = if k == 0 {
            (addr, (PAGE_BYTES - u64::from(first_offset)).min(cover_len))
        } else {
            let va = base_page_va + (k as u64) * PAGE_BYTES;
            (va, (end_va - va).min(PAGE_BYTES))
        };
        let (seg_bda, avail, seg_pin) = resolve_span(seg_va, seg_len)?;
        let covered_end_va = seg_va.saturating_add(avail);
        let page_base = if k == 0 {
            seg_bda.checked_sub(u64::from(first_offset))?
        } else {
            seg_bda
        };
        page_bdas.push(page_base);
        k += 1;
        while k < num_pages {
            let next_va = base_page_va + (k as u64) * PAGE_BYTES;
            let next_seg_len = (end_va - next_va).min(PAGE_BYTES);
            if next_va >= covered_end_va || covered_end_va - next_va < next_seg_len {
                break;
            }
            page_bdas.push(seg_bda.checked_add(next_va - seg_va)?);
            k += 1;
        }
        if let Some(arc) = seg_pin {
            let ptr = Arc::as_ptr(&arc) as usize;
            if ptr != last_pin_ptr {
                last_pin_ptr = ptr;
                if let Some(set) = pin_set.as_mut() {
                    if set.insert(ptr) {
                        pins.push(arc);
                    }
                } else if !pins.iter().any(|existing| Arc::ptr_eq(existing, &arc)) {
                    pins.push(arc);
                    if pins.len() >= 8 {
                        let mut set = FxHashSet::with_capacity_and_hasher(
                            pins.len() * 2,
                            Default::default(),
                        );
                        for p in pins.iter() {
                            set.insert(Arc::as_ptr(p) as usize);
                        }
                        pin_set = Some(set);
                    }
                }
            }
        }
    }
    Some(first_offset)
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
    // Batched detile runs on its own timeline (not tracked by `sparse_window::ORDER`), so reading
    // an unpinned `vram_tiles` sparse-window BDA can race with tile demotion and read zeros.
    // Demote any overlapping tiles (e.g. partial boundary pages or `inplace::remake`) first so
    // the source resolves strictly to pinned `MIRRORS`/`IMPORTS` backing memory.
    // Holding `_pin` blocks any concurrent promotion across the whole `[addr, addr + cover_len)`
    // range (re-checked under `REG` in `vram_tiles_batch`), so the scattered fallback below does
    // not need to re-pin, re-check `owns`, or demote per 64 KiB page.
    let _pin = crate::phys::vram_tiles::pin_host_import(addr, cover_len);
    if crate::phys::vram_tiles::owns(addr, cover_len) {
        let _ = crate::phys::vram_tiles::demote_for_texture(addr, cover_len);
        if crate::phys::vram_tiles::owns(addr, cover_len) {
            return None;
        }
    }
    if let Some((bda, pin)) = crate::resource::device_address_pinned(addr, cover_len) {
        return Some(GpuSource::Contiguous { bda, pin });
    }
    crate::resource::import_at(addr);
    if let Some((bda, pin)) = crate::resource::device_address_pinned(addr, cover_len) {
        return Some(GpuSource::Contiguous { bda, pin });
    }

    // Scattered fallback: step through `[addr, addr + cover_len)` by covering span.
    let mut page_bdas = PageBdaScratch::take(0);
    let mut pins: PinVec<victory_vulkan::mirror::Held> = PinVec::new();
    let first_offset = resolve_scattered_pages(
        addr,
        cover_len,
        &mut page_bdas.0,
        &mut pins,
        |seg_va, seg_len| match crate::resource::device_address_pinned_span(seg_va, seg_len) {
            Some(span) => Some(span),
            None => {
                crate::resource::import_at(seg_va);
                crate::resource::device_address_pinned_span(seg_va, seg_len)
            }
        },
    )?;
    Some(GpuSource::Scattered {
        page_bdas,
        first_offset,
        pins,
    })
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
    if addr < 0x10000 || reads == 0 {
        FALLBACK_UNCOVERED.fetch_add(1, Relaxed);
        return false;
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

    let tables = layout.pattern_tables();
    let is_linear = layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR;
    let pattern_key = if is_linear {
        PatternKey { p0: 0, p1: 0, lens: u64::MAX }
    } else {
        let bw = layout.block[0].max(1) as usize;
        let bh = layout.block[1].max(1) as usize;
        if tables[0].len() < bw || tables[1].len() < bh {
            FALLBACK_PARAMS.fetch_add(1, Relaxed);
            return false;
        }
        // `Layout::pattern` points into immutable `'static` `SwizzlePattern` tables.
        PatternKey {
            p0: tables[0].as_ptr() as usize,
            p1: tables[1].as_ptr() as usize,
            lens: (bw as u64) | ((bh as u64) << 32),
        }
    };
    let all_shaders = shaders();
    let device_raw = device.device().handle().as_raw();
    let cached_bda = PATTERN_BDA_CACHE.with(|cell| {
        cell.get_or_init(|| RefCell::new(Box::new(PatternBdaCache::new(device_raw))))
            .borrow_mut()
            .get(device_raw, pattern_key)
    });
    let tables_bda = match cached_bda {
        Some(bda) => bda,
        None => {
            let table_words: SmallVec<[u32; 128]> = if is_linear {
                smallvec::smallvec![0, 0]
            } else {
                let bw = layout.block[0].max(1) as usize;
                let bh = layout.block[1].max(1) as usize;
                let mut v = SmallVec::with_capacity(bw + bh);
                v.extend_from_slice(&tables[0][..bw]);
                v.extend_from_slice(&tables[1][..bh]);
                v
            };
            let Ok(bda) =
                victory_vulkan::detile::upload_pattern_table(device, all_shaders, &table_words)
            else {
                return false;
            };
            PATTERN_BDA_CACHE.with(|cell| {
                cell.get_or_init(|| RefCell::new(Box::new(PatternBdaCache::new(device_raw))))
                    .borrow_mut()
                    .insert(device_raw, pattern_key, bda);
            });
            bda
        }
    };

    let (src_bda, scattered, first_offset) = match &source {
        GpuSource::Contiguous { bda, .. } => (*bda, false, 0u32),
        GpuSource::Scattered { first_offset, .. } => (0u64, true, *first_offset),
    };

    let orig_mips = d.mips + mip_shift;
    let count = orig_mips.saturating_sub(base) as usize * d.layers as usize;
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
