//! Fast CPU texture detile and WC streaming-load helpers.
//!
//! When a texture falls back from P5(b) GPU detile to CPU detile/upload, its
//! guest bytes frequently reside in Write-Combining (WC) memory. Random/scalar
//! reads from WC memory stall the CPU pipeline (~100-300 MB/s), whereas
//! pulling the tiled source once into cached RAM with `x86_64` AVX2 `MOVNTDQA`
//! (`_mm256_stream_load_si256`) runs at 15-25 GB/s before detiling every mip
//! and layer from cached memory (eliminating both random WC reads and double
//! WC reads across mip 0 + lower mips).

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::counters::memory::{Class, Reader};
use crate::resource::ResourceDesc;

/// O14 (opt-in VRAM saver, `VICTORY_MIP_CLAMP=1`): `1` for large (`>= 1024`) read-only placed
/// textures with at least 3 mips so the host `VkImage` skips mip 0 (75% less VRAM, 4x less detile
/// work). **Off by default**: mip 0 is resident and the world is shown at the title's full
/// resolution; the clamp halves it for every eligible texture (it was on by default before).
#[cold]
fn init_mip_clamp(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = clamp_enabled(std::env::var("VICTORY_MIP_CLAMP").ok().as_deref());
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

#[inline]
fn mip_clamp_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_mip_clamp(&ON),
    }
}

fn mip_clamp_shift(desc: &ResourceDesc, has_layout: bool) -> u32 {
    clamp_shift(mip_clamp_enabled(), desc, has_layout)
}

/// Fast path for [`mip_range`]: when `first == 0` and O14 mip clamping is off
/// (the default), both upload base and view start are guaranteed to be `0`
/// without querying `resource::texture_layout`.
#[inline]
pub(super) fn fast_mip_range(first: u32) -> Option<(u32, u32)> {
    fast_mip_range_with(mip_clamp_enabled(), first)
}

#[inline]
pub(super) fn fast_mip_range_with(clamp_on: bool, first: u32) -> Option<(u32, u32)> {
    (first == 0 && !clamp_on).then_some((0, 0))
}

fn clamp_enabled(var: Option<&str>) -> bool {
    var == Some("1")
}

fn clamp_shift(enabled: bool, desc: &ResourceDesc, has_layout: bool) -> u32 {
    u32::from(enabled && has_layout && desc.mip_clamp_eligible())
}

/// Selects the host `VkImage` mip shift: read-only placed textures with a
/// known layout drop all unmapped mips `0..base` directly (even when `base >= 2`);
/// writable textures or missing layouts cap at O14's `wanted_shift`.
pub(super) fn mip_shift_for(desc: &ResourceDesc, has_layout: bool, base: u32) -> u32 {
    let wanted_shift = mip_clamp_shift(desc, has_layout);
    if !desc.gpu_writable() && has_layout {
        base
    } else {
        wanted_shift.min(base)
    }
}

/// Packed levels share upload blocks. The shader still sees the requested
/// level at LOD zero, even when the upload must start at the top of the chain.
pub(super) fn mip_range(
    desc: &ResourceDesc,
    first: u32,
    layout: Option<&victory_formats::texture::Layout>,
) -> (u32, u32) {
    let view = first.max(mip_clamp_shift(desc, layout.is_some()));
    let upload = layout.filter(|_| view > 0).map_or(0, |l| crate::resource::read_from(l, view));
    (upload, view)
}

/// One layout lookup for mip selection, source sizing and detile (including
/// CPU fallback). Keep this local to a single bind: a new bind must observe
/// the current console mode. Plain mip-zero view hits never force the cell.
pub(super) struct TextureLayout<'a> {
    desc: &'a ResourceDesc,
    cached: std::cell::OnceCell<Option<std::sync::Arc<victory_formats::texture::Texture>>>,
}

impl<'a> TextureLayout<'a> {
    pub(super) fn new(desc: &'a ResourceDesc) -> Self {
        Self { desc, cached: Default::default() }
    }

    pub(super) fn get(&self) -> Option<&victory_formats::texture::Texture> {
        self.cached
            .get_or_init(|| crate::resource::texture_layout(self.desc).filter(|t| t.planes.len() == 1))
            .as_deref()
    }
}

/// Whether the memory of a linear layout starts with mip 0 as packed rows. Linear mips lie smallest
/// first, so with more than one mip 0 is not at the start.
pub(super) fn starts_packed(layout: &victory_formats::texture::Layout) -> bool {
    layout.mips.first().is_none_or(|m| m.offset == 0 && m.pitch == m.width && m.rows == m.height && m.depth <= 1)
}

/// Returns `true` when `addr` lives in a Write-Combining or Uncached guest
/// memory reservation where scalar/strided CPU reads are severely penalized.
#[inline]
pub(crate) fn is_uncached_wc(addr: u64) -> bool {
    matches!(
        crate::counters::memory::classify(addr),
        Class::WriteCombined | Class::Uncached
    )
}

#[cold]
fn init_blood_detile(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = victory_blood::detile_swizzle::supported()
        && std::env::var_os("VICTORY_BLOOD_DETILE").is_none_or(|v| v != "0");
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether Blood's zero-trap AVX2 detile/swizzle/row-pack kernels are enabled (`VICTORY_BLOOD_DETILE=0` disables).
#[inline]
pub(crate) fn blood_detile_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init_blood_detile(&ON),
    }
}

/// Detiles one subresource into `linear`, using `victory_blood::detile_v3::detile` by default
/// (AVX2+BMI1+BMI2 gated; `VICTORY_BLOOD_DETILE_V3=0|off|false` falls back to `detile_v2`;
/// `VICTORY_BLOOD_DETILE_V2=0|off|false` falls back to `detile_swizzle`;
/// `VICTORY_BLOOD_DETILE=0` disables all Blood detile kernels) and falling back to [`victory_formats::texture::Layout::detile`].
#[inline]
pub(crate) fn detile_into(
    layout: &victory_formats::texture::Layout,
    tiled: &[u8],
    mip: u32,
    slice: u32,
    linear: &mut [u8],
    row_pitch: usize,
    depth_pitch: usize,
) -> Result<(), victory_formats::texture::Error> {
    if blood_detile_enabled() {
        if victory_blood::detile_v3::enabled()
            && victory_blood::detile_v3::detile(layout, tiled, mip, slice, linear, row_pitch, depth_pitch)
        {
            return Ok(());
        }
        if victory_blood::detile_v2::enabled()
            && victory_blood::detile_v2::detile(layout, tiled, mip, slice, linear, row_pitch, depth_pitch)
        {
            return Ok(());
        }
        if victory_blood::detile_swizzle::detile(layout, tiled, mip, slice, linear, row_pitch, depth_pitch) {
            return Ok(());
        }
    }
    layout.detile(tiled, mip, slice, linear, row_pitch, depth_pitch)
}

/// Packs `rows` rows of `row_bytes` from `src` (`src_pitch` stride) into `dst` (`dst_pitch` stride),
/// using Blood's zero-trap AVX2 row packer when enabled (`VICTORY_BLOOD_DETILE=0` disables).
#[inline]
pub(crate) fn pack_rows(src: &[u8], dst: &mut [u8], rows: usize, row_bytes: usize, src_pitch: usize, dst_pitch: usize) {
    if blood_detile_enabled() && victory_blood::detile_swizzle::pack_rows(src, dst, rows, row_bytes, src_pitch, dst_pitch) {
        return;
    }
    for r in 0..rows {
        let so = r * src_pitch;
        let doff = r * dst_pitch;
        dst[doff..doff + row_bytes].copy_from_slice(&src[so..so + row_bytes]);
    }
}

/// Copies `src` (WC / uncached guest memory) into cached `dst` using AVX2
/// `MOVNTDQA` 32-byte burst loads on `x86_64` (portable scalar fallback elsewhere).
#[allow(dead_code)]
#[inline]
pub(crate) fn copy_from_wc(dst: &mut [u8], src: &[u8]) {
    victory_core::nt_copy::copy_from_wc(dst, src);
}

/// Pulls `raw` (originating at guest `addr`) into a cached `Vec<u8>` via
/// `MOVNTDQA` if `addr` is WC/UC, or borrows `raw` zero-copy if already cached.
#[inline]
pub(crate) fn pull_if_wc<'a>(addr: u64, raw: &'a [u8]) -> Cow<'a, [u8]> {
    if !raw.is_empty() && is_uncached_wc(addr) {
        Cow::Owned(victory_core::nt_copy::copy_from_wc_to_vec(raw))
    } else {
        Cow::Borrowed(raw)
    }
}

/// Output of [`detile_placed_with_layout`]: mip 0 (detiled or cached raw linear bytes)
/// plus all remaining mips/layers `((mip - mip_shift, layer), tight rows)`.
pub(super) struct CpuDetiledLevels {
    /// `Some(Some(bytes))` = tiled mip 0 detiled; `Some(None)` = mip 0 is raw
    /// linear bytes (in `raw_mip0` if pulled from WC, else caller's `addr`);
    /// `None` = `base > 0` (no mip 0).
    pub(super) mip0: Option<Option<Vec<u8>>>,
    /// Cached copy of raw linear mip 0 when `mip0 == Some(None)` and `addr` is WC.
    pub(super) raw_mip0: Option<Vec<u8>>,
    /// Every level `(mip - mip_shift, layer)` from `base..orig_mips` and
    /// `0..layers`, excluding `(0, 0)` which is in `mip0`.
    pub(super) rest: Vec<((u32, u32), Vec<u8>)>,
}

#[cfg(test)]
pub(super) fn detile_placed_cpu(
    addr: u64,
    desc: &ResourceDesc,
    d: victory_vulkan::image::Description,
    needed: u64,
    base: u32,
    mip_shift: u32,
) -> CpuDetiledLevels {
    detile_placed_with_layout(addr, None, &TextureLayout::new(desc), d, needed, base, mip_shift)
}

/// Detiles all required levels of a placed texture at `addr` on the CPU,
/// pulling WC/UC guest memory **once** via AVX2 `MOVNTDQA` into cached RAM
/// before running `layout.detile` across mip 0 and all remaining levels.
/// `copy`: the bytes from `addr` on, copied before; the memory itself is then not read, and a raw mip 0 is always in `raw_mip0`.
pub(super) fn detile_placed_with_layout(
    addr: u64,
    copy: Option<&[u8]>,
    texture: &TextureLayout<'_>,
    d: victory_vulkan::image::Description,
    needed: u64,
    base: u32,
    mip_shift: u32,
) -> CpuDetiledLevels {
    static LEVELS: AtomicU64 = AtomicU64::new(0);
    static FAILED: AtomicU64 = AtomicU64::new(0);

    let orig_mips = d.mips + mip_shift;
    let has_rest = base > 0 || orig_mips > 1 || d.layers > 1;
    let log_fail = |why: &str| {
        if !has_rest {
            return;
        }
        let n = FAILED.fetch_add(1, Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(
                addr = format_args!("{addr:#x}"),
                why,
                failed = n,
                mips = orig_mips,
                layers = d.layers,
                base,
                "a placed texture's levels were not uploaded: they show what the image's memory held"
            );
        }
    };

    let pull_raw_mip0 = || -> Option<Vec<u8>> {
        if let Some(copy) = copy {
            return copy.get(..needed as usize).filter(|_| base == 0).map(<[u8]>::to_vec);
        }
        if base != 0 || !is_uncached_wc(addr) {
            return None;
        }
        // SAFETY: caller verified `addr..addr+needed` lies in readable mappings.
        let raw = unsafe { std::slice::from_raw_parts(addr as *const u8, needed as usize) };
        if super::gpu_detile::lows_v4::enabled() {
            Some(super::gpu_detile::lows_v4::copy_from_wc_parallel_to_vec(raw))
        } else {
            Some(victory_core::nt_copy::copy_from_wc_to_vec(raw))
        }
    };

    let desc = texture.desc;
    let Some(texture) = texture.get() else {
        log_fail("no layout");
        return CpuDetiledLevels {
            mip0: (base == 0).then_some(None),
            raw_mip0: pull_raw_mip0(),
            rest: Vec::new(),
        };
    };
    let layout = &texture.planes[0].layout;
    let is_linear = layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR;
    let needs_detile_mip0 = !is_linear || !starts_packed(layout);

    // Fast path: single-mip, single-layer tightly packed linear 1D/2D texture needs no detiling.
    if base == 0 && !has_rest && !needs_detile_mip0 {
        return CpuDetiledLevels {
            mip0: Some(None),
            raw_mip0: pull_raw_mip0(),
            rest: Vec::new(),
        };
    }

    let reads = if base > 0 {
        layout.bytes_from(base)
    } else {
        texture.size
    };
    let readable_all = match copy {
        Some(copy) => copy.len() as u64 >= reads,
        None => crate::resource::readable_end(addr).is_some_and(|end| addr.saturating_add(reads) <= end),
    };
    if !readable_all {
        log_fail("layout not readable");
        return CpuDetiledLevels {
            mip0: (base == 0).then_some(None),
            raw_mip0: pull_raw_mip0(),
            rest: Vec::new(),
        };
    }

    crate::counters::memory::read(Reader::Detile, addr, reads);
    let is_wc = copy.is_none() && is_uncached_wc(addr);
    let keep_raw = copy.is_some() || is_wc;
    let run_detile = |tiled_slice: &[u8]| -> CpuDetiledLevels {

    let element = layout.desc.element_bytes as usize;
    let want_detile_mip0 = base == 0
        && needs_detile_mip0
        && layout.mips.first().is_some_and(|m| {
            (m.width as usize * element * m.height as usize * m.depth as usize) as u64 == needed
        });

    let layers = d.array_layers();
    let mut specs: smallvec::SmallVec<[(u32, u32, usize, usize, usize); 16]> =
        smallvec::SmallVec::with_capacity((d.mips * layers) as usize);
    let mut total_bytes = 0usize;
    for layer in 0..layers {
        for mip in base..orig_mips {
            if (mip, layer) == (0, 0) && !want_detile_mip0 {
                continue;
            }
            let Some(m) = layout.mips.get(mip as usize) else {
                log_fail("mip outside the layout");
                return CpuDetiledLevels {
                    mip0: (base == 0).then_some(None),
                    raw_mip0: (base == 0 && tiled_slice.len() >= needed as usize && keep_raw)
                        .then(|| tiled_slice[..needed as usize].to_vec()),
                    rest: Vec::new(),
                };
            };
            let row = m.width as usize * element;
            let depth_pitch = row * m.height as usize;
            let len = depth_pitch * m.depth as usize;
            total_bytes = total_bytes.saturating_add(len);
            specs.push((mip, layer, row, depth_pitch, len));
        }
    }

    let detile_one = |(mip, layer, row, depth_pitch, len): (u32, u32, usize, usize, usize)| {
        let mut rows = vec![0u8; len];
        detile_into(layout, tiled_slice, mip, layer, &mut rows, row, depth_pitch)
            .map(|()| ((mip, layer), rows))
    };

    let in_rayon = rayon::current_thread_index().is_some();
    let v4 = super::gpu_detile::lows_v4::enabled();
    // Under `VICTORY_LOWS_V4=1`, always route multi-slice heavy detiles through the
    // bounded scoped fan-out (including `heap-publish`, avoiding both serial stalls
    // and global rayon pool contention).
    let detiled_all: Result<Vec<_>, _> = if v4 {
        super::gpu_detile::lows_v4::run_detile_specs(&specs, total_bytes, in_rayon, detile_one)
    } else if specs.len() > 1 && total_bytes >= 256 * 1024 && !in_rayon {
        use rayon::prelude::*;
        specs.par_iter().copied().map(detile_one).collect()
    } else {
        specs.into_iter().map(detile_one).collect()
    };

    let Ok(all) = detiled_all else {
        super::tex_modes::detile_failed(desc);
        log_fail("detile refused");
        return CpuDetiledLevels {
            mip0: (base == 0).then_some(None),
            raw_mip0: (base == 0 && tiled_slice.len() >= needed as usize && keep_raw)
                .then(|| tiled_slice[..needed as usize].to_vec()),
            rest: Vec::new(),
        };
    };

    let mut mip0_bytes: Option<Vec<u8>> = None;
    let mut rest = Vec::with_capacity(all.len());
    for ((mip, layer), rows) in all {
        if (mip, layer) == (0, 0) && want_detile_mip0 {
            mip0_bytes = Some(rows);
        } else {
            rest.push(((mip - mip_shift, layer), rows));
        }
    }

    if !rest.is_empty() {
        let added = rest.len() as u64;
        let n = LEVELS.fetch_add(added, Relaxed) + added;
        let before = n - added;
        if before == 0 || before.leading_zeros() != n.leading_zeros() {
            tracing::info!(levels = n, base, "placed textures: levels past mip 0 uploaded");
        }
    }

    let (mip0, raw_mip0) = if base == 0 {
        if let Some(det) = mip0_bytes {
            (Some(Some(det)), None)
        } else {
            let cached_raw = if keep_raw && tiled_slice.len() >= needed as usize {
                Some(tiled_slice[..needed as usize].to_vec())
            } else {
                None
            };
            (Some(None), cached_raw)
        }
    } else {
        (None, None)
    };

    CpuDetiledLevels {
        mip0,
        raw_mip0,
        rest,
    }
    };
    match copy {
        Some(copy) => run_detile(&copy[..reads as usize]),
        None => {
            // SAFETY: `addr..addr+reads` lies in readable memory (checked above).
            let raw_tiled = unsafe { std::slice::from_raw_parts(addr as *const u8, reads as usize) };
            if is_wc && super::gpu_detile::lows_v4::enabled() {
                super::gpu_detile::lows_v4::with_wc_pull_buf(raw_tiled, run_detile)
            } else {
                let tiled = pull_if_wc(addr, raw_tiled);
                run_detile(tiled.as_ref())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

    #[test]
    fn copy_from_wc_matches_bytes_for_aligned_and_unaligned_spans() {
        let _serial = crate::test_serial::lock();
        let src: Vec<u8> = (0..10_000usize).map(|i| (i.wrapping_mul(29) ^ (i >> 3) ^ 0x3C) as u8).collect();
        for &(off, len) in &[(0, 0), (1, 15), (0, 64), (5, 64), (17, 128), (31, 129), (3, 4097), (0, 8192)] {
            let mut dst = vec![0xEEu8; len + 11];
            copy_from_wc(&mut dst[7..7 + len], &src[off..off + len]);
            assert_eq!(&dst[7..7 + len], &src[off..off + len], "off={off} len={len}");
            assert!(dst[..7].iter().all(|&b| b == 0xEE) && dst[7 + len..].iter().all(|&b| b == 0xEE));
        }
    }

    #[test]
    fn pull_if_wc_copies_only_wc_and_preserves_tiled_detile_exactness() {
        let _serial = crate::test_serial::lock();
        let desc = Desc { dimension: Dimension::Tex2d, width: 128, height: 128, depth: 1, mips: 4, element_bytes: 16, block: 4, samples: 1, swizzle: Swizzle::SW_4KB_S };
        let layout = Layout::new(&desc).expect("layout");
        let mut tiled = vec![0u8; layout.size as usize];
        let mut expected = Vec::new();
        for mip in 0..4u32 {
            let m = &layout.mips[mip as usize];
            let (row, len) = (m.width as usize * 16, m.width as usize * 16 * m.height as usize);
            let linear: Vec<u8> = (0..len).map(|i| ((i.wrapping_mul(17) ^ (mip as usize * 53)) & 0xFF) as u8).collect();
            layout.tile(&mut tiled, mip, 0, &linear, row, len).expect("tile");
            expected.push((mip, row, len, linear));
        }
        let addr = tiled.as_ptr() as u64;
        assert!(matches!(pull_if_wc(addr, &tiled), Cow::Borrowed(_)));
        crate::counters::memory::reserved(addr, tiled.len() as u64, 0x400, 0);
        let pulled = pull_if_wc(addr, &tiled);
        assert!(matches!(pulled, Cow::Owned(_)) && pulled.as_ref() == tiled.as_slice());
        for (mip, row, len, want) in expected {
            let mut got = vec![0u8; len];
            detile_into(&layout, pulled.as_ref(), mip, 0, &mut got, row, len).expect("detile");
            assert_eq!(got, want, "mip {mip}");
        }
        crate::counters::memory::released(addr);
    }

    #[test]
    fn three_d_lut_detiles_all_depth_slices_tightly_for_tiled_and_linear() {
        let _serial = crate::test_serial::lock();
        for swizzle in [Swizzle::SW_4KB_S, Swizzle::LINEAR] {
            let desc = Desc { dimension: Dimension::Tex3d, width: 33, height: 33, depth: 33, mips: 1, element_bytes: 4, block: 1, samples: 1, swizzle };
            let layout = Layout::new(&desc).expect("33x33x33 layout");
            let m = &layout.mips[0];
            let (row, depth_pitch) = (m.width as usize * 4, m.width as usize * 4 * m.height as usize);
            let total = depth_pitch * m.depth as usize;
            assert_eq!(total, 33 * 33 * 33 * 4);
            let expected: Vec<u8> = (0..total).map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8).collect();
            let mut tiled = vec![0u8; layout.size as usize];
            layout.tile(&mut tiled, 0, 0, &expected, row, depth_pitch).expect("tile 33x33x33");
            let mut got = vec![0u8; total];
            detile_into(&layout, &tiled, 0, 0, &mut got, row, depth_pitch).expect("detile 33x33x33");
            assert_eq!(got, expected, "swizzle={swizzle:?}");
        }
    }

    /// The clouds' noise volumes (128x128x128 BC5 with 8 levels, 32x32x32 R8 with 6): each element of each level
    /// comes from the address the layout names for it.
    #[test]
    fn noise_volumes_detile_every_level() {
        let _serial = crate::test_serial::lock();
        for (side, mips, element_bytes, block) in [(128, 8, 16, 4), (32, 6, 1, 1)] {
            for swizzle in [Swizzle::SW_4KB_S, Swizzle::SW_64KB_S, Swizzle::SW_4KB_D, Swizzle::SW_64KB_D] {
                let desc = Desc { dimension: Dimension::Tex3d, width: side, height: side, depth: side, mips, element_bytes, block, samples: 1, swizzle };
                let Ok(layout) = Layout::new(&desc) else { continue };
                let n = element_bytes as usize;
                let tiled: Vec<u8> = (0..layout.size as u32).map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8).collect();
                let mut used = std::collections::HashSet::new();
                for (mip, m) in layout.mips.iter().enumerate() {
                    let (row, rows) = (m.width as usize * n, m.height as usize);
                    let mut got = vec![0u8; row * rows * m.depth as usize];
                    detile_into(&layout, &tiled, mip as u32, 0, &mut got, row, row * rows).expect("detile");
                    for (i, e) in got.chunks_exact(n).enumerate() {
                        let (x, y, z) = (i % m.width as usize, i / m.width as usize % rows, i / m.width as usize / rows);
                        let at = layout.offset(mip as u32, x as u32, y as u32, z as u32).expect("inside") as usize;
                        assert_eq!(e, &tiled[at..at + n], "{swizzle:?} mip {mip} ({x}, {y}, {z})");
                        assert!(used.insert(at), "{swizzle:?} mip {mip}: two elements at {at:#x}");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod placed_tests {
    use super::*;

    #[test]
    fn placed_layout_is_lazy_and_shared_across_upload_steps() {
        let _serial = crate::test_serial::lock();
        let desc = ResourceDesc::sampled(83, 1024, 1024).with_mips_and_flags(9, 0x300000);
        let texture = TextureLayout::new(&desc);
        assert!(texture.cached.get().is_none());
        let first = texture.get().expect("BC5 layout");
        assert!(std::ptr::eq(first, texture.get().unwrap()));
        assert!(texture.cached.get().is_some());
    }

    #[test]
    fn lighting_srv_keeps_its_level_inside_a_packed_mip_tail() {
        let _serial = crate::test_serial::lock();
        // b72 TL_PS_PBR_MATERIAL_STANDARD, table 0 slot 46. Exercise a
        // last-level SRV on that BC5 chain (the dump omits MostDetailedMip).
        let desc = ResourceDesc::sampled(83, 1024, 1024).with_mips_and_flags(9, 0x300000);
        let texture = crate::resource::texture_layout(&desc).expect("BC5 mip chain");
        let layout = &texture.planes[0].layout;
        let (base, first) = mip_range(&desc, 8, Some(layout));
        assert!(base < 8, "last mip shares an upload block");
        assert_eq!(first, 8);
        assert_eq!(mip_range(&desc, 4, None), (0, 4));
        assert_eq!(mip_range(&desc, 0, Some(layout)), (0, 0));
    }

    /// Full resolution by default: a 2048x2048 read-only BC7 with 12 mips and mip 0 resident keeps mip 0.
    #[test]
    fn the_o14_clamp_is_opt_in_and_a_default_load_keeps_mip_zero() {
        let _serial = crate::test_serial::lock();
        let big = ResourceDesc::sampled(78, 2048, 2048).with_mips_and_flags(12, 0);
        assert!(big.mip_clamp_eligible());
        assert!(!clamp_enabled(None));
        assert!(!clamp_enabled(Some("0")));
        assert!(clamp_enabled(Some("1")));
        assert_eq!(clamp_shift(clamp_enabled(None), &big, true), 0);
        assert_eq!(mip_shift_for(&big, true, 0), 0, "nothing unmapped: nothing dropped");
        assert_eq!(clamp_shift(clamp_enabled(Some("1")), &big, true), 1, "the opt-in still clamps");
    }

    #[test]
    fn mip_shift_for_drops_unmapped_high_mips_for_readonly_streamed_textures() {
        let _serial = crate::test_serial::lock();
        let ro = ResourceDesc::sampled(71, 2048, 2048).with_mips_and_flags(12, 0);
        assert_eq!(mip_shift_for(&ro, true, 3), 3);
        assert_eq!(mip_shift_for(&ro, true, 0), 0);
        // Without a layout, fall back cleanly to 0 (no mip shift).
        assert_eq!(mip_shift_for(&ro, false, 3), 0);
        // GPU-writable textures stay capped at O14's <= 1 shift (0 for writable).
        let rw = ro.with_mips_and_flags(12, 0x4); // ALLOW_UNORDERED_ACCESS
        assert_eq!(mip_shift_for(&rw, true, 4), 0);
    }
}
