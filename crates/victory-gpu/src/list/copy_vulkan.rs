//! `CopyTextureRegion` on the Vulkan host: a buffer's rows into a texture.
//!
//! On Linux this call did nothing at all, and Scaleform fills its glyph
//! cache (a 2048x2048 `A8_UNORM` texture) exactly this way: each new glyph is
//! rasterised into an upload buffer and copied into its cell. The cache's
//! image was made once, at the first draw that sampled it, so every glyph
//! added later was missing and the text drew as boxes.
//!
//! The copy is done the console's way: into the texture's own memory, which
//! is what this backend uploads a sampled texture from, in the texture's own
//! layout ([`copy_layout`]: tiling, padded rows, mips and layers). The
//! rectangle is then copied into the texture's image if one was already made
//! from memory ([`crate::target::refresh_rect`]); an image made later reads
//! the memory whole. It runs when the title records the copy: the
//! source rows are the ones the title wrote before recording, which is the
//! only order a title can rely on for an upload buffer it fills itself.
//!
//! A buffer (placed footprint) to a texture is done here; a texture to
//! texture copy is a stream command (`copy_images`, or `copy_memory` when the
//! source's texels are in console memory); a read back is a stream command
//! too (`copy_readback`). Every call is counted by what became of it
//! ([`Tally`]), and the counts are logged as the calls come.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use victory_formats::texture::{Dimension, Swizzle, Texture};

use super::copies::CopyLocation;
use super::copy_layout;
use crate::object::This;

/// `D3D12_TEXTURE_COPY_TYPE`: a subresource index, or a placed footprint.
const SUBRESOURCE: u32 = 0;
const FOOTPRINT: u32 = 1;

const NOT_MAPPED: &str = "the destination's mip is not mapped";

/// What became of the calls so far: by path for those done, by reason for
/// those left out.
#[derive(Default)]
struct Tally {
    done: FxHashMap<&'static str, u64>,
    left_out: FxHashMap<&'static str, u64>,
    total: u64,
}

impl Tally {
    fn line(&self) -> String {
        let part = |m: &FxHashMap<&'static str, u64>| {
            let mut entries: Vec<_> = m.iter().collect();
            entries.sort_unstable_by_key(|(k, _)| *k);
            entries.into_iter().map(|(k, n)| format!("{k}: {n}")).collect::<Vec<_>>().join("; ")
        };
        format!(
            "done {} ({}); left out {} ({})",
            self.done.values().sum::<u64>(),
            part(&self.done),
            self.left_out.values().sum::<u64>(),
            part(&self.left_out)
        )
    }
}

static TALLY: Mutex<Option<Tally>> = Mutex::new(None);

/// Counts one call's outcome, and says the tally for the first few calls and
/// then every 64th.
fn count(outcome: Result<&'static str, &'static str>) {
    let line = {
        let mut guard = TALLY.lock();
        let tally = guard.get_or_insert_with(Tally::default);
        match outcome {
            Ok(path) => *tally.done.entry(path).or_default() += 1,
            Err(why) => *tally.left_out.entry(why).or_default() += 1,
        }
        tally.total += 1;
        let n = tally.total;
        (n <= 8 || n.is_multiple_of(64)).then(|| tally.line())
    };
    if let Some(line) = line {
        tracing::info!(tally = %line, "texture copies so far");
    }
}

/// Deferred arguments for `CopyTextureRegion` (non-buffer-to-texture modes).
pub(super) struct CopyTexOp {
    pub(super) dst: CopyLocation,
    pub(super) at: (u32, u32, u32),
    pub(super) src: CopyLocation,
    pub(super) source_box: Option<[u32; 6]>,
}

/// Validated `buffer_to_texture` copy with packed source rows snapshotted at call time so the
/// title may overwrite its upload buffer as soon as `CopyTextureRegion` returns.
pub(super) struct BufToTexCopy {
    dst_resource: This,
    texture: *const u8,
    desc: crate::resource::ResourceDesc,
    layout: Arc<Texture>,
    region: copy_layout::Region,
    data: Box<[u8]>,
}

// SAFETY: `dst_resource` is kept alive until the list finishes (D3D12 lifetime rule), and `texture`
// is only written after `readable_end` confirms it is mapped; `data` is owned.
unsafe impl Send for BufToTexCopy {}

/// Logs and counts a failed `CopyTextureRegion`.
pub(super) fn report_error(
    dst: &CopyLocation,
    at: (u32, u32, u32),
    src: &CopyLocation,
    source_box: Option<&[u32; 6]>,
    why: &'static str,
) {
    static SAID: Mutex<Option<FxHashMap<&'static str, u64>>> = Mutex::new(None);
    let n = {
        let mut said = SAID.lock();
        let n = said.get_or_insert_default().entry(why).or_default();
        *n += 1;
        *n
    };
    // Each reason says itself with its first copies, then at powers of two.
    if n <= 3 || n.is_power_of_two() {
        tracing::warn!(
            n,
            why,
            at = ?at,
            source_box = ?source_box,
            destination_kind = dst.kind,
            source_kind = src.kind,
            destination = crate::resource::summary(dst.resource),
            source = crate::resource::summary(src.resource),
            destination_image = crate::target::has(dst.resource),
            source_image = crate::target::has(src.resource),
            "a texture copy left out"
        );
    }
    count(Err(why));
}

/// `CopyTextureRegion` for the Vulkan host (direct path).
pub(super) fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    // SAFETY: the title passes both locations (null is tolerated), and a box
    // when it copies part of the source.
    let (dst, src, source_box) = unsafe { (dst.as_ref(), src.as_ref(), source_box.as_ref()) };
    let (Some(dst), Some(src)) = (dst, src) else {
        return;
    };
    copy_texture_region_val(this, dst, (x, y, z), src, source_box);
}

/// Replays `CopyTextureRegion` from by-value arguments.
pub(super) fn copy_texture_region_val(
    this: This,
    dst: &CopyLocation,
    (x, y, z): (u32, u32, u32),
    src: &CopyLocation,
    source_box: Option<&[u32; 6]>,
) {
    let done = match (dst.kind, src.kind) {
        (SUBRESOURCE, SUBRESOURCE) => super::copy_images::texture_to_texture(this, dst, (x, y, z), src, source_box),
        (SUBRESOURCE, FOOTPRINT) => buffer_to_texture(dst, (x, y, z), src, source_box).map(|()| "buffer to texture"),
        (FOOTPRINT, SUBRESOURCE) => {
            super::copy_readback::record(this, dst, (x, y, z), src, source_box).map(|()| "texture to buffer (read back)")
        }
        (FOOTPRINT, _) => Err("a buffer to buffer copy through CopyTextureRegion"),
        _ => Err("an unknown copy location type"),
    };
    match done {
        Ok(path) => count(Ok(path)),
        Err(why) => report_error(dst, (x, y, z), src, source_box, why),
    }
}

/// Validates a `buffer_to_texture` copy and snapshots the source rows (deferred replay writes them later).
pub(super) fn capture_buf_to_tex(
    dst: &CopyLocation,
    at: (u32, u32, u32),
    src: &CopyLocation,
    source_box: Option<&[u32; 6]>,
) -> Result<Box<BufToTexCopy>, &'static str> {
    if dst.kind != SUBRESOURCE || src.kind != FOOTPRINT {
        return Err("not a buffer to texture copy");
    }
    let (texture, desc) =
        crate::resource::texture_memory(dst.resource).ok_or("the destination is no texture")?;
    desc.vulkan_image().map_err(|_| "the destination has no Vulkan shape")?;
    let layout = crate::resource::texture_layout(&desc).ok_or("a texture whose layout is not known")?;
    let [plane] = layout.planes.as_slice() else {
        return Err("a texture with a depth and a stencil plane");
    };
    let buffer = crate::resource::buffer_address(src.resource).ok_or("the source is no buffer")?;
    // A subresource location's index is the union's first dword.
    let index = dst.footprint.offset as u32;
    let (region, source) = copy_layout::plan(&plane.layout, index, at, src.footprint.parts(), source_box)?;
    let from = buffer + src.footprint.offset + source.start;
    let span = source.span();
    if !cpu_may_touch(from, span) {
        return Err("the source rows are not readable");
    }
    let mapped = plane.layout.bytes_from(region.mip);
    if !cpu_may_touch(texture as u64, mapped) {
        return Err(NOT_MAPPED);
    }
    crate::counters::memory::read(crate::counters::memory::Reader::CopyRows, from, span);
    let row = source.row_bytes as usize;
    let mut data = vec![0u8; row * (source.rows * source.slices) as usize];
    for (i, to) in data.chunks_exact_mut(row).enumerate() {
        let (slice, y) = (i as u64 / source.rows, i as u64 % source.rows);
        let at = from + slice * source.slice_pitch + y * source.pitch;
        // SAFETY: each row is inside `[from, from + span)`, readable as checked above.
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, to.as_mut_ptr(), row) };
    }
    Ok(Box::new(BufToTexCopy { dst_resource: dst.resource, texture, desc, layout, region, data: data.into_boxed_slice() }))
}

/// Whether all of `start..start + len` is mapped for the CPU. `readable_end` is the wrong question here: it stops at a
/// page a VRAM tile or shadow holds, which the first access brings home. Asked that way, w343 left out every copy
/// into three tables for the whole run (8,010 of them), the hair's strand widths among them, and both leads were bald.
fn cpu_may_touch(start: u64, len: u64) -> bool {
    let within = |end: Option<u64>| end.is_some_and(|end| start + len <= end);
    if !within(crate::maps::mapped_end(start)) {
        return false;
    }
    if !within(crate::resource::readable_end(start)) {
        KINDS[TRAPPED].fetch_add(1, Relaxed);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 4 {
            let shadow = crate::phys::vram_shadow::owns(start, len);
            tracing::info!(start = %format_args!("{start:#x}"), len, shadow, "a buffer to texture copy touches pages held in video memory: they come home");
        }
    }
    true
}

/// Replays a snapshotted `buffer_to_texture` copy.
pub(super) fn apply_buf_to_tex(copy: BufToTexCopy) {
    count(write_buf_to_tex(&copy).map(|()| "buffer to texture"));
}

/// Writes the copy into the texture's memory, laid out as the console does, and into its image.
fn write_buf_to_tex(copy: &BufToTexCopy) -> Result<(), &'static str> {
    let layout = &copy.layout.planes[0].layout;
    let (start, mapped) = (copy.texture as u64, layout.bytes_from(copy.region.mip));
    // No image is being made from the texels this writes over.
    super::stamp_late::settle(super::stamp_late::Why::Copy);
    // Asked again: a deferred copy runs later than it was checked.
    if !cpu_may_touch(start, mapped) {
        return Err(NOT_MAPPED);
    }
    crate::counters::memory::wrote(crate::counters::memory::Writer::CopyRows, start, copy.data.len() as u64);
    {
        // SAFETY: `start..start + mapped` is the texture's own mapped memory (just checked); `data` is ours.
        let memory = unsafe { std::slice::from_raw_parts_mut(copy.texture.cast_mut(), mapped as usize) };
        copy_layout::write(layout, memory, &copy.region, &copy.data)?;
    }
    note_kind(copy);
    refresh_image(copy);
    Ok(())
}

/// Brings the image made from the texture's memory, if there is one, up to date with the copy.
fn refresh_image(copy: &BufToTexCopy) {
    use crate::target::Level;
    let Some(queue) = crate::record::shared() else { return };
    let keys = [copy.dst_resource as usize, copy.texture as usize];
    if !keys.iter().any(|&k| crate::target::made_from_memory(k as This)) {
        return;
    }
    let layout = &copy.layout.planes[0].layout;
    let r = &copy.region;
    let m = &layout.mips[r.mip as usize];
    let (n, block) = (layout.desc.element_bytes as usize, layout.desc.block);
    let row = m.width as usize * n;
    let size = row * m.height as usize * m.depth as usize;
    let flat = layout.desc.dimension != Dimension::Tex3d;
    let level = if flat && (r.mip, r.z) == (0, 0) {
        let (x, y) = (r.x * block, r.y * block);
        let rect = (x, y, (r.width * block).min(layout.desc.width - x), (r.height * block).min(layout.desc.height - y));
        let mut packed = Vec::new();
        let mip0 = if copy_layout::starts_packed(layout) {
            copy.texture
        } else if r.whole(layout) {
            copy.data.as_ptr()
        } else {
            // Only the rectangle is read out of it.
            packed.resize(size, 0u8);
            for (y, from) in copy.data.chunks_exact(r.width as usize * n).enumerate() {
                let at = (r.y as usize + y) * row + r.x as usize * n;
                packed[at..at + from.len()].copy_from_slice(from);
            }
            packed.as_ptr()
        };
        // SAFETY: each of the three holds mip 0 of `copy.desc` as packed rows.
        unsafe { crate::target::refresh_rect(queue.device(), &keys, &copy.desc, mip0, rect) }
    } else if r.whole(layout) {
        crate::target::refresh_level(queue.device(), &keys, &copy.desc, (r.mip, if flat { r.z } else { 0 }), &copy.data)
    } else {
        let mapped = layout.bytes_from(r.mip) as usize;
        // SAFETY: the caller has just written this range.
        let memory = unsafe { std::slice::from_raw_parts(copy.texture, mapped) };
        let memory = crate::target::detile::pull_if_wc(copy.texture as u64, memory);
        let layer = if flat { r.z } else { 0 };
        let mut rows = vec![0u8; size];
        match crate::target::detile::detile_into(layout, &memory, r.mip, layer, &mut rows, row, row * m.height as usize) {
            Ok(()) => crate::target::refresh_level(queue.device(), &keys, &copy.desc, (r.mip, layer), &rows),
            Err(_) => Level::Unreadable("the layout refused the walk"),
        }
    };
    if let Level::Refused(why) = &level {
        tracing::warn!(%why, "a copied rectangle did not reach its image");
    }
    if !matches!(level, Level::Done(_)) {
        // An image of another shape (its first mips left out, or another texture at this address): made again.
        KINDS[REMADE].fetch_add(1, Relaxed);
        crate::target::memory_changed(copy.texture as u64, copy.texture as u64 + copy.layout.size);
    }
}

/// `copy_buf_tex.*`: copies done by how the destination lies in memory. All but `packed` were written wrong before.
static KINDS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const KIND_NAMES: [&str; 6] = ["packed", "linear", "tiled", "past_mip0", "image_remade", "trapped"];
const REMADE: usize = 4;
/// Ranges whose pages were in video memory ([`cpu_may_touch`]).
const TRAPPED: usize = 5;

/// Counts the copy by layout, and names each of the first few kinds of destination once.
fn note_kind(copy: &BufToTexCopy) {
    static SEEN: Mutex<Vec<(crate::resource::ResourceDesc, u32)>> = Mutex::new(Vec::new());
    static PROVIDER: std::sync::Once = std::sync::Once::new();
    PROVIDER.call_once(|| {
        crate::counters::register_provider(|out| {
            out.extend(KIND_NAMES.iter().zip(&KINDS).map(|(k, n)| (format!("copy_buf_tex.{k}"), n.load(Relaxed))));
        });
    });
    let layout = &copy.layout.planes[0].layout;
    let kind = match (copy.region.mip, copy.region.z) {
        (0, 0) if copy_layout::starts_packed(layout) => 0,
        (0, 0) if layout.desc.swizzle == Swizzle::LINEAR => 1,
        (0, 0) => 2,
        _ => 3,
    };
    KINDS[kind].fetch_add(1, Relaxed);
    let mut seen = SEEN.lock();
    let key = (copy.desc, copy.region.mip);
    if seen.len() < 32 && !seen.contains(&key) {
        seen.push(key);
        drop(seen);
        tracing::info!(
            destination = crate::resource::summary(copy.dst_resource),
            swizzle = layout.desc.swizzle.name(),
            region = ?copy.region,
            kind = KIND_NAMES[kind],
            "a buffer to texture copy into a new kind of texture"
        );
    }
}

/// The copy, or why it is not done (direct path).
fn buffer_to_texture(
    dst: &CopyLocation,
    at: (u32, u32, u32),
    src: &CopyLocation,
    source_box: Option<&[u32; 6]>,
) -> Result<(), &'static str> {
    write_buf_to_tex(&*capture_buf_to_tex(dst, at, src, source_box)?)
}

#[cold]
fn init_memory_copies_on(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = std::env::var_os("VICTORY_COPY_MEMORY").is_some_and(|v| v == "1");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

/// `VICTORY_COPY_MEMORY=1` turns on the snapshot copies between texture
/// memory ranges and the reads back. Off by default: 7 of 12 runs with it on
/// ended on a black frame at 40 s against 0 of 6 with it off (cause not found,
/// see AGENTS.md), so it is not on until that is understood.
#[inline]
pub(super) fn memory_copies_on() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_memory_copies_on(&ON),
    }
}

#[cfg(test)]
#[path = "copy_vulkan_tests.rs"]
mod tests;
