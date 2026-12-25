//! `CopyTextureRegion` on the Vulkan host: a buffer's rows into a texture.
//!
//! On Linux this call did nothing at all, and Scaleform fills its glyph
//! cache (a 2048x2048 `A8_UNORM` texture) exactly this way: each new glyph is
//! rasterised into an upload buffer and copied into its cell. The cache's
//! image was made once, at the first draw that sampled it, so every glyph
//! added later was missing and the text drew as boxes.
//!
//! The copy is done the console's way: into the texture's own memory, which
//! is what this backend uploads a sampled texture from (mip 0, tightly
//! packed). The rectangle is then copied into the texture's image if one was
//! already made from memory ([`crate::target::refresh`]); an image made later
//! reads the memory whole. It runs when the title records the copy: the
//! source rows are the ones the title wrote before recording, which is the
//! only order a title can rely on for an upload buffer it fills itself.
//!
//! A buffer (placed footprint) to subresource 0 is done here; a texture to
//! texture copy is a stream command (`copy_images`, or `copy_memory` when the
//! source's texels are in console memory); a read back is a stream command
//! too (`copy_readback`). Every call is counted by what became of it
//! ([`Tally`]), and the counts are logged as the calls come.

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::copies::CopyLocation;
use crate::object::This;

/// `D3D12_TEXTURE_COPY_TYPE`: a subresource index, or a placed footprint.
const SUBRESOURCE: u32 = 0;
const FOOTPRINT: u32 = 1;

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
    to: u64,
    mip0: u64,
    dst_row: u64,
    row_bytes: u64,
    rows: u64,
    rect: (u32, u32, u32, u32),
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

struct BufToTexPlan {
    texture: *const u8,
    from: u64,
    to: u64,
    pitch: u64,
    dst_row: u64,
    mip0: u64,
    rows: u64,
    row_bytes: u64,
    last: u64,
    rect: (u32, u32, u32, u32),
}

fn plan_buf_to_tex(
    dst: &CopyLocation,
    (x, y, z): (u32, u32, u32),
    src: &CopyLocation,
    source_box: Option<&[u32; 6]>,
) -> Result<BufToTexPlan, &'static str> {
    if dst.kind != SUBRESOURCE || src.kind != FOOTPRINT {
        return Err("not a buffer to texture copy");
    }
    // A subresource location's index is the union's first dword.
    if dst.footprint.offset as u32 != 0 || z != 0 {
        return Err("a subresource other than mip 0 of layer 0");
    }
    let (texture, desc) =
        crate::resource::texture_memory(dst.resource).ok_or("the destination is no texture")?;
    let image = desc.vulkan_image().map_err(|_| "the destination has no Vulkan shape")?;
    let buffer = crate::resource::buffer_address(src.resource).ok_or("the source is no buffer")?;
    let (format, width, height, _depth, pitch) = src.footprint.parts();
    let (element, block) = crate::resource::element(format).ok_or("a format with no size")?;
    let block = block as u32;
    let [left, top, _front, right, bottom, _back] =
        source_box.copied().unwrap_or([0, 0, 0, width, height, 1]);
    if right <= left || bottom <= top || right > width || bottom > height {
        return Err("an empty or outside source box");
    }
    let (w, h) = (right - left, bottom - top);
    if x + w > image.width || y + h > image.height {
        return Err("the rectangle is outside the destination");
    }
    // Rows of blocks, on both sides.
    let rows = u64::from(h.div_ceil(block));
    let row_bytes = u64::from(w.div_ceil(block)) * element;
    let dst_row = u64::from(image.width.div_ceil(block)) * element;
    let mip0 = dst_row * u64::from(image.height.div_ceil(block));
    let from = buffer + src.footprint.offset + u64::from(top / block) * u64::from(pitch)
        + u64::from(left / block) * element;
    let to = texture as u64 + u64::from(y / block) * dst_row + u64::from(x / block) * element;
    let last = (rows - 1) * u64::from(pitch) + row_bytes;
    if crate::resource::readable_end(from).is_none_or(|end| from + last > end) {
        return Err("the source rows are not readable");
    }
    if crate::resource::readable_end(texture as u64).is_none_or(|end| texture as u64 + mip0 > end) {
        return Err("the destination's mip 0 is not mapped");
    }
    Ok(BufToTexPlan {
        texture,
        from,
        to,
        pitch: u64::from(pitch),
        dst_row,
        mip0,
        rows,
        row_bytes,
        last,
        rect: (x, y, w, h),
    })
}

/// Validates a `buffer_to_texture` copy and snapshots the source rows for deferred replay.
pub(super) fn capture_buf_to_tex(
    dst: &CopyLocation,
    at: (u32, u32, u32),
    src: &CopyLocation,
    source_box: Option<&[u32; 6]>,
) -> Result<Box<BufToTexCopy>, &'static str> {
    let p = plan_buf_to_tex(dst, at, src, source_box)?;
    crate::counters::memory::read(crate::counters::memory::Reader::CopyRows, p.from, p.last);
    let total = (p.rows * p.row_bytes) as usize;
    let mut data = vec![0u8; total];
    if p.rows == 1 || p.pitch == p.row_bytes {
        // SAFETY: `plan_buf_to_tex` verified `[p.from, p.from + p.last)` is readable.
        unsafe {
            std::ptr::copy_nonoverlapping(p.from as *const u8, data.as_mut_ptr(), total);
        }
    } else {
        for r in 0..p.rows {
            // SAFETY: each row is inside `[p.from, p.from + p.last)` verified above.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (p.from + r * p.pitch) as *const u8,
                    data.as_mut_ptr().add((r * p.row_bytes) as usize),
                    p.row_bytes as usize,
                );
            }
        }
    }
    Ok(Box::new(BufToTexCopy {
        dst_resource: dst.resource,
        texture: p.texture,
        to: p.to,
        mip0: p.mip0,
        dst_row: p.dst_row,
        row_bytes: p.row_bytes,
        rows: p.rows,
        rect: p.rect,
        data: data.into_boxed_slice(),
    }))
}

/// Replays a snapshotted `buffer_to_texture` copy into texture memory and refreshes its image.
pub(super) fn apply_buf_to_tex(copy: BufToTexCopy) {
    if crate::resource::readable_end(copy.texture as u64).is_none_or(|end| copy.texture as u64 + copy.mip0 > end) {
        count(Err("the destination's mip 0 is not mapped"));
        return;
    }
    crate::counters::memory::wrote(crate::counters::memory::Writer::CopyRows, copy.to, copy.rows * copy.row_bytes);
    if copy.rows == 1 || copy.dst_row == copy.row_bytes {
        // SAFETY: `mip0` bounds were verified above and `copy.data` is owned.
        unsafe {
            std::ptr::copy_nonoverlapping(copy.data.as_ptr(), copy.to as *mut u8, copy.data.len());
        }
    } else {
        for r in 0..copy.rows {
            // SAFETY: each row lies inside the mapped mip 0 and owned `copy.data`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    copy.data.as_ptr().add((r * copy.row_bytes) as usize),
                    (copy.to + r * copy.dst_row) as *mut u8,
                    copy.row_bytes as usize,
                );
            }
        }
    }
    if let Some(queue) = crate::record::shared() {
        let keys = [copy.dst_resource as usize, copy.texture as usize];
        // SAFETY: `copy.texture` is readable for the whole of mip 0 (checked above).
        let refreshed = unsafe {
            crate::target::refresh(queue.device(), &keys, copy.texture, copy.rect)
        };
        if let Some(Err(why)) = refreshed {
            tracing::warn!(%why, "a copied rectangle did not reach its image");
        }
    }
    count(Ok("buffer to texture"));
}

/// The copy, or why it is not done (direct path, no snapshot allocation).
fn buffer_to_texture(
    dst: &CopyLocation,
    at: (u32, u32, u32),
    src: &CopyLocation,
    source_box: Option<&[u32; 6]>,
) -> Result<(), &'static str> {
    let p = plan_buf_to_tex(dst, at, src, source_box)?;
    {
        use crate::counters::memory::{Reader, Writer, read, wrote};
        read(Reader::CopyRows, p.from, p.last);
        wrote(Writer::CopyRows, p.to, p.rows * p.row_bytes);
    }
    if p.rows == 1 || (p.pitch == p.row_bytes && p.dst_row == p.row_bytes) {
        // SAFETY: both ranges were checked above; contiguous rows copy as one span.
        unsafe {
            std::ptr::copy(p.from as *const u8, p.to as *mut u8, (p.rows * p.row_bytes) as usize);
        }
    } else {
        for r in 0..p.rows {
            // SAFETY: both ranges were checked above: the source rows lie in
            // readable memory, the destination rows inside mip 0 of the
            // texture's own memory, and the two are different resources.
            unsafe {
                std::ptr::copy(
                    (p.from + r * p.pitch) as *const u8,
                    (p.to + r * p.dst_row) as *mut u8,
                    p.row_bytes as usize,
                );
            }
        }
    }
    let Some(queue) = crate::record::shared() else {
        return Ok(());
    };
    let keys = [dst.resource as usize, p.texture as usize];
    // SAFETY: `p.texture` is readable for the whole of mip 0 (checked above).
    let refreshed = unsafe {
        crate::target::refresh(queue.device(), &keys, p.texture, p.rect)
    };
    if let Some(Err(why)) = refreshed {
        tracing::warn!(%why, "a copied rectangle did not reach its image");
    }
    Ok(())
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
