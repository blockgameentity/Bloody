//! What a sampled image is made from: its title memory, detiled when the
//! description says it is tiled, and the book of which memory each image came
//! from, so a remap or a streamed write into that memory makes it again
//! (`crate::remap`).

use std::collections::HashMap;

use parking_lot::{Mutex, RwLock};

use super::{TARGETS, UPLOADED};
use crate::resource::ResourceDesc;

/// Mip 0 of a texture in title memory at `ptr`, as packed rows: the
/// description's swizzle detiled ([`crate::resource::texture_layout`]), or
/// `None` when the memory is already linear (or the layout is one this
/// cannot walk), in which case the bytes are uploaded as they are.
///
/// A texture the title streams into its tiled heap is in the console's
/// swizzle (`SW_4KB_S` unless the description says otherwise); uploaded as
/// linear rows its icons were streaks of every fourth texel.
pub(super) fn linear_mip0(ptr: *const u8, desc: &ResourceDesc, needed: u64) -> Option<Vec<u8>> {
    let texture = crate::resource::texture_layout(desc).filter(|t| t.planes.len() == 1)?;
    let layout = &texture.planes[0].layout;
    if layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR {
        return None;
    }
    let end = crate::resource::readable_end(ptr as u64)?;
    if (ptr as u64).saturating_add(texture.size) > end {
        return None;
    }
    crate::counters::memory::read(
        crate::counters::memory::Reader::Detile,
        ptr as u64,
        texture.size,
    );
    let mip = layout.mips.first()?;
    let row = mip.width as usize * layout.desc.element_bytes as usize;
    let rows = mip.height as usize;
    if (row * rows) as u64 != needed {
        return None;
    }
    // SAFETY: the texture's whole layout lies in readable memory (checked).
    let tiled = unsafe { std::slice::from_raw_parts(ptr, texture.size as usize) };
    let mut linear = vec![0u8; row * rows];
    layout
        .detile(tiled, 0, 0, &mut linear, row, row * rows)
        .ok()?;
    Some(linear)
}

/// 4 MiB address buckets for O(1) overlap queries in [`memory_changed`].
const BUCKET_SHIFT: u32 = 22;

#[derive(Default)]
struct MadeIndex {
    by_key: HashMap<usize, (u64, u64)>,
    buckets: HashMap<u64, Vec<(usize, u64, u64)>>,
}

impl MadeIndex {
    fn insert(&mut self, key: usize, start: u64, end: u64) {
        if let Some((old_s, old_e)) = self.by_key.insert(key, (start, end)) {
            self.remove_from_buckets(key, old_s, old_e);
        }
        if end <= start {
            return;
        }
        let b0 = start >> BUCKET_SHIFT;
        let b1 = (end - 1) >> BUCKET_SHIFT;
        for b in b0..=b1 {
            self.buckets.entry(b).or_default().push((key, start, end));
        }
    }

    fn remove(&mut self, key: usize) {
        if let Some((s, e)) = self.by_key.remove(&key) {
            self.remove_from_buckets(key, s, e);
        }
    }

    fn remove_from_buckets(&mut self, key: usize, start: u64, end: u64) {
        if end <= start {
            return;
        }
        let b0 = start >> BUCKET_SHIFT;
        let b1 = (end - 1) >> BUCKET_SHIFT;
        for b in b0..=b1 {
            if let Some(list) = self.buckets.get_mut(&b) {
                list.retain(|&(k, _, _)| k != key);
                if list.is_empty() {
                    self.buckets.remove(&b);
                }
            }
        }
    }

    fn overlapping(&self, start: u64, end: u64) -> Vec<usize> {
        if end <= start {
            return Vec::new();
        }
        let b0 = start >> BUCKET_SHIFT;
        let b1 = (end - 1) >> BUCKET_SHIFT;
        let mut hit = Vec::new();
        for b in b0..=b1 {
            if let Some(list) = self.buckets.get(&b) {
                for &(key, s, e) in list {
                    if s < end && start < e {
                        hit.push(key);
                    }
                }
            }
        }
        hit
    }
}

/// The title memory each image in [`UPLOADED`] was made from, indexed by 4 MiB
/// buckets behind an `RwLock` so concurrent DirectStorage workers never
/// contend or O(N)-scan 40k textures in [`memory_changed`].
static MADE_FROM: std::sync::OnceLock<RwLock<MadeIndex>> = std::sync::OnceLock::new();

fn made_from() -> &'static RwLock<MadeIndex> {
    MADE_FROM.get_or_init(|| RwLock::new(MadeIndex::default()))
}

/// Keys whose memory changed since their image was made ([`stale`]).
static DIRTY: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// Whether [`DIRTY`] may hold anything: the bind path asks every time.
static ANY_DIRTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Lock-free bounding box of all ranges in [`MADE_FROM`].
static MADE_MIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
static MADE_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes that the image for `key` was just filled from `start..start + len`.
pub(super) fn uploaded(key: usize, start: u64, len: u64, desc: &ResourceDesc) {
    UPLOADED
        .lock()
        .get_or_insert_with(Default::default)
        .insert(key);
    // A texture the GPU writes is the GPU's: its memory is not what it
    // shows, and making it again from there would undo what was drawn (an
    // R8 target remade from memory every frame turned the picture black).
    if desc.gpu_writable() {
        return;
    }
    keep_shadow(key, start, len);
    let end = start.saturating_add(len);
    made_from().write().insert(key, start, end);
    MADE_MIN.fetch_min(start, std::sync::atomic::Ordering::Release);
    MADE_MAX.fetch_max(end, std::sync::atomic::Ordering::Release);
}

/// The bytes a texture's image is read from: its whole layout when it is
/// tiled (detiling walks all of it), else mip 0.
pub(super) fn span(desc: &ResourceDesc, needed: u64) -> u64 {
    crate::resource::texture_layout(desc).map_or(needed, |t| t.size.max(needed))
}

/// Marks every image made from memory overlapping `start..end`, so its next
/// bind makes it again; answers how many were marked.
pub(crate) fn memory_changed(start: u64, end: u64) -> u64 {
    if end <= MADE_MIN.load(std::sync::atomic::Ordering::Acquire)
        || start >= MADE_MAX.load(std::sync::atomic::Ordering::Acquire)
    {
        return 0;
    }
    let hit = made_from().read().overlapping(start, end);
    if hit.is_empty() {
        return 0;
    }
    let mut dirty = DIRTY.lock();
    let dirty = dirty.get_or_insert_with(Default::default);
    let before = dirty.len();
    dirty.extend(hit);
    ANY_DIRTY.store(true, std::sync::atomic::Ordering::Release);
    (dirty.len() - before) as u64
}

/// Whether the image for `key` has to be made again: its memory changed
/// ([`memory_changed`]). Taken: answering yes clears the mark.
pub(crate) fn stale(key: usize) -> bool {
    if !ANY_DIRTY.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let mut dirty = DIRTY.lock();
    let Some(set) = dirty.as_mut() else {
        return false;
    };
    let was = set.remove(&key);
    if set.is_empty() {
        ANY_DIRTY.store(false, std::sync::atomic::Ordering::Release);
    }
    was
}

/// Forgets the image for `key`, so the next bind makes a new one from the
/// memory as it is now. The old image may still be named by a list in flight,
/// so it is handed to `crate::remap` and freed once the GPU is past it.
pub(crate) fn retire(key: usize) {
    UPLOADED.lock().as_mut().map(|set| set.remove(&key));
    made_from().write().remove(key);
    if let Some(descriptions) = super::DESCRIPTIONS.lock().as_mut() {
        descriptions.remove(&key);
    }
    if let Some(shadows) = SHADOWS.lock().as_mut() {
        shadows.remove(&key);
    }
    let target = TARGETS
        .lock()
        .as_mut()
        .and_then(|targets| targets.remove(&key));
    if let Some(target) = target {
        let d = target.image.description();
        crate::counters::image_gone(
            victory_vulkan::upload::byte_size(d.format, d.width, d.height).unwrap_or(0),
        );
        crate::remap::retire(Box::new(target));
    }
}

/// Textures the title has `Map`ped: the CPU may write them at any time
/// without a call saying so (Scaleform rasterises each new glyph straight
/// into its glyph cache).
static MAPPED: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// What a mapped texture's image was made from: `(start, bytes, when last
/// compared)`.
static SHADOWS: Mutex<Option<HashMap<usize, (u64, Vec<u8>, std::time::Instant)>>> =
    Mutex::new(None);

/// Notes that the title mapped the texture `key`.
pub(crate) fn note_mapped(key: usize) {
    MAPPED
        .lock()
        .get_or_insert_with(Default::default)
        .insert(key);
}

/// Keeps the bytes a mapped texture's image was just made from.
fn keep_shadow(key: usize, start: u64, len: u64) {
    if !MAPPED.lock().as_ref().is_some_and(|m| m.contains(&key)) {
        return;
    }
    // SAFETY: the image was just uploaded from these bytes, so they are
    // mapped and readable.
    let bytes = unsafe { std::slice::from_raw_parts(start as *const u8, len as usize) }.to_vec();
    crate::counters::memory::read(crate::counters::memory::Reader::MappedCompare, start, len);
    SHADOWS
        .lock()
        .get_or_insert_with(HashMap::new)
        .insert(key, (start, bytes, std::time::Instant::now()));
}

/// The first and last byte at which `now` and `then` differ, or `None` if
/// they are equal. Compared a block at a time with `memcmp`: the per-frame
/// check of a 2048x2048 glyph cache is nearly always "unchanged", and a byte
/// by byte `zip` over its 4 MiB took over half of a run's CPU.
fn changed_span(now: &[u8], then: &[u8]) -> Option<(usize, usize)> {
    const BLOCK: usize = 4096;
    let len = now.len().min(then.len());
    let (now, then) = (&now[..len], &then[..len]);
    if now == then {
        return None;
    }
    let first_block = now
        .chunks(BLOCK)
        .zip(then.chunks(BLOCK))
        .position(|(a, b)| a != b)?;
    let last_block = now
        .chunks(BLOCK)
        .zip(then.chunks(BLOCK))
        .rposition(|(a, b)| a != b)?;
    let within = |block: usize| (block * BLOCK, ((block + 1) * BLOCK).min(len));
    let (lo, hi) = within(first_block);
    let first = lo
        + now[lo..hi]
            .iter()
            .zip(&then[lo..hi])
            .position(|(a, b)| a != b)?;
    let (lo, hi) = within(last_block);
    let last = lo
        + now[lo..hi]
            .iter()
            .zip(&then[lo..hi])
            .rposition(|(a, b)| a != b)?;
    Some((first, last))
}

/// Brings the image of a mapped texture up to date with what the CPU wrote
/// into its memory since: compared at most every 4 ms (a `memcmp` of the
/// texture, 0.2 ms for a 2048x2048 glyph cache), and the band of rows that
/// differ is copied into the image where it is (`vkCopyMemoryToImage`). A
/// texture never mapped returns at once.
///
/// Scaleform rasterises each new glyph straight into its mapped glyph cache,
/// and the cache's image was made once, at its first bind, so every glyph
/// added later never drew ("N t" for "Notices"). Making the image again
/// instead retired the one every list in flight named, and a run with that
/// drew a black frame (93.86% of the frame non-background without it, 0%
/// with): here the image stays, and the same slot keeps naming it.
///
/// shortcut: the rows are written while lists in flight may still sample the
/// image. A glyph cache only writes cells nothing draws from yet; a texture
/// rewritten in place would show a torn frame. Linear textures only (a tiled
/// one keeps its first image). `VICTORY_GLYPH_REFRESH=0` turns it off.
///
/// Takes [`SHADOWS`] and [`TARGETS`] one after the other, never together:
/// [`super::sampled_view`] takes the second inside the first.
pub(crate) fn refresh_mapped(device: &victory_vulkan::device::Device, key: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_GLYPH_REFRESH").is_none_or(|v| v != "0")) {
        return;
    }
    let (snapshot, first, last) = {
        let mut shadows = SHADOWS.lock();
        let Some((start, bytes, checked)) = shadows.as_mut().and_then(|s| s.get_mut(&key)) else {
            return;
        };
        // At most once per `CHECK_EVERY`: an uncapped run presents ~600
        // frames a second and the compare reads the whole texture, so one
        // per frame was a quarter of the run's CPU. A title at 60 Hz still
        // gets one per frame.
        const CHECK_EVERY: std::time::Duration = std::time::Duration::from_millis(4);
        static EVERY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if checked.elapsed() < CHECK_EVERY
            && !*EVERY.get_or_init(|| std::env::var_os("VICTORY_GLYPH_EVERY").is_some())
        {
            return;
        }
        *checked = std::time::Instant::now();
        // SAFETY: the memory of a resource a descriptor names this frame,
        // which the title keeps alive while it is in use; the length is the
        // one it was uploaded with.
        let now = unsafe { std::slice::from_raw_parts(*start as *const u8, bytes.len()) };
        crate::counters::memory::read(
            crate::counters::memory::Reader::MappedCompare,
            *start,
            bytes.len() as u64,
        );
        let Some((first, last)) = changed_span(now, bytes) else {
            return;
        };
        // What is copied is what the shadow then says was: the CPU may go
        // on writing the memory meanwhile.
        (now.to_vec(), first, last)
    };
    let linear =
        crate::resource::texture_memory(key as crate::object::This).is_some_and(|(_, desc)| {
            crate::resource::texture_layout(&desc).is_none_or(|t| {
                t.planes.first().is_none_or(|p| {
                    p.layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR
                })
            })
        });
    if !linear {
        return;
    }
    let result = {
        let targets = TARGETS.lock();
        let Some(image) = targets.as_ref().and_then(|t| t.get(&key)).map(|t| &t.image) else {
            return;
        };
        let d = image.description();
        let (Some(row), Some(whole)) = (
            victory_vulkan::upload::byte_size(d.format, d.width, 1),
            victory_vulkan::upload::byte_size(d.format, d.width, d.height),
        ) else {
            return;
        };
        if row == 0 || whole as usize > snapshot.len() || last as u64 >= whole {
            return;
        }
        // In rows of blocks, then in texels: a compressed row is 4 texels high.
        let block_h = d.height.div_ceil((whole / row) as u32).max(1);
        let (top, bottom) = (first as u64 / row, last as u64 / row + 1);
        let y = top as u32 * block_h;
        let rect = (
            0,
            y,
            d.width,
            ((bottom - top) as u32 * block_h).min(d.height - y),
        );
        // SAFETY: `snapshot` holds the whole of mip 0 (`whole` bytes, checked).
        unsafe { victory_vulkan::upload::refresh_region(device, image, snapshot.as_ptr(), rect) }
            .map(|()| (rect.1, rect.1 + rect.3))
    };
    match result {
        Ok(rows) => {
            if let Some((_, bytes, _)) = SHADOWS.lock().as_mut().and_then(|s| s.get_mut(&key)) {
                bytes.copy_from_slice(&snapshot);
            }
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() || std::env::var_os("VICTORY_GLYPH_TRACE").is_some() {
                tracing::info!(
                    n,
                    frame = crate::frame::current(),
                    key = format_args!("{key:#x}"),
                    ?rows,
                    "a mapped texture's written rows reached its image"
                );
            }
        }
        Err(why) => {
            tracing::warn!(key = format_args!("{key:#x}"), %why, "a mapped texture's written rows did not reach its image");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The span of changed bytes is exact across block edges, and an equal
    /// pair has none.
    #[test]
    fn the_changed_span_is_the_first_and_last_differing_byte() {
        let then = vec![7u8; 10_000];
        assert_eq!(changed_span(&then, &then), None);
        let mut now = then.clone();
        now[5000] = 1;
        assert_eq!(changed_span(&now, &then), Some((5000, 5000)));
        now[4095] = 1;
        now[9999] = 1;
        assert_eq!(changed_span(&now, &then), Some((4095, 9999)));
        now[0] = 1;
        assert_eq!(changed_span(&now, &then), Some((0, 9999)));
    }

    /// A change to memory an image was made from marks it once; a change
    /// beside it does not; a retired key is forgotten.
    #[test]
    fn a_change_marks_the_images_made_from_it_once() {
        let plain = ResourceDesc::sampled(41, 64, 64);
        uploaded(7, 0x1000, 0x1000, &plain);
        uploaded(8, 0x4000, 0x1000, &plain);
        assert_eq!(memory_changed(0x2000, 0x3000), 0, "beside both");
        assert!(!stale(7));
        assert_eq!(memory_changed(0x1800, 0x1900), 1);
        assert!(stale(7), "marked");
        assert!(!stale(7), "taken once");
        assert!(!stale(8));
        retire(8);
        assert_eq!(
            memory_changed(0x4000, 0x5000),
            0,
            "retired: no longer made from it"
        );
    }
}
