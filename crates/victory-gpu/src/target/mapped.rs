//! In-place row refresh for CPU-mapped textures (such as Scaleform's glyph
//! cache) that the title writes directly without a remap call.
//!
//! No call reports such a write, so the shadow is all that finds it: it must never hold bytes newer
//! than the image's, or "unchanged" is said of an old image for good. So the copy is made before the
//! upload reads the memory ([`Upload`]) and, where it can be, is what is uploaded. Where the image's
//! bytes are not known the shadow says so and the whole of mip 0 is written at the next check.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use super::TARGETS;
use crate::resource::ResourceDesc;

/// Textures the title has `Map`ped: the CPU may write them at any time
/// without a call saying so (Scaleform rasterises each new glyph straight
/// into its glyph cache).
static MAPPED: Mutex<Option<FxHashSet<usize>>> = Mutex::new(None);
/// Lock-free live count of [`MAPPED`].
static MAPPED_COUNT: AtomicUsize = AtomicUsize::new(0);
/// When [`MAPPED_COUNT`] is 1, holds that sole key so [`is_mapped`] and [`keep_shadow`] skip the lock.
static MAPPED_SINGLE: AtomicUsize = AtomicUsize::new(0);

/// What a mapped texture's image was made from.
struct Shadow {
    start: u64,
    len: usize,
    /// What the image shows of `start..start + len`; `None` = not known, the next check writes all of it.
    bytes: Option<Vec<u8>>,
    /// When last compared.
    checked: Instant,
    /// A [`refresh_mapped`] is writing the image: a second one could land first and be noted last.
    writing: bool,
    /// When the last such write ended.
    written: Option<Instant>,
}

impl Shadow {
    fn new(start: u64, len: usize, bytes: Option<Vec<u8>>) -> Shadow {
        Shadow { start, len, bytes, checked: Instant::now(), writing: false, written: None }
    }
}

/// Each shadow has its own lock: a compare reads a whole texture and must not hold up the binds of others.
static SHADOWS: Mutex<Option<FxHashMap<usize, Arc<Mutex<Shadow>>>>> = Mutex::new(None);

const FILTER_BITS: u32 = 10;
/// How many keys of [`SHADOWS`] fall in each bucket. Every texture bind asks whether its texture has a shadow and
/// nearly none does, so a zero here answers without the lock. Changed under it.
static FILTER: [AtomicU32; 1 << FILTER_BITS] = [const { AtomicU32::new(0) }; 1 << FILTER_BITS];

#[inline]
fn bucket(key: usize) -> &'static AtomicU32 {
    &FILTER[((key as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - FILTER_BITS)) as usize]
}

/// The shadow of `key`, if it has one.
#[inline]
fn shadow_of(key: usize) -> Option<Arc<Mutex<Shadow>>> {
    if bucket(key).load(Ordering::Acquire) == 0 {
        return None;
    }
    SHADOWS.lock().as_ref()?.get(&key).cloned()
}

/// Notes that the title mapped the texture `key`; whether that is new.
pub(crate) fn note_mapped(key: usize) -> bool {
    let mut guard = MAPPED.lock();
    let set = guard.get_or_insert_with(FxHashSet::default);
    let new = set.insert(key);
    if new {
        let len = set.len();
        MAPPED_SINGLE.store(if len == 1 { key } else { 0 }, Ordering::Release);
        MAPPED_COUNT.store(len, Ordering::Release);
    }
    new
}

/// The title maps the texture `key`. One that has an image already (`tex-prep` makes them early) was
/// uploaded without a shadow: from here on the CPU may write it, and what it wrote is found only if
/// the shadow exists. It says "not known", so the image is written once; [`due`] keeps that off an
/// image the GPU wrote, which a title maps to read back.
pub(crate) fn note_map(key: usize, desc: &ResourceDesc) {
    // Mapped before the record is looked up: an upload that ends meanwhile sees one or the other.
    if !note_mapped(key) || desc.gpu_writable() || !packed(desc) {
        return;
    }
    let Some((start, end)) = super::made::span_of(key) else { return };
    unknown(key, start, end - start);
    // Caches that skip a bind may hold it, and the refresh runs at binds.
    crate::list::table_cache::bump_texture(key);
}

/// Gives `key` a shadow that knows nothing, unless it has one: that is of a thread that made the image meanwhile.
fn unknown(key: usize, start: u64, len: u64) {
    let mut guard = SHADOWS.lock();
    let map = guard.get_or_insert_with(FxHashMap::default);
    if !map.contains_key(&key) {
        insert(map, key, Shadow::new(start, len as usize, None));
    }
}

/// Whether the texels of `key`'s image are the GPU's, or the memory no longer holds them: writing all
/// of it from memory would undo that.
fn gpu_owns(key: usize) -> bool {
    !super::UPLOADED.contains(key)
        || crate::hazard::gpu_written(key)
        || TARGETS.with_ref(key, |t| t._tracked.gpu_wrote.load(Ordering::Acquire)).unwrap_or(false)
        || super::made::span_of(key).is_some_and(|(s, e)| crate::devmem::released_overlaps(s, e))
}

/// A command that writes `key`'s image on the GPU is recorded.
pub(crate) fn gpu_writes(key: usize) {
    TARGETS.with_ref(key, |t| t._tracked.gpu_wrote.store(true, Ordering::Release));
}

/// Whether the title has mapped the texture `key` (its image is refreshed from
/// the CPU's writes at binds, so a cache that skips a bind must not hold it).
#[inline]
pub(crate) fn is_mapped(key: usize) -> bool {
    let count = MAPPED_COUNT.load(Ordering::Acquire);
    if count == 0 {
        return false;
    }
    if count == 1 {
        let single = MAPPED_SINGLE.load(Ordering::Acquire);
        if single != 0 {
            return single == key;
        }
    }
    MAPPED.lock().as_ref().is_some_and(|m| m.contains(&key))
}

/// Drops the shadow snapshot for a retired target so its bytes can be freed,
/// or for an image the GPU now owns ([`crate::list::map_readback`]).
#[inline]
pub(crate) fn forget_shadow(key: usize) {
    if bucket(key).load(Ordering::Acquire) == 0 {
        return;
    }
    if let Some(shadows) = SHADOWS.lock().as_mut()
        && shadows.remove(&key).is_some()
    {
        bucket(key).fetch_sub(1, Ordering::Release);
    }
}

/// Drops mapped-texture tracking when the owning `Resource` is dropped.
#[inline]
pub(super) fn forget_mapped(key: usize) {
    if MAPPED_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    if let Some(mapped) = MAPPED.lock().as_mut()
        && mapped.remove(&key)
    {
        let len = mapped.len();
        let single = if len == 1 { mapped.iter().copied().next().unwrap_or(0) } else { 0 };
        MAPPED_SINGLE.store(single, Ordering::Release);
        MAPPED_COUNT.store(len, Ordering::Release);
    }
}

/// Whether the texture's rows are refreshed at all: a tiled one keeps its first image and needs no shadow.
fn linear(desc: &ResourceDesc) -> bool {
    crate::resource::texture_layout(desc).is_none_or(|t| {
        t.planes.first().is_none_or(|p| p.layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR)
    })
}

/// Whether the memory starts with mip 0 as the packed rows an upload takes (`made::linear_mip0`
/// has nothing to do). Linear mips lie smallest first, so mip 0 is at the start only when alone.
fn packed(desc: &ResourceDesc) -> bool {
    crate::resource::texture_layout(desc).is_none_or(|t| {
        t.planes.len() == 1
            && t.planes[0].layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR
            && t.planes[0].layout.mips.first().is_some_and(|m| {
                m.offset == 0 && m.pitch == m.width && m.rows == m.height && m.depth <= 1
            })
    })
}

/// A copy of title memory that is known to be readable.
///
/// # Safety
/// `start..start + len` is mapped and readable.
unsafe fn copy_of(start: u64, len: usize) -> Vec<u8> {
    // SAFETY: the caller's contract.
    let raw = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
    let bytes = super::detile::pull_if_wc(start, raw).into_owned();
    crate::counters::memory::read(crate::counters::memory::Reader::MappedCompare, start, len as u64);
    bytes
}

fn readable(start: u64, len: usize) -> bool {
    start >= 0x10000 && crate::maps::readable_end(start).is_some_and(|end| end >= start.saturating_add(len as u64))
}

fn insert(map: &mut FxHashMap<usize, Arc<Mutex<Shadow>>>, key: usize, shadow: Shadow) {
    if map.insert(key, Arc::new(Mutex::new(shadow))).is_none() {
        bucket(key).fetch_add(1, Ordering::Release);
    }
}

/// The old order (`VICTORY_PLACED_VOLATILE_ORDERED=0`): the memory as it is after the upload.
pub(super) fn keep_shadow(key: usize, start: u64, len: u64, desc: &ResourceDesc) {
    if !is_mapped(key) || !linear(desc) {
        return;
    }
    // SAFETY: the image was just uploaded from these bytes, so they are
    // mapped and readable.
    let bytes = unsafe { copy_of(start, len as usize) };
    let mut guard = SHADOWS.lock();
    insert(guard.get_or_insert_with(FxHashMap::default), key, Shadow::new(start, len as usize, Some(bytes)));
}

/// An upload of `start..start + len` into `key`'s image, begun before anything reads the memory.
pub(super) struct Upload {
    key: usize,
    start: u64,
    len: usize,
    desc: ResourceDesc,
    begun: Instant,
    /// The copy, when the title had mapped the texture and the memory was readable.
    bytes: Option<Vec<u8>>,
}

impl Upload {
    pub(super) fn begin(key: usize, start: u64, len: u64, desc: &ResourceDesc) -> Upload {
        let len = len as usize;
        let begun = Instant::now();
        let bytes = (is_mapped(key) && linear(desc) && readable(start, len)).then(|| {
            // SAFETY: just checked.
            unsafe { copy_of(start, len) }
        });
        Upload { key, start, len, desc: *desc, begun, bytes }
    }

    /// The copy, when it is exactly the `needed` bytes of packed rows the upload takes: uploading it
    /// saves a read of the memory, and image and shadow are then the same bytes.
    pub(super) fn copy(&self, needed: u64) -> Option<&[u8]> {
        self.bytes.as_deref().filter(|b| b.len() as u64 == needed && packed(&self.desc))
    }

    /// The image is filled. `alone`: no other upload into it ran at the same time.
    pub(super) fn end(self, alone: bool) {
        // Asked again: the title may have mapped it during the upload.
        if !is_mapped(self.key) || !linear(&self.desc) {
            return;
        }
        let mut guard = SHADOWS.lock();
        let map = guard.get_or_insert_with(FxHashMap::default);
        // Rows an older check wrote meanwhile may lie over the upload's or under them. One that ends
        // after this finds another shadow than its own (`finish`).
        let crossed = map.get(&self.key).is_some_and(|s| {
            s.try_lock().is_none_or(|s| s.written.is_some_and(|at| at >= self.begun))
        });
        let bytes = self.bytes.filter(|_| alone && !crossed);
        if bytes.is_some() || packed(&self.desc) {
            insert(map, self.key, Shadow::new(self.start, self.len, bytes));
        }
    }
}

/// `key` was handed an image filled earlier for another address: what the memory held then is not known.
pub(super) fn reused(key: usize, start: u64, len: u64, desc: &ResourceDesc) {
    if is_mapped(key) && packed(desc) {
        unknown(key, start, len);
    }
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

#[inline]
fn refresh_enabled() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_GLYPH_REFRESH").is_none_or(|v| v != "0");
        ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    match ON.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

#[inline]
fn check_every_bind() -> bool {
    static EVERY: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_GLYPH_EVERY").is_some();
        EVERY.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    match EVERY.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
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
/// Takes [`SHADOWS`], the shadow and [`TARGETS`] one after the other, never two together.
pub(crate) fn refresh_mapped(device: &victory_vulkan::device::Device, key: usize) {
    let Some(shadow) = shadow_of(key) else { return };
    if !refresh_enabled() {
        return;
    }
    let Some((snapshot, changed)) = due(key, &shadow) else { return };
    let result = write_rows(device, key, &snapshot, changed);
    finish(key, &shadow, matches!(result, Some(Ok(_))).then_some(snapshot));
    match result {
        Some(Ok(rows)) => {
            static SAID: AtomicU64 = AtomicU64::new(0);
            let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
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
        Some(Err(why)) => {
            tracing::warn!(key = format_args!("{key:#x}"), %why, "a mapped texture's written rows did not reach its image");
        }
        None => {}
    }
}

/// [`rewritten`], but an image of unknown bytes that the GPU wrote is left alone from now on.
#[allow(clippy::type_complexity)]
fn due(key: usize, shadow: &Mutex<Shadow>) -> Option<(Vec<u8>, Option<(usize, usize)>)> {
    let is_unknown = shadow.try_lock()?.bytes.is_none();
    if is_unknown && gpu_owns(key) {
        forget_shadow(key);
        return None;
    }
    rewritten(shadow)
}

/// The memory now and the first and last byte the image lacks (`None`: all of mip 0), or `None` when
/// there is nothing to write or it is too early to look. After `Some`, call [`finish`].
#[allow(clippy::type_complexity)]
fn rewritten(shadow: &Mutex<Shadow>) -> Option<(Vec<u8>, Option<(usize, usize)>)> {
    // Another thread is comparing it now: its answer serves this bind too, as one of the last 4 ms does.
    let mut shadow = shadow.try_lock()?;
    // At most once per `CHECK_EVERY`: an uncapped run presents ~600
    // frames a second and the compare reads the whole texture, so one
    // per frame was a quarter of the run's CPU. A title at 60 Hz still
    // gets one per frame.
    const CHECK_EVERY: Duration = Duration::from_millis(4);
    if shadow.writing || (shadow.checked.elapsed() < CHECK_EVERY && !check_every_bind()) {
        return None;
    }
    shadow.checked = Instant::now();
    let (start, len) = (shadow.start, shadow.len);
    let found = match &shadow.bytes {
        Some(then) => {
            // SAFETY: the memory of a resource a descriptor names this frame,
            // which the title keeps alive while it is in use; the length is the
            // one it was uploaded with.
            let raw_now = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
            let now = super::detile::pull_if_wc(start, raw_now);
            crate::counters::memory::read(crate::counters::memory::Reader::MappedCompare, start, len as u64);
            let span = changed_span(now.as_ref(), then)?;
            // What is copied is what the shadow then says was: the CPU may go
            // on writing the memory meanwhile.
            (now.into_owned(), Some(span))
        }
        None if readable(start, len) => {
            // SAFETY: just checked.
            (unsafe { copy_of(start, len) }, None)
        }
        None => return None,
    };
    shadow.writing = true;
    Some(found)
}

/// Ends what [`rewritten`] began: the image now shows `shown` (`None`: nothing was written).
fn finish(key: usize, shadow: &Arc<Mutex<Shadow>>, shown: Option<Vec<u8>>) {
    let wrote = shown.is_some();
    {
        let mut shadow = shadow.lock();
        shadow.writing = false;
        if wrote {
            shadow.bytes = shown;
            shadow.written = Some(Instant::now());
        }
    }
    // The image was filled again meanwhile, and these older rows may lie over the newer ones.
    if wrote
        && let Some(current) = shadow_of(key)
        && !Arc::ptr_eq(&current, shadow)
    {
        current.lock().bytes = None;
    }
}

/// Writes the rows of `changed` (`None`: all) of `snapshot` into mip 0 of `key`'s image; the rows
/// written, or `None` when the image cannot take them.
fn write_rows(
    device: &victory_vulkan::device::Device,
    key: usize,
    snapshot: &[u8],
    changed: Option<(usize, usize)>,
) -> Option<Result<(u32, u32), String>> {
    let image = TARGETS.with_ref(key, |t| Arc::clone(&t.image))?;
    let d = image.description();
    if !d.is_2d() {
        return None;
    }
    let row = victory_vulkan::upload::byte_size(d.format, d.width, 1)?;
    let whole = victory_vulkan::upload::byte_size(d.format, d.width, d.height)?;
    if row == 0 || whole < row || whole as usize > snapshot.len() {
        return None;
    }
    let (first, last) = changed.unwrap_or((0, whole as usize - 1));
    if last as u64 >= whole {
        return None;
    }
    // In rows of blocks, then in texels: a compressed row is 4 texels high.
    let block_h = d.height.div_ceil((whole / row) as u32).max(1);
    let (top, bottom) = (first as u64 / row, last as u64 / row + 1);
    let y = top as u32 * block_h;
    let rect = (0, y, d.width, ((bottom - top) as u32 * block_h).min(d.height - y));
    // SAFETY: `snapshot` holds the whole of mip 0 (`whole` bytes, checked).
    let sent = unsafe { victory_vulkan::upload::refresh_region(device, &image, snapshot.as_ptr(), rect) };
    Some(sent.map(|()| (rect.1, rect.1 + rect.3)))
}

/// Tests: what the next check of `key` would write (see [`rewritten`]); nothing is written.
#[cfg(test)]
pub(super) fn next_write(key: usize) -> Option<Option<(usize, usize)>> {
    std::thread::sleep(Duration::from_millis(6));
    let shadow = shadow_of(key)?;
    let (_, changed) = due(key, &shadow)?;
    finish(key, &shadow, None);
    Some(changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 64 x 64 R32_FLOAT, linear: 256-byte rows, packed.
    fn desc() -> ResourceDesc {
        ResourceDesc::sampled(41, 64, 64).with_layout(1)
    }

    /// Rows of an older check and a new upload cross: whichever landed last, the image's bytes are not known.
    #[test]
    fn a_check_that_crosses_an_upload_leaves_no_false_shadow() {
        let _serial = crate::test_serial::lock();
        let key = 0x7000_5550usize;
        let mut memory = vec![3u8; 0x4000];
        let start = memory.as_mut_ptr() as u64;
        if !readable(start, 0x4000) {
            return;
        }
        // SAFETY: `memory` lives to the end of the test and nothing else borrows it.
        let write = |v: u8| unsafe { std::ptr::write_volatile((start as *mut u8).add(0x100), v) };
        note_mapped(key);
        super::super::UPLOADED.insert(key);
        for check_ends_first in [true, false] {
            forget_shadow(key);
            Upload::begin(key, start, 0x4000, &desc()).end(true);
            assert_eq!(next_write(key), None);
            write(if check_ends_first { 7 } else { 8 });
            std::thread::sleep(Duration::from_millis(6));
            let old = shadow_of(key).unwrap();
            let (rows, changed) = rewritten(&old).expect("written");
            assert_eq!(changed, Some((0x100, 0x100)));
            std::thread::sleep(Duration::from_millis(6));
            assert!(rewritten(&old).is_none(), "one write at a time");
            let upload = Upload::begin(key, start, 0x4000, &desc());
            if check_ends_first {
                finish(key, &old, Some(rows));
                upload.end(true);
            } else {
                upload.end(true);
                finish(key, &old, Some(rows));
            }
            assert_eq!(next_write(key), Some(None), "all of it is written again");
        }
        super::super::UPLOADED.remove(key);
        forget_shadow(key);
        forget_mapped(key);
        drop(memory);
    }

    /// The filter follows the map: a key is found from `keep_shadow` to `forget_shadow`, whatever else shares
    /// its bucket, and every bucket is back where it was after the last one goes.
    #[test]
    fn a_texture_has_a_shadow_from_keep_to_forget() {
        let _serial = crate::test_serial::lock();
        let memory = [vec![3u8; 0x4000], vec![4u8; 0x4000]];
        let desc = desc();
        let a = 0x7000_1230usize;
        let b = (1..).map(|i| a + i * 16).find(|&k| std::ptr::eq(bucket(k), bucket(a))).unwrap();
        let before = bucket(a).load(Ordering::Relaxed);
        assert!(shadow_of(a).is_none());
        keep_shadow(a, memory[0].as_ptr() as u64, 0x4000, &desc);
        assert!(shadow_of(a).is_none(), "never mapped");
        for (key, m) in [(a, &memory[0]), (b, &memory[1]), (a, &memory[1])] {
            note_mapped(key);
            keep_shadow(key, m.as_ptr() as u64, 0x4000, &desc);
        }
        assert_eq!(bucket(a).load(Ordering::Relaxed), before + 2);
        assert_eq!(shadow_of(a).unwrap().lock().bytes.as_ref(), Some(&memory[1]));
        forget_shadow(a);
        forget_shadow(a);
        assert!(shadow_of(a).is_none() && shadow_of(b).is_some());
        forget_shadow(b);
        assert_eq!(bucket(a).load(Ordering::Relaxed), before);
        forget_mapped(a);
        forget_mapped(b);
    }

    /// The span of changed bytes is exact across block edges, and an equal
    /// pair has none.
    #[test]
    fn the_changed_span_is_the_first_and_last_differing_byte() {
        let _serial = crate::test_serial::lock();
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
}
