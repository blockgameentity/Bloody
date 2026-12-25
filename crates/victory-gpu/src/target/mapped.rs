//! In-place row refresh for CPU-mapped textures (such as Scaleform's glyph
//! cache) that the title writes directly without a remap call.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use super::TARGETS;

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
    bytes: Vec<u8>,
    /// When last compared.
    checked: std::time::Instant,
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

/// Notes that the title mapped the texture `key`.
pub(crate) fn note_mapped(key: usize) {
    let mut guard = MAPPED.lock();
    let set = guard.get_or_insert_with(FxHashSet::default);
    if set.insert(key) {
        let len = set.len();
        MAPPED_SINGLE.store(if len == 1 { key } else { 0 }, Ordering::Release);
        MAPPED_COUNT.store(len, Ordering::Release);
    }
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

/// Keeps the bytes a mapped texture's image was just made from.
pub(super) fn keep_shadow(key: usize, start: u64, len: u64) {
    if !is_mapped(key) {
        return;
    }
    // SAFETY: the image was just uploaded from these bytes, so they are
    // mapped and readable.
    let raw = unsafe { std::slice::from_raw_parts(start as *const u8, len as usize) };
    let bytes = super::detile::pull_if_wc(start, raw).into_owned();
    crate::counters::memory::read(crate::counters::memory::Reader::MappedCompare, start, len);
    let mut guard = SHADOWS.lock();
    let map = guard.get_or_insert_with(FxHashMap::default);
    let shadow = Shadow { start, bytes, checked: std::time::Instant::now() };
    if map.insert(key, Arc::new(Mutex::new(shadow))).is_none() {
        bucket(key).fetch_add(1, Ordering::Release);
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
    let (snapshot, first, last) = {
        // Another thread is comparing it now: its answer serves this bind too, as one of the last 4 ms does.
        let Some(mut shadow) = shadow.try_lock() else { return };
        let Shadow { start, bytes, checked } = &mut *shadow;
        // At most once per `CHECK_EVERY`: an uncapped run presents ~600
        // frames a second and the compare reads the whole texture, so one
        // per frame was a quarter of the run's CPU. A title at 60 Hz still
        // gets one per frame.
        const CHECK_EVERY: std::time::Duration = std::time::Duration::from_millis(4);
        if checked.elapsed() < CHECK_EVERY && !check_every_bind() {
            return;
        }
        *checked = std::time::Instant::now();
        // SAFETY: the memory of a resource a descriptor names this frame,
        // which the title keeps alive while it is in use; the length is the
        // one it was uploaded with.
        let raw_now = unsafe { std::slice::from_raw_parts(*start as *const u8, bytes.len()) };
        let now = super::detile::pull_if_wc(*start, raw_now);
        crate::counters::memory::read(
            crate::counters::memory::Reader::MappedCompare,
            *start,
            bytes.len() as u64,
        );
        let Some((first, last)) = changed_span(now.as_ref(), bytes) else {
            return;
        };
        // What is copied is what the shadow then says was: the CPU may go
        // on writing the memory meanwhile.
        (now.into_owned(), first, last)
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
        let Some(image) = TARGETS.with_ref(key, |t| Arc::clone(&t.image)) else {
            return;
        };
        let d = image.description();
        if !d.is_2d() {
            return;
        }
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
        unsafe { victory_vulkan::upload::refresh_region(device, &image, snapshot.as_ptr(), rect) }
            .map(|()| (rect.1, rect.1 + rect.3))
    };
    match result {
        Ok(rows) => {
            // A shadow made meanwhile (the image was made again) is another one and holds newer bytes.
            shadow.lock().bytes.copy_from_slice(&snapshot);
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
        Err(why) => {
            tracing::warn!(key = format_args!("{key:#x}"), %why, "a mapped texture's written rows did not reach its image");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The filter follows the map: a key is found from `keep_shadow` to `forget_shadow`, whatever else shares
    /// its bucket, and every bucket is back where it was after the last one goes.
    #[test]
    fn a_texture_has_a_shadow_from_keep_to_forget() {
        let _serial = crate::test_serial::lock();
        let memory = [vec![3u8; 64], vec![4u8; 64]];
        let a = 0x7000_1230usize;
        let b = (1..).map(|i| a + i * 16).find(|&k| std::ptr::eq(bucket(k), bucket(a))).unwrap();
        let before = bucket(a).load(Ordering::Relaxed);
        assert!(shadow_of(a).is_none());
        keep_shadow(a, memory[0].as_ptr() as u64, 64);
        assert!(shadow_of(a).is_none(), "never mapped");
        for (key, m) in [(a, &memory[0]), (b, &memory[1]), (a, &memory[1])] {
            note_mapped(key);
            keep_shadow(key, m.as_ptr() as u64, 64);
        }
        assert_eq!(bucket(a).load(Ordering::Relaxed), before + 2);
        assert_eq!(shadow_of(a).unwrap().lock().bytes, memory[1]);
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
