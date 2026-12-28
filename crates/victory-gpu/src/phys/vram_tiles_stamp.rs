//! Stamp-time tile lookups: the publish generation thread caches validate against, a batched
//! fast-hit counter, and the span lookup (with lazy promotion) that `import_cache` asks.

use std::cell::{OnceCell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};

use victory_devmem::GRANULE;

use super::{FAST_HITS, MAX_ENSURE_SPAN, PUBLISHED, batch, enabled, fast, promote, promotion_off, written};

static TILES_GEN: crate::padded::Padded<AtomicU64> = crate::padded::Padded(AtomicU64::new(0));
static OWNS_GEN: crate::padded::Padded<AtomicU64> = crate::padded::Padded(AtomicU64::new(0));
static OWNS_GEN_ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
#[cfg(test)]
pub(crate) static OWNS_GEN_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

const TILE_SLOTS: usize = 8;
const MISS_SLOTS: usize = 64;
const MISS_SLOTS_V2: usize = 1024;
const REQUESTED_BIT: u64 = 1 << 63;

#[repr(C)]
#[derive(Clone, Copy)]
struct TileEntry {
    tiles_gen: u64,
    lo: u64,
    end: u64, // 0 = empty sentinel
    base_dev: u64,
}

const _: () = assert!(std::mem::size_of::<TileEntry>() == std::mem::size_of::<victory_blood::stamp_v3::V3TileEntry>());

impl TileEntry {
    const EMPTY: Self = Self { tiles_gen: u64::MAX, lo: 0, end: 0, base_dev: 0 };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MissEntry {
    page: u64,
    tiles_gen: u64, // u64::MAX = empty sentinel
    frame_tagged: u64, // bit 63 = skip_cached / promote::request already ran in this frame
    skip_epoch: u64, // 0 = promote::request ran; nonzero = skip_cache_hit matched at this epoch
}

const _: () = assert!(std::mem::size_of::<MissEntry>() == std::mem::size_of::<victory_blood::stamp_v3::V3MissEntry>());

impl MissEntry {
    const EMPTY: Self = Self { page: 0, tiles_gen: u64::MAX, frame_tagged: 0, skip_epoch: 0 };
}

#[derive(Clone, Copy)]
struct LastMiss {
    address: u64,
    want: u64,
    tiles_gen: u64, // u64::MAX = empty sentinel
    frame_tagged: u64,
    skip_epoch: u64,
}

impl LastMiss {
    const EMPTY: Self = Self { address: 0, want: 0, tiles_gen: u64::MAX, frame_tagged: 0, skip_epoch: 0 };
}

/// Boxed per-thread stamp cache (only 8 bytes inline in `PT_TLS`).
struct StampCache {
    tiles: [TileEntry; TILE_SLOTS],
    tile_next: usize,
    misses: [MissEntry; MISS_SLOTS],
    last_miss: LastMiss,
    /// Lazy 1,024-slot cache used only when `VICTORY_TABLE_STAMP_V2=1`, keyed on
    /// `promote::front_epoch()` so unrelated tile-map remaps do not wipe it.
    misses_v2: Option<Box<[MissEntry]>>,
    last_miss_v2: LastMiss,
}

impl StampCache {
    #[cold]
    fn new() -> Box<RefCell<Self>> {
        Box::new(RefCell::new(Self {
            tiles: [TileEntry::EMPTY; TILE_SLOTS],
            tile_next: 0,
            misses: [MissEntry::EMPTY; MISS_SLOTS],
            last_miss: LastMiss::EMPTY,
            misses_v2: None,
            last_miss_v2: LastMiss::EMPTY,
        }))
    }

    #[inline]
    fn find_tile(&mut self, tiles_gen: u64, address: u64, addr_end: u64) -> Option<(u64, u64, u64)> {
        for i in 0..TILE_SLOTS {
            let e = self.tiles[i];
            if e.tiles_gen == tiles_gen && e.lo <= address && addr_end <= e.end {
                if i > 0 {
                    self.tiles.swap(i, i - 1);
                }
                return Some((e.lo, e.end, e.base_dev));
            }
        }
        None
    }

    #[inline]
    fn insert_tile(&mut self, tiles_gen: u64, lo: u64, end: u64, base_dev: u64) {
        if let Some(slot) = self.tiles.iter_mut().find(|e| e.end == 0 || (e.tiles_gen == tiles_gen && e.lo == lo)) {
            *slot = TileEntry { tiles_gen, lo, end, base_dev };
            return;
        }
        let at = self.tile_next;
        self.tiles[at] = TileEntry { tiles_gen, lo, end, base_dev };
        self.tile_next = (at + 1) & (TILE_SLOTS - 1);
    }

    #[inline]
    fn miss_hit_page(&self, page: u64, tiles_gen: u64, promo_off: bool, frame: u64) -> bool {
        let e = self.misses[miss_slot(page)];
        if e.page != page || e.tiles_gen != tiles_gen {
            return false;
        }
        if promo_off {
            return true;
        }
        if e.frame_tagged != (frame | REQUESTED_BIT) {
            return false;
        }
        e.skip_epoch == 0 || (fast::fast_enabled() && e.skip_epoch == fast::skip_epoch())
    }

    #[inline]
    fn miss_hit_last(&self, address: u64, want: u64, tiles_gen: u64, promo_off: bool, frame: u64) -> bool {
        let l = self.last_miss;
        if l.address != address || l.want != want || l.tiles_gen != tiles_gen {
            return false;
        }
        if promo_off {
            return true;
        }
        if l.frame_tagged != (frame | REQUESTED_BIT) {
            return false;
        }
        l.skip_epoch == 0 || (fast::fast_enabled() && l.skip_epoch == fast::skip_epoch())
    }

    #[inline]
    fn record_miss(
        &mut self,
        address: u64,
        want: u64,
        tiles_gen: u64,
        single_page: bool,
        page: u64,
        frame_tagged: u64,
        skip_epoch: u64,
    ) {
        self.last_miss = LastMiss { address, want, tiles_gen, frame_tagged, skip_epoch };
        if single_page {
            let slot = &mut self.misses[miss_slot(page)];
            // Never downgrade a requested entry for the same `(page, tiles_gen, frame)` to unrequested.
            if slot.page == page
                && slot.tiles_gen == tiles_gen
                && (slot.frame_tagged & REQUESTED_BIT) != 0
                && (frame_tagged & REQUESTED_BIT) == 0
                && (slot.frame_tagged & !REQUESTED_BIT) == frame_tagged
            {
                return;
            }
            *slot = MissEntry { page, tiles_gen, frame_tagged, skip_epoch };
        }
    }
    #[inline]
    fn miss_hit_page_v2(&self, page: u64, front_epoch: u64, frame: u64) -> bool {
        let Some(tab) = self.misses_v2.as_deref() else { return false };
        let e = tab[miss_slot_v2(page)];
        if e.page != page || e.tiles_gen != front_epoch || e.frame_tagged != (frame | REQUESTED_BIT) {
            return false;
        }
        e.skip_epoch == 0 || (fast::fast_enabled() && e.skip_epoch == fast::skip_epoch())
    }

    #[inline]
    fn miss_hit_last_v2(&self, address: u64, want: u64, front_epoch: u64, frame: u64) -> bool {
        let l = self.last_miss_v2;
        if l.address != address || l.want != want || l.tiles_gen != front_epoch || l.frame_tagged != (frame | REQUESTED_BIT) {
            return false;
        }
        l.skip_epoch == 0 || (fast::fast_enabled() && l.skip_epoch == fast::skip_epoch())
    }

    #[inline]
    fn record_miss_v2(
        &mut self,
        address: u64,
        want: u64,
        front_epoch: u64,
        single_page: bool,
        page: u64,
        frame_tagged: u64,
        skip_epoch: u64,
    ) {
        self.last_miss_v2 = LastMiss { address, want, tiles_gen: front_epoch, frame_tagged, skip_epoch };
        if single_page {
            let tab = self
                .misses_v2
                .get_or_insert_with(|| vec![MissEntry::EMPTY; MISS_SLOTS_V2].into_boxed_slice());
            tab[miss_slot_v2(page)] = MissEntry { page, tiles_gen: front_epoch, frame_tagged, skip_epoch };
        }
    }
}

#[inline]
fn miss_slot(page: u64) -> usize {
    (((page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 58) as usize
}

#[inline]
fn miss_slot_v2(page: u64) -> usize {
    (((page >> 16).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 54) as usize
}

thread_local! {
    static FAST_HIT_BATCH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static STAMP_CACHE: OnceCell<Box<RefCell<StampCache>>> = const { OnceCell::new() };
}

/// Even while no snapshot is being published; bumped twice per `publish()`.
#[inline]
pub(crate) fn generation() -> u64 {
    TILES_GEN.load(Acquire)
}

#[inline]
pub(crate) fn owns_gen_enabled() -> bool {
    #[cfg(test)]
    match OWNS_GEN_FORCE.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    match OWNS_GEN_ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_owns_gen_on(),
    }
}

#[cold]
fn init_owns_gen_on() -> bool {
    let on = std::env::var_os("VICTORY_TILES_OWNS_GEN").is_some_and(|v| v == "1");
    OWNS_GEN_ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Even while no `spans`/`pending_spans` change is being published; unchanged across
/// `PROT_NONE` <-> `PROT_READ`-only light publishes (`VICTORY_TILES_OWNS_GEN=1`, off until compiled).
#[inline]
pub(crate) fn owns_generation() -> u64 {
    if owns_gen_enabled() {
        OWNS_GEN.load(Acquire)
    } else {
        TILES_GEN.load(Acquire)
    }
}

#[inline]
fn record_fast_hit() {
    let n = FAST_HIT_BATCH.get() + 1;
    if n < 256 {
        FAST_HIT_BATCH.set(n);
    } else {
        FAST_HIT_BATCH.set(0);
        FAST_HITS.fetch_add(u64::from(n), Relaxed);
    }
}

/// Odd while a snapshot is being published (cached spans are then not trusted).
pub(super) fn begin_publish() {
    TILES_GEN.fetch_add(1, AcqRel);
}

pub(super) fn end_publish() {
    TILES_GEN.fetch_add(1, Release);
}

/// Odd while a publish changing `spans`, `pending_spans`, or `LIVE == 0` is running.
pub(super) fn begin_owns_publish() {
    OWNS_GEN.fetch_add(1, AcqRel);
}

pub(super) fn end_owns_publish() {
    OWNS_GEN.fetch_add(1, Release);
}

/// Returns `Some(skip_epoch)` when the per-thread negative cache says `[address, address + want)` is not promotable now.
#[inline]
fn skip_cached_epoch(address: u64, want: u64) -> Option<u64> {
    if !fast::fast_enabled() {
        return None;
    }
    let start_page = address & !(GRANULE - 1);
    let end_page = address.saturating_add(want.min(MAX_ENSURE_SPAN)).saturating_add(GRANULE - 1) & !(GRANULE - 1);
    if fast::skip_cache_hit(start_page, end_page) {
        Some(fast::skip_epoch())
    } else {
        None
    }
}

/// Records one fast tile BDA hit into this thread's local batch.
#[inline]
pub(crate) fn count_fast_hit() {
    record_fast_hit();
}

/// Requests async promotion for a known host-resident span without touching `PUBLISHED`.
#[inline]
pub(crate) fn maybe_request_promote(address: u64, byte_size: u64) {
    // Asked here, not by the callers: one of them (the stamp memo) did not, and a capture run crashed on it (w416-cap).
    if !enabled() || (byte_size == 0 && !written::allowed()) || promotion_off() || !promote::enabled() {
        return;
    }
    let want = byte_size.max(1);
    let start_page = address & !(GRANULE - 1);
    let single_page = address
        .checked_add(want)
        .is_some_and(|end| (end.saturating_sub(1) & !(GRANULE - 1)) == start_page);
    let frame = crate::frame::current();
    if crate::list::table_stamp_v2::enabled() {
        let front_epoch = promote::front_epoch();
        let already = STAMP_CACHE.with(|c| {
            let Some(cell) = c.get() else { return false };
            let cache = cell.borrow();
            (single_page && cache.miss_hit_page_v2(start_page, front_epoch, frame))
                || cache.miss_hit_last_v2(address, want, front_epoch, frame)
        });
        if already {
            return;
        }
        let skip_epoch = if let Some(epoch) = skip_cached_epoch(address, want) {
            epoch
        } else {
            promote::request(address, want);
            0
        };
        if promote::front_epoch() == front_epoch {
            STAMP_CACHE.with(|c| {
                c.get_or_init(StampCache::new).borrow_mut().record_miss_v2(
                    address,
                    want,
                    front_epoch,
                    single_page,
                    start_page,
                    frame | REQUESTED_BIT,
                    skip_epoch,
                );
            });
        }
        return;
    }
    let tiles_gen = TILES_GEN.load(Acquire);
    let tiles_even = tiles_gen & 1 == 0;
    if tiles_even {
        let already = STAMP_CACHE.with(|c| {
            let Some(cell) = c.get() else { return false };
            let cache = cell.borrow();
            (single_page && cache.miss_hit_page(start_page, tiles_gen, false, frame))
                || cache.miss_hit_last(address, want, tiles_gen, false, frame)
        });
        if already {
            return;
        }
    }
    let skip_epoch = if let Some(epoch) = skip_cached_epoch(address, want) {
        epoch
    } else {
        promote::request(address, want);
        0
    };
    if tiles_even && generation() == tiles_gen {
        STAMP_CACHE.with(|c| {
            c.get_or_init(StampCache::new).borrow_mut().record_miss(
                address,
                want,
                tiles_gen,
                single_page,
                start_page,
                frame | REQUESTED_BIT,
                skip_epoch,
            );
        });
    }
}

/// Single-lookup tile span `(lo, end, base_device)` covering `[address, address + byte_size)`.
pub(crate) fn stamp_device_span(address: u64, byte_size: u64) -> Option<(u64, u64, u64)> {
    if !enabled() || (byte_size == 0 && !written::allowed()) {
        return None;
    }
    let want = byte_size.max(1);
    let tiles_gen = TILES_GEN.load(Acquire);
    let tiles_even = tiles_gen & 1 == 0;
    let addr_end = address.checked_add(want);
    let start_page = address & !(GRANULE - 1);
    let single_page = addr_end.is_some_and(|end| (end.saturating_sub(1) & !(GRANULE - 1)) == start_page);
    let promo_off = promotion_off();
    let promote_async = !promo_off && promote::enabled();
    let frame = if tiles_even && promote_async { crate::frame::current() } else { 0 };

    if tiles_even {
        let fast_ans = STAMP_CACHE.with(|c| {
            let Some(cell) = c.get() else { return None };
            let mut cache = cell.borrow_mut();
            if let Some(end) = addr_end
                && let Some(span) = cache.find_tile(tiles_gen, address, end)
            {
                return Some(Some(span));
            }
            if (promo_off || promote_async)
                && ((single_page && cache.miss_hit_page(start_page, tiles_gen, promo_off, frame))
                    || cache.miss_hit_last(address, want, tiles_gen, promo_off, frame))
            {
                return Some(None);
            }
            None
        });
        if let Some(ans) = fast_ans {
            if ans.is_some() {
                record_fast_hit();
            }
            return ans;
        }
    }

    let snap = PUBLISHED.load();
    if let Some(span) = snap.device_span(address, want) {
        if tiles_even && generation() == tiles_gen {
            STAMP_CACHE.with(|c| {
                c.get_or_init(StampCache::new).borrow_mut().insert_tile(tiles_gen, span.0, span.1, span.2);
            });
        }
        record_fast_hit();
        return Some(span);
    }
    drop(snap);

    if promo_off {
        if tiles_even && generation() == tiles_gen {
            STAMP_CACHE.with(|c| {
                c.get_or_init(StampCache::new).borrow_mut().record_miss(
                    address,
                    want,
                    tiles_gen,
                    single_page,
                    start_page,
                    frame,
                    0,
                );
            });
        }
        return None;
    }

    if let Some(epoch) = skip_cached_epoch(address, want) {
        if tiles_even && generation() == tiles_gen {
            STAMP_CACHE.with(|c| {
                c.get_or_init(StampCache::new).borrow_mut().record_miss(
                    address,
                    want,
                    tiles_gen,
                    single_page,
                    start_page,
                    frame | REQUESTED_BIT,
                    epoch,
                );
            });
        }
        return None;
    }

    if promote_async {
        promote::request(address, want);
        if tiles_even && generation() == tiles_gen {
            STAMP_CACHE.with(|c| {
                c.get_or_init(StampCache::new).borrow_mut().record_miss(
                    address,
                    want,
                    tiles_gen,
                    single_page,
                    start_page,
                    frame | REQUESTED_BIT,
                    0,
                );
            });
        }
        return None;
    }

    batch::ensure_span(address, want);
    let snap = PUBLISHED.load();
    snap.device_span(address, want)
}

/// Read-only pointers to TLS `TileEntry[8]` / `MissEntry[1024]` caches for `stamp_v3`.
#[inline]
pub(crate) fn with_stamp_v3_caches<R>(
    f: impl FnOnce(*const victory_blood::stamp_v3::V3TileEntry, *const victory_blood::stamp_v3::V3MissEntry, u64, bool, bool) -> R,
) -> R {
    let tiles_on = enabled();
    let promote_off = !tiles_on || promotion_off() || !promote::enabled();
    let v2_on = !promote_off && crate::list::table_stamp_v2::enabled();
    let front_epoch = if v2_on { promote::front_epoch() } else { 0 };
    STAMP_CACHE.with(|c| {
        let Some(cell) = c.get() else {
            return f(std::ptr::null(), std::ptr::null(), front_epoch, promote_off, false);
        };
        let cache = cell.borrow();
        let tile_ptr = if tiles_on { cache.tiles.as_ptr().cast() } else { std::ptr::null() };
        let miss_ptr = if v2_on {
            cache.misses_v2.as_deref().filter(|t| t.len() == MISS_SLOTS_V2).map_or(std::ptr::null(), |t| t.as_ptr().cast())
        } else {
            std::ptr::null()
        };
        f(tile_ptr, miss_ptr, front_epoch, promote_off, v2_on && !miss_ptr.is_null())
    })
}

/// Fast-path BDA lookup + lazy promotion for `[address, address + byte_size)` across any eligible
/// `< 512 GiB` physical run. Returns `Some` only when the entire requested span is covered.
#[inline]
pub(crate) fn stamp_device_address(address: u64, byte_size: u64) -> Option<u64> {
    stamp_device_span(address, byte_size).map(|(lo, _, base_dev)| base_dev + (address - lo))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamp_cache_tile_and_miss_validate_gen_frame_and_no_downgrade() {
        let cell = StampCache::new();
        let mut c = cell.borrow_mut();

        c.insert_tile(4, 0x10_0000, 0x12_0000, 0xD0_0000);
        c.insert_tile(4, 0x20_0000, 0x21_0000, 0xE0_0000);
        assert_eq!(c.find_tile(4, 0x20_0100, 0x20_0200), Some((0x20_0000, 0x21_0000, 0xE0_0000)));
        assert_eq!(c.tiles[0].lo, 0x20_0000, "MTF transpose toward slot 0");
        assert_eq!(c.find_tile(6, 0x20_0100, 0x20_0200), None, "gen bump invalidates tile cache");
        assert_eq!(c.find_tile(4, 0x20_0f00, 0x21_0001), None, "span past end misses");

        // Record requested miss for single page in frame 7 at gen 4.
        let page = 0x30_0000u64;
        c.record_miss(page + 0x100, 64, 4, true, page, 7 | REQUESTED_BIT, 0);
        assert!(c.miss_hit_page(page, 4, false, 7));
        assert!(c.miss_hit_page(page, 4, true, 7));
        assert!(!c.miss_hit_page(page, 4, false, 8), "new frame must re-check promote::request");
        assert!(!c.miss_hit_page(page, 6, false, 7), "new tiles_gen must invalidate");

        // An unrequested (promo_off) miss must not downgrade an existing requested miss.
        c.record_miss(page + 0x200, 32, 4, true, page, 7, 0);
        assert!(c.miss_hit_page(page, 4, false, 7));

        // Multi-page last_miss hit matches exact span only.
        let multi = 0x40_0000u64;
        c.record_miss(multi, 0x2_0000, 4, false, multi, 7 | REQUESTED_BIT, 0);
        assert!(c.miss_hit_last(multi, 0x2_0000, 4, false, 7));
        assert!(!c.miss_hit_last(multi, 0x3_0000, 4, false, 7));
    }

    #[test]
    fn stamp_cache_v2_holds_512_pages_across_tiles_gen_and_invalidates_on_epoch_or_frame() {
        let cell = StampCache::new();
        let mut c = cell.borrow_mut();
        let front_epoch = (1u64 << 63) | 5;
        for i in 0..512u64 {
            let page = 0x100_0000 + i * GRANULE;
            c.record_miss_v2(page, 64, front_epoch, true, page, 9 | REQUESTED_BIT, 0);
        }
        for i in 0..512u64 {
            let page = 0x100_0000 + i * GRANULE;
            assert!(c.miss_hit_page_v2(page, front_epoch, 9), "page {i} must hit 1024-slot misses_v2");
            assert!(!c.miss_hit_page_v2(page, front_epoch + 1, 9), "answers_shortened epoch bump must miss");
            assert!(!c.miss_hit_page_v2(page, front_epoch, 10), "new frame must miss");
        }
        // Multi-page last_miss_v2 is isolated from legacy last_miss.
        let multi = 0x800_0000u64;
        c.record_miss_v2(multi, 0x2_0000, front_epoch, false, multi, 9 | REQUESTED_BIT, 0);
        assert!(c.miss_hit_last_v2(multi, 0x2_0000, front_epoch, 9));
        assert!(!c.miss_hit_last_v2(multi, 0x2_0000, front_epoch + 1, 9));
        assert!(!c.miss_hit_last(multi, 0x2_0000, front_epoch, false, 9));
    }
}

