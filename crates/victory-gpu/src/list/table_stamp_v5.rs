//! Runtime switch `VICTORY_STAMP_FAST_V5=1` (default **OFF**; accepts `1|on|true`, no warm).
//!
//! Root causes measured in `r200-reflex2-4k` (HEAD, V2=ON, RT=ON, 4K) and `r200-w4-main2`:
//! - `table_stamp`: 5.62 ms/f crit (1,339 calls @ 4.20 us/call; 30.63 ms/f summed across threads;
//!   p50 = 1 us, p99 = 45 us, max = 305 ms).
//! - `root_argument.*`: 1.36-1.61 ms/f crit (`stamp` 1.06-1.16, `lock` 0.13-0.17, `exclude` 0.08-0.11).
//! - In `guest-23/24/25.folded`: `arc_swap` (`get_debt` + `replace`) is 35-40% inclusive of
//!   `table_stamp` samples and `maybe_request_promote` is 12.8-13.4% inclusive.
//! - `v4_try_inline_retire` kicks any slot missing the 1,024-entry direct-mapped `UNOWNED`
//!   `(target, want, tiles_gen)` cache out of Blood into Rust `finish_callbacks` ->
//!   `renew_scoped_batch` -> `owns_none_cached` -> `vram_tiles::owns` (`arc_swap` + `EytzRanges`).
//! - `wide_hit` (`1.09M` in `r200-reflex2-4k`, `6.21M` in `r200-w4-main2`) re-queries
//!   `table_fill::fill_gen_at` because `root_dispatch_fast()` is OFF by default, and
//!   `wide::unmoved` uses a scalar `key_epoch(t.key)` loop instead of Blood 4-way `t.bucket` loads.
//! - `scan_table_record_raw_skip` borrows `BLOOD_TLS` twice (`ahead::table_skip` + scan), samples
//!   `vram_tiles::generation()` 4x and `tables_generation()` 3x, and calls contended `shared::put`
//!   even when another thread already published the refreshed entry for this frame.
//! - `roots/set.rs::exclude_table_if_needed` skips `LAST_EXCLUDED` when `root_dispatch_fast()` is
//!   OFF, paying `host_pages()` + `blood::enabled()` + `FAST_4WAY` `RefCell` borrow on every call.
//!
//! When `VICTORY_STAMP_FAST_V5=1`:
//! 1. **64 KiB granule negative `UNOWNED_GRANULE` cache** (lazy 4,096-entry direct-mapped per
//!    thread, 64 KiB when allocated, 0 B when off) covering 1..=4 granules; populates the existing
//!    1,024-entry `UNOWNED` table on hit so Blood v4 stays inline on subsequent scans.
//! 2. **Per-thread promote-request dedup** (`PROMOTE_V5`, lazy 2,048-entry `(page, end_page, frame,
//!    tiles_gen)`) skipping redundant `vram_tiles::maybe_request_promote` calls on unchanged views.
//! 3. **Fused single-borrow scan setup**: single `BLOOD_TLS` borrow for `ahead::table_skip_memo` +
//!    `scan_v4_kernel_raw`, single `vram_tiles::generation()` + `tables_generation()` snapshot, and
//!    batched `tiles_gen` passed into `renew_scoped_batch`.
//! 4. **Read-only `shared::matches_current` guard** skipping contended `shared::put` CAS + 12 stores
//!    when another thread already published the matching entry for `cur_frame`.
//! 5. **`table_shared::lookup` reuses `fg` for `wide::try_hit_with_fill`**, **`wide::unmoved` uses
//!    Blood 4-way `table_shared_ops::epochs_valid(&e.tex)`**, and **`roots/set.rs` checks an
//!    unconditional intra-granule `LAST_EXCLUDED_PAGE`** before `host_pages()`/`FAST_4WAY`.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use victory_devmem::GRANULE;

#[cfg(test)]
thread_local! {
    /// Tests and benches: `Some(on)` overrides `VICTORY_STAMP_FAST_V5` on this thread.
    pub(crate) static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cold]
fn init_enabled(slot: &AtomicU8) -> bool {
    let on = matches!(
        std::env::var("VICTORY_STAMP_FAST_V5").ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    );
    slot.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Whether `VICTORY_STAMP_FAST_V5` is enabled (default OFF; accepts `1|on|true`).
#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on;
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_enabled(&ON),
    }
}

const GRANULE_MASK: u64 = GRANULE - 1;
const UNOWNED_G_BITS: u32 = 12;
const UNOWNED_G_LEN: usize = 1 << UNOWNED_G_BITS; // 4,096 * 16 B = 64 KiB/thread (lazy)
const MAX_GRANULES: u64 = 4;

#[repr(C)]
#[derive(Clone, Copy)]
struct GranuleEntry {
    page: u64,
    tiles_gen: u64,
}

impl GranuleEntry {
    const EMPTY: Self = Self { page: 0, tiles_gen: u64::MAX };
}

const PROMOTE_BITS: u32 = 11;
const PROMOTE_LEN: usize = 1 << PROMOTE_BITS; // 2,048 * 32 B = 64 KiB/thread (lazy)

#[repr(C)]
#[derive(Clone, Copy)]
struct PromoteEntry {
    start_page: u64,
    end_page: u64,
    frame: u64,
    tiles_gen: u64,
}

const _: () = {
    assert!(std::mem::size_of::<GranuleEntry>() == 16);
    assert!(std::mem::size_of::<PromoteEntry>() == 32);
};

impl PromoteEntry {
    const EMPTY: Self = Self { start_page: 0, end_page: 0, frame: u64::MAX, tiles_gen: u64::MAX };
}

thread_local! {
    static UNOWNED_GRANULE: RefCell<Option<Box<[GranuleEntry]>>> = const { RefCell::new(None) };
    static PROMOTE_SEEN: RefCell<Option<Box<[PromoteEntry]>>> = const { RefCell::new(None) };
    /// Last 64 KiB granule proven excluded in `roots/set.rs::exclude_table_if_needed`.
    static LAST_EXCLUDED_PAGE: Cell<u64> = const { Cell::new(u64::MAX) };
}

#[inline]
fn granule_idx(page: u64) -> usize {
    let h = (page >> 16).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> (64 - UNOWNED_G_BITS)) as usize
}

#[inline]
fn promote_idx(start_page: u64, end_page: u64) -> usize {
    let h = (start_page >> 16).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (end_page >> 16).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h >> (64 - PROMOTE_BITS)) as usize
}

/// Passes immutable raw pointers to `UNOWNED_GRANULE` and `PROMOTE_SEEN` for Phase 1
/// of `stamp_v5`. Drops both `RefCell` borrows before `f` returns so Phase 2 callbacks
/// may borrow mutably.
#[inline]
pub(in crate::list) fn with_v5_inline_ptrs<R>(
    f: impl FnOnce(
        *const victory_blood::stamp_v5::V5GranuleEntry,
        *const victory_blood::stamp_v5::V5PromoteEntry,
    ) -> R,
) -> R {
    UNOWNED_GRANULE.with(|gc| {
        let gg = gc.borrow();
        let g_ptr = gg
            .as_deref()
            .map_or(std::ptr::null(), |s| s.as_ptr().cast::<victory_blood::stamp_v5::V5GranuleEntry>());
        PROMOTE_SEEN.with(|pc| {
            let pg = pc.borrow();
            let p_ptr = pg
                .as_deref()
                .map_or(std::ptr::null(), |s| s.as_ptr().cast::<victory_blood::stamp_v5::V5PromoteEntry>());
            f(g_ptr, p_ptr)
        })
    })
}

/// Clears V5 thread-local caches (tests / benches).
#[cfg(test)]
pub(crate) fn clear_here() {
    UNOWNED_GRANULE.with(|c| *c.borrow_mut() = None);
    PROMOTE_SEEN.with(|c| *c.borrow_mut() = None);
    LAST_EXCLUDED_PAGE.with(|c| c.set(u64::MAX));
}

/// Checks if `[target, target + want)` (1..=4 granules) is completely covered by cached
/// unowned 64 KiB granules at even generation `g`.
#[inline]
pub(in crate::list) fn granules_unowned_hit(target: u64, want: u64, g: u64) -> bool {
    let first = target & !GRANULE_MASK;
    let Some(end) = target.checked_add(want.saturating_sub(1)) else { return false };
    let last = end & !GRANULE_MASK;
    let span = (last - first) >> 16;
    if span >= MAX_GRANULES {
        return false;
    }
    UNOWNED_GRANULE.with(|c| {
        let guard = c.borrow();
        let Some(tab) = guard.as_deref() else { return false };
        let mut p = first;
        loop {
            let e = tab[granule_idx(p)];
            if e.tiles_gen != g || e.page != p {
                return false;
            }
            if p == last {
                return true;
            }
            p += GRANULE;
        }
    })
}

/// Records `page` (64 KiB aligned) as unowned at even generation `g`.
#[inline]
pub(super) fn store_granule_unowned(page: u64, g: u64) {
    UNOWNED_GRANULE.with(|c| {
        let mut guard = c.borrow_mut();
        let tab = guard.get_or_insert_with(|| vec![GranuleEntry::EMPTY; UNOWNED_G_LEN].into_boxed_slice());
        tab[granule_idx(page)] = GranuleEntry { page, tiles_gen: g };
    });
}

/// Returns `Some(true)` if `[target, target + want)` fits in a single 64 KiB granule and that
/// granule is unowned (caching the granule proof on miss), `Some(false)` if a single granule is
/// owned (caller should fall back to exact `vram_tiles::owns(target, want)`), or `None` if the
/// span crosses a granule boundary.
#[inline]
pub(in crate::list) fn probe_single_granule(target: u64, want: u64, g_before: u64) -> Option<bool> {
    let page = target & !GRANULE_MASK;
    let end = target.checked_add(want.saturating_sub(1))?;
    if (end & !GRANULE_MASK) != page {
        return None;
    }
    if crate::phys::vram_tiles::owns(page, GRANULE) {
        return Some(false);
    }
    if crate::phys::vram_tiles::generation() == g_before {
        store_granule_unowned(page, g_before);
    }
    Some(true)
}

/// Returns `true` when `maybe_request_promote(address, byte_size)` has not yet run on this thread
/// for `(start_page, end_page, frame, tiles_gen)` and records it so repeated hits stay a ~2 ns TLS hit.
#[inline]
pub(in crate::list) fn should_request_promote(address: u64, byte_size: u64, frame: u64, tiles_gen: u64) -> bool {
    if tiles_gen & 1 != 0 {
        return true;
    }
    let want = byte_size.max(1);
    let start_page = address & !GRANULE_MASK;
    let end_page = address.saturating_add(want).saturating_add(GRANULE_MASK) & !GRANULE_MASK;
    let idx = promote_idx(start_page, end_page);
    PROMOTE_SEEN.with(|c| {
        let mut guard = c.borrow_mut();
        let tab = guard.get_or_insert_with(|| vec![PromoteEntry::EMPTY; PROMOTE_LEN].into_boxed_slice());
        let e = tab[idx];
        if e.tiles_gen == tiles_gen && e.frame == frame && e.start_page == start_page && e.end_page == end_page {
            return false;
        }
        tab[idx] = PromoteEntry { start_page, end_page, frame, tiles_gen };
        true
    })
}

/// Fast intra-granule hit for `roots/set.rs::exclude_table_if_needed`.
/// Returns `true` if `[address, address + 8192)` lies strictly inside the last excluded 64 KiB page.
#[inline]
pub(crate) fn last_excluded_hit(address: u64, table_bytes: u64) -> bool {
    let off = address & GRANULE_MASK;
    if off > GRANULE - table_bytes {
        return false;
    }
    let page = address & !GRANULE_MASK;
    LAST_EXCLUDED_PAGE.with(|c| c.get() == page)
}

/// Records `address`'s 64 KiB page when `[address, address + table_bytes)` lies inside it.
#[inline]
pub(crate) fn note_excluded_page(address: u64, table_bytes: u64) {
    let off = address & GRANULE_MASK;
    if off <= GRANULE - table_bytes {
        let page = address & !GRANULE_MASK;
        LAST_EXCLUDED_PAGE.with(|c| c.set(page));
    }
}

#[cfg(test)]
#[path = "table_stamp_v5_tests.rs"]
mod tests;
