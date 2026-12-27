//! The device address a stamp writes, without a lock in the common case.
//!
//! Every `stamp_slot` asked [`super::import_span`] and then
//! [`super::device_address_of`]: three or four read guards of `MIRRORS` and
//! `IMPORTS`, the `phys::clip` exclusion mutex and the global import-hit counter,
//! all shared cache lines that every recording and heap-scan thread writes
//! (a read guard is an atomic add on the lock word). `rr1`: 39M stamps, 34M of
//! them import hits. Consecutive stamps land in the same import (a 64 MiB chunk
//! or a physical window), so each thread keeps the last range it found, valid
//! while neither table has taken a write guard since
//! (`crate::held::TrackedRw::generation`, `MIRRORS_GEN`): the answer is the
//! one the tables would give, and a write invalidates every thread's copy.
//! `VICTORY_IMPORT_CACHE=0` turns it off (the old calls, for an A/B).

use std::cell::{Cell, OnceCell, RefCell};
use std::sync::atomic::{AtomicU8, Ordering};

#[path = "root_memo.rs"]
pub(crate) mod root_memo;
use root_memo::{Found, Memo, Tag};

#[path = "root_ranges.rs"]
pub(crate) mod root_ranges;
use root_ranges::Wide;

const TILE_TAG: u64 = 1 << 63;
const NO_TILES_TAG: u64 = 1 << 62;

#[derive(Clone, Copy)]
struct Last {
    mirrors_gen: u64,
    imports_gen: u64,
    /// `NO_TILES_TAG` = host range with tiles off, `tiles_gen` = host range with tiles on,
    /// `tiles_gen | TILE_TAG` = promoted tile range.
    tiles_tag: u64,
    start: u64,
    end: u64, // 0 = empty sentinel
    device: u64,
}

impl Last {
    const EMPTY: Self = Self { mirrors_gen: 0, imports_gen: 0, tiles_tag: NO_TILES_TAG, start: 0, end: 0, device: 0 };

    #[inline]
    fn is_tile(self) -> bool {
        (self.tiles_tag & TILE_TAG) != 0
    }
}

const LAST_SLOTS: usize = 8;

/// Boxed 8-slot MTF cache for `stamp_device_address` / `host_span` / `covered_device_address`
/// (only 8 bytes inline in `PT_TLS`).
struct LastCache {
    entries: [Last; LAST_SLOTS],
    next: usize,
}

impl LastCache {
    #[cold]
    fn new() -> Box<RefCell<Self>> {
        Box::new(RefCell::new(Self { entries: [Last::EMPTY; LAST_SLOTS], next: 0 }))
    }

    #[inline]
    fn insert(&mut self, entry: Last) {
        let match_tile = entry.is_tile();
        if let Some(slot) = self
            .entries
            .iter_mut()
            .find(|e| e.end == 0 || (e.is_tile() == match_tile && e.start == entry.start))
        {
            *slot = entry;
            return;
        }
        let at = self.next;
        self.entries[at] = entry;
        self.next = (at + 1) & (LAST_SLOTS - 1);
    }

    #[inline]
    fn find_host(&mut self, address: u64, end: u64, mirrors_gen: u64, imports_gen: u64, host_tag: u64) -> Option<Last> {
        for i in 0..LAST_SLOTS {
            let l = self.entries[i];
            if l.start <= address
                && end <= l.end
                && l.tiles_tag == host_tag
                && l.mirrors_gen == mirrors_gen
                && l.imports_gen == imports_gen
            {
                if i > 0 {
                    self.entries.swap(i, i - 1);
                }
                return Some(l);
            }
        }
        None
    }

    #[inline]
    fn find_stamp(
        &mut self,
        address: u64,
        end: u64,
        mirrors_gen: u64,
        imports_gen: u64,
        host_tag: u64,
        tile_tag: u64,
    ) -> Option<(bool, u64)> {
        for i in 0..LAST_SLOTS {
            let l = self.entries[i];
            if l.start <= address && end <= l.end {
                if l.tiles_tag == tile_tag {
                    if i > 0 {
                        self.entries.swap(i, i - 1);
                    }
                    return Some((true, l.device + (address - l.start)));
                }
                if l.tiles_tag == host_tag && l.mirrors_gen == mirrors_gen && l.imports_gen == imports_gen {
                    if i > 0 {
                        self.entries.swap(i, i - 1);
                    }
                    return Some((false, l.device + (address - l.start)));
                }
            }
        }
        None
    }
}

thread_local! {
    static LAST: OnceCell<Box<RefCell<LastCache>>> = const { OnceCell::new() };
}

#[cfg(test)]
static FORCE_ENABLED: AtomicU8 = AtomicU8::new(0);

#[cold]
fn init_enabled(cell: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_IMPORT_CACHE").is_some_and(|v| v == "0");
    cell.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
fn enabled() -> bool {
    #[cfg(test)]
    match FORCE_ENABLED.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(&ON),
    }
}

#[inline]
fn tags(tiles_on: bool, tiles_even: bool, tiles_gen: u64) -> (u64, u64) {
    let host_tag = if !tiles_on {
        NO_TILES_TAG
    } else if tiles_even {
        tiles_gen
    } else {
        u64::MAX
    };
    let tile_tag = if tiles_on && tiles_even { tiles_gen | TILE_TAG } else { u64::MAX };
    (host_tag, tile_tag)
}

/// [`super::import_span`] of `address..address + byte_size`, then the device
/// address of `address` ([`super::device_address_of`]): what a descriptor stamp
/// writes. From this thread's last import ranges when one still covers the span.
pub(crate) fn stamp_device_address(address: u64, byte_size: u64) -> u64 {
    if !enabled() {
        crate::phys::vram_seam::before_stamp(address, byte_size);
        let _ = super::import_span(address, byte_size);
        return super::device_address_for(address, byte_size);
    }
    let tiles_on = crate::phys::vram_tiles::enabled();
    let tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
    let tiles_even = tiles_gen & 1 == 0;
    let (host_tag, tile_tag) = tags(tiles_on, tiles_even, tiles_gen);
    let mirrors_gen = super::MIRRORS_GEN.load(Ordering::Acquire);
    let imports_gen = super::IMPORTS.generation();
    let end = address.saturating_add(byte_size);
    let hit = LAST.with(|c| {
        c.get()
            .and_then(|cell| cell.borrow_mut().find_stamp(address, end, mirrors_gen, imports_gen, host_tag, tile_tag))
    });
    if let Some((is_tile, dev)) = hit {
        if is_tile {
            crate::phys::vram_tiles::count_fast_hit();
        } else if tiles_on {
            crate::phys::vram_tiles::maybe_request_promote(address, byte_size);
        }
        return dev;
    }
    if tiles_on {
        if let Some((lo, span_end, base_dev)) = crate::phys::vram_tiles::stamp_device_span(address, byte_size) {
            if tiles_even && crate::phys::vram_tiles::generation() == tiles_gen {
                LAST.with(|c| {
                    c.get_or_init(LastCache::new).borrow_mut().insert(Last {
                        mirrors_gen,
                        imports_gen,
                        tiles_tag: tiles_gen | TILE_TAG,
                        start: lo,
                        end: span_end,
                        device: base_dev,
                    });
                });
            }
            return base_dev + (address - lo);
        }
    }
    // A pool view over several VRAM windows stays on the host (`VICTORY_VRAM_SEAM`).
    crate::phys::vram_seam::before_stamp(address, byte_size);
    let _ = super::import_span(address, byte_size);
    let device = super::device_address_for(address, byte_size);
    if let Some(found) = lookup_import(address, tiles_on, tiles_gen) {
        LAST.with(|c| {
            c.get_or_init(LastCache::new).borrow_mut().insert(found);
        });
    }
    device
}

/// The write generations of the mirror and import tables: a device address
/// [`super::device_address_of`] answered holds while both are unchanged (the
/// stamp memo keeps them beside each address it remembers).
#[inline]
pub(crate) fn tables_generation() -> (u64, u64) {
    (super::MIRRORS_GEN.load(Ordering::Acquire), super::IMPORTS.generation())
}

/// Finds the import range over `address` if no mirrored heap shares any of it
/// (the mirror table is asked first and would answer there). When `tiles_on`,
/// intersects with the uncovered host gap at `tiles_gen`.
fn lookup_import(address: u64, tiles_on: bool, tiles_gen: u64) -> Option<Last> {
    // One table at a time (no guard of one is held while the other is taken).
    let import = {
        let imports = super::IMPORTS.read();
        let imports_gen = super::IMPORTS.generation();
        imports.get_key_value(&address).map(|(range, &(_, device, _))| (range.clone(), device, imports_gen))
    };
    import.and_then(|(range, device, imports_gen)| {
        let mirrors = super::MIRRORS.read();
        let mirrors_gen = super::MIRRORS_GEN.load(Ordering::Acquire);
        if mirrors.overlaps(&range) {
            return None;
        }
        let (start, end, dev, tiles_tag) = if tiles_on {
            if tiles_gen & 1 != 0 || crate::phys::vram_tiles::generation() != tiles_gen {
                return None;
            }
            let (glo, ghi) = crate::phys::vram_tiles::host_gap_for(address, range.start, range.end)?;
            if crate::phys::vram_tiles::generation() != tiles_gen {
                return None;
            }
            (glo, ghi, device + (glo - range.start), tiles_gen)
        } else {
            (range.start, range.end, device, NO_TILES_TAG)
        };
        Some(Last {
            mirrors_gen,
            imports_gen,
            tiles_tag,
            start,
            end,
            device: dev,
        })
    })
}

/// Import ranges each thread keeps for root arguments: widened to 16 so shaders touching 9-14
/// distinct allocations (tables, constant buffers, instance buffers) do not thrash `ROOT_LAST`.
const ROOT_RANGES: usize = 16;

thread_local! {
    static ROOT_LAST: RefCell<([Last; ROOT_RANGES], usize)> =
        const { RefCell::new(([Last::EMPTY; ROOT_RANGES], 0)) };
    /// Import hits answered from [`ROOT_LAST`], added to the shared counter every 256.
    static ROOT_HITS: Cell<u32> = const { Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// Tests: root addresses answered from this thread's ranges.
    pub(crate) static ROOT_FAST: Cell<u64> = const { Cell::new(0) };
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn match_root_entry(
    l: Last,
    address: u64,
    tiles_on: bool,
    tiles_ro: bool,
    tiles_even: bool,
    tiles_gen: u64,
    mirrors_gen: u64,
    imports_gen: u64,
) -> Option<(bool, u64)> {
    if !(l.start <= address && address < l.end) {
        return None;
    }
    if l.is_tile() {
        (tiles_on && !tiles_ro && tiles_even && l.tiles_tag == (tiles_gen | TILE_TAG))
            .then(|| (true, l.device + (address - l.start)))
    } else {
        let host_ok = tiles_ro || !tiles_on || (tiles_even && l.tiles_tag == tiles_gen);
        (l.mirrors_gen == mirrors_gen && l.imports_gen == imports_gen && host_ok)
            .then(|| (false, l.device + (address - l.start)))
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn lookup_root_last_in(
    ranges: &mut [Last; ROOT_RANGES],
    last_slot: usize,
    address: u64,
    tiles_on: bool,
    tiles_ro: bool,
    tiles_even: bool,
    tiles_gen: u64,
    mirrors_gen: u64,
    imports_gen: u64,
) -> Option<(usize, bool, u64)> {
    if last_slot < ROOT_RANGES
        && let Some((is_tile, dev)) = match_root_entry(
            ranges[last_slot],
            address,
            tiles_on,
            tiles_ro,
            tiles_even,
            tiles_gen,
            mirrors_gen,
            imports_gen,
        )
    {
        return Some((last_slot, is_tile, dev));
    }
    for i in 0..ROOT_RANGES {
        if i == last_slot {
            continue;
        }
        if let Some((is_tile, dev)) = match_root_entry(
            ranges[i],
            address,
            tiles_on,
            tiles_ro,
            tiles_even,
            tiles_gen,
            mirrors_gen,
            imports_gen,
        ) {
            // Transpose one step toward the front so hot allocations stay in the first cache lines
            // without shifting the whole array or thrashing slot 0.
            let new_idx = if i > 0 {
                ranges.swap(i, i - 1);
                i - 1
            } else {
                0
            };
            return Some((new_idx, is_tile, dev));
        }
    }
    None
}

fn insert_root_last(entry: Last, match_tile: bool) {
    ROOT_LAST.with(|r| {
        let mut r = r.borrow_mut();
        let (ranges, next) = &mut *r;
        let at = ranges
            .iter()
            .position(|e| e.end == 0 || (e.is_tile() == match_tile && e.start == entry.start))
            .unwrap_or(*next);
        ranges[at] = entry;
        *next = (at + 1) % ROOT_RANGES;
    });
}

/// Slow path for a root address that missed [`ROOT_LAST`] (or when caching/exclusion bypassed it).
/// Caller must NOT hold a borrow of [`ROOT_LAST`].
fn root_device_address_slow(
    address: u64,
    cache_on: bool,
    excluded: bool,
    tiles_on: bool,
    tiles_ro: bool,
    tiles_even: bool,
    tiles_gen: u64,
) -> (bool, u64, bool) {
    if tiles_on && !tiles_ro {
        if let Some((lo, end, base_dev)) = crate::phys::vram_tiles::stamp_device_span(address, 1) {
            if cache_on && tiles_even && crate::phys::vram_tiles::generation() == tiles_gen {
                let (mirrors_gen, imports_gen) = tables_generation();
                insert_root_last(
                    Last {
                        mirrors_gen,
                        imports_gen,
                        tiles_tag: tiles_gen | TILE_TAG,
                        start: lo,
                        end,
                        device: base_dev,
                    },
                    true,
                );
            }
            return (true, base_dev + (address - lo), false);
        }
    }
    if (tiles_ro || !tiles_on) && !excluded {
        if let Some(span) = super::range_blood::lookup_host_span(address) {
            if cache_on {
                insert_root_last(
                    Last {
                        mirrors_gen: span.mirrors_gen,
                        imports_gen: span.imports_gen,
                        tiles_tag: NO_TILES_TAG,
                        start: span.start,
                        end: span.end,
                        device: span.device,
                    },
                    false,
                );
            }
            return (true, span.device + (address - span.start), true);
        }
    }
    let (imported, device) = if tiles_ro {
        if let Some(device) = super::host_device_address_of(address) {
            (true, device)
        } else {
            let imported = super::import_at(address).is_some();
            let device = super::host_device_address_of(address)
                .unwrap_or_else(|| super::device_address_of(address));
            (imported, device)
        }
    } else {
        let imported = super::import_at(address).is_some();
        let device = super::device_address_of(address);
        (imported, device)
    };
    // Kept when a table answered (`lookup_import` keeps only an import range no mirror shares).
    if device != address && cache_on {
        if let Some(l) = lookup_import(address, tiles_on && !tiles_ro, tiles_gen)
            && l.start <= address
            && address < l.end
        {
            insert_root_last(l, false);
        }
    }
    (imported, device, false)
}

/// What a root argument's publish needs of `address`: whether [`super::import_at`] answered a
/// buffer (it imports the range when none covers it yet), and [`super::device_address_of`].
pub(crate) fn root_device_address(address: u64) -> (bool, u64) {
    let found = root_device_address_inner(address);
    if found.0 && crate::phys::vram_tiles::coherent::observing() {
        crate::phys::vram_tiles::coherent::observe_stamp(address, 1, found.1);
    }
    found
}

fn root_device_address_inner(address: u64) -> (bool, u64) {
    let tiles_on = crate::phys::vram_tiles::enabled();
    let tiles_ro = tiles_on && !crate::phys::vram_tiles::written::allowed();
    let tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
    let tiles_even = tiles_gen & 1 == 0;
    let cache_on = enabled();
    let excluded = crate::phys::clip::excluded_va(address);
    if cache_on && !excluded {
        let (mirrors_gen, imports_gen) = tables_generation();
        let hit = ROOT_LAST.with(|r| {
            let mut guard = r.borrow_mut();
            lookup_root_last_in(
                &mut guard.0,
                0,
                address,
                tiles_on,
                tiles_ro,
                tiles_even,
                tiles_gen,
                mirrors_gen,
                imports_gen,
            )
        });
        if let Some((_, is_tile, device)) = hit {
            if is_tile {
                crate::phys::vram_tiles::count_fast_hit();
            } else if tiles_on && !tiles_ro {
                crate::phys::vram_tiles::maybe_request_promote(address, 1);
            }
            #[cfg(test)]
            ROOT_FAST.with(|c| c.set(c.get() + 1));
            root_hits_add(1);
            return (true, device);
        }
    }
    let (imported, device, blood_hit) =
        root_device_address_slow(address, cache_on, excluded, tiles_on, tiles_ro, tiles_even, tiles_gen);
    if blood_hit {
        root_hits_add(1);
    }
    (imported, device)
}

/// Batched root-argument resolver for `device_words_addrs`: loads all global flags, generations,
/// and `observing` ONCE per flush, holds a single `ROOT_LAST` borrow across consecutive fast-path
/// hits (dropping it only on a miss), and flushes hit counters once at the end of the batch.
/// `VICTORY_ROOT_WORD_REUSE=1`: a slot whose address did not change keeps its word ([`root_memo`]).
pub(crate) fn resolve_roots_into(
    addrs: &[(u32, u64)],
    content_of: impl Fn(u64) -> u64,
    out: &mut smallvec::SmallVec<[(u32, u64); 16]>,
) {
    if !addrs.is_empty() {
        root_memo::with(|memo| root_ranges::with(|wide| resolve_roots_with(addrs, content_of, out, memo, wide)));
    }
}

fn resolve_roots_with(
    addrs: &[(u32, u64)],
    content_of: impl Fn(u64) -> u64,
    out: &mut smallvec::SmallVec<[(u32, u64); 16]>,
    memo: Option<&Memo>,
    wide: Option<&Wide>,
) {
    let cache_on = enabled();
    let tiles_on = crate::phys::vram_tiles::enabled();
    let tiles_ro = tiles_on && !crate::phys::vram_tiles::written::allowed();
    let mut tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
    let mut tiles_even = tiles_gen & 1 == 0;
    let (mut mirrors_gen, mut imports_gen) = if cache_on { tables_generation() } else { (0, 0) };
    let observing = crate::phys::vram_tiles::coherent::observing();
    // An observed run wants every resolution reported; without the range cache nothing is kept at all.
    let memo = memo.filter(|_| cache_on && !observing);
    let tag = |mirrors, imports, tiles| Tag { mirrors, imports, tiles, tiles_on, tiles_ro };
    if let Some(m) = memo {
        m.settle(tag(mirrors_gen, imports_gen, tiles_gen));
    }

    let mut idx = 0usize;
    let mut fast_hits = 0u32;
    let mut total_hits = 0u32;
    let mut tile_fast_hits = 0u32;
    let mut last_slot = 0usize;

    while idx < addrs.len() {
        let miss: Option<(u32, u64, bool)> = if cache_on {
            ROOT_LAST.with(|r| {
                let mut guard = r.borrow_mut();
                let ranges = &mut guard.0;
                while idx < addrs.len() {
                    let (slot, address) = addrs[idx];
                    let at = content_of(address);
                    if crate::phys::clip::excluded_va(at) {
                        return Some((slot, at, true));
                    }
                    if let Some(m) = memo
                        && let Some((is_tile, device)) = m.find(slot, at)
                    {
                        if is_tile {
                            tile_fast_hits += 1;
                        } else if tiles_on && !tiles_ro {
                            // As for a range hit: the page is still wanted this frame.
                            crate::phys::vram_tiles::maybe_request_promote(at, 1);
                        }
                        fast_hits += 1;
                        total_hits += 1;
                        m.count(Found::Reused);
                        #[cfg(test)]
                        root_memo::TEST_REUSED.with(|c| c.set(c.get() + 1));
                        out.push((slot, device));
                        idx += 1;
                        continue;
                    }
                    let kept = wide.and_then(|w| {
                        let l = w.get(at);
                        let hit =
                            match_root_entry(l, at, tiles_on, tiles_ro, tiles_even, tiles_gen, mirrors_gen, imports_gen);
                        w.count(hit.is_some());
                        hit
                    });
                    let found = kept.or_else(|| {
                        let (hit_idx, is_tile, device) = lookup_root_last_in(
                            ranges,
                            last_slot,
                            at,
                            tiles_on,
                            tiles_ro,
                            tiles_even,
                            tiles_gen,
                            mirrors_gen,
                            imports_gen,
                        )?;
                        last_slot = hit_idx;
                        if let Some(w) = wide {
                            w.keep(at, ranges[hit_idx]);
                        }
                        Some((is_tile, device))
                    });
                    if let Some((is_tile, device)) = found {
                        if is_tile {
                            tile_fast_hits += 1;
                        } else if tiles_on && !tiles_ro {
                            crate::phys::vram_tiles::maybe_request_promote(at, 1);
                        }
                        fast_hits += 1;
                        total_hits += 1;
                        super::note_published(slot, at, Some(0));
                        out.push((slot, device));
                        if let Some(m) = memo {
                            m.count(Found::Ranged);
                            m.keep(slot, at, is_tile, device);
                        }
                        if observing {
                            crate::phys::vram_tiles::coherent::observe_stamp(at, 1, device);
                        }
                        idx += 1;
                    } else {
                        return Some((slot, at, false));
                    }
                }
                None
            })
        } else {
            let (slot, address) = addrs[idx];
            let at = content_of(address);
            Some((slot, at, crate::phys::clip::excluded_va(at)))
        };

        if let Some((slot, at, excluded)) = miss {
            let (imported, device, blood_hit) =
                root_device_address_slow(at, cache_on, excluded, tiles_on, tiles_ro, tiles_even, tiles_gen);
            if blood_hit {
                total_hits += 1;
            }
            if let Some(w) = wide.filter(|_| cache_on && !excluded) {
                // What the slow path just kept, if it kept this one; stale or foreign, the next look refuses it.
                if let Some(l) = ROOT_LAST.with(|r| r.borrow().0.iter().find(|l| l.start <= at && at < l.end).copied()) {
                    w.keep(at, l);
                }
            }
            if cache_on {
                let before = (mirrors_gen, imports_gen, tiles_gen);
                tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
                tiles_even = tiles_gen & 1 == 0;
                (mirrors_gen, imports_gen) = tables_generation();
                if let Some(m) = memo {
                    m.count(Found::Resolved);
                    m.settle(tag(mirrors_gen, imports_gen, tiles_gen));
                    // Only an answer no table changed under: which side of a change it took is not known.
                    if !excluded && before == (mirrors_gen, imports_gen, tiles_gen) {
                        m.keep(slot, at, crate::phys::vram_tiles::is_window_bda(device), device);
                    }
                }
            }
            super::note_published(slot, at, imported.then_some(0));
            out.push((slot, device));
            if imported && observing {
                crate::phys::vram_tiles::coherent::observe_stamp(at, 1, device);
            }
            idx += 1;
        }
    }

    #[cfg(test)]
    if fast_hits > 0 {
        ROOT_FAST.with(|c| c.set(c.get() + u64::from(fast_hits)));
    }
    #[cfg(not(test))]
    let _ = fast_hits;
    if total_hits > 0 {
        root_hits_add(total_hits);
    }
    for _ in 0..tile_fast_hits {
        crate::phys::vram_tiles::count_fast_hit();
    }
}

/// Counts `add` import hits in this thread and adds multiples of 256 to the shared counter
/// (exact to within 255 per thread, as `counters::stamp_called`).
#[inline]
fn root_hits_add(add: u32) {
    let n = ROOT_HITS.with(Cell::get) + add;
    if n < 256 {
        ROOT_HITS.with(|c| c.set(n));
        return;
    }
    ROOT_HITS.with(|c| c.set(n & 255));
    crate::counters::import_hits(u64::from(n & !255));
}

/// A plain host import range of this thread's last answer: title addresses `start..end` map linearly to
/// `device..` (no promoted tile inside it, no mirror sharing it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostSpan {
    pub start: u64,
    pub end: u64,
    pub device: u64,
}

#[cold]
fn init_covered_fast(cell: &AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_COVERED_FAST").is_some_and(|v| v == "0");
    cell.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline]
fn covered_fast_enabled() -> bool {
    if let Some(on) = victory_core::ab::live::get(victory_core::ab::live::Live::CoveredFast) {
        return on;
    }
    static FAST: AtomicU8 = AtomicU8::new(0);
    match FAST.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_covered_fast(&FAST),
    }
}

/// The thread's last import range when it is a plain host range that holds `address..address + size` under the
/// rules `stamp_device_address` and [`covered_device_address`] use for it (neither table written since, the tile
/// map not in flux and unchanged): what a lean stamp (`list::stamp_cbv`) may map a nearby address with.
pub(crate) fn host_span(address: u64, size: u64) -> Option<HostSpan> {
    if !enabled() {
        return None;
    }
    let tiles_on = crate::phys::vram_tiles::enabled();
    let tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
    let (host_tag, _) = tags(tiles_on, tiles_gen & 1 == 0, tiles_gen);
    let (mirrors_gen, imports_gen) = tables_generation();
    let end = address.saturating_add(size);
    let l = LAST.with(|c| {
        c.get().and_then(|cell| cell.borrow_mut().find_host(address, end, mirrors_gen, imports_gen, host_tag))
    })?;
    Some(HostSpan { start: l.start, end: l.end, device: l.device })
}

/// The device address [`super::device_address_covered`] answers for `address..address + size`, without its pin
/// and without the `IMPORT_HELD` table (the stamp memo's `fixed` check wants the address alone, once per whole
/// stamp, and every guard it takes is an atomic add on a line the other recording threads write too). From this
/// thread's last import range under the rules `stamp_device_address` uses for it: the range covers the whole
/// span, neither table was written since, and no promoted tile can lie inside the host gap it names.
/// `VICTORY_COVERED_FAST=0` = the full call.
pub(crate) fn covered_device_address(address: u64, size: u64) -> Option<u64> {
    if size == 0 {
        return None;
    }
    if enabled() && covered_fast_enabled() {
        let tiles_on = crate::phys::vram_tiles::enabled();
        let tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
        let (host_tag, _) = tags(tiles_on, tiles_gen & 1 == 0, tiles_gen);
        let (mirrors_gen, imports_gen) = tables_generation();
        let end = address.saturating_add(size);
        if let Some(l) = LAST.with(|c| {
            c.get().and_then(|cell| cell.borrow_mut().find_host(address, end, mirrors_gen, imports_gen, host_tag))
        }) {
            return Some(l.device + (address - l.start));
        }
    }
    if let Some((range, &(_, device))) = super::MIRRORS.read().get_key_value(&address)
        && range.end.saturating_sub(address) >= size
    {
        return Some(device + (address - range.start));
    }
    if let Some(device) = crate::phys::vram_tiles::device_address_for(address, size) {
        return Some(device);
    }
    let imports = super::IMPORTS.read();
    let (range, &(_, device, _)) = imports.get_key_value(&address)?;
    (range.end.saturating_sub(address) >= size).then(|| device + (address - range.start))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_covered_address_is_the_one_the_full_call_answers() {
        let _serial = crate::test_serial::lock();
        let base = 0x6200_0000_0000u64;
        super::super::hold_import(base, 1 << 20, 9, 0xd300_0000_0000);
        let full = |a: u64, n: u64| super::super::device_address_covered(a, n).map(|(d, _)| d);
        // Cold (nothing cached yet), then from the range the stamp of the first one cached.
        for _ in 0..2 {
            for (a, n) in [(base, 256), (base + 0x4000, 64), (base + (1 << 20) - 64, 64), (base + (1 << 20) - 32, 64), (base - 16, 64), (base + 5, 0), (base + (2 << 20), 8)] {
                assert_eq!(covered_device_address(a, n), full(a, n), "{a:#x} {n}");
                let _ = stamp_device_address(a, n.max(1));
            }
        }
        // A write to the table and the range moved: the cache does not outlive it.
        super::super::retire_imports(base, base + (1 << 20));
        super::super::hold_import(base, 1 << 20, 10, 0xd400_0000_0000);
        assert_eq!(covered_device_address(base + 0x4000, 64), Some(0xd400_0000_4000));
        super::super::retire_imports(base, base + (1 << 20));
        assert_eq!(covered_device_address(base + 0x4000, 64), None);
    }

    #[test]
    fn a_cached_range_answers_as_the_tables_do_until_either_is_written() {
        let _serial = crate::test_serial::lock();
        let base = 0x6100_0000_0000u64;
        super::super::hold_import(base, 1 << 20, 7, 0xd100_0000_0000);
        assert_eq!(stamp_device_address(base + 0x40, 64), 0xd100_0000_0040);
        // From the cache now: same answer, and a span past the range is not.
        assert_eq!(stamp_device_address(base + 0x1000, 64), 0xd100_0000_1000);
        assert_eq!(stamp_device_address(base + (1 << 20) - 32, 64), super::super::device_address_of(base + (1 << 20) - 32));
        // A write to the table (another import) and the range moved: the new answer.
        super::super::retire_imports(base, base + (1 << 20));
        super::super::hold_import(base, 1 << 20, 8, 0xd200_0000_0000);
        assert_eq!(stamp_device_address(base + 0x1000, 64), 0xd200_0000_1000);
        super::super::retire_imports(base, base + (1 << 20));
        assert_eq!(stamp_device_address(base + 0x1000, 64), base + 0x1000, "no import: the title's pointer");
    }

    #[test]
    fn resolve_roots_into_holds_14_ranges_and_matches_single_and_disabled() {
        let _serial = crate::test_serial::lock();
        let prev_no_import = super::super::NO_IMPORT_TEST.with(|n| n.replace(true));
        let prev_force = FORCE_ENABLED.swap(1, Ordering::SeqCst);
        let mem = vec![0u64; (30 << 20) / 8];
        let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
        let count = 14usize;
        let mut addrs = Vec::with_capacity(count);
        let mut expected = Vec::with_capacity(count);
        for i in 0..count {
            let lo = base + (i as u64) * 0x20_0000;
            let dev = 0xe100_0000_0000u64 + (i as u64) * 0x20_0000;
            super::super::hold_import(lo, 0x10_0000, 100 + i as u64, dev);
            addrs.push((i as u32, lo + 0x100));
            expected.push((i as u32, dev + 0x100));
        }

        // First call populates all 14 entries in the widened 16-entry ROOT_LAST.
        let mut out = smallvec::SmallVec::new();
        resolve_roots_into(&addrs, |a| a, &mut out);
        assert_eq!(out.as_slice(), expected.as_slice());

        // Second call must hit ROOT_LAST for every single one of the 14 distinct allocations.
        ROOT_FAST.with(|c| c.set(0));
        out.clear();
        resolve_roots_into(&addrs, |a| a, &mut out);
        assert_eq!(out.as_slice(), expected.as_slice());
        assert_eq!(
            ROOT_FAST.with(Cell::get),
            count as u64,
            "all 14 distinct ranges stay hot in ROOT_LAST"
        );

        // Disabled mode (`VICTORY_IMPORT_CACHE=0`) yields identical outputs with 0 fast hits.
        FORCE_ENABLED.store(2, Ordering::SeqCst);
        ROOT_FAST.with(|c| c.set(0));
        out.clear();
        resolve_roots_into(&addrs, |a| a, &mut out);
        assert_eq!(out.as_slice(), expected.as_slice());
        assert_eq!(ROOT_FAST.with(Cell::get), 0);

        // Re-enable and invalidate import 5 by moving it to a new device address.
        FORCE_ENABLED.store(1, Ordering::SeqCst);
        let lo5 = base + 5 * 0x20_0000;
        let new_dev5 = 0xe900_0000_0000u64;
        super::super::retire_imports(lo5, lo5 + 0x10_0000);
        super::super::hold_import(lo5, 0x10_0000, 200, new_dev5);
        expected[5] = (5, new_dev5 + 0x100);
        out.clear();
        resolve_roots_into(&addrs, |a| a, &mut out);
        assert_eq!(out.as_slice(), expected.as_slice());

        // Mirror generation bump invalidates cached host entries.
        let mirror_dev = 0xec00_0000_0000u64;
        super::super::MIRRORS.write().insert(lo5..lo5 + 0x10_0000, (999, mirror_dev));
        super::super::MIRRORS_GEN.fetch_add(1, Ordering::Release);
        expected[5] = (5, mirror_dev + 0x100);
        out.clear();
        resolve_roots_into(&addrs, |a| a, &mut out);
        assert_eq!(out.as_slice(), expected.as_slice());
        super::super::MIRRORS.write().remove(lo5..lo5 + 0x10_0000);
        super::super::MIRRORS_GEN.fetch_add(1, Ordering::Release);

        // `content_of` indirection is honored before lookup.
        let alias = 0x7000_0000_0000u64;
        let real = base + 0x100;
        out.clear();
        resolve_roots_into(&[(7, alias)], |a| if a == alias { real } else { a }, &mut out);
        assert_eq!(out.as_slice(), &[(7, expected[0].1)]);

        // Clean up.
        for i in 0..count {
            let lo = base + (i as u64) * 0x20_0000;
            super::super::retire_imports(lo, lo + 0x10_0000);
        }
        FORCE_ENABLED.store(prev_force, Ordering::SeqCst);
        super::super::NO_IMPORT_TEST.with(|n| n.set(prev_no_import));
        drop(mem);
    }

    #[test]
    fn root_last_validates_tile_and_mirror_generations_and_transposes_on_hit() {
        let mut ranges: [Last; ROOT_RANGES] = [Last::EMPTY; ROOT_RANGES];
        ranges[0] = Last {
            mirrors_gen: 3,
            imports_gen: 7,
            tiles_tag: 4,
            start: 0x1000,
            end: 0x2000,
            device: 0xA000,
        };
        ranges[1] = Last {
            mirrors_gen: 3,
            imports_gen: 7,
            tiles_tag: 4 | TILE_TAG,
            start: 0x3000,
            end: 0x4000,
            device: 0xB000,
        };

        // Tile hit when tiles_on && !tiles_ro && even matching gen; transposes index 1 -> 0.
        assert_eq!(
            lookup_root_last_in(&mut ranges, 0, 0x3100, true, false, true, 4, 3, 7),
            Some((0, true, 0xB100))
        );
        assert!(ranges[0].is_tile());

        // Tile entry rejected on odd gen, mismatched gen, or tiles_ro.
        assert_eq!(lookup_root_last_in(&mut ranges, 0, 0x3100, true, false, false, 5, 3, 7), None);
        assert_eq!(lookup_root_last_in(&mut ranges, 0, 0x3100, true, false, true, 6, 3, 7), None);
        assert_eq!(lookup_root_last_in(&mut ranges, 0, 0x3100, true, true, true, 4, 3, 7), None);

        // Host entry rejected on mirrors_gen, imports_gen, or tiles_gen mismatch (when !tiles_ro && tiles_on).
        assert_eq!(lookup_root_last_in(&mut ranges, 0, 0x1100, true, false, true, 4, 3, 7), Some((0, false, 0xA100)));
        assert_eq!(lookup_root_last_in(&mut ranges, 0, 0x1100, true, false, true, 4, 4, 7), None);
        assert_eq!(lookup_root_last_in(&mut ranges, 0, 0x1100, true, false, true, 4, 3, 8), None);
        assert_eq!(lookup_root_last_in(&mut ranges, 0, 0x1100, true, false, true, 6, 3, 7), None);
        // With tiles_ro, host entry ignores tiles_gen.
        assert_eq!(lookup_root_last_in(&mut ranges, 0, 0x1100, true, true, false, 99, 3, 7), Some((0, false, 0xA100)));
    }
}
