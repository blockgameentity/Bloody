//! Root arguments to device addresses: from this thread's import ranges ([`super::root_last`]), else the tables.

use std::cell::Cell;

use super::root_last::{self, Now, RUN, RootLast, match_root_entry};
use super::root_memo::{self, Found, Memo, Tag};
use super::root_ranges::{self, Wide};
use super::{Last, NO_TILES_TAG, TILE_TAG, enabled, lookup_import, tables_generation};
use crate::resource;

thread_local! {
    /// Import hits answered from the thread's ranges, added to the shared counter every 256.
    static ROOT_HITS: Cell<u32> = const { Cell::new(0) };
    /// Root slots `< 128` already reported to `resource::note_published` on this thread
    /// (`VICTORY_ROOT_DISPATCH_FAST=1`): skips the call and shared `SAID_BITS` load thereafter.
    static SAID_SLOTS_LOCAL: Cell<u128> = const { Cell::new(0) };
}

#[inline]
fn note_published_fast(slot: u32, at: u64) {
    if slot < 128 {
        let bit = 1u128 << slot;
        let seen = SAID_SLOTS_LOCAL.with(Cell::get);
        if seen & bit != 0 {
            return;
        }
        resource::note_published(slot, at, Some(0));
        SAID_SLOTS_LOCAL.with(|c| c.set(seen | bit));
    } else {
        resource::note_published(slot, at, Some(0));
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: root addresses answered from this thread's ranges.
    pub(crate) static ROOT_FAST: Cell<u64> = const { Cell::new(0) };
}

fn keep(entry: Last) {
    root_last::with(|r| r.insert(entry));
}

/// Slow path for a root address that missed `root_last` (or when caching/exclusion bypassed it).
/// Caller must NOT hold a borrow of `root_last`.
fn root_device_address_slow(
    address: u64,
    cache_on: bool,
    excluded: bool,
    now: &Now,
) -> (bool, u64, bool) {
    let &Now { tiles_on, tiles_ro, tiles_even, tiles_gen, .. } = now;
    if tiles_on && !tiles_ro {
        if let Some((lo, end, base_dev)) = crate::phys::vram_tiles::stamp_device_span(address, 1) {
            if cache_on && tiles_even && crate::phys::vram_tiles::generation() == tiles_gen {
                let (mirrors_gen, imports_gen) = tables_generation();
                keep(Last {
                    mirrors_gen,
                    imports_gen,
                    tiles_tag: tiles_gen | TILE_TAG,
                    start: lo,
                    end,
                    device: base_dev,
                });
            }
            return (true, base_dev + (address - lo), false);
        }
    }
    if (tiles_ro || !tiles_on) && !excluded {
        if let Some(span) = resource::range_blood::lookup_host_span(address) {
            if cache_on {
                keep(Last {
                    mirrors_gen: span.mirrors_gen,
                    imports_gen: span.imports_gen,
                    tiles_tag: NO_TILES_TAG,
                    start: span.start,
                    end: span.end,
                    device: span.device,
                });
            }
            return (true, span.device + (address - span.start), true);
        }
    }
    let (imported, device) = if tiles_ro {
        if let Some(device) = resource::host_device_address_of(address) {
            (true, device)
        } else {
            let imported = resource::import_at(address).is_some();
            let device = resource::host_device_address_of(address)
                .unwrap_or_else(|| resource::device_address_of(address));
            (imported, device)
        }
    } else {
        let imported = resource::import_at(address).is_some();
        let device = resource::device_address_of(address);
        (imported, device)
    };
    // Kept when a table answered (`lookup_import` keeps only an import range no mirror shares).
    if device != address && cache_on {
        if let Some(l) = lookup_import(address, tiles_on && !tiles_ro, tiles_gen)
            && l.start <= address
            && address < l.end
        {
            keep(l);
        }
    }
    (imported, device, false)
}

/// What a root argument's publish needs of `address`: whether [`resource::import_at`] answered a
/// buffer (it imports the range when none covers it yet), and [`resource::device_address_of`].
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
    let (mirrors_gen, imports_gen) = tables_generation();
    let now = Now { tiles_on, tiles_ro, tiles_even, tiles_gen, mirrors_gen, imports_gen };
    if cache_on && !excluded {
        let hit = root_last::with(|r| r.find(0, address, &now));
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
        root_device_address_slow(address, cache_on, excluded, &now);
    if blood_hit {
        root_hits_add(1);
    }
    (imported, device)
}

/// Batched root-argument resolver for `device_words_addrs`: loads all global flags, generations,
/// and `observing` ONCE per flush, holds a single `root_last` borrow across consecutive fast-path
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

/// What a flush counts, added to the shared counters at its end.
#[derive(Default)]
struct Tally {
    /// Answered from the thread's own ranges or memo.
    fast: u32,
    total: u32,
    tiles: u32,
}

impl Tally {
    /// A hit on a tile, or on the host, where the page is then asked for in a tile: it is still wanted this frame.
    #[inline]
    fn hit(&mut self, address: u64, is_tile: bool, now: &Now) {
        if is_tile {
            self.tiles += 1;
        } else if now.tiles_on && !now.tiles_ro {
            crate::phys::vram_tiles::maybe_request_promote(address, 1);
        }
        self.fast += 1;
        self.total += 1;
    }
}

/// The next address no kept range answers: its slot, itself (after `content_of`), whether it is excluded.
type Miss = Option<(u32, u64, bool)>;

/// Answers `addrs[*idx..]` from `ranges` up to the first miss, [`RUN`] addresses a scan.
fn answer_runs(
    ranges: &mut RootLast,
    addrs: &[(u32, u64)],
    idx: &mut usize,
    content_of: &impl Fn(u64) -> u64,
    now: &Now,
    observing: bool,
    tally: &mut Tally,
    out: &mut smallvec::SmallVec<[(u32, u64); 16]>,
) -> Miss {
    while *idx < addrs.len() {
        let mut at = [0u64; RUN];
        let mut len = 0;
        let mut excluded = None;
        for (to, &(slot, address)) in at.iter_mut().zip(&addrs[*idx..]) {
            *to = content_of(address);
            if crate::phys::clip::excluded_va(*to) {
                excluded = Some((slot, *to, true));
                break;
            }
            len += 1;
        }
        let mut devices = [0u64; RUN];
        let (found, tiles) = ranges.find_run(&at[..len], now, &mut devices);
        for (i, (&at, &device)) in at[..found].iter().zip(&devices).enumerate() {
            let slot = addrs[*idx + i].0;
            tally.hit(at, tiles >> i & 1 != 0, now);
            if !victory_vulkan::pipeline::root_dispatch_fast() {
                resource::note_published(slot, at, Some(0));
            } else {
                note_published_fast(slot, at);
            }
            out.push((slot, device));
            if observing {
                crate::phys::vram_tiles::coherent::observe_stamp(at, 1, device);
            }
        }
        *idx += found;
        if found < len {
            return Some((addrs[*idx].0, at[found], false));
        }
        if excluded.is_some() {
            return excluded;
        }
    }
    None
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
    let read = || {
        let tiles_gen = if tiles_on { crate::phys::vram_tiles::generation() } else { 0 };
        let (mirrors_gen, imports_gen) = if cache_on { tables_generation() } else { (0, 0) };
        Now { tiles_on, tiles_ro, tiles_even: tiles_gen & 1 == 0, tiles_gen, mirrors_gen, imports_gen }
    };
    let mut now = read();
    let observing = crate::phys::vram_tiles::coherent::observing();
    // An observed run wants every resolution reported; without the range cache nothing is kept at all.
    let memo = memo.filter(|_| cache_on && !observing);
    let tag = |n: &Now| Tag { mirrors: n.mirrors_gen, imports: n.imports_gen, tiles: n.tiles_gen, tiles_on, tiles_ro };
    if let Some(m) = memo {
        m.settle(tag(&now));
    }
    // The memo and the wide ranges are asked an address at a time, before these.
    let runs = memo.is_none() && wide.is_none() && root_last::blood();

    let mut idx = 0usize;
    let mut tally = Tally::default();
    let mut last_slot = 0usize;

    while idx < addrs.len() {
        let miss: Miss = if !cache_on {
            let (slot, address) = addrs[idx];
            let at = content_of(address);
            Some((slot, at, crate::phys::clip::excluded_va(at)))
        } else if runs {
            root_last::with(|r| answer_runs(r, addrs, &mut idx, &content_of, &now, observing, &mut tally, out))
        } else {
            root_last::with(|ranges| {
                while idx < addrs.len() {
                    let (slot, address) = addrs[idx];
                    let at = content_of(address);
                    if crate::phys::clip::excluded_va(at) {
                        return Some((slot, at, true));
                    }
                    if let Some(m) = memo
                        && let Some((is_tile, device)) = m.find(slot, at)
                    {
                        tally.hit(at, is_tile, &now);
                        m.count(Found::Reused);
                        #[cfg(test)]
                        root_memo::TEST_REUSED.with(|c| c.set(c.get() + 1));
                        out.push((slot, device));
                        idx += 1;
                        continue;
                    }
                    let kept = wide.and_then(|w| {
                        let hit = match_root_entry(&w.get(at), at, &now);
                        w.count(hit.is_some());
                        hit
                    });
                    let found = kept.or_else(|| {
                        let (hit_idx, is_tile, device) = ranges.find(last_slot, at, &now)?;
                        last_slot = hit_idx;
                        if let Some(w) = wide {
                            w.keep(at, ranges.entry(hit_idx));
                        }
                        Some((is_tile, device))
                    });
                    let Some((is_tile, device)) = found else {
                        return Some((slot, at, false));
                    };
                    tally.hit(at, is_tile, &now);
                    resource::note_published(slot, at, Some(0));
                    out.push((slot, device));
                    if let Some(m) = memo {
                        m.count(Found::Ranged);
                        m.keep(slot, at, is_tile, device);
                    }
                    if observing {
                        crate::phys::vram_tiles::coherent::observe_stamp(at, 1, device);
                    }
                    idx += 1;
                }
                None
            })
        };

        if let Some((slot, at, excluded)) = miss {
            let (imported, device, blood_hit) = root_device_address_slow(at, cache_on, excluded, &now);
            if blood_hit {
                tally.total += 1;
            }
            if let Some(w) = wide.filter(|_| cache_on && !excluded) {
                // What the slow path just kept, if it kept this one; stale or foreign, the next look refuses it.
                if let Some(l) = root_last::with(|r| r.over(at)) {
                    w.keep(at, l);
                }
            }
            if cache_on {
                let before = now;
                now = read();
                if let Some(m) = memo {
                    m.count(Found::Resolved);
                    m.settle(tag(&now));
                    // Only an answer no table changed under: which side of a change it took is not known.
                    if !excluded && before == now {
                        m.keep(slot, at, crate::phys::vram_tiles::is_window_bda(device), device);
                    }
                }
            }
            resource::note_published(slot, at, imported.then_some(0));
            out.push((slot, device));
            if imported && observing {
                crate::phys::vram_tiles::coherent::observe_stamp(at, 1, device);
            }
            idx += 1;
        }
    }

    #[cfg(test)]
    ROOT_FAST.with(|c| c.set(c.get() + u64::from(tally.fast)));
    #[cfg(not(test))]
    let _ = tally.fast;
    if tally.total > 0 {
        root_hits_add(tally.total);
    }
    for _ in 0..tally.tiles {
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
