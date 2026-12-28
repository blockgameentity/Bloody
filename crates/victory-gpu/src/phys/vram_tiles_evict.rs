//! Budget check, LRU eviction and the "why did it not promote" diagnostic of `vram_tiles::batch`
//! (split out of `vram_tiles_batch.rs` to keep that file under its line cap).

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};

use victory_devmem::GRANULE;
use victory_devmem::vram_tiles::PageKey;

use super::super::vram::config;
use super::super::vram_host::unprotect;
use super::super::vram_sparse::unbind_mark;
use super::{EVICTED, POOL, REG, TileLease, fast, publish_prot, tiles_budget};

pub(super) fn ensure_budget_for(want: usize, pool: &victory_vulkan::sparse_window::slabs::TileSlabPool) -> usize {
    let margin = config().map_or(8, |c| c.pressure_margin_pct);
    victory_vulkan::budget::refresh();
    let pressure = victory_vulkan::budget::current()
        .is_some_and(|s| s.exact && victory_devmem::vram::under_pressure(s.budget, s.usage, margin));
    let room = pool.available_tiles(tiles_budget(), pressure);
    if room < want {
        // Do not repeatedly evict a batch for the same outstanding leases.
        let retiring = pool.stats().1.saturating_sub(REG.lock_for(super::remap_fast::Inflight::None).len());
        if retiring < want - room {
            evict_coldest(want - room - retiring);
        }
        return pool.available_tiles(tiles_budget(), pressure);
    }
    room
}

pub(super) fn evict_coldest(count: usize) {
    let Some(pool) = POOL.get().cloned() else { return };
    let fast = fast::fast_enabled();
    if super::smooth::enabled() {
        return evict_coldest_smooth(count, pool, fast);
    }
    let mut reg = REG.lock_for(super::remap_fast::Inflight::None);
    // Only discard clean host-backed copies. Pool tiles can hold unique GPU
    // writes even after a snapshot or removal of every alias.
    let keys = victims(&reg, count, false);
    let mark = unbind_mark();
    let mut retired = Vec::new();
    let mut unprotect_vas = Vec::new();
    for key in keys {
        let Some(e) = reg.get(key) else { continue };
        let tile = e.tile.clone();
        let Some(_gate) = tile.gate.try_lock() else { continue };
        if e.aliases.iter().any(|&va| crate::devmem::pool::is_gpu_writable(va)) {
            tile.gpu_writable.store(true, SeqCst);
            continue;
        }
        if let Some((_, aliases)) = reg.demote_page(key, false, false) {
            tile.dead.store(true, SeqCst);
            for &va in &aliases {
                victory_vulkan::sparse_window::demote_tile(va, GRANULE, tile.slot.memory, mark);
            }
            unprotect_vas.extend(aliases);
            retired.push(TileLease { pool: pool.clone(), slab_id: tile.slot.slab_id, slot_idx: tile.slot.slot_idx });
        }
    }
    let evicted_ranges = if !unprotect_vas.is_empty() {
        let r = fast::coalesce_page_ranges(unprotect_vas);
        unprotect(&r);
        r
    } else {
        Vec::new()
    };
    let clean_evicted = retired.len();
    let writable_keys = if clean_evicted < count {
        let need = count - clean_evicted;
        victims(&reg, need, true)
    } else {
        Vec::new()
    };
    if !retired.is_empty() {
        publish_prot(&reg);
        crate::list::stamp_memo::note_import_retired();
    }
    drop(reg);
    if !retired.is_empty() {
        if fast {
            fast::bump_skip_epoch();
        }
        let ranges: Vec<(u64, u64)> = evicted_ranges.into_iter().map(|(va, l)| (va, va + l)).collect();
        if !ranges.is_empty() {
            crate::list::heap_roots::on_imports_retired(&ranges);
        }
    }
    EVICTED.fetch_add(clean_evicted as u64, Relaxed);
    for lease in retired {
        crate::remap::retire(Box::new(lease));
    }
    if !writable_keys.is_empty() {
        let writable_evicted = super::sync::evict_writable_keys(&writable_keys);
        EVICTED.fetch_add(writable_evicted as u64, Relaxed);
    }
}

/// Smooth-mode `evict_coldest`: releases `REG` before `unprotect` (`mprotect(RW)`).
/// Victim gates are held with `try_lock` (never blocks), `tile.dead` is set before dropping `REG`,
/// and `phase::open::try_open` blocks overlapping remaps until after the registry commit.
fn evict_coldest_smooth(
    count: usize,
    pool: std::sync::Arc<victory_vulkan::sparse_window::slabs::TileSlabPool>,
    fast: bool,
) {
    let mut attempt = 0usize;
    let (retired, evicted_ranges, writable_keys) = loop {
        let reg = REG.lock_for(super::remap_fast::Inflight::None);
        let keys = victims(&reg, count, false);
        let mut cands = Vec::with_capacity(keys.len());
        for key in keys {
            let Some(e) = reg.get(key) else { continue };
            let tile = e.tile.clone();
            if e.aliases.iter().any(|&va| crate::devmem::pool::is_gpu_writable(va)) {
                tile.gpu_writable.store(true, SeqCst);
                continue;
            }
            let aliases: smallvec::SmallVec<[u64; 4]> = e.aliases.iter().copied().collect();
            cands.push((key, tile, aliases));
        }
        let mut held = Vec::with_capacity(cands.len());
        let mut picked_idx = Vec::with_capacity(cands.len());
        let mut unprotect_vas = Vec::new();
        for (i, (_, tile, aliases)) in cands.iter().enumerate() {
            let Some(gate) = tile.gate.try_lock() else { continue };
            unprotect_vas.extend(aliases.iter().copied());
            picked_idx.push(i);
            held.push(gate);
        }
        let evicted_ranges = if unprotect_vas.is_empty() {
            Vec::new()
        } else {
            fast::coalesce_page_ranges(unprotect_vas)
        };
        let opening = if !evicted_ranges.is_empty() {
            match super::phase::open::try_open(&evicted_ranges) {
                Some(o) => Some(o),
                None if attempt < 2 => {
                    attempt += 1;
                    super::smooth::note_remap_wait();
                    drop(reg);
                    super::phase::open::wait_remaps(&evicted_ranges);
                    drop(held);
                    continue;
                }
                None => None,
            }
        } else {
            None
        };
        let mut reg = if let Some(ref o) = opening {
            for &i in &picked_idx {
                cands[i].1.dead.store(true, SeqCst);
            }
            super::smooth::note_protect_outside_reg();
            o.run(reg, || unprotect(&evicted_ranges), || REG.lock_for(super::remap_fast::Inflight::None))
        } else {
            if !evicted_ranges.is_empty() {
                unprotect(&evicted_ranges);
            }
            reg
        };
        let mark = unbind_mark();
        let mut retired = Vec::with_capacity(picked_idx.len());
        for &i in &picked_idx {
            let (key, ref tile, _) = cands[i];
            let matches = reg.get(key).is_some_and(|e| std::sync::Arc::ptr_eq(&e.tile, tile));
            if matches && let Some((_, aliases)) = reg.demote_page(key, false, false) {
                tile.dead.store(true, SeqCst);
                for &va in &aliases {
                    victory_vulkan::sparse_window::demote_tile(va, GRANULE, tile.slot.memory, mark);
                }
                retired.push(TileLease { pool: pool.clone(), slab_id: tile.slot.slab_id, slot_idx: tile.slot.slot_idx });
            }
        }
        let clean_evicted = retired.len();
        let writable_keys = if clean_evicted < count {
            victims(&reg, count - clean_evicted, true)
        } else {
            Vec::new()
        };
        if !retired.is_empty() {
            publish_prot(&reg);
            crate::list::stamp_memo::note_import_retired();
        }
        drop(reg);
        drop(opening);
        drop(held);
        break (retired, evicted_ranges, writable_keys);
    };
    if !retired.is_empty() {
        if fast {
            fast::bump_skip_epoch();
        }
        let ranges: Vec<(u64, u64)> = evicted_ranges.into_iter().map(|(va, l)| (va, va + l)).collect();
        if !ranges.is_empty() {
            crate::list::heap_roots::on_imports_retired(&ranges);
        }
    }
    EVICTED.fetch_add(retired.len() as u64, Relaxed);
    for lease in retired {
        crate::remap::retire(Box::new(lease));
    }
    if !writable_keys.is_empty() {
        let writable_evicted = super::sync::evict_writable_keys(&writable_keys);
        EVICTED.fetch_add(writable_evicted as u64, Relaxed);
    }
}

/// `VICTORY_TILE_EVICT_SLABS` (default on, `=0` = plain coldest-first): the frames a tile must have gone
/// unrequested before its slab may be drained as a whole (`VICTORY_TILE_EVICT_SLAB_AGE`, default 120).
fn slab_drain_age() -> Option<u64> {
    static AGE: OnceLock<Option<u64>> = OnceLock::new();
    *AGE.get_or_init(|| {
        if std::env::var("VICTORY_TILE_EVICT_SLABS").is_ok_and(|v| v.trim() == "0") {
            return None;
        }
        Some(std::env::var("VICTORY_TILE_EVICT_SLAB_AGE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(120))
    })
}

/// What victim selection needs of one live tile.
struct Cand {
    key: PageKey,
    slab: u32,
    last_use: u64,
    ready: bool,
    writable: bool,
}

#[path = "vram_tiles_evict_idle.rs"]
mod idle;

/// Periodic 1 s hook from `sync::tick()`.
pub(super) fn tick_idle_drain(now: u64) {
    idle::tick(now);
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    idle::counts(out);
}

/// Evicts an explicit list of clean (non-writable) candidate keys, re-checking `is_gpu_writable`
/// under `tile.gate` before demoting so a tile that gained a writable alias is skipped safely.
fn evict_clean_keys(
    keys: Vec<PageKey>,
    pool: std::sync::Arc<victory_vulkan::sparse_window::slabs::TileSlabPool>,
    fast: bool,
) -> usize {
    let mut attempt = 0usize;
    let use_smooth = super::smooth::enabled();
    let (retired, evicted_ranges) = loop {
        let reg = REG.lock_for(super::remap_fast::Inflight::None);
        let mut cands = Vec::with_capacity(keys.len());
        for &key in &keys {
            let Some(e) = reg.get(key) else { continue };
            let tile = e.tile.clone();
            if e.aliases.iter().any(|&va| crate::devmem::pool::is_gpu_writable(va)) {
                tile.gpu_writable.store(true, SeqCst);
                continue;
            }
            if tile.gpu_writable.load(SeqCst) || !tile.ready.is_ready() {
                continue;
            }
            let aliases: smallvec::SmallVec<[u64; 4]> = e.aliases.iter().copied().collect();
            cands.push((key, tile, aliases));
        }
        let mut held = Vec::with_capacity(cands.len());
        let mut picked_idx = Vec::with_capacity(cands.len());
        let mut unprotect_vas = Vec::new();
        for (i, (_, tile, aliases)) in cands.iter().enumerate() {
            let Some(gate) = tile.gate.try_lock() else { continue };
            unprotect_vas.extend(aliases.iter().copied());
            picked_idx.push(i);
            held.push(gate);
        }
        let evicted_ranges = if unprotect_vas.is_empty() {
            Vec::new()
        } else {
            fast::coalesce_page_ranges(unprotect_vas)
        };
        let opening = if use_smooth && !evicted_ranges.is_empty() {
            match super::phase::open::try_open(&evicted_ranges) {
                Some(o) => Some(o),
                None if attempt < 2 => {
                    attempt += 1;
                    super::smooth::note_remap_wait();
                    drop(reg);
                    super::phase::open::wait_remaps(&evicted_ranges);
                    drop(held);
                    continue;
                }
                None => None,
            }
        } else {
            None
        };
        let mut reg = if let Some(ref o) = opening {
            for &i in &picked_idx {
                cands[i].1.dead.store(true, SeqCst);
            }
            super::smooth::note_protect_outside_reg();
            o.run(reg, || unprotect(&evicted_ranges), || REG.lock_for(super::remap_fast::Inflight::None))
        } else {
            if !evicted_ranges.is_empty() {
                unprotect(&evicted_ranges);
            }
            reg
        };
        let mark = unbind_mark();
        let mut retired = Vec::with_capacity(picked_idx.len());
        for &i in &picked_idx {
            let (key, ref tile, _) = cands[i];
            let matches = reg.get(key).is_some_and(|e| std::sync::Arc::ptr_eq(&e.tile, tile));
            if matches
                && !tile.gpu_writable.load(SeqCst)
                && let Some((_, aliases)) = reg.demote_page(key, false, false)
            {
                tile.dead.store(true, SeqCst);
                for &va in &aliases {
                    victory_vulkan::sparse_window::demote_tile(va, GRANULE, tile.slot.memory, mark);
                }
                retired.push(TileLease { pool: pool.clone(), slab_id: tile.slot.slab_id, slot_idx: tile.slot.slot_idx });
            }
        }
        if !retired.is_empty() {
            publish_prot(&reg);
            crate::list::stamp_memo::note_import_retired();
        }
        drop(reg);
        drop(opening);
        drop(held);
        break (retired, evicted_ranges);
    };
    let count = retired.len();
    if count != 0 {
        if fast {
            fast::bump_skip_epoch();
        }
        let ranges: Vec<(u64, u64)> = evicted_ranges.into_iter().map(|(va, l)| (va, va + l)).collect();
        if !ranges.is_empty() {
            crate::list::heap_roots::on_imports_retired(&ranges);
        }
    }
    EVICTED.fetch_add(count as u64, Relaxed);
    for lease in retired {
        crate::remap::retire(Box::new(lease));
    }
    count
}

fn collect_cands(reg: &super::reglock::Registry) -> Vec<Cand> {
    reg.keys_and_tiles()
        .into_iter()
        .map(|(key, t)| Cand {
            key,
            slab: t.slot.slab_id,
            last_use: reg.get(key).map_or(u64::MAX, |e| e.last_use),
            ready: t.ready.is_ready(),
            writable: t.gpu_writable.load(SeqCst),
        })
        .collect()
}

fn victims(reg: &super::reglock::Registry, count: usize, writable: bool) -> Vec<PageKey> {
    let Some(min_age) = slab_drain_age() else {
        return reg.coldest_n(count, &|t| t.ready.is_ready() && t.gpu_writable.load(SeqCst) == writable);
    };
    let all = collect_cands(reg);
    pick_victims(&all, count, writable, crate::frame::current(), min_age)
}

/// Up to `count` ready tiles of the asked class. A slab is freed (`vkFreeMemory`) only when its last
/// tile leaves, so coldest-first over the whole pool releases almost nothing. Slabs whose every live
/// tile is ready and at least `min_age` frames unrequested go first, emptiest first, so that small
/// successive calls keep draining the same slab; everything else follows coldest-first.
fn pick_victims(all: &[Cand], count: usize, writable: bool, now: u64, min_age: u64) -> Vec<PageKey> {
    if count == 0 {
        return Vec::new();
    }
    // Per slab: (drainable, live tiles, newest use).
    let mut slabs: HashMap<u32, (bool, u32, u64)> = HashMap::new();
    for c in all {
        let s = slabs.entry(c.slab).or_insert((true, 0, 0));
        s.0 &= c.ready && now.saturating_sub(c.last_use) >= min_age;
        s.1 += 1;
        s.2 = s.2.max(c.last_use);
    }
    let mut order: Vec<((bool, u32, u64, u32), u64, PageKey)> = all
        .iter()
        .filter(|c| c.ready && c.writable == writable)
        .map(|c| {
            let (drain, live, newest) = slabs[&c.slab];
            let rank = if drain { (false, live, newest, c.slab) } else { (true, 0, 0, 0) };
            (rank, c.last_use, c.key)
        })
        .collect();
    if order.len() > count {
        order.select_nth_unstable(count);
        order.truncate(count);
    }
    order.sort_unstable();
    order.into_iter().map(|(_, _, k)| k).collect()
}

/// Diagnostic reason why the first uncovered page of `[start, start + len)` did not promote.
pub(super) fn first_uncovered_reason(start: u64, len: u64) -> (&'static str, u64) {
    let _site = super::reglock::scope(super::reglock::Site::Census);
    let lo = start & !(GRANULE - 1);
    let hi = start.saturating_add(len).saturating_add(GRANULE - 1) & !(GRANULE - 1);
    let now = crate::frame::current();
    let reg = REG.lock_for(super::remap_fast::Inflight::None);
    let mut va = lo;
    while va < hi {
        if reg.owner(va).is_some() { va += GRANULE; continue; }
        if let Some(why) = super::written::reason(va) { return (why, va); }
        if reg.is_va_excluded(va) { return ("va_excluded", va); }
        if super::pin::overlaps_va(va) { return ("import_pinned", va); }
        let Some(run) = super::super::run_at(va).filter(|r| r.fd >= 0 && r.va + r.len >= va + GRANULE) else {
            return ("no_memfd_run", va);
        };
        let key = (run.backing, (run.offset + (va - run.va)) / GRANULE);
        if reg.is_host(key) { return ("host_banned", va); }
        if reg.is_host_or_cooling(key, now) { return ("cooling", va); }
        if reg.is_view_rejected(key) { return ("view_rejected", va); }
        return ("unpromoted_other", va);
    }
    ("none", lo)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashSet};

    use super::*;

    fn cand(n: u64, slab: u32, last_use: u64) -> Cand {
        Cand { key: (1, n), slab, last_use, ready: true, writable: false }
    }

    #[test]
    fn a_cold_slab_is_drained_before_older_tiles_of_hot_slabs() {
        // Slab 1 holds the oldest tile but also a just-requested one; slab 2 is wholly cold.
        let all = [cand(0, 1, 1), cand(1, 1, 999), cand(2, 2, 50), cand(3, 2, 60)];
        assert_eq!(pick_victims(&all, 2, false, 1000, 120), [(1, 2), (1, 3)]);
        // Past the cold slabs the order is coldest-first, as before.
        assert_eq!(pick_victims(&all, 3, false, 1000, 120), [(1, 2), (1, 3), (1, 0)]);
    }

    #[test]
    fn a_hot_or_pending_tile_keeps_its_slab_out_of_the_drain() {
        let mut all = [cand(0, 1, 10), cand(1, 1, 950), cand(2, 2, 20), cand(3, 2, 30), cand(4, 3, 40)];
        all[3].ready = false;
        // Only slab 3 qualifies; then coldest-first. The pending tile is never picked.
        assert_eq!(pick_victims(&all, 9, false, 1000, 120), [(1, 4), (1, 0), (1, 2), (1, 1)]);
    }

    #[test]
    fn each_class_is_picked_only_when_asked_for() {
        let mut all = [cand(0, 1, 10), cand(1, 1, 10), cand(2, 2, 10)];
        all[1].writable = true;
        assert_eq!(pick_victims(&all, 9, false, 1000, 120), [(1, 2), (1, 0)]);
        assert_eq!(pick_victims(&all, 9, true, 1000, 120), [(1, 1)]);
        assert!(pick_victims(&all, 0, false, 1000, 120).is_empty());
    }

    /// 32 slabs of 128 tiles with ages scattered over all of them, every 8th slab in use. Evicting in
    /// the pressure tick's steps of 16 must free whole slabs, and never touch a tile of a hot slab
    /// while a cold slab is left.
    #[test]
    fn scattered_ages_free_whole_slabs_in_small_steps() {
        let now = 100_000;
        let mut live: Vec<Cand> = (0..32 * 128u64)
            .map(|n| {
                let slab = (n / 128) as u32;
                let hot = slab % 8 == 0 && n % 128 == 7;
                cand(n, slab, if hot { now } else { n.wrapping_mul(2_654_435_761) % 90_000 })
            })
            .collect();
        let slabs = |l: &[Cand]| l.iter().map(|c| c.slab).collect::<BTreeSet<_>>().len();
        let evict = 8 * 128;
        let plain: HashSet<PageKey> = {
            let mut by_age: Vec<(u64, PageKey)> = live.iter().map(|c| (c.last_use, c.key)).collect();
            by_age.sort_unstable();
            by_age.iter().take(evict).map(|p| p.1).collect()
        };
        let left_plain = live.iter().filter(|c| !plain.contains(&c.key)).map(|c| c.slab).collect::<BTreeSet<_>>().len();
        for _ in 0..evict / 16 {
            let out: HashSet<PageKey> = pick_victims(&live, 16, false, now, 120).into_iter().collect();
            assert_eq!(out.len(), 16);
            assert!(live.iter().filter(|c| out.contains(&c.key)).all(|c| c.slab % 8 != 0));
            live.retain(|c| !out.contains(&c.key));
        }
        assert_eq!(left_plain, 32, "coldest-first alone frees no slab here");
        assert_eq!(slabs(&live), 24, "8 slabs' worth of tiles evicted, 8 slabs freed");
    }
}
