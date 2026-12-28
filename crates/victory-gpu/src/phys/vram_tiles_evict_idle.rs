//! Idle wholly-cold slab drain for `vram_tiles` (`VICTORY_TILE_IDLE_DRAIN_FRAMES` or `VICTORY_VRAM_TRIM=1`).
//!
//! On large-VRAM GPUs (e.g. 24 GiB RTX 4090), `tiles_budget()` defaults to 25 % of device-local RAM
//! (~6 GiB), so `evict_coldest` never triggers and `sparse_window_slabs_copy` grows monotonically
//! (`s60-emit-slim-v2`: 1.73 GiB at t90, 2.00 GiB at end, `evicted = 0`, 5 of 261 slabs freed).
//! When enabled, the 1 s `sync::tick()` drains up to [`IDLE_DRAIN_MAX_PER_TICK`] tiles per tick from
//! slabs whose **every** live tile is clean (`!gpu_writable`), ready, and unrequested for at least
//! `min_age` frames, releasing whole 8 MiB slabs back to `vkFreeMemory` via `remap::retire`.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_devmem::vram_tiles::PageKey;

use super::{Cand, collect_cands, evict_clean_keys};
use super::super::{POOL, REG, fast, remap_fast};

const DEFAULT_IDLE_DRAIN_FRAMES: u64 = 600;
const IDLE_DRAIN_MAX_PER_TICK: usize = 256;

static IDLE_DRAINED_TILES: AtomicU64 = AtomicU64::new(0);
static IDLE_DRAIN_SLABS_ELIGIBLE: AtomicU64 = AtomicU64::new(0);

pub(super) fn parse_idle_drain_frames(frames: Option<&str>, trim: Option<&str>) -> Option<u64> {
    match frames.map(str::trim) {
        Some("0" | "off" | "false") => None,
        Some(v) => v.parse::<u64>().ok().filter(|&n| n > 0),
        None => (!trim.is_some_and(|v| matches!(v.trim(), "0" | "off" | "false")))
            .then_some(DEFAULT_IDLE_DRAIN_FRAMES),
    }
}

fn idle_drain_frames() -> Option<u64> {
    static FRAMES: OnceLock<Option<u64>> = OnceLock::new();
    *FRAMES.get_or_init(|| {
        parse_idle_drain_frames(
            std::env::var("VICTORY_TILE_IDLE_DRAIN_FRAMES").ok().as_deref(),
            std::env::var("VICTORY_VRAM_TRIM").ok().as_deref(),
        )
    })
}

/// Picks up to `max_tiles` keys belonging ONLY to wholly-cold, clean (`!writable`), ready slabs
/// (emptiest slab first, then oldest `newest_use`), plus the count of wholly-cold eligible slabs.
/// A slab with even one hot, pending, or GPU-writable tile is never touched.
pub(super) fn pick_idle_slab_victims(all: &[Cand], now: u64, min_age: u64, max_tiles: usize) -> (Vec<PageKey>, u64) {
    // Per slab: (wholly_cold_clean_ready, count, newest_use).
    let mut slabs: HashMap<u32, (bool, u32, u64)> = HashMap::new();
    for c in all {
        let s = slabs.entry(c.slab).or_insert((true, 0, 0));
        s.0 &= c.ready && !c.writable && now.saturating_sub(c.last_use) >= min_age;
        s.1 += 1;
        s.2 = s.2.max(c.last_use);
    }
    let mut eligible: Vec<(u32, u64, u32)> = slabs
        .into_iter()
        .filter_map(|(id, (ok, count, newest))| ok.then_some((count, newest, id)))
        .collect();
    let eligible_count = eligible.len() as u64;
    if max_tiles == 0 || eligible.is_empty() {
        return (Vec::new(), eligible_count);
    }
    eligible.sort_unstable();
    let mut chosen: HashMap<u32, (u32, u64)> = HashMap::new();
    let mut total = 0usize;
    for (count, newest, id) in eligible {
        if total >= max_tiles {
            break;
        }
        chosen.insert(id, (count, newest));
        total += count as usize;
    }
    let mut out: Vec<((u32, u64, u32), u64, PageKey)> = all
        .iter()
        .filter_map(|c| {
            let &(count, newest) = chosen.get(&c.slab)?;
            Some(((count, newest, c.slab), c.last_use, c.key))
        })
        .collect();
    out.sort_unstable();
    out.truncate(max_tiles);
    (out.into_iter().map(|(_, _, k)| k).collect(), eligible_count)
}

/// Periodic 1 s hook from `sync::tick()`: drains up to [`IDLE_DRAIN_MAX_PER_TICK`] tiles from
/// wholly-cold clean slabs when `VICTORY_TILE_IDLE_DRAIN_FRAMES` or `VICTORY_VRAM_TRIM=1` is set.
/// Never touches hot, pending, or GPU-writable tiles, and retires leases through `remap::retire`.
pub(super) fn tick(now: u64) {
    let Some(min_age) = idle_drain_frames() else { return };
    let Some(pool) = POOL.get().cloned() else { return };
    let (keys, eligible) = {
        let reg = REG.lock_for(remap_fast::Inflight::None);
        let all = collect_cands(&reg);
        pick_idle_slab_victims(&all, now, min_age, IDLE_DRAIN_MAX_PER_TICK)
    };
    IDLE_DRAIN_SLABS_ELIGIBLE.store(eligible, Relaxed);
    if keys.is_empty() {
        return;
    }
    let drained = evict_clean_keys(keys, pool, fast::fast_enabled());
    IDLE_DRAINED_TILES.fetch_add(drained as u64, Relaxed);
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    out.push(("vram_tiles.idle_drained".into(), IDLE_DRAINED_TILES.load(Relaxed)));
    out.push(("vram_tiles.idle_drain_slabs_eligible".into(), IDLE_DRAIN_SLABS_ELIGIBLE.load(Relaxed)));
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn cand(n: u64, slab: u32, last_use: u64, ready: bool, writable: bool) -> Cand {
        Cand { key: (1, n), slab, last_use, ready, writable }
    }

    #[test]
    fn idle_drain_switch_defaults_on_and_respects_explicit_zero() {
        assert_eq!(parse_idle_drain_frames(None, None), Some(DEFAULT_IDLE_DRAIN_FRAMES));
        assert_eq!(parse_idle_drain_frames(None, Some("0")), None);
        assert_eq!(parse_idle_drain_frames(None, Some("1")), Some(DEFAULT_IDLE_DRAIN_FRAMES));
        assert_eq!(parse_idle_drain_frames(Some("300"), None), Some(300));
        assert_eq!(parse_idle_drain_frames(Some("0"), Some("1")), None);
        assert_eq!(parse_idle_drain_frames(Some("off"), Some("1")), None);
        assert_eq!(parse_idle_drain_frames(Some("bad"), Some("1")), None);
    }

    #[test]
    fn idle_drain_picks_only_wholly_cold_clean_ready_slabs_emptiest_first() {
        let now = 2000;
        let all = [
            // Slab 1: hot tile keeps whole slab alive.
            cand(0, 1, 10, true, false),
            cand(1, 1, 1900, true, false),
            // Slab 2: GPU-writable tile keeps whole slab alive (never evict unique GPU writes).
            cand(2, 2, 10, true, false),
            cand(3, 2, 20, true, true),
            // Slab 3: pending (not ready) tile keeps whole slab alive.
            cand(4, 3, 10, true, false),
            cand(5, 3, 20, false, false),
            // Slab 4: wholly cold, clean, ready, 2 tiles (older).
            cand(6, 4, 100, true, false),
            cand(7, 4, 200, true, false),
            // Slab 5: wholly cold, clean, ready, 1 tile (emptiest: goes first).
            cand(8, 5, 500, true, false),
        ];
        let (keys, eligible) = pick_idle_slab_victims(&all, now, 600, 2);
        assert_eq!(eligible, 2);
        assert_eq!(keys, [(1, 8), (1, 6)], "emptiest eligible slab drains first");

        let (keys_all, eligible_all) = pick_idle_slab_victims(&all, now, 600, 16);
        assert_eq!(eligible_all, 2);
        assert_eq!(keys_all, [(1, 8), (1, 6), (1, 7)]);

        let (none, _) = pick_idle_slab_victims(&all, now, 600, 0);
        assert!(none.is_empty());
    }

    /// Models 20 full 8 MiB slabs (128 tiles each = 160 MiB): 12 hot slabs and 8 idle slabs.
    /// Running the 1 s idle drain in steps of `IDLE_DRAIN_MAX_PER_TICK` frees all 8 idle slabs
    /// (64 MiB) with zero hot or writable tiles touched.
    #[test]
    fn idle_drain_model_reclaims_exact_idle_slabs_without_touching_hot_or_writable() {
        let now = 5000;
        let mut live: Vec<Cand> = (0..20 * 128u64)
            .map(|n| {
                let slab = (n / 128) as u32;
                let hot = slab < 10 && n % 128 == 0;
                let writable = slab >= 10 && slab < 12 && n % 128 == 1;
                cand(n, slab, if hot { now - 10 } else { 100 }, true, writable)
            })
            .collect();
        let before_slabs = live.iter().map(|c| c.slab).collect::<BTreeSet<_>>().len();
        assert_eq!(before_slabs, 20);
        let mut drained_total = 0usize;
        for _ in 0..8 {
            let (keys, _) = pick_idle_slab_victims(&live, now, 600, IDLE_DRAIN_MAX_PER_TICK);
            if keys.is_empty() {
                break;
            }
            let drop_set: BTreeSet<PageKey> = keys.into_iter().collect();
            for c in &live {
                if drop_set.contains(&c.key) {
                    assert!(c.slab >= 12 && !c.writable && c.ready);
                }
            }
            drained_total += drop_set.len();
            live.retain(|c| !drop_set.contains(&c.key));
        }
        let after_slabs = live.iter().map(|c| c.slab).collect::<BTreeSet<_>>().len();
        assert_eq!(drained_total, 8 * 128, "all 8 idle slabs drained (64 MiB)");
        assert_eq!(after_slabs, 12, "all 10 hot + 2 writable slabs preserved whole");
    }
}
