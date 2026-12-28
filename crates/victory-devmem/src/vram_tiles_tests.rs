use super::*;

const P: u64 = GRANULE;

#[test]
fn alias_coherent_promotion_coalesces_contiguous_vas_and_survives_single_fault() {
    let mut reg = TileRegistry::default();
    // Scattered physical pages (backing=1, page 9 and page 2) mapped at contiguous VAs.
    let va0 = 0x1000_0000;
    let va1 = va0 + P;
    let alias = 0x2000_0000; // Alias of page 9 at another virtual address.
    reg.insert_tile((1, 9), "tile_A", &[va0, alias], true);
    reg.insert_tile((1, 2), "tile_B", &[va1], true);

    let map = reg.snapshot_map(0x5e_0000_0000, 0, 512 << 30);
    // Contiguous VA pages va0..va1 coalesce into one 128 KiB span!
    assert_eq!(map.device_address(va0), Some(0x5e_0000_0000 + va0));
    assert_eq!(map.device_room(va0), Some(2 * P));
    assert_eq!(map.device_address(alias + 0x100), Some(0x5e_0000_0000 + alias + 0x100));
    assert!(map.owns_any(va0 + 0x1000, 16));
    assert!(map.owns_prot_none(va0 + 0x1000, 16));
    assert_eq!(map.readable_end(va0 - P, va0 + P), va0);

    // CPU faults on `alias` -> demotes (1, 9), removing both `va0` and `alias`, leaving `va1`.
    let (entry, aliases) = reg.demote_page((1, 9), true, false).unwrap();
    assert_eq!(entry.tile, "tile_A");
    assert_eq!(aliases, vec![va0, alias]);
    assert!(reg.is_host((1, 9)));
    assert_eq!(reg.owner(va0), None);
    assert_eq!(reg.owner(alias), None);
    assert_eq!(reg.owner(va1), Some((1, 2)));
    assert!(reg.was_freed(va0) && reg.was_freed(alias));
}

#[test]
fn prot_read_tiles_remain_cpu_readable_while_owned_for_writes() {
    let mut reg = TileRegistry::default();
    let va0 = 0x3000_0000;
    let va1 = va0 + P;
    reg.insert_tile((2, 0), "ro_tile", &[va0], false);
    reg.insert_tile((2, 1), "rw_tile", &[va1], true);

    let map = reg.snapshot_map(0x5e_0000_0000, 0, 512 << 30);
    assert!(map.owns_any(va0, P));
    assert!(!map.owns_prot_none(va0, P));
    assert!(map.owns_prot_none(va1, P));
    assert_eq!(map.prot_none_bounds(), (va1, va1 + P));
    // Readable probe crosses `PROT_READ` tile `va0` and stops only at `PROT_NONE` tile `va1`.
    assert_eq!(map.readable_end(va0, va1 + P), va1);

    assert!(reg.set_prot_none((2, 1), false));
    let map2 = reg.snapshot_map(0x5e_0000_0000, 0, 512 << 30);
    assert_eq!(map2.readable_end(va0, va1 + P), va1 + P);
    assert!(!map2.owns_prot_none(va0, 2 * P));
    assert_eq!(map2.prot_none_bounds(), (u64::MAX, 0));
}

#[test]
fn exclude_va_range_and_coldest_n() {
    let mut reg = TileRegistry { tick: 10, ..TileRegistry::default() };
    reg.insert_tile((1, 0), "a", &[0x1000_0000], true);
    reg.tick = 5;
    reg.insert_tile((1, 1), "b", &[0x1001_0000], false);
    reg.tick = 20;
    reg.insert_tile((1, 2), "c", &[0x1002_0000], true);

    assert_eq!(reg.coldest_n(2, &|_| true), vec![(1, 1), (1, 0)]);
    let live_hit = reg.exclude_va_range(0x1001_1000, 8192);
    assert_eq!(live_hit, vec![(1, 1)]);
    assert!(reg.is_va_excluded(0x1001_0000));
    assert!(!reg.is_va_excluded(0x1002_0000));
}

#[test]
fn drop_views_in_keeps_physical_tile_alive_for_later_remap() {
    let mut reg = TileRegistry::default();
    reg.insert_tile((7, 3), "tile_3", &[0x4000_0000], true);
    let dropped = reg.drop_views_in(0x4000_0000, 0x4001_0000);
    assert_eq!(dropped, vec![0x4000_0000]);
    assert_eq!(reg.len(), 1, "physical tile stays alive");
    assert_eq!(reg.owner(0x4000_0000), None);
    assert!(reg.add_alias((7, 3), 0x5000_0000));
    assert_eq!(reg.owner(0x5000_0000), Some((7, 3)));
}

#[test]
fn overlapping_finds_partial_writes_inside_single_tile() {
    let mut reg = TileRegistry::default();
    reg.insert_tile((5, 2), "tile_2", &[0x1000_0000], true);
    let hits = reg.overlapping(5, 2 * P + 0x2000, 0x8000);
    assert_eq!(hits, vec![((5, 2), 0x2000, 0x8000)]);
}

#[test]
fn zero_alloc_gap_for_matches_uncovered_host_intervals() {
    let mut reg = TileRegistry::default();
    reg.insert_tile((1, 0), "a", &[0x2000_0000], false);
    reg.insert_tile((1, 1), "b", &[0x2002_0000], false);
    let map = reg.snapshot_map(0x5e_0000_0000, 0, 512 << 30);

    let lo = 0x1fff_0000;
    let hi = 0x2004_0000;
    assert_eq!(map.gap_for(0x1fff_1000, lo, hi), Some((0x1fff_0000, 0x2000_0000)));
    assert_eq!(map.gap_for(0x2000_0000, lo, hi), None);
    assert_eq!(map.gap_for(0x2001_0000, lo, hi), Some((0x2001_0000, 0x2002_0000)));
    assert_eq!(map.gap_for(0x2002_1000, lo, hi), None);
    assert_eq!(map.gap_for(0x2003_0000, lo, hi), Some((0x2003_0000, 0x2004_0000)));
    assert_eq!(map.gap_for(hi, lo, hi), None);
}

#[test]
fn cooldown_demotion_allows_repromotion_after_backoff_then_bans_permanently() {
    let mut reg = TileRegistry::default();
    let key = (9, 4);

    // Strike 1 at frame 10 -> cooldown until frame 10 + 30 = 40.
    reg.insert_tile(key, "t1", &[0x1000_0000], false);
    assert!(reg.demote_page_cooldown(key, 10, 30, 2, false).is_some());
    assert!(!reg.is_host(key));
    assert!(reg.is_host_or_cooling(key, 10));
    assert!(reg.is_host_or_cooling(key, 39));
    assert!(!reg.has_expired_cooldown(39));
    assert!(!reg.is_host_or_cooling(key, 40));
    assert!(reg.has_expired_cooldown(40));

    // Strike 2 at frame 50 -> doubled cooldown until 50 + 60 = 110.
    reg.insert_tile(key, "t2", &[0x1000_0000], false);
    assert!(reg.demote_page_cooldown(key, 50, 30, 2, false).is_some());
    assert!(reg.is_host_or_cooling(key, 109));
    assert!(!reg.is_host_or_cooling(key, 110));

    // Strike 3 (> max_strikes=2) -> permanent host ban.
    reg.insert_tile(key, "t3", &[0x1000_0000], false);
    assert!(reg.demote_page_cooldown(key, 120, 30, 2, false).is_some());
    assert!(reg.is_host(key));
    assert!(reg.is_host_or_cooling(key, 1_000_000));
}

#[test]
fn view_rejection_clears_only_for_remapped_backing_slice() {
    let mut reg = TileRegistry::<()>::default();
    reg.mark_view_rejected((3, 5));
    reg.mark_view_rejected((3, 8));
    reg.mark_view_rejected((4, 5));
    assert!(reg.is_view_rejected((3, 5)));

    assert!(reg.clear_view_rejected_in(3, 5, 7));
    assert!(!reg.is_view_rejected((3, 5)));
    assert!(reg.is_view_rejected((3, 8)));
    assert!(reg.is_view_rejected((4, 5)));
    assert!(!reg.clear_view_rejected_in(3, 5, 7));
    reg.mark_host((3, 8));
    reg.clear_rejected_views();
    assert!(!reg.has_rejected_views());
    assert!(reg.is_host((3, 8)), "unmapping an alias must not lift a CPU-write ban");
}

/// Cost of one `snapshot_map` at the size of a world load (w38-tiles2: 12k tiles, 61k aliases).
/// Prints the time; run with `--release --no-capture` to measure.
#[test]
fn snapshot_map_cost_at_world_size() {
    let mut reg = TileRegistry::default();
    for i in 0..12_000u64 {
        let base = 0x10_0000_0000 + i * 5 * P;
        let vas: Vec<u64> = (0..5).map(|k| base + k * P + (k * 0x1_0000_0000)).collect();
        reg.insert_tile((1, i), i, &vas, i % 3 == 0);
    }
    let t = std::time::Instant::now();
    let n = 20;
    for _ in 0..n {
        std::hint::black_box(reg.snapshot_map(0x5e_0000_0000, 0, 1 << 47));
    }
    eprintln!("snapshot_map: {:?} each", t.elapsed() / n);
}

/// What a fault demotion costs to publish at the size of a world load: one tile demoted, the light map against a full one.
/// Prints both (`--release --no-capture`); asserts only that they are equal.
#[test]
fn publish_after_one_demotion_light_against_full_at_world_size() {
    let mut reg = TileRegistry::default();
    for i in 0..12_000u64 {
        let base = 0x10_0000_0000 + i * 5 * P;
        let vas: Vec<u64> = (0..5).map(|k| base + k * P + (k * 0x1_0000_0000)).collect();
        reg.insert_tile((1, i), i, &vas, i % 3 == 0);
    }
    let mut prev = reg.snapshot_map(0x5e_0000_0000, 0, 1 << 47);
    let (mut light_t, mut full_t) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
    let n = 200u64;
    for i in 0..n {
        reg.demote_page_cooldown((1, i * 50), 0, 30, 3, false).unwrap();
        let t = std::time::Instant::now();
        let light = reg.snapshot_map_light(&prev).expect("a demotion keeps the log");
        light_t += t.elapsed();
        let t = std::time::Instant::now();
        let full = reg.snapshot_map(0x5e_0000_0000, 0, 1 << 47);
        full_t += t.elapsed();
        assert_eq!(light, full);
        prev = full;
    }
    eprintln!("publish after a demotion: light {:?} full {:?} (x{:.1})", light_t / n as u32, full_t / n as u32, full_t.as_secs_f64() / light_t.as_secs_f64().max(1e-9));
}

/// `snapshot_map` (kept from `pn_vas`) equals the per-alias lookup through every mutation:
/// insert, alias add/overwrite, prot flips, view drops, demotions.
#[test]
fn snapshot_map_matches_reference_through_mutations() {
    let mut reg = TileRegistry::default();
    let check = |reg: &TileRegistry<u64>| {
        assert_eq!(reg.snapshot_map(7, 0, 1 << 47), reg.snapshot_map_reference(7, 0, 1 << 47));
    };
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for step in 0..4000u64 {
        let key = (1, rnd(64));
        let va = 0x1000_0000 + rnd(256) * P;
        match rnd(7) {
            0 => {
                if reg.get_mut(key).is_none() {
                    let extra = 0x1000_0000 + rnd(256) * P;
                    reg.insert_tile(key, step, &[va, extra], rnd(2) == 0);
                    if rnd(2) == 0 {
                        reg.set_pending(key, true);
                    }
                }
            }
            1 => {
                reg.add_alias(key, va);
            }
            2 => {
                reg.set_prot_none(key, rnd(2) == 0);
            }
            3 => {
                reg.set_pending(key, rnd(2) == 0);
            }
            4 => {
                reg.drop_views_in(va, va + rnd(4) * P);
            }
            5 => {
                reg.demote_page(key, false, rnd(2) == 0);
            }
            _ => {
                reg.demote_page_cooldown(key, step, 2, 3, false);
            }
        }
        check(&reg);
    }
}

#[test]
fn pending_tiles_are_hidden_from_ready_spans_but_owned() {
    let mut reg = TileRegistry::default();
    let va0 = 0x2000_0000u64;
    let va1 = va0 + P;
    reg.insert_tile((1, 0), "ready", &[va0], false);
    reg.insert_tile((1, 1), "pending", &[va1], true);
    assert!(reg.set_pending((1, 1), true));

    let map = reg.snapshot_map(0x5e_0000_0000, 0, 512 << 30);
    assert_eq!(map.device_address(va0), Some(0x5e_0000_0000 + va0));
    assert_eq!(map.device_room(va0), Some(P));
    assert_eq!(map.device_address(va1), None, "pending tile must not expose sparse-window BDA");
    assert_eq!(map.device_room(va1), None);
    assert!(!map.owns_ready(va1, P));
    assert!(map.owns_any(va1, P), "pending tile must remain owned for backing-write safety");
    assert!(map.owns_prot_none(va1, P));
    assert_eq!(map.readable_end(va0, va1 + P), va1);

    assert!(reg.set_pending((1, 1), false));
    let ready_map = reg.snapshot_map(0x5e_0000_0000, 0, 512 << 30);
    assert_eq!(ready_map.device_address(va1), Some(0x5e_0000_0000 + va1));
    assert_eq!(ready_map.device_room(va0), Some(2 * P));
    assert!(ready_map.owns_ready(va1, P));
    assert!(ready_map.pending_spans.is_empty());
}

#[test]
fn live_keys_in_va_range_does_not_exclude_vas() {
    let mut reg = TileRegistry::default();
    reg.insert_tile((1, 0), "a", &[0x1000_0000, 0x1002_0000], true);
    reg.insert_tile((1, 1), "b", &[0x1001_0000], false);
    let keys = reg.live_keys_in_va_range(0x1000_0000, 3 * P);
    assert_eq!(keys, vec![(1, 0), (1, 1)]);
    assert!(!reg.is_va_excluded(0x1000_0000));
    assert!(!reg.is_va_excluded(0x1001_0000));
    assert!(!reg.is_va_excluded(0x1002_0000));
}

#[test]
fn gap_for_excludes_pending_protected_tiles() {
    let mut reg = TileRegistry::default();
    let va0 = 0x3000_0000u64;
    let va1 = va0 + P;
    let va2 = va0 + 2 * P;
    let va3 = va0 + 3 * P;
    reg.insert_tile((1, 0), "ready", &[va0], false);
    reg.insert_tile((1, 2), "pending", &[va2], false);
    assert!(reg.set_pending((1, 2), true));

    let map = reg.snapshot_map(0x5e_0000_0000, 0, 512 << 30);
    assert_eq!(map.gap_for(va1, va0, va3 + P), Some((va1, va2)));
    assert_eq!(map.gap_for(va2, va0, va3 + P), None);
    assert_eq!(map.gap_for(va3, va0, va3 + P), Some((va3, va3 + P)));
}



#[test]
fn a_seam_page_is_never_host_banned_or_cooling() {
    let mut reg = TileRegistry::default();
    reg.insert_tile((1, 4), "t", &[0x4000_0000], false);
    reg.demote_page_cooldown((1, 4), 10, 30, 3, false);
    reg.mark_host((1, 5));
    assert!(reg.is_host_or_cooling((1, 4), 11) && reg.is_host_or_cooling((1, 5), 11));
    assert!(reg.mark_seam((1, 4)) && reg.mark_seam((1, 5)));
    assert!(!reg.mark_seam((1, 5)), "marking twice is a no-op");
    assert!(!reg.is_host_or_cooling((1, 4), 11), "the cooldown is dropped");
    assert!(!reg.is_host_or_cooling((1, 5), 11), "the permanent ban is dropped");
    // A later demotion strike does not bring the page back to the host while it is marked.
    reg.insert_tile((1, 4), "t", &[0x4000_0000], false);
    reg.demote_page_cooldown((1, 4), 20, 30, 3, false);
    assert!(!reg.is_host_or_cooling((1, 4), 21));
    assert!(reg.unmark_seam((1, 4)));
    assert!(reg.is_host_or_cooling((1, 4), 21), "unmarked, the strike counts again");
}

#[path = "vram_tiles_bench_tests.rs"]
mod bench;
