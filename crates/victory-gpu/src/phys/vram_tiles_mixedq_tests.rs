use super::*;
use victory_devmem::vram_tiles::TileRegistry;

const P: u64 = GRANULE;
const BASE: u64 = 1200;
/// The first hold without the backoff (`VICTORY_COOLING_BACKOFF=0`), used by the model.
const DEFAULT_BASE: u64 = 600;
const MAX: u64 = 19_200;

fn seen(last: u64, repeats: u32, until: u64) -> Seen {
    Seen { hash: 1, last, repeats, until }
}

#[test]
fn a_new_view_holds_the_base_and_a_repeat_doubles_up_to_the_cap() {
    assert_eq!(plan(None, 100, BASE, MAX), (1344, 0), "1300 up to the 64-frame grid");
    // The gap rule needs a gap; with a short one the doubling decides: 2400, 4800, 9600, 19200, then flat.
    let mut prev = seen(100, 0, 1344);
    let mut holds = Vec::new();
    for _ in 0..7 {
        let now = prev.last + 1;
        let (until, repeats) = plan(Some(prev), now, BASE, MAX);
        assert_eq!(until % 64, 0, "ends on the grid");
        holds.push(until - now);
        prev = seen(now, repeats, until);
    }
    assert!(holds[0] >= 2400 && holds[0] < 2400 + 64 + 1);
    assert!(holds[3] >= 19_200 && holds[3] < 19_200 + 64 + 1);
    assert!(holds[6] <= MAX + 64, "capped: {holds:?}");
}

#[test]
fn a_view_that_relapses_every_g_frames_is_held_through_the_next_relapse() {
    // The view was demoted at 1000 and again 10,300 frames later (the one repeat w229's log showed): the hold is twice that gap, capped.
    let (until, repeats) = plan(Some(seen(1000, 0, 2200)), 11_300, BASE, 40_000);
    assert_eq!(repeats, 1);
    assert!(until >= 11_300 + 20_600 && until < 11_300 + 20_600 + 64);
    // A cap below the gap rule wins; the base is a floor even for a cap set under it.
    assert!(plan(Some(seen(1000, 0, 2200)), 11_300, BASE, MAX).0 <= 11_300 + MAX + 64);
    assert!(plan(None, 5, BASE, 10).0 >= 5 + BASE, "max below base is lifted to the base");
    assert_eq!(plan(Some(seen(0, u32::MAX, 0)), u64::MAX - 5, BASE, MAX).0, u64::MAX, "saturates");
}

#[test]
fn the_keys_of_a_view_are_its_backed_granules_once() {
    // A view of 5 granules starting mid-granule touches 6; granule 2 has no run, 3 and 4 show one page.
    let key_of = |va: u64| match va / P {
        2 => None,
        3 | 4 => Some((7, 100)),
        g => Some((7, g)),
    };
    let keys = keys_of(P + 0x100, 5 * P, key_of);
    assert_eq!(keys, vec![(7, 1), (7, 5), (7, 6), (7, 100)]);
    assert!(keys_of(0, 0, key_of).is_empty());
}

#[test]
fn the_tiles_hold_is_the_longer_of_the_cause_and_the_quarantine() {
    let q = Quarantine { until: 500, base: 0, keys: Vec::new(), joined: Vec::new(), clean_until: None };
    assert_eq!(hold(None, Some(&q)), Some(500));
    assert_eq!(hold(Some(900), Some(&q)), Some(900));
    assert_eq!(hold(Some(30), Some(&q)), Some(500));
    assert_eq!(hold(Some(30), None), Some(30), "no quarantine: the old hold");
    assert_eq!(hold(None, None), None);
}

#[test]
fn a_refusal_the_quarantine_explains_is_counted_once_and_a_plain_cooldown_is_not() {
    let mut reg = Registry::default();
    let key = (41, 0);
    reg.quarantine_pages(&[key, (41, 1)], 900, 0, 10, 64);
    let before = WITHHELD.load(Relaxed);
    assert!(cooling(&reg, key, 20), "cooling");
    assert!(cooling(&reg, key, 21));
    assert_eq!(WITHHELD.load(Relaxed), before + 1, "once per page and episode");
    assert!(!cooling(&reg, (41, 9), 20), "a page nobody holds is promotable and never counted");
    assert_eq!(WITHHELD.load(Relaxed), before + 1);
    // A page whose own cooldown still runs is refused for that, not for the quarantine.
    let mut other = Registry::default();
    other.hold_pages(&[(42, 0)], 100);
    other.quarantine_pages(&[(42, 0)], 900, 0, 10, 64);
    let before = WITHHELD.load(Relaxed);
    assert!(cooling(&other, (42, 0), 50));
    assert_eq!(WITHHELD.load(Relaxed), before);
}

/// Which rule holds a mixed view's pages in the model.
#[derive(Clone, Copy, PartialEq)]
enum Rule {
    /// The cause's own hold only.
    Off,
    /// `plan`: 600 frames at once.
    Fixed,
    /// `plan_backoff`, and the seam's strikes under `backoff::cpu_touch`.
    Backoff,
}

/// What one run of the model saw.
struct Out {
    /// Frames times pages of V that were neither tiles nor the seam: what the GPU reads over PCIe for no CPU's sake.
    cooled: u64,
    fallbacks: u64,
    promoted: u64,
    withheld: u64,
    peak_quarantined: usize,
    reg: TileRegistry<u32>,
}

fn va(k: PageKey) -> u64 {
    0x1000_0000 + (k.0 * 64 + k.1) * P
}

/// A view `V` of 8 pages whose last one (the seam) the CPU writes every `write_period` frames, next to a view `U` that nobody writes.
/// Each frame: the sweep, one promoter pass over every page that is not blocked (`is_host_or_cooling`; a refusal is counted as
/// `note_withheld` does in `mixedq::cooling`), the CPU's write (a fault demotes the seam tile with the real cooldown: 30 frames, 3 strikes, then a ban), then
/// `keep_whole`'s check of V: tiles and a blocked page = mixed = the fallback, which demotes V's tiles with a hold (the cause's: the seam's
/// cooldown, or 240 frames for a banned seam; with the quarantine also `plan`'s) and quarantines V's pages.
fn model(rule: Rule, frames: u64, write_period: u64) -> Out {
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let v: Vec<PageKey> = (0..8).map(|p| (1, p)).collect();
    let u: Vec<PageKey> = (0..8).map(|p| (2, p)).collect();
    let seam = (1, 7);
    let (mut fallbacks, mut promoted, mut withheld, mut peak, mut cooled) = (0, 0, 0, 0, 0);
    let mut seam_born = 0;
    let mut last: Option<Seen> = None;
    for now in 1..=frames {
        reg.sweep_quarantine(now);
        reg.has_expired_cooldown(now);
        for &k in v.iter().chain(&u) {
            if reg.get(k).is_some() {
                continue;
            }
            if reg.is_host_or_cooling(k, now) {
                withheld += u64::from(reg.note_withheld(k, now));
                continue;
            }
            reg.insert_tile(k, 0, &[va(k)], false);
            promoted += 1;
            if k == seam {
                seam_born = now;
            }
        }
        if now % write_period == 0 && reg.get(seam).is_some() {
            if rule == Rule::Backoff {
                backoff::cpu_touch(&mut reg, seam, seam_born, now, now - seam_born < 8, (30, 3));
            } else {
                reg.demote_page_cooldown(seam, now, 30, 3, false);
            }
        }
        let live: Vec<PageKey> = v.iter().copied().filter(|&k| reg.get(k).is_some()).collect();
        cooled += v.iter().filter(|&&k| k != seam && reg.get(k).is_none()).count() as u64;
        if live.is_empty() || !v.iter().any(|&k| reg.is_host_or_cooling(k, now)) {
            continue;
        }
        fallbacks += 1;
        let cause = if v.iter().any(|&k| reg.is_host(k)) {
            Some(now + 240)
        } else {
            v.iter().filter(|&&k| reg.get(k).is_none()).filter_map(|&k| reg.cooldown_until(k)).filter(|&u| u > now).max()
        };
        let mut until = cause;
        if rule != Rule::Off {
            let (began, end, repeats) = if rule == Rule::Backoff {
                plan_backoff(last, now, FIRST_HOLD, MAX, v.iter().any(|&k| reg.is_host(k)))
            } else {
                let (end, repeats) = plan(last, now, DEFAULT_BASE, MAX);
                (now, end, repeats)
            };
            let end = end.max(cause.unwrap_or(0));
            reg.quarantine_pages(&v, end, cause.unwrap_or(now), now, 64);
            last = Some(Seen { hash: 1, last: began, repeats, until: end });
            until = Some(end);
        }
        for k in live {
            if let Some(u) = until {
                reg.demote_page_hold(k, u);
            }
        }
        peak = peak.max(reg.quarantine_len());
    }
    Out { cooled, fallbacks, promoted, withheld, peak_quarantined: peak, reg }
}

#[test]
fn the_quarantine_cuts_the_fallbacks_of_a_view_whose_seam_the_cpu_keeps_writing() {
    let (off, on) = (model(Rule::Off, 30_000, 900), model(Rule::Fixed, 30_000, 900));
    eprintln!(
        "model, 30k frames, a seam write every 900: fallbacks {} -> {}, promoted {} -> {}, withheld {} -> {}",
        off.fallbacks, on.fallbacks, off.promoted, on.promoted, off.withheld, on.withheld
    );
    assert!(off.fallbacks >= 50, "without it the banned seam makes the view mixed again every ~240 frames: {}", off.fallbacks);
    assert!(on.fallbacks * 4 <= off.fallbacks, "{} -> {}", off.fallbacks, on.fallbacks);
    assert!(on.promoted < off.promoted, "pages that would be promoted to be demoted again are not: {} -> {}", off.promoted, on.promoted);
    assert_eq!(off.withheld, 0, "no quarantine, nothing withheld by it");
    assert!(on.withheld > 0 && on.withheld <= off.promoted - on.promoted + 8 * 4, "{}", on.withheld);
}

#[test]
fn a_view_that_was_never_mixed_loses_no_promotion() {
    // No CPU write: nothing is ever mixed, so nothing is quarantined and every page of both views is promoted exactly once.
    let o = model(Rule::Fixed, 5000, u64::MAX);
    assert_eq!((o.fallbacks, o.peak_quarantined, o.withheld), (0, 0, 0));
    assert_eq!(o.promoted, 16);
    assert_eq!(o.reg.quarantine_len(), 0);
    // With the writer, only V's pages are ever in the book: U, which shares no page with V, is promoted once and never held.
    let w = model(Rule::Fixed, 30_000, 900);
    assert!((0..8).all(|p| !w.reg.is_quarantined((2, p), 29_999) && w.reg.get((2, p)).is_some()), "U stays whole and tiled");
    assert!(w.peak_quarantined <= 8, "bounded by the view: {}", w.peak_quarantined);
}

#[test]
fn a_quarantine_ends_on_time_and_the_pages_are_promoted_again() {
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let v: Vec<PageKey> = (0..4).map(|p| (3, p)).collect();
    for &k in &v {
        reg.insert_tile(k, 0, &[va(k)], false);
    }
    let (until, repeats) = plan(None, 100, BASE, MAX);
    assert_eq!((until, repeats), (1344, 0));
    reg.quarantine_pages(&v, until, 100, 100, 64);
    for &k in &v {
        reg.demote_page_hold(k, until).unwrap();
    }
    assert!(v.iter().all(|&k| reg.is_host_or_cooling(k, 1343) && reg.is_quarantined(k, 1343)), "refused until the end");
    assert_eq!(reg.sweep_quarantine(1343), 0);
    assert_eq!(reg.sweep_quarantine(1344), 4, "expired: counted once, all four");
    reg.has_expired_cooldown(1344);
    assert!(v.iter().all(|&k| !reg.is_host_or_cooling(k, 1344) && !reg.is_quarantined(k, 1344)), "the promoter may take them again");
    // A relapse at 1500, 1400 frames after the first: twice the gap beats the doubled base (2400).
    let (until2, repeats2) = plan(Some(seen(100, 0, until)), 1500, BASE, MAX);
    assert_eq!(repeats2, 1);
    assert_eq!(until2, (1500u64 + 2800).next_multiple_of(64));
    assert_eq!(reg.quarantine_pages(&v, until2, 1500, 1500, 64), 4, "re-admitted: a new episode");
}

#[test]
fn the_quarantine_never_makes_the_fallbacks_of_a_view_more_and_covers_every_period() {
    for period in [100u64, 300, 900, 3000, 10_300] {
        let (off, on) = (model(Rule::Off, 60_000, period), model(Rule::Fixed, 60_000, period));
        eprintln!("model, 60k frames, a seam write every {period}: fallbacks {} -> {}, promoted {} -> {}, withheld {}", off.fallbacks, on.fallbacks, off.promoted, on.promoted, on.withheld);
        assert!(on.fallbacks <= off.fallbacks && on.promoted <= off.promoted, "period {period}");
    }
}

#[test]
fn repeat_only_remembers_the_first_fallback_and_holds_from_the_second() {
    let mut slot = Seen { hash: 0, last: 0, repeats: 0, until: 0 };
    assert_eq!(book(&mut slot, 7, 100, (600, 19_200), None, true, None), (None, None));
    assert_eq!((slot.hash, slot.last, slot.until), (7, 100, 0), "remembered, nothing held");
    let (prev, until) = book(&mut slot, 7, 400, (600, 19_200), None, true, None);
    assert_eq!(prev.map(|p| p.last), Some(100));
    assert!(until.is_some_and(|u| u >= 400 + 1200), "a repeat is held, doubled: {until:?}");
    // Another view in the slot is a first sighting again (a collision forgets: the old behaviour for it, never a longer hold).
    assert_eq!(book(&mut slot, 9, 500, (600, 19_200), None, true, None), (None, None));
    // Without the switch the first fallback is held, as before, and never shorter than its cause.
    let (prev, until) = book(&mut slot, 11, 100, (600, 19_200), Some(5000), false, None);
    assert_eq!((prev, until), (None, Some(5000)));
}

#[test]
fn the_backoff_holds_a_view_for_less_and_makes_it_mixed_no_more_often_than_no_quarantine() {
    for period in [100u64, 300, 900, 3000, 10_300] {
        let [off, fixed, new] = [Rule::Off, Rule::Fixed, Rule::Backoff].map(|r| model(r, 60_000, period));
        eprintln!(
            "model, 60k frames, a seam write every {period} (off / fixed / backoff): fallbacks {} / {} / {}, promoted {} / {} / {}, \
             cooled page-frames {} / {} / {}",
            off.fallbacks, fixed.fallbacks, new.fallbacks, off.promoted, fixed.promoted, new.promoted, off.cooled, fixed.cooled, new.cooled
        );
        assert!(new.fallbacks <= off.fallbacks && new.promoted <= off.promoted, "period {period}: no thrash");
        // A seam written this often is banned either way, and the view then relapses to the cap either way.
        let slack = if period <= 300 { fixed.cooled / 10 } else { 0 };
        assert!(new.cooled <= fixed.cooled + slack, "period {period}: {} against {}", new.cooled, fixed.cooled);
    }
}

#[test]
fn one_write_costs_a_view_one_short_hold() {
    let (fixed, new) = (model(Rule::Fixed, 5000, 4000), model(Rule::Backoff, 5000, 4000));
    assert_eq!((fixed.fallbacks, new.fallbacks), (1, 1));
    assert!(fixed.cooled >= 7 * 600, "{}", fixed.cooled);
    assert!(new.cooled <= 7 * (FIRST_HOLD + GRID_FRAMES), "{}", new.cooled);
}

/// Views that overlap in one page each (0..2, 1..3, 2..4, ...): the first is made mixed by a CPU write, the others by the page they
/// share with the one before. Returns the frame every page is free again.
fn chain(split: bool) -> u64 {
    const N: u64 = 12;
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    for p in 0..=N {
        reg.insert_tile((5, p), 0, &[va((5, p))], false);
    }
    reg.demote_page_cooldown((5, 0), 1000, 30, 3, false);
    reg.mark_cpu_struck((5, 0));
    // Each view is bound 20 frames after the one before it.
    for i in 0..N {
        let now = 1000 + i * 20;
        let keys = [(5, i), (5, i + 1)];
        let missing = keys.iter().copied().filter(|&k| reg.get(k).is_none());
        let cause = missing.fold(Cause::Other, |c, k| super::super::cause::fold(c, &reg, k, now, split));
        let hold = match cause {
            Cause::Other => continue,
            Cause::Collateral(u) => u,
            _ if split => plan_backoff(None, now, FIRST_HOLD, MAX, false).1,
            _ => plan(None, now, DEFAULT_BASE, MAX).0,
        };
        for k in keys {
            if reg.get(k).is_some() {
                reg.demote_page_hold(k, hold);
            }
        }
    }
    (0..=N).filter_map(|p| reg.cooldown_until((5, p))).max().unwrap()
}

#[test]
fn a_chain_of_overlapping_views_ends_with_the_view_the_cpu_wrote() {
    let (old, new) = (chain(false), chain(true));
    eprintln!("chain of 12 views, a write at 1000: all pages free at {old} -> {new}");
    assert!(old >= 1000 + 11 * 20 + 600, "each link began 600 frames of its own: {old}");
    assert!(new <= 1000 + FIRST_HOLD + GRID_FRAMES, "all of them end with the first: {new}");
}

#[test]
fn a_banned_page_starts_long_and_a_fallback_inside_a_hold_is_not_a_relapse() {
    let (last, until, repeats) = plan_backoff(None, 100, FIRST_HOLD, MAX, true);
    assert_eq!((last, repeats), (100, 0));
    assert!(until >= 100 + LONG_HOLD);
    // Mixed again while it is still held: the same episode, nothing doubled.
    assert_eq!(plan_backoff(Some(seen(last, repeats, until)), 300, FIRST_HOLD, MAX, false), (last, until, repeats));
    // The cause's hold is never cut short, and the book keeps the beginning of the episode.
    let mut slot = Seen { hash: 0, last: 0, repeats: 0, until: 0 };
    let cpu = Some(Cause::Until(900));
    assert_eq!(book(&mut slot, 3, 100, (FIRST_HOLD, MAX), Some(900), false, cpu).1, Some(900));
    assert_eq!(book(&mut slot, 3, 200, (FIRST_HOLD, MAX), Some(230), false, cpu).1, Some(900));
    assert_eq!((slot.last, slot.repeats), (100, 0));
}

#[test]
fn a_collateral_view_waits_for_its_cause_and_leaves_no_history() {
    if !enabled() || !backoff::enabled() || !super::super::fast::fast_enabled() {
        return;
    }
    let (start, len) = (0x7cd0_0000_0000u64, 3 * P);
    let slot = slot_of(view_hash(start, len));
    let q = admit(start, len, Cause::Collateral(777), Some(777), 700).expect("held");
    assert_eq!((q.until, q.base), (777, 777));
    assert_ne!(TABLE.lock()[slot].hash, view_hash(start, len), "not booked");
    admit(start, len, Cause::Until(730), Some(730), 700).expect("held");
    assert_eq!(TABLE.lock()[slot].hash, view_hash(start, len), "the CPU's is");
}

#[test]
fn v2_caps_transient_until_quarantine_but_preserves_cause_hold_and_permanent() {
    let mut slot = EMPTY;
    let hash = view_hash(0x73_760b_df00, 6 << 20);
    let (v2_base, v2_max) = (super::super::seam::v2_quarantine_first(), super::super::seam::v2_quarantine_max());
    // Transient relapsing view starts at 30 frames and caps at 240 (grid-rounded), never 19,200.
    let mut now = 100u64;
    let mut holds = Vec::new();
    for _ in 0..6 {
        let (_, until) = book(&mut slot, hash, now, (v2_base, v2_max), None, false, Some(Cause::Until(now + 10)));
        let until = until.unwrap();
        holds.push(until - now);
        now = until + 1;
    }
    assert!(holds[0] >= 120 && holds[0] <= 120 + 64, "first hold {holds:?}");
    assert!(holds.iter().all(|&h| h <= 960 + 64), "capped holds {holds:?}");

    // Longer cause_hold (e.g. a hot page held by seam_adapt for 600 frames) is never shortened.
    let mut adapt_slot = EMPTY;
    let (_, until) = book(&mut adapt_slot, hash, 100, (v2_base, v2_max), Some(700), false, Some(Cause::Until(700)));
    assert_eq!(until, Some(700));

    // Permanent views keep LONG_HOLD (600+) when v3 is off.
    super::super::lease::cooling_lease_v3::set_test_override(Some(false));
    let mut perm_slot = EMPTY;
    let (_, until) = book(&mut perm_slot, hash, 100, (60, MAX), None, false, Some(Cause::Permanent));
    super::super::lease::cooling_lease_v3::set_test_override(None);
    assert!(until.unwrap() >= 700);
}

#[test]
fn v3_record_rescues_clean_nontile_pages_and_keeps_live_tile_and_struck_sync() {
    use super::super::lease::cooling_lease_v3;
    let now = 100u64;
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let banned = (77, 0);
    let struck = (77, 1);
    let tile = (77, 2);
    let clean: Vec<PageKey> = (3..8).map(|p| (77, p)).collect();
    reg.mark_host(banned);
    reg.insert_tile(struck, 0, &[va(struck)], false);
    reg.demote_page_cooldown(struck, now, 30, 3, false);
    reg.mark_cpu_struck(struck);
    reg.insert_tile(tile, 0, &[va(tile)], false);

    let mut keys = vec![banned, struck, tile];
    keys.extend_from_slice(&clean);
    let q = Quarantine { until: now + 192, base: now, keys, joined: Vec::new(), clean_until: Some(now + 24) };

    let mut before = Vec::new();
    cooling_lease_v3::counts(&mut before);
    let get = |v: &[(String, u64)], name: &str| v.iter().find(|(k, _)| k.ends_with(name)).map_or(0, |(_, x)| *x);

    record_with(&mut reg, &q, now, 64);
    // Match what `demote_mixed_range` does for live tiles.
    reg.demote_page_hold(tile, q.until).unwrap();

    let mut after = Vec::new();
    cooling_lease_v3::counts(&mut after);
    assert_eq!(get(&after, ".clean_pages_rescued") - get(&before, ".clean_pages_rescued"), 5);
    assert_eq!(
        get(&after, ".collateral_quarantines_avoided") - get(&before, ".collateral_quarantines_avoided"),
        5
    );
    assert_eq!(
        get(&after, ".clean_frames_rescued") - get(&before, ".clean_frames_rescued"),
        5 * (192 - 24)
    );

    // Banned page stays permanently host-resident and out of quarantine.
    assert!(reg.is_host(banned) && !reg.is_quarantined(banned, now));
    // Struck page retains full 192-frame quarantine and live strike.
    assert!(reg.is_quarantined(struck, now + 191) && !reg.is_quarantined(struck, now + 192));
    assert!(reg.is_struck_at(struck, now + 1));
    // Clean non-tile pages expire after 24 frames, NOT 192.
    assert!(clean.iter().all(|&k| reg.is_quarantined(k, now + 23) && !reg.is_quarantined(k, now + 24)));
    assert!(clean.iter().all(|&k| !reg.is_host_or_cooling(k, now + 24)));
    // Live tile's quarantine matches `host_cooldowns`, so `shorten_quarantine` frees it cleanly (no `Page::Held` desync).
    assert!(reg.shorten_quarantine(tile, 0, now + 5));
    assert!(!reg.is_host_or_cooling(tile, now + 5));
}

#[test]
fn v3_caps_collateral_other_and_permanent_holds_at_admit() {
    if !enabled() || !backoff::enabled() || !super::super::fast::fast_enabled() {
        return;
    }
    use super::super::lease::cooling_lease_v3;
    cooling_lease_v3::set_test_override(Some(true));
    crate::phys::pool_promote::cooling_slim_v2::set_test_override(Some(false));
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            cooling_lease_v3::set_test_override(None);
            crate::phys::pool_promote::cooling_slim_v2::set_test_override(None);
        }
    }
    let _g = Guard;

    let now = 5_000u64;
    // Collateral capped to 24 even with `cooling_slim_v2` OFF.
    let qc = admit(0x7cd1_0000_0000, 4 * P, Cause::Collateral(now + 600), Some(now + 600), now).unwrap();
    assert_eq!(qc.until, now + cooling_lease_v3::COLLATERAL_MAX_HOLD_FRAMES);
    assert_eq!(qc.clean_until, Some(now + cooling_lease_v3::COLLATERAL_MAX_HOLD_FRAMES));
    assert!(qc.base <= qc.until);

    // `Cause::Other` capped to 64 even across repeated relapses (never 19,200).
    let (os, ol) = (0x7cd2_0000_0000, 4 * P);
    let mut t = now;
    for _ in 0..8 {
        let qo = admit(os, ol, Cause::Other, None, t).unwrap();
        assert!(qo.until <= t + cooling_lease_v3::OTHER_MAX_HOLD_FRAMES, "got {}", qo.until - t);
        assert_eq!(qo.clean_until, Some(t + cooling_lease_v3::COLLATERAL_MAX_HOLD_FRAMES));
        assert!(TABLE.lock()[slot_of(view_hash(os, ol))].until <= t + cooling_lease_v3::OTHER_MAX_HOLD_FRAMES);
        t = qo.until + 1;
    }

    // `Cause::Permanent` capped to 192 (not 600..19,200), clean siblings capped to 24.
    let (ps, pl) = (0x7cd3_0000_0000, 4 * P);
    let qp = admit(ps, pl, Cause::Permanent, Some(now + 240), now).unwrap();
    assert!(qp.until <= now + cooling_lease_v3::PERMANENT_CLEAN_HOLD_FRAMES, "got {}", qp.until - now);
    assert_eq!(qp.clean_until, Some(now + cooling_lease_v3::COLLATERAL_MAX_HOLD_FRAMES));
    assert_eq!(TABLE.lock()[slot_of(view_hash(ps, pl))].until, qp.until);
}

#[test]
fn v3_model_keeps_thrashing_seam_banned_without_fault_spike() {
    super::super::lease::cooling_lease_v3::set_test_override(Some(true));
    let hot_v3 = model(Rule::Backoff, 10_000, 10);
    super::super::lease::cooling_lease_v3::set_test_override(Some(false));
    let hot_legacy = model(Rule::Backoff, 10_000, 10);
    super::super::lease::cooling_lease_v3::set_test_override(None);

    assert!(hot_v3.reg.is_host((1, 7)), "thrashing seam must still be banned under v3");
    assert!(hot_legacy.reg.is_host((1, 7)));
    assert!(
        hot_v3.fallbacks <= hot_legacy.fallbacks + 2,
        "v3 must not spike fallbacks: {} vs {}",
        hot_v3.fallbacks,
        hot_legacy.fallbacks
    );
}
