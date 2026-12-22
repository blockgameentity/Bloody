use super::*;
use victory_devmem::vram_tiles::TileRegistry;

const P: u64 = GRANULE;
const BASE: u64 = 1200;
/// The shipped default (`VICTORY_MIXED_QUARANTINE_FRAMES`), used by the model.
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
    let q = Quarantine { until: 500, base: 0, keys: Vec::new() };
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

/// What one run of the model saw.
struct Out {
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
fn model(quarantine: bool, frames: u64, write_period: u64) -> Out {
    let mut reg: TileRegistry<u32> = TileRegistry::default();
    let v: Vec<PageKey> = (0..8).map(|p| (1, p)).collect();
    let u: Vec<PageKey> = (0..8).map(|p| (2, p)).collect();
    let seam = (1, 7);
    let (mut fallbacks, mut promoted, mut withheld, mut peak) = (0, 0, 0, 0);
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
        }
        if now % write_period == 0 && reg.get(seam).is_some() {
            reg.demote_page_cooldown(seam, now, 30, 3, false);
        }
        let live: Vec<PageKey> = v.iter().copied().filter(|&k| reg.get(k).is_some()).collect();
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
        if quarantine {
            let (end, repeats) = plan(last, now, DEFAULT_BASE, MAX);
            let end = end.max(cause.unwrap_or(0));
            reg.quarantine_pages(&v, end, cause.unwrap_or(now), now, 64);
            last = Some(Seen { hash: 1, last: now, repeats, until: end });
            until = Some(end);
        }
        for k in live {
            if let Some(u) = until {
                reg.demote_page_hold(k, u);
            }
        }
        peak = peak.max(reg.quarantine_len());
    }
    Out { fallbacks, promoted, withheld, peak_quarantined: peak, reg }
}

#[test]
fn the_quarantine_cuts_the_fallbacks_of_a_view_whose_seam_the_cpu_keeps_writing() {
    let (off, on) = (model(false, 30_000, 900), model(true, 30_000, 900));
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
    let o = model(true, 5000, u64::MAX);
    assert_eq!((o.fallbacks, o.peak_quarantined, o.withheld), (0, 0, 0));
    assert_eq!(o.promoted, 16);
    assert_eq!(o.reg.quarantine_len(), 0);
    // With the writer, only V's pages are ever in the book: U, which shares no page with V, is promoted once and never held.
    let w = model(true, 30_000, 900);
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
        let (off, on) = (model(false, 60_000, period), model(true, 60_000, period));
        eprintln!("model, 60k frames, a seam write every {period}: fallbacks {} -> {}, promoted {} -> {}, withheld {}", off.fallbacks, on.fallbacks, off.promoted, on.promoted, on.withheld);
        assert!(on.fallbacks <= off.fallbacks && on.promoted <= off.promoted, "period {period}");
    }
}

#[test]
fn repeat_only_remembers_the_first_fallback_and_holds_from_the_second() {
    let mut slot = Seen { hash: 0, last: 0, repeats: 0, until: 0 };
    assert_eq!(book(&mut slot, 7, 100, 600, 19_200, None, true), (None, None));
    assert_eq!((slot.hash, slot.last, slot.until), (7, 100, 0), "remembered, nothing held");
    let (prev, until) = book(&mut slot, 7, 400, 600, 19_200, None, true);
    assert_eq!(prev.map(|p| p.last), Some(100));
    assert!(until.is_some_and(|u| u >= 400 + 1200), "a repeat is held, doubled: {until:?}");
    // Another view in the slot is a first sighting again (a collision forgets: the old behaviour for it, never a longer hold).
    assert_eq!(book(&mut slot, 9, 500, 600, 19_200, None, true), (None, None));
    // Without the switch the first fallback is held, as before, and never shorter than its cause.
    let (prev, until) = book(&mut slot, 11, 100, 600, 19_200, Some(5000), false);
    assert_eq!((prev, until), (None, Some(5000)));
}
