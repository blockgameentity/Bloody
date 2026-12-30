use super::*;

const KEY: PageKey = (9, 4);
const VA: u64 = 0x40_0000;

fn tile(reg: &mut TileRegistry<u32>, now: u64) -> u64 {
    assert!(!reg.is_host_or_cooling(KEY, now), "promotable at {now}");
    reg.has_expired_cooldown(now);
    reg.insert_tile(KEY, 0, &[VA], false);
    now
}

fn free_at(reg: &TileRegistry<u32>) -> Option<u64> {
    (!reg.is_host(KEY)).then(|| reg.cooldown_until(KEY).unwrap())
}

#[test]
fn a_first_hold_is_short_and_only_a_relapse_doubles_it() {
    let first = next(None, 1000, 60, 19_200);
    assert_eq!(first, Episode { last: 1000, until: 1072, repeats: 0 }, "1060 up to the fine grid");
    assert_eq!(next_on(false, None, 1000, 60, 19_200).until, 1088, "VICTORY_COOLING_FINE_GRID=0: the 64-frame grid");
    assert_eq!(next(Some(first), 1050, 60, 19_200), first, "inside the hold: the same episode");
    let mut e = first;
    let mut holds = Vec::new();
    for _ in 0..12 {
        e = next(Some(e), e.until + 5, 60, 19_200);
        assert_eq!(e.until % if e.until - e.last < FINE_BELOW { FINE_GRID_FRAMES } else { GRID_FRAMES }, 0);
        holds.push(e.until - e.last);
    }
    assert!(holds.windows(2).all(|w| w[0] <= w[1] + GRID_FRAMES), "{holds:?}");
    assert!((120..120 + GRID_FRAMES).contains(&holds[0]) && (240..240 + GRID_FRAMES).contains(&holds[1]), "{holds:?}");
    let top = 60 << MAX_SHIFT;
    assert!((top..top + GRID_FRAMES).contains(holds.last().unwrap()), "{holds:?}");
}

#[test]
fn health_keeps_and_then_ends_a_history() {
    let e = Episode { last: 0, until: 1000, repeats: 3 };
    assert_eq!(next(Some(e), 1000 + 999, 60, 19_200).repeats, 4, "well for less than it was held");
    assert_eq!(next(Some(e), 1000 + 1000, 60, 19_200).repeats, 3);
    assert_eq!(next(Some(e), 1000 + 4000, 60, 19_200).repeats, 0);
    // A short hold still asks for RELAPSE frames of health.
    let short = Episode { last: 0, until: 64, repeats: 0 };
    assert_eq!(next(Some(short), 64 + RELAPSE - 1, 60, 19_200).repeats, 1);
    assert_eq!(next(Some(short), 64 + RELAPSE, 60, 19_200).repeats, 0);
}

#[test]
fn the_cap_the_floor_and_the_end_of_time() {
    let e = Episode { last: 0, until: 100, repeats: u32::MAX };
    assert!(next(Some(e), 101, 600, 1200).until <= 101 + 1200 + GRID_FRAMES);
    assert!(next(None, 5, 600, 10).until >= 605, "a cap below the first hold is lifted to it");
    assert_eq!(next(Some(e), u64::MAX - 5, 600, 1200).until, u64::MAX);
    // Only remembered, never held (`REPEAT_ONLY`): health counts from when it was seen.
    let seen = Episode { last: 5000, until: 0, repeats: 0 };
    assert_eq!(next(Some(seen), 5010, 60, 1200).repeats, 1);
}

#[test]
fn a_page_written_every_frame_is_banned_and_one_touched_now_and_then_is_not() {
    // Every frame: every touch comes at age 1; the short probation, the long one, the ban. `0` = the long one, the ban.
    for (first, holds) in [(Some(FIRST_PROBATION), &[FIRST_PROBATION, PROBATION][..]), (None, &[PROBATION][..])] {
        let mut reg = TileRegistry::default();
        let mut now = 100;
        for &hold in holds {
            let born = tile(&mut reg, now);
            cpu_touch_with(&mut reg, KEY, born, born + 1, true, (30, 3), first).unwrap();
            now = free_at(&reg).expect("not banned yet");
            assert_eq!(now, born + 1 + hold);
        }
        let born = tile(&mut reg, now);
        cpu_touch_with(&mut reg, KEY, born, born + 1, true, (30, 3), first).unwrap();
        assert_eq!(free_at(&reg), None, "banned");
    }
    // Every 1000 frames, for 20,000 frames: never out for longer than a first strike.
    let mut reg = TileRegistry::default();
    let mut born = tile(&mut reg, 100);
    for touch in 1..=20 {
        let now = 100 + touch * 1000;
        cpu_touch(&mut reg, KEY, born, now, false, (30, 3)).unwrap();
        let free = free_at(&reg).unwrap_or_else(|| panic!("banned at touch {touch}"));
        assert!(free <= now + 60, "touch {touch}: {}", free - now);
        born = tile(&mut reg, free);
    }
    // Every 100 frames: banned at the fourth touch, as before.
    let mut reg = TileRegistry::default();
    let mut now = 100;
    let mut touches = 0;
    while !reg.is_host(KEY) {
        let born = tile(&mut reg, now);
        cpu_touch(&mut reg, KEY, born, born + 100, false, (30, 3)).unwrap();
        touches += 1;
        now = free_at(&reg).unwrap_or(0);
    }
    assert_eq!(touches, 4);
}

#[test]
fn no_strikes_allowed_still_bans_at_once() {
    let mut reg = TileRegistry::default();
    let born = tile(&mut reg, 10);
    cpu_touch(&mut reg, KEY, born, 11, true, (30, 0)).unwrap();
    assert!(reg.is_host(KEY));
}

#[test]
fn an_importer_never_bans_and_its_strikes_are_not_the_cpus() {
    let mut reg = TileRegistry::default();
    let mut now = 100;
    let mut longest = 0;
    for _ in 0..12 {
        let born = tile(&mut reg, now);
        importer(&mut reg, KEY, born, born + 1).unwrap();
        let free = free_at(&reg).expect("never a ban");
        longest = longest.max(free - (born + 1));
        now = free;
    }
    assert_eq!(longest, 30 << SOFT_SHIFT);
    // The CPU's first touch after all of that is a first strike.
    let born = tile(&mut reg, now);
    cpu_touch(&mut reg, KEY, born, born + 50, false, (30, 3)).unwrap();
    assert_eq!(free_at(&reg), Some(born + 50 + 30));
}

#[test]
fn the_probation_switch() {
    assert_eq!(first_probation_for(None), Some(FIRST_PROBATION));
    assert_eq!(first_probation_for(Some("0")), None, "the rollback");
    assert_eq!(first_probation_for(Some("600")), None, "no shorter than the long one: one step");
    assert_eq!(first_probation_for(Some(" 240 ")), Some(240));
    assert_eq!(first_probation_for(Some("junk")), Some(FIRST_PROBATION));
}

/// One page the CPU writes every frame until `writes_end`, promoted whenever it may be, over `frames` frames:
/// `(frames off the tiles, demotions, banned)`.
fn life_of_a_page(first: Option<u64>, writes_end: u64, frames: u64) -> (u64, u32, bool) {
    let mut reg = TileRegistry::default();
    let (mut born, mut off, mut demotions) = (None, 0, 0);
    for now in 1..=frames {
        if born.is_none() && !reg.is_host_or_cooling(KEY, now) {
            born = Some(tile(&mut reg, now));
        } else if let Some(b) = born.filter(|_| now < writes_end) {
            cpu_touch_with(&mut reg, KEY, b, now, true, (30, 3), first).unwrap();
            demotions += 1;
            born = None;
        }
        off += u64::from(born.is_none());
    }
    (off, demotions, reg.is_host(KEY))
}

#[test]
fn a_page_written_once_is_back_five_times_sooner_and_a_hot_one_costs_one_demotion_more() {
    let (old, new) = (None, Some(FIRST_PROBATION));
    // An initialisation that ends right after the promotion.
    assert_eq!(life_of_a_page(old, 3, 2000), (PROBATION, 1, false));
    assert_eq!(life_of_a_page(new, 3, 2000), (FIRST_PROBATION, 1, false));
    // One that ends between the two steps is worse off: the short probation is spent for nothing.
    let (off_old, off_new) = (life_of_a_page(old, 300, 2000), life_of_a_page(new, 300, 2000));
    assert_eq!((off_old.0, off_old.1), (PROBATION, 1));
    assert!(off_new.0 > off_old.0 && off_new.0 <= FIRST_PROBATION + PROBATION + 1 && off_new.1 == 2, "{off_new:?}");
    // A page written for good ends banned either way.
    let (hot_old, hot_new) = (life_of_a_page(old, u64::MAX, 5000), life_of_a_page(new, u64::MAX, 5000));
    assert!(hot_old.2 && hot_new.2);
    assert_eq!(hot_new.1, hot_old.1 + 1, "{hot_old:?} {hot_new:?}");
}

/// A view that is mixed again `after` frames after each hold ends, for `frames` frames: `(frames held, holds)`. `after == None`: it is
/// mixed once and never again. Every hold is one demotion and one promotion, so `holds` is the churn.
fn life_of_a_view(fine: bool, start: u64, after: Option<u64>, frames: u64) -> (u64, u32) {
    let (mut now, mut last, mut held, mut holds) = (start, None, 0, 0);
    while now < start + frames {
        let e = next_on(fine, last, now, 60, 19_200);
        held += e.until.min(start + frames) - now;
        holds += 1;
        last = Some(e);
        let Some(after) = after else { break };
        now = e.until + after;
    }
    (held, holds)
}

#[test]
fn a_view_mixed_once_is_back_sooner_on_the_fine_grid() {
    let (mut coarse, mut fine, mut worst) = (0, 0, (0, 0));
    for start in 1000..1064 {
        let (c, f) = (life_of_a_view(false, start, None, 10_000).0, life_of_a_view(true, start, None, 10_000).0);
        assert!(f <= c && f >= 60, "start {start}: {f} {c}");
        (coarse, fine) = (coarse + c, fine + f);
        worst = (worst.0.max(c), worst.1.max(f));
    }
    assert_eq!(worst, (123, 75));
    assert!(fine * 4 < coarse * 3, "{fine} {coarse}");
}

#[test]
fn a_thrashing_view_is_held_no_more_often_on_the_fine_grid() {
    // Mixed again at once, a few frames after, and just inside the relapse window.
    for after in [1, 15, RELAPSE - 1] {
        for start in [1000, 1001, 1031, 1063] {
            for frames in [1_000, 10_000, 100_000] {
                let (coarse, fine) = (life_of_a_view(false, start, Some(after), frames), life_of_a_view(true, start, Some(after), frames));
                assert!(fine.1 <= coarse.1 + 1, "after {after} start {start} frames {frames}: {fine:?} {coarse:?}");
            }
        }
    }
    // What counts as health has its floor at RELAPSE, whatever grid the hold ended on.
    let first = next_on(true, None, 1000, 60, 19_200);
    assert_eq!(next_on(true, Some(first), first.until + RELAPSE - 1, 60, 19_200).repeats, 1);
    assert_eq!(next_on(true, Some(first), first.until + RELAPSE, 60, 19_200).repeats, 0);
}

#[test]
fn v3_resets_backoff_promptly_after_clean_expiry_but_escalates_on_relapse() {
    // Short hold (60 frames -> until = 1072, hold_len = 72).
    let first = next_on_v3(true, true, None, 1000, 60, 19_200);
    assert_eq!(first, Episode { last: 1000, until: 1072, repeats: 0 });
    // Immediate relapse inside 72-frame clean window escalates backoff.
    let relapsed = next_on_v3(true, true, Some(first), first.until + 10, 60, 19_200);
    assert_eq!(relapsed.repeats, 1);
    let relapsed2 = next_on_v3(true, true, Some(relapsed), relapsed.until + 10, 60, 19_200);
    assert_eq!(relapsed2.repeats, 2);
    // Clean expiry surviving 72 frames resets promptly to 0 under v3 (legacy still escalates!).
    assert_eq!(next_on_v3(true, true, Some(first), first.until + 72, 60, 19_200).repeats, 0);
    assert_eq!(next_on_v3(true, false, Some(first), first.until + 72, 60, 19_200).repeats, 1);

    // Long hold (600 frames): reset window clamped to BACKOFF_RESET_MAX_FRAMES (240).
    let long = Episode { last: 100, until: 700, repeats: 4 };
    assert_eq!(next_on_v3(true, true, Some(long), 700 + 239, 60, 19_200).repeats, 5);
    assert_eq!(next_on_v3(true, true, Some(long), 700 + 240, 60, 19_200).repeats, 0);
    // Legacy still requires 600 * 4 = 2,400 quiet frames to reset.
    assert_eq!(next_on_v3(true, false, Some(long), 700 + 240, 60, 19_200).repeats, 5);
}
