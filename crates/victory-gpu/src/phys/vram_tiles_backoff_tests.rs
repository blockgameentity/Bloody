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
    assert_eq!(first, Episode { last: 1000, until: 1088, repeats: 0 }, "1060 up to the grid");
    assert_eq!(next(Some(first), 1050, 60, 19_200), first, "inside the hold: the same episode");
    let mut e = first;
    let mut holds = Vec::new();
    for _ in 0..12 {
        e = next(Some(e), e.until + 5, 60, 19_200);
        assert_eq!(e.until % GRID_FRAMES, 0);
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
    // Every frame: the first touch comes at age 1, a probation; the second is the ban.
    let mut reg = TileRegistry::default();
    let born = tile(&mut reg, 100);
    cpu_touch(&mut reg, KEY, born, born + 1, true, (30, 3)).unwrap();
    let free = free_at(&reg).expect("not banned at the first touch");
    assert_eq!(free, born + 1 + PROBATION);
    let born = tile(&mut reg, free);
    cpu_touch(&mut reg, KEY, born, born + 1, true, (30, 3)).unwrap();
    assert_eq!(free_at(&reg), None, "banned at the second");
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
