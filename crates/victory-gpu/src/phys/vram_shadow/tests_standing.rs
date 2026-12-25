use super::*;

/// The arena view of w238 and w239 and one of the ranges shadowed inside it.
const ARENA: (u64, u64) = (0xf520_0000, 182_452_224);
const INSIDE: (u64, u64) = (0xf7c1_1300, 512 << 10);

fn plan((start, len): (u64, u64)) -> Plan {
    Plan::of(start, len, 256 << 10, 64 << 20, 4).unwrap()
}

#[test]
fn a_view_blocks_exactly_the_shadows_it_would_straddle() {
    let mut s = Standing::new();
    assert!(!s.blocks(&plan(INSIDE), 0));
    assert!(s.note(ARENA.0, ARENA.1, &plan(INSIDE), 0));
    assert!(s.blocks(&plan(INSIDE), 1));
    // The next range of the arena is another address: a ban of the range would have missed it.
    assert!(s.blocks(&plan((0xfae6_b9f0, 1 << 20)), 1));
    // Off the arena nothing is refused (GatherCopy's 6 MiB UAV).
    assert!(!s.blocks(&plan((0x73_760b_df00, 6 << 20)), 1));
    // A shadow that holds the view whole serves it: `Inside`, no straddle.
    let mut t = Standing::new();
    let (a, b) = (plan((0x7000_0000, 1 << 20)), plan((0x7000_0000, 8 << 20)));
    assert!(t.note(0x700f_0000, 0x2_0000, &a, 0));
    assert!(t.blocks(&a, 1) && !t.blocks(&b, 1));
}

#[test]
fn the_other_threads_of_one_event_are_not_further_strikes() {
    let mut s = Standing::new();
    let p = plan(INSIDE);
    assert!(s.note(ARENA.0, ARENA.1, &p, 100));
    for t in 100..140 {
        assert!(!s.note(ARENA.0, ARENA.1, &p, t));
    }
    assert!(!s.blocks(&p, 100 + 16_000), "an arena's first event: 16 s");
    assert!(s.note(ARENA.0, ARENA.1, &p, 100 + 16_000));
    assert!(s.blocks(&p, 100 + 16_000 + 63_999) && !s.blocks(&p, 100 + 16_000 + 64_000));
}

#[test]
fn a_neighbour_that_touches_an_edge_starts_short_and_nothing_is_for_the_run() {
    let mut s = Standing::new();
    let p = plan((0x7000_8000, 1 << 20));
    let mut now = 0;
    let mut holds = Vec::new();
    for _ in 0..6 {
        assert!(s.note(0x7000_0000, 0x1_0000, &p, now));
        let mut w = 0;
        while s.blocks(&p, now + w) {
            w += 1000;
        }
        holds.push(w);
        now += w;
    }
    assert_eq!(holds, [4_000, 16_000, 64_000, 256_000, 256_000, 256_000]);
}

#[test]
fn the_book_is_bounded_and_drops_the_view_that_ends_first() {
    let mut s = Standing::new();
    let p = plan(INSIDE);
    s.note(ARENA.0, ARENA.1, &p, 0);
    for i in 0..3 * KEEP as u64 {
        s.note(0x9000_0000 + i * 0x10_0000, 0x1000, &plan((0x9000_0800 + i * 0x10_0000, 512 << 10)), 1);
    }
    assert!(s.views.len() <= KEEP);
    assert!(s.blocks(&p, 2), "the arena's time ends last");
}

/// 120 s of w239's arena: a range in it is ripe [`RIPE_MS`] after the last shadow went, the job threads resolve the arena view every frame.
/// Answers the shadows sent home on a job thread.
fn trips_home(on: bool) -> u32 {
    const RIPE_MS: u64 = 1_500;
    let mut s = Standing::new();
    let (mut trips, mut ripe) = (0, 0);
    for now in (0..120_000).step_by(66) {
        let p = plan((INSIDE.0 + (now / 66 % 16) * 0x80, INSIDE.1));
        if now < ripe || on && s.blocks(&p, now) {
            continue;
        }
        // Made; the next frame's arena view straddles it.
        s.note(ARENA.0, ARENA.1, &p, now);
        trips += 1;
        ripe = now + RIPE_MS;
    }
    trips
}

#[test]
fn the_arena_sends_a_shadow_home_three_times_in_two_minutes_not_every_two_seconds() {
    let (old, new) = (trips_home(false), trips_home(true));
    assert!(old >= 70, "{old}");
    assert_eq!(new, 3, "at 0, 16 and 80 s");
}

#[test]
fn an_arena_keeps_small_shadows_out_for_good_and_a_page_view_does_not() {
    let small = |start| Plan::small(start, 32, 4, 1024).unwrap();
    let mut s = Standing::new();
    assert!(!s.blocks(&small(0xf7cf_7680), 0));
    assert!(s.note(ARENA.0, ARENA.1, &small(0xf7cf_7680), 0));
    // Another address of the arena, long after the time of a large shadow ran out.
    assert!(s.blocks(&small(0xf7cf_a280), 10_000_000));
    assert!(!s.blocks(&plan(INSIDE), 10_000_000));
    assert!(!s.blocks(&small(0x73_40e4_ff34), 1));
    // A 64 KiB view of a constants page: its time only.
    let mut t = Standing::new();
    assert!(t.note(0x7000_0000, 0x1_0000, &small(0x7000_0100), 0));
    assert!(t.blocks(&small(0x7000_0200), 1) && !t.blocks(&small(0x7000_0200), 16_001));
}
