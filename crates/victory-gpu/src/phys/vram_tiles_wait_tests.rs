use super::*;

const G: u64 = GRANULE;

fn va(i: u64) -> u64 {
    0x7000_0000_0000 + i * G
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn modes_parse() {
    assert_eq!(mode_for(None), Mode::Bound);
    assert_eq!(mode_for(Some("1")), Mode::Bound);
    assert_eq!(mode_for(Some("0")), Mode::Off);
    assert_eq!(mode_for(Some("2")), Mode::Ledger);
    assert_eq!(mode_for(Some("check")), Mode::Check);
}

#[test]
fn writes_merge_and_hit_by_granule() {
    let w = Writes::of(vec![(va(4), G), (va(1) + 10, 20), (va(5), 8), (va(1), 0)]);
    assert_eq!(w, Writes::Ranges(vec![(va(1) + 10, 20), (va(4), G + 8)]));
    assert!(w.hits(va(1)) && w.hits(va(4)) && w.hits(va(5)));
    assert!(!w.hits(va(0)) && !w.hits(va(2)) && !w.hits(va(3)) && !w.hits(va(6)));
    // A range ending exactly at the granule's start does not touch it.
    assert!(!Writes::of(vec![(va(2) - 16, 16)]).hits(va(2)));
    assert!(Writes::of(vec![(va(2) - 16, 17)]).hits(va(2)));
    assert!(Writes::Opaque.hits(va(9)));
}

#[test]
fn views_merge_and_overflow_to_everything() {
    let mut l = Ledger::default();
    l.note_view(va(2), G);
    l.note_view(va(4), 2 * G);
    l.note_view(va(3), G); // bridges the two
    assert_eq!(l.views.len(), 1);
    assert!(l.viewed(va(2)) && l.viewed(va(5)));
    assert!(!l.viewed(va(1)) && !l.viewed(va(6)));
    for i in 0..(VIEWS_MOST as u64 + 2) {
        l.note_view(va(100) + i * 3 * G, 1);
    }
    assert!(l.viewed(va(0)), "past the cap every tile counts as viewed");
}

#[test]
fn a_lane_with_nothing_issued_since_born_is_not_waited_for() {
    let l = Ledger::default();
    // Compute had 7 issued at the tile's making and still 7: nothing can name the tile there.
    let t = l.target(false, [10, 7], &[va(0)], [14, 7], [3, 2]);
    assert_eq!(t.lanes, [14, 0]);
    assert!(!t.tracked);
    let t = l.target(false, [14, 7], &[va(0)], [14, 7], [3, 2]);
    assert_eq!(t.lanes, [0, 0]);
}

#[test]
fn declared_writers_cut_the_wait_and_opaque_ones_do_not() {
    let mut l = Ledger::default();
    l.on_issued(0, 11, Writes::of(vec![(va(1), 64)]));
    l.on_issued(0, 12, Writes::of(vec![(va(2), 64)]));
    l.on_issued(1, 5, Writes::of(vec![(va(1), 64)]));
    l.on_issued(0, 13, Writes::of(vec![(va(3), 64)]));
    let issued = [13, 5];
    let t = l.target(true, [0, 0], &[va(1)], issued, [0, 0]);
    assert_eq!((t.lanes, t.tracked), ([11, 5], true));
    // Completed work needs no wait.
    let t = l.target(true, [0, 0], &[va(1)], issued, [11, 5]);
    assert_eq!(t.lanes, [0, 0]);
    // Born after the writer: it cannot have written this tile's VRAM.
    let t = l.target(true, [11, 0], &[va(1)], issued, [0, 0]);
    assert_eq!(t.lanes, [0, 5]);
    // A submission with no declaration may have written anything.
    l.on_issued(1, 6, Writes::Opaque);
    let t = l.target(true, [0, 0], &[va(1)], [13, 6], [0, 0]);
    assert_eq!(t.lanes, [11, 6]);
    // A UAV view over the tile: only the born bound is known.
    l.note_view(va(1), 1);
    let t = l.target(true, [0, 0], &[va(1)], [13, 6], [0, 0]);
    assert_eq!((t.lanes, t.tracked), ([13, 6], false));
    // A tile with several aliases waits for the writers of any of them.
    let t = l.target(true, [0, 0], &[va(2), va(3)], [13, 6], [0, 0]);
    assert_eq!(t.lanes[0], 13);
}

#[test]
fn prune_forgets_finished_submissions_only() {
    let mut l = Ledger::default();
    l.on_issued(0, 1, Writes::Opaque);
    l.on_issued(0, 2, Writes::Opaque);
    l.on_issued(1, 1, Writes::Opaque);
    l.prune([1, 0]);
    assert_eq!(l.batches.len(), 2);
    l.prune([2, 1]);
    assert!(l.batches.is_empty());
}

/// Random issue / complete / make / view / read sequences against a model that keeps the true
/// writers of every tile: the planned wait is never earlier than the last true writer still in flight
/// and never later than the full wait.
#[test]
fn the_exact_wait_is_never_early_and_never_late() {
    const TILES: usize = 12;
    for seed in 1..=300u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut led = Ledger::default();
        let (mut issued, mut completed) = ([0u64; 2], [0u64; 2]);
        // Per tile: born, and every (lane, value, declared) submission that truly wrote it.
        let mut born = [[0u64; 2]; TILES];
        let mut truth: Vec<Vec<(usize, u64, bool)>> = vec![Vec::new(); TILES];
        let mut viewed = [false; TILES];
        for _ in 0..400 {
            match rng.below(10) {
                0..=4 => {
                    let lane = rng.below(2) as usize;
                    issued[lane] += 1 + rng.below(2);
                    let value = issued[lane];
                    let opaque = rng.below(8) == 0;
                    let mut ranges = Vec::new();
                    for t in 0..TILES {
                        if rng.below(4) == 0 {
                            let off = rng.below(G);
                            ranges.push((va(t as u64) + off, 1 + rng.below(G - off)));
                            truth[t].push((lane, value, true));
                        } else if opaque && rng.below(3) == 0 {
                            // Undeclared in truth, covered by the opaque marker.
                            truth[t].push((lane, value, false));
                        }
                    }
                    led.on_issued(lane, value, if opaque { Writes::Opaque } else { Writes::of(ranges) });
                }
                5 | 6 => {
                    let lane = rng.below(2) as usize;
                    completed[lane] = (completed[lane] + rng.below(4)).min(issued[lane]);
                    led.prune(completed);
                }
                7 => {
                    let t = rng.below(TILES as u64) as usize;
                    born[t] = issued;
                    truth[t].clear();
                }
                8 => {
                    // A view is persistent: every tile it overlaps is viewed for good.
                    let start = va(rng.below(TILES as u64)) + rng.below(G);
                    let len = 1 + rng.below(2 * G);
                    led.note_view(start, len);
                    for (t, v) in viewed.iter_mut().enumerate() {
                        *v |= start < va(t as u64) + G && start + len > va(t as u64);
                    }
                }
                _ => {
                    let t = rng.below(TILES as u64) as usize;
                    for ledger in [false, true] {
                        let tg = led.target(ledger, born[t], &[va(t as u64)], issued, completed);
                        for l in 0..2 {
                            assert!(tg.lanes[l] <= issued[l], "never later than the full wait");
                            // Bound mode (and a viewed tile): any submission after born may name the
                            // tile. Ledger mode: every true writer after born must be covered.
                            let last = if ledger && !viewed[t] {
                                truth[t].iter().filter(|w| w.0 == l && w.1 > born[t][l]).map(|w| w.1).max()
                            } else {
                                (issued[l] > born[t][l]).then_some(issued[l])
                            };
                            if let Some(last) = last
                                && last > completed[l]
                            {
                                assert!(
                                    tg.lanes[l] >= last,
                                    "seed {seed} ledger={ledger} lane {l}: wait {} misses writer {last} (completed {})",
                                    tg.lanes[l],
                                    completed[l]
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn the_plan_takes_the_newest_of_every_tile() {
    let a = [va(1)];
    let b = [va(2)];
    let tiles = [Tile { born: [0, 0], vas: &a }, Tile { born: [9, 9], vas: &b }];
    let (lanes, tracked) = plan(&tiles, [10, 9], [0, 0], Mode::Bound);
    assert_eq!(lanes, [10, 9]);
    assert!(!tracked);
    let tiles = [Tile { born: [10, 9], vas: &a }, Tile { born: [10, 9], vas: &b }];
    assert_eq!(plan(&tiles, [10, 9], [0, 0], Mode::Bound).0, [0, 0]);
}

#[test]
fn fault_fast_v2_switch_parsing_and_mode_selection() {
    assert!(!parse_switch(None));
    assert!(!parse_switch(Some("0")));
    assert!(!parse_switch(Some("off")));
    assert!(!parse_switch(Some("false")));
    assert!(parse_switch(Some("1")));
    assert!(parse_switch(Some(" ON ")));
    assert!(parse_switch(Some("True")));

    assert_eq!(mode_for_with(None, false), Mode::Bound);
    assert_eq!(mode_for_with(None, true), Mode::Ledger);
    assert_eq!(mode_for_with(Some("1"), true), Mode::Ledger);
    assert_eq!(mode_for_with(Some("0"), true), Mode::Off);
    assert_eq!(mode_for_with(Some("check"), true), Mode::Check);
    assert_eq!(mode_for_with(Some("2"), false), Mode::Ledger);
}

#[test]
fn fault_fast_v2_completed_written_tile_skips_wait_and_only_waits_for_own_writer() {
    let mut l = Ledger::default();
    // Writer 11 on gfx wrote va(1); writer 12 on gfx wrote va(2); writer 13 on gfx wrote va(3).
    l.on_issued(0, 11, Writes::of(vec![(va(1), 64)]));
    l.on_issued(0, 12, Writes::of(vec![(va(2), 64)]));
    l.on_issued(0, 13, Writes::of(vec![(va(3), 64)]));
    let issued = [13, 0];

    // (b) GPU-written tile with completed >= last_write_fence (11) skips GPU wait (0),
    // even while unrelated later submissions 12 and 13 are still in flight.
    let tg = l.target_with_clamp(true, true, [0, 0], &[va(1)], issued, [11, 0]);
    assert_eq!(tg.lanes, [0, 0]);
    assert!(tg.tracked);

    // (c) GPU-written tile with completed < last_write_fence waits ONLY for 11, never 12 or 13.
    let tg = l.target_with_clamp(true, true, [0, 0], &[va(1)], issued, [10, 0]);
    assert_eq!(tg.lanes, [11, 0]);
    assert!(tg.tracked);

    // Bound mode with clamp_done also zeroes completed targets.
    let tg = l.target_with_clamp(false, true, [0, 0], &[va(1)], [13, 4], [13, 4]);
    assert_eq!(tg.lanes, [0, 0]);
    assert!(!tg.tracked);
    let tg = l.target_with_clamp(false, true, [0, 0], &[va(1)], [13, 4], [13, 3]);
    assert_eq!(tg.lanes, [0, 4]);
}

#[test]
fn fault_fast_v2_written_since_proves_unrelated_submissions_not_stale() {
    let mut l = Ledger::default();
    l.on_issued(0, 11, Writes::of(vec![(va(2), 64)]));
    // Only va(2) was written after since_issued=[10, 0], and completed=[10, 0] (no pruning past 10).
    assert!(!l.written_since(&[va(1)], [10, 0], [10, 0]));
    assert!(l.written_since(&[va(2)], [10, 0], [10, 0]));
    // If completed > since_issued, a post-since_issued writer might have been pruned: conservative true.
    assert!(l.written_since(&[va(1)], [10, 0], [11, 0]));
    // Viewed tile conservatively returns true.
    l.note_view(va(1), 16);
    assert!(l.written_since(&[va(1)], [10, 0], [10, 0]));
}

#[test]
fn ledger_written_since_survives_prune_of_unrelated_batches() {
    let mut l = Ledger::default();
    l.on_issued(0, 11, Writes::of(vec![(va(2), 64)]));
    l.on_issued(1, 5, Writes::of(vec![(va(3), 128)]));
    l.prune([11, 5]);
    // Both post-anchor batches completed and were pruned, yet neither wrote va(1).
    assert!(!l.written_since(&[va(1)], [10, 4], [11, 5]));
    // Tiles that were written by the pruned batches stay conservatively true.
    assert!(l.written_since(&[va(2)], [10, 4], [11, 5]));
    assert!(l.written_since(&[va(3)], [10, 4], [11, 5]));
    // An opaque pruned batch still forces true for anything before it.
    l.on_issued(0, 12, Writes::Opaque);
    l.prune([12, 5]);
    assert!(l.written_since(&[va(1)], [10, 4], [12, 5]));
    assert!(!l.written_since(&[va(1)], [12, 5], [12, 5]));
}

#[test]
fn sub_granule_views_in_same_page_coalesce_to_one_entry() {
    let mut l = Ledger::default();
    for off in (0..GRANULE).step_by(256) {
        l.note_view(va(7) + off, 16);
    }
    assert_eq!(l.views.len(), 1);
    assert!(l.viewed(va(7)));
    assert!(!l.viewed(va(6)) && !l.viewed(va(8)));
}
