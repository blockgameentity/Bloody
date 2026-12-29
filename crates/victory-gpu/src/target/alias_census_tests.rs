use super::*;

const ALL: [u32; 6] = [u32::MAX, 0, 0, 0, 0, 0];
const MIB: u64 = 1 << 20;

fn row(key: u64, pages: std::ops::Range<u64>, last_use: u64) -> Row {
    Row {
        key,
        start: key << 24,
        pages: pages.map(|p| (7, p * PAGE)).collect(),
        alloc: 2 * MIB,
        texels: MIB,
        last_use,
        ..Row::default()
    }
}

#[test]
fn only_whole_barriers_from_or_to_undefined_are_signals() {
    // The two forms w352's log shows for its 2560x1440 depth target.
    assert_eq!(signal_of(UNDEFINED, 3, ALL), Some(Signal::On));
    assert_eq!(signal_of(6, UNDEFINED, ALL), Some(Signal::Off));
    assert_eq!(signal_of(4, 6, ALL), None);
    assert_eq!(signal_of(UNDEFINED, UNDEFINED, ALL), None);
    // One subresource, or a range of mips: the rest of the texture keeps its contents.
    assert_eq!(signal_of(6, UNDEFINED, [0; 6]), None);
    assert_eq!(signal_of(6, UNDEFINED, [0, 1, 0, 1, 0, 1]), None);
}

#[test]
fn pages_of_two_images_are_counted_once_in_the_union() {
    let rows = [row(1, 0..4, 1000), row(2, 2..6, 1000), row(3, 10..12, 1000), Row { alloc: MIB, last_use: 1000, ..Row::default() }];
    let (s, shared) = summarize(&rows, 1000);
    assert_eq!(shared, [2, 2, 0, 0]);
    assert_eq!((s.shown_bytes, s.union_bytes), (10 * PAGE, 8 * PAGE));
    assert_eq!(s.shared, Tally { n: 2, bytes: 4 * MIB });
    assert_eq!(s.unknown, Tally { n: 1, bytes: MIB });
    assert_eq!((s.images, s.texel_bytes), (Tally { n: 4, bytes: 7 * MIB }, 3 * MIB));
    assert_eq!((s.same_start, s.idle), (Tally::default(), Tally::default()));
}

#[test]
fn the_same_page_offset_of_another_backing_is_not_shared() {
    let mut other = row(2, 0..4, 0);
    other.pages.iter_mut().for_each(|p| p.0 = 8);
    let (s, _) = summarize(&[row(1, 0..4, 0), other], 0);
    assert_eq!(s.shared, Tally::default());
    assert_eq!(s.union_bytes, 8 * PAGE);
}

#[test]
fn an_idle_image_is_covered_only_when_used_images_show_all_its_pages() {
    let now = 5000;
    // 1 is idle and covered by 2 and 3; 4 is idle with one page of its own; 5 shares only with 6, idle too.
    let rows = [
        row(1, 0..4, 10),
        row(2, 0..2, now),
        row(3, 2..4, now),
        row(4, 3..5, 10),
        row(5, 20..22, 10),
        row(6, 20..22, 10),
    ];
    let (s, _) = summarize(&rows, now);
    assert_eq!(s.idle.n, 4);
    assert_eq!(s.idle_covered, Tally { n: 1, bytes: 2 * MIB });
}

#[test]
fn two_images_at_one_address_are_told() {
    let mut b = row(2, 0..4, 0);
    b.start = 1 << 24;
    assert_eq!(summarize(&[row(1, 0..4, 0), b, row(3, 8..9, 0)], 0).0.same_start.n, 2);
}

#[test]
fn dead_needs_the_titles_word_time_and_no_use_since() {
    let mut s = Signals::default();
    s.note(Signal::On, 100);
    s.note(Signal::Off, 200);
    let with = |signals, last_use| Row { signals: Some(signals), last_use, ..Row::default() };
    assert!(with(s, 200).dead(200 + IDLE_FRAMES));
    assert!(!with(s, 200).dead(199 + IDLE_FRAMES), "too soon");
    assert!(!with(s, 201).dead(5000), "used by us after the title's word");
    s.note(Signal::On, 300);
    assert!(!with(s, 200).dead(5000), "begun again");
    assert!(!Row::default().dead(5000), "the title never said so");
    assert_eq!((s.ons, s.offs, s.last_on, s.last_off), (2, 1, 300, 200));
}

#[test]
fn every_line_of_the_table_has_the_columns_of_its_head() {
    let mut r = row(1, 0..4, 0);
    r.shape = "8x8\t1\t1\t28\t0x5\tR8\t0x1".into();
    let text = table(&[r], &[0], 0);
    let lines: Vec<_> = text.lines().skip(1).map(|l| l.split('\t').count()).collect();
    assert_eq!(lines, [22, 22]);
}

#[test]
fn reclaim_candidates_pick_only_dead_covered_or_stale_unshared_targets() {
    let now = 2000;
    let mut dead_sig = Signals::default();
    dead_sig.note(Signal::On, 100);
    dead_sig.note(Signal::Off, now - DEAD_COMPACT_FRAMES);

    let mut dead_row = row(1, 0..2, now - DEAD_COMPACT_FRAMES);
    dead_row.signals = Some(dead_sig);
    dead_row.alloc = 8 * MIB;

    // Shared image handle must never be reclaimed.
    let mut shared_dead = row(2, 2..4, now - DEAD_COMPACT_FRAMES);
    shared_dead.signals = Some(dead_sig);
    shared_dead.shared_image = true;
    shared_dead.alloc = 16 * MIB;

    // Used again after `last_off`: not dead.
    let mut revived = row(3, 4..6, now - 10);
    revived.signals = Some(dead_sig);

    // Idle and fully covered by active newer target `5` and `6`.
    let mut covered = row(4, 10..14, now - COVERED_COMPACT_FRAMES);
    covered.alloc = 4 * MIB;
    let active_a = row(5, 10..12, now - 5);
    let active_b = row(6, 12..14, now - 1);

    // Idle but only partially covered: keep.
    let partial = row(7, 13..16, now - COVERED_COMPACT_FRAMES);

    // Same start + identical pages as active newer row `9`: stale duplicate `8`.
    let mut dup_old = row(8, 20..22, now - DEAD_COMPACT_FRAMES);
    dup_old.start = 0x7000_0000;
    dup_old.alloc = 6 * MIB;
    let mut dup_new = row(9, 20..22, now - 2);
    dup_new.start = 0x7000_0000;

    // Too recent to reclaim.
    let mut too_fresh = row(10, 20..22, now - DEAD_COMPACT_FRAMES + 1);
    too_fresh.start = 0x7000_0000;

    let rows = [dead_row, shared_dead, revived, covered, active_a, active_b, partial, dup_old, dup_new, too_fresh];
    let picked = reclaim_candidates(&rows, now, ReclaimPolicy::COMPACT_4K);
    assert_eq!(
        picked,
        vec![
            ReclaimCandidate { key: 1, bytes: 8 * MIB, expected_last_use: now - DEAD_COMPACT_FRAMES, reason: ReclaimReason::DeadBarrier },
            ReclaimCandidate { key: 8, bytes: 6 * MIB, expected_last_use: now - DEAD_COMPACT_FRAMES, reason: ReclaimReason::SameStartStale },
            ReclaimCandidate { key: 4, bytes: 4 * MIB, expected_last_use: now - COVERED_COMPACT_FRAMES, reason: ReclaimReason::IdleCovered },
        ]
    );
    let total_bytes: u64 = picked.iter().map(|c| c.bytes).sum();
    assert_eq!(total_bytes, 18 * MIB, "largest-first reclaim preserves exact byte sum");

    // Per-sweep cap keeps only the largest targets.
    let capped = reclaim_candidates(&rows, now, ReclaimPolicy { max_per_sweep: 2, ..ReclaimPolicy::COMPACT_4K });
    assert_eq!(capped.len(), 2);
    assert_eq!(capped[0].key, 1);
    assert_eq!(capped[1].key, 8);
}

#[test]
fn mem_slim_v3_reclaims_dead_and_covered_sooner_without_touching_live_targets() {
    let now = 500;
    let mut dead_early = row(11, 0..1, now - DEAD_SLIM_V3_FRAMES);
    dead_early.alloc = 12 * MIB;
    dead_early.signals = Some(Signals { start: 0x1000, offs: 1, last_off: now - DEAD_SLIM_V3_FRAMES, dead: true, ..Signals::default() });
    let mut live_uncovered = row(12, 30..34, now - COVERED_SLIM_V3_FRAMES);
    live_uncovered.alloc = 16 * MIB;
    let mut covered_early = row(13, 10..12, now - COVERED_SLIM_V3_FRAMES);
    covered_early.alloc = 4 * MIB;
    let active_cover = row(14, 10..12, now - 4);
    let rows = [dead_early, live_uncovered, covered_early, active_cover];
    // COMPACT_4K holds both back; MEM_SLIM_V3 reclaims dead_early and covered_early only.
    assert!(reclaim_candidates(&rows, now, ReclaimPolicy::COMPACT_4K).is_empty());
    assert_eq!(
        reclaim_candidates(&rows, now, ReclaimPolicy::MEM_SLIM_V3),
        vec![
            ReclaimCandidate { key: 11, bytes: 12 * MIB, expected_last_use: now - DEAD_SLIM_V3_FRAMES, reason: ReclaimReason::DeadBarrier },
            ReclaimCandidate { key: 13, bytes: 4 * MIB, expected_last_use: now - COVERED_SLIM_V3_FRAMES, reason: ReclaimReason::IdleCovered },
        ]
    );
}
