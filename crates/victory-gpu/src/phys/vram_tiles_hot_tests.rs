use super::*;

const W: u64 = PROMOTE_WINDOW;

fn piece(w: u64, heat: u32) -> Piece {
    Piece { lo: w * W, hi: (w + 1) * W, heat }
}

#[test]
fn pieces_are_cut_at_window_boundaries() {
    assert_eq!(windows(0, W), vec![(0, W)]);
    assert_eq!(windows(W / 2, 2 * W + 3 * GRANULE), vec![(W / 2, W), (W, 2 * W), (2 * W, 2 * W + 3 * GRANULE)]);
    assert!(windows(5 * W, 5 * W).is_empty());
}

#[test]
fn a_drain_takes_the_hottest_windows_first_up_to_its_cap() {
    // 128 tiles a window; cap 256 = two windows.
    let p = plan(vec![piece(0, 1), piece(1, 9), piece(2, 5), piece(3, 9)], 256, 0);
    let taken: Vec<_> = p.take.iter().map(|x| x.lo / W).collect();
    assert_eq!(taken, vec![1, 3], "heat 9 twice, lower address first");
    assert_eq!(p.keep.iter().map(|x| x.lo / W).collect::<Vec<_>>(), vec![2, 0]);
    assert_eq!(p.cold_taken_tiles, 0);
}

#[test]
fn one_piece_is_taken_even_when_it_exceeds_the_cap() {
    let p = plan(vec![piece(4, 3)], 16, 0);
    assert_eq!(p.take.len(), 1);
    assert!(p.keep.is_empty());
}

#[test]
fn cold_pieces_wait_for_the_meter_and_never_displace_hot_ones() {
    // Two hot windows (256 tiles), three cold; cap 512, the meter allows 100 tiles: the first cold window crosses it, the second is held back.
    let p = plan(vec![piece(0, 0), piece(1, 4), piece(2, 0), piece(3, 2), piece(4, 0)], 512, 100);
    let taken: Vec<_> = p.take.iter().map(|x| x.lo / W).collect();
    assert_eq!(taken, vec![1, 3, 0], "hot by heat, then the first cold one the meter pays");
    assert_eq!(p.cold_taken_tiles, 128);
    assert_eq!(p.keep.iter().map(|x| x.lo / W).collect::<Vec<_>>(), vec![2, 4]);
}

#[test]
fn nothing_cold_is_taken_with_an_empty_meter() {
    let p = plan(vec![piece(0, 0), piece(1, 0)], 512, 0);
    assert!(p.take.is_empty());
    assert_eq!(p.keep.len(), 2);
}

#[test]
fn a_cold_piece_that_does_not_fit_the_cap_stays() {
    // Cap 128: the hot window fills it; the cold one is kept even with tokens.
    let p = plan(vec![piece(0, 0), piece(1, 1)], 128, u64::MAX);
    assert_eq!(p.take.len(), 1);
    assert_eq!(p.take[0].lo, W);
    assert_eq!(p.keep.len(), 1);
}

#[test]
fn heat_halves_every_half_life_and_vanishes() {
    assert_eq!(decayed(8, 100, 100, 512), 8);
    assert_eq!(decayed(8, 100, 611, 512), 8);
    assert_eq!(decayed(8, 100, 612, 512), 4);
    assert_eq!(decayed(8, 100, 100 + 3 * 512, 512), 1);
    assert_eq!(decayed(u32::MAX, 0, 40 * 512, 512), 0);
}

#[test]
fn a_sighting_heats_every_window_of_the_view_and_ages_out() {
    let mut b = Book::default();
    b.note(W - 4096, 2 * W, 10, 512); // windows 0, 1, 2 (the view's last byte is in window 2)
    b.note(W + 5, 16, 10, 512);
    assert_eq!(b.of_window(0, 10, 512), 1);
    assert_eq!(b.of_window(1, 10, 512), 2);
    assert_eq!(b.of_window(2, 10, 512), 1);
    assert_eq!(b.of_window(3, 10, 512), 0);
    assert_eq!(b.of_window(1, 10 + 512, 512), 1, "halved after one half-life");
    // A new sighting decays the old score first, then adds.
    b.note(W, 1, 10 + 512, 512);
    assert_eq!(b.of_window(1, 10 + 512, 512), 2);
}

#[test]
fn a_huge_view_heats_a_bounded_number_of_windows() {
    let mut b = Book::default();
    b.note(0, 1 << 40, 0, 512);
    assert_eq!(b.heat.len() as u64, NOTE_WINDOWS_MAX);
}

#[test]
fn the_book_sweeps_when_full() {
    let mut b = Book::default();
    for w in 0..BOOK_MAX as u64 {
        b.heat.insert(w, (1, 0));
    }
    b.note(7 * W, 1, 100_000, 512); // every old entry decayed to 0
    assert!(b.heat.len() < 10);
    assert_eq!(b.of_window(7, 100_000, 512), 1);
}

#[test]
fn every_demote_policy_has_its_own_counter_slot() {
    let all = [
        DemotePolicy::NoBan,
        DemotePolicy::Written,
        DemotePolicy::MarkHost,
        DemotePolicy::FaultCooldown,
        DemotePolicy::MixedCooldown,
        DemotePolicy::MixedHold(3),
        DemotePolicy::TextureCooldown(2),
    ];
    let mut seen: Vec<usize> = all.iter().map(|p| p.slot()).collect();
    seen.sort_unstable();
    assert_eq!(seen, (0..DEMOTED_NAMES.len()).collect::<Vec<_>>());
}
