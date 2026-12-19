//! `Queue::take_with` / `state_at` (hot-first promotion, `vram_tiles_hot`).
use super::*;
use victory_devmem::GRANULE;

const W: u64 = 8 << 20;

/// The old cut: one piece per promote window.
fn window_cut(lo: u64, hi: u64) -> Vec<(u64, u64)> {
    super::super::hot::cut_at(lo, hi, W)
}

fn queue_with(ranges: &[(u64, u64)]) -> Queue {
    let mut q = Queue::default();
    let now = Instant::now();
    for &(lo, hi) in ranges {
        q.push(lo, hi - lo, now);
    }
    q
}

fn invariants(q: &Queue) {
    let mut last_end = None;
    for (&lo, &hi) in &q.pending {
        assert!(lo < hi);
        if let Some(e) = last_end {
            assert!(lo > e, "pending ranges are disjoint and never touch: {lo:#x} after {e:#x}");
        }
        last_end = Some(hi);
    }
}

/// Takes the odd windows, keeps the even ones.
fn odd_windows(pieces: Vec<(u64, u64)>) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    pieces.into_iter().partition(|&(lo, _)| (lo / W) % 2 == 1)
}

#[test]
fn kept_pieces_stay_pending_and_taken_ones_fly() {
    let mut q = queue_with(&[(0, 4 * W)]);
    let batch = q.take_cut(window_cut, odd_windows);
    assert_eq!(batch, vec![(W, W), (3 * W, W)]);
    assert_eq!(q.pending.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), vec![(0, W), (2 * W, 3 * W)]);
    assert!(q.held.get(&W).is_some_and(|v| v.0 == 2 * W && v.1.is_none()));
    invariants(&q);
}

#[test]
fn touching_kept_pieces_are_joined_again() {
    let mut q = queue_with(&[(0, 4 * W)]);
    let batch = q.take_cut(window_cut, |p| (vec![p[3]], p[..3].to_vec()));
    assert_eq!(batch, vec![(3 * W, W)]);
    assert_eq!(q.pending.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), vec![(0, 3 * W)]);
}

#[test]
fn a_pick_that_takes_nothing_keeps_every_byte() {
    let mut q = queue_with(&[(W / 2, 2 * W + 100 * GRANULE), (9 * W, 10 * W)]);
    let before: Vec<_> = q.pending.iter().map(|(&a, &b)| (a, b)).collect();
    assert!(q.take_cut(window_cut, |p| (Vec::new(), p)).is_empty());
    assert_eq!(q.pending.iter().map(|(&a, &b)| (a, b)).collect::<Vec<_>>(), before);
    assert!(q.held.is_empty());
}

#[test]
fn the_state_of_a_page_follows_the_queue() {
    let now = Instant::now();
    let mut q = queue_with(&[(0, 2 * W)]);
    assert_eq!(q.state_at(W, now), AskState::Pending);
    assert_eq!(q.state_at(5 * W, now), AskState::Unasked);
    let batch = q.take_cut(window_cut, |p| (p, Vec::new()));
    assert_eq!(batch.len(), 2);
    assert_eq!(q.state_at(W, now), AskState::InFlight);
    q.finish_with(&batch, &[true, false], now, Duration::ZERO);
    assert_eq!(q.state_at(W / 2, now), AskState::Quiet);
    assert_eq!(q.state_at(W / 2, now + RETRY_AFTER + Duration::from_secs(1)), AskState::Unasked);
}

/// A queue of 400 windows, 20 of them hot, drained by the real `plan` with the default 64 MiB pieces (8 windows)
/// and a meter of 100 tiles a drain: every byte is taken exactly once, the pieces holding a hot window go first,
/// and a drain stays under its cap unless one piece alone is bigger than it.
#[test]
fn draining_with_the_planner_takes_hot_pieces_first_and_loses_no_byte() {
    use super::super::hot::{Piece, plan};
    let hot_window = |w: u64| w % 20 == 3;
    let heat = |lo: u64, hi: u64| u32::from((lo / W..=(hi - 1) / W).any(hot_window)) * 5;
    let mut q = Queue::default();
    q.pending.insert(0, 400 * W); // one joined range (a request is capped at 512 MiB, joins are not)
    let mut seen: Vec<(u64, u64)> = Vec::new();
    let mut order: Vec<u64> = Vec::new();
    let mut drains = 0;
    while !q.pending.is_empty() {
        drains += 1;
        assert!(drains < 1000, "the drain loop ends");
        let batch = q.take_cut(|lo, hi| super::super::hot::cut_at(lo, hi, 64 << 20), |pieces| {
            let ps = pieces.into_iter().map(|(lo, hi)| Piece { lo, hi, heat: heat(lo, hi) }).collect();
            let p = plan(ps, 2048, 100);
            (p.take.iter().map(|x| (x.lo, x.hi)).collect(), p.keep.iter().map(|x| (x.lo, x.hi)).collect())
        });
        assert!(batch.len() == 1 || batch.iter().map(|&(_, n)| n / GRANULE).sum::<u64>() <= 2048, "a drain stays under its cap");
        invariants(&q);
        for &(lo, n) in &batch {
            order.push(lo / (8 * W));
            seen.push((lo, lo + n));
        }
        // Retire the batch: the walk is done.
        q.finish(&batch, Instant::now());
    }
    seen.sort_unstable();
    assert_eq!(seen.len(), 50, "every 64 MiB piece once");
    assert!(seen.windows(2).all(|w| w[0].1 == w[1].0) && seen[0].0 == 0 && seen[49].1 == 400 * W, "no gap, no overlap");
    // The 20 pieces that hold a hot window are the first 20 taken.
    let hot_pieces: Vec<u64> = (0..50).filter(|&p| heat(p * 8 * W, (p + 1) * 8 * W) > 0).collect();
    assert_eq!(hot_pieces.len(), 20);
    assert!(order[..20].iter().all(|p| hot_pieces.contains(p)), "hot first: {:?}", &order[..24]);
}
