use std::time::{Duration, Instant};

use super::super::{GRANULE as P, MAX_ENSURE_SPAN};
use super::{Asked, QUEUE_MOST, Queue, RETRY_AFTER};

/// The start of an 8 MiB window.
const BASE: u64 = 1 << 32;
const ADDED: Asked = Asked {
    added: true,
    dropped: false,
};
const NOTHING: Asked = Asked {
    added: false,
    dropped: false,
};
const DROPPED: Asked = Asked {
    added: false,
    dropped: true,
};

#[test]
fn a_longer_or_shifted_request_in_a_queued_window_keeps_its_bytes() {
    let (mut q, now) = (Queue::default(), Instant::now());
    assert_eq!(q.push(BASE + 2 * P + 5, 1, now), ADDED);
    assert_eq!(q.push(BASE + 2 * P, P, now), NOTHING);
    assert_eq!(q.push(BASE + P + 7, 3 * P, now), ADDED);
    assert_eq!(q.take(), [(BASE + P, 4 * P)]);
}

#[test]
fn gaps_are_not_queued_until_asked() {
    let (mut q, now) = (Queue::default(), Instant::now());
    q.push(BASE, 64, now);
    q.push(BASE + 4 * P, 64, now);
    assert_eq!(q.pending.len(), 2);
    q.push(BASE + P, 3 * P, now);
    assert_eq!(q.take(), [(BASE, 5 * P)]);
}

#[test]
fn in_flight_and_cooling_pages_are_left_out_until_expiry() {
    let (mut q, now) = (Queue::default(), Instant::now());
    q.push(BASE + 2 * P, 2 * P, now);
    let batch = q.take();
    assert_eq!(q.push(BASE + 2 * P, 2 * P, now), NOTHING);
    assert_eq!(q.push(BASE + P, 4 * P, now), ADDED);
    assert_eq!(q.take(), [(BASE + P, P), (BASE + 4 * P, P)]);
    q.finish(&batch, now);
    q.finish(&[(BASE + P, P), (BASE + 4 * P, P)], now);
    assert_eq!(q.push(BASE + P, 4 * P, now), NOTHING);
    assert_eq!(q.push(BASE, 6 * P, now), ADDED);
    assert_eq!(q.take(), [(BASE, P), (BASE + 5 * P, P)]);
    let later = now + RETRY_AFTER;
    assert_eq!(q.push(BASE + 3 * P, P, later), ADDED);
    assert_eq!(q.take(), [(BASE + 3 * P, P)]);
    // The expired range around it was split, not lost or overlapped.
    assert_eq!(
        q.held.get(&(BASE + 2 * P)),
        Some(&(BASE + 3 * P, Some(now)))
    );
    assert_eq!(q.held.get(&(BASE + 3 * P)), Some(&(BASE + 4 * P, None)));
}

#[test]
fn a_full_queue_drops_only_new_disjoint_ranges() {
    let (mut q, now) = (Queue::default(), Instant::now());
    for i in 0..QUEUE_MOST as u64 {
        assert_eq!(q.push(BASE + i * 2 * P, 1, now), ADDED);
    }
    let far = BASE + (QUEUE_MOST as u64) * 4 * P;
    assert_eq!(q.push(far, 1, now), DROPPED);
    assert_eq!(q.push(BASE + P, 1, now), ADDED);
    q.take();
    // A dropped range was not remembered.
    assert_eq!(q.push(far, 1, now), ADDED);
}

#[test]
fn the_address_end_and_the_span_cap_do_not_overflow_or_hide_bytes() {
    let (mut q, now) = (Queue::default(), Instant::now());
    // `ensure_span` walks nothing here either.
    assert_eq!(q.push(u64::MAX - 5, u64::MAX, now), NOTHING);
    q.push(BASE, u64::MAX, now);
    q.push(BASE + MAX_ENSURE_SPAN, P, now);
    assert_eq!(
        q.take(),
        [(BASE, MAX_ENSURE_SPAN), (BASE + MAX_ENSURE_SPAN, P)]
    );
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PageState {
    Idle,
    Pending,
    InFlight,
    Cooling(Instant),
}

impl PageState {
    fn is_live_held(self, now: Instant) -> bool {
        match self {
            Self::InFlight => true,
            Self::Cooling(t) => now.saturating_duration_since(t) < RETRY_AFTER,
            Self::Idle | Self::Pending => false,
        }
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        debug_assert!(lo < hi);
        lo + (self.next() % (hi - lo))
    }
}

fn ref_pages(addr: u64, span: u64) -> (usize, usize) {
    let lo = ((addr - BASE) / P) as usize;
    let end = (addr - BASE) + span.clamp(1, MAX_ENSURE_SPAN);
    let hi = end.div_ceil(P) as usize;
    (lo, hi)
}

fn assert_queue_matches_model<const N: usize>(
    q: &Queue,
    model: &[PageState; N],
    now: Instant,
) {
    let mut prev_pending_end = None;
    for (&start, &end) in &q.pending {
        assert!(start >= BASE && end <= BASE + (N as u64) * P);
        assert_eq!(start % P, 0);
        assert_eq!(end % P, 0);
        assert!(start < end);
        if let Some(prev) = prev_pending_end {
            assert!(prev < start, "pending ranges touched or overlapped");
        }
        prev_pending_end = Some(end);
    }

    let mut prev_held_end = None;
    for (&start, &(end, _)) in &q.held {
        assert!(start >= BASE && end <= BASE + (N as u64) * P);
        assert_eq!(start % P, 0);
        assert_eq!(end % P, 0);
        assert!(start < end);
        if let Some(prev) = prev_held_end {
            assert!(prev <= start, "held ranges overlapped");
        }
        prev_held_end = Some(end);
    }

    for (page, &state) in model.iter().enumerate() {
        let addr = BASE + (page as u64) * P;
        let in_pending = q
            .pending
            .range(..=addr)
            .next_back()
            .is_some_and(|(_, &end)| end > addr);
        let held_entry = q
            .held
            .range(..=addr)
            .next_back()
            .and_then(|(_, &(end, t))| (end > addr).then_some(t));
        assert!(
            !(in_pending && held_entry.is_some_and(|t| super::live(t, now))),
            "page {page} both pending and live held"
        );
        match state {
            PageState::Pending => assert!(in_pending, "page {page} missing from pending"),
            PageState::InFlight => {
                assert!(!in_pending && held_entry == Some(None), "page {page} not in flight");
            }
            PageState::Cooling(t) if now.saturating_duration_since(t) < RETRY_AFTER => {
                assert!(
                    !in_pending && held_entry == Some(Some(t)),
                    "page {page} cooling timestamp mismatch"
                );
            }
            PageState::Idle | PageState::Cooling(_) => {
                assert!(
                    !in_pending && held_entry.is_none_or(|ht| !super::live(ht, now)),
                    "page {page} expected idle/expired"
                );
            }
        }
    }
}

fn gen_range<const N: usize>(rng: &mut XorShift64, anchor: (u64, u64)) -> (u64, u64) {
    let (alo, ahi) = ref_pages(anchor.0, anchor.1);
    match rng.range(0, 5) {
        // Shifted / unaligned request across arbitrary small pages.
        0 => {
            let page = rng.range(0, (N as u64).saturating_sub(8));
            let off = if rng.next() & 1 == 0 { rng.range(0, P) } else { 0 };
            let span = rng.range(0, 6 * P + 1);
            (BASE + page * P + off, span)
        }
        // Nested subrange or wrapping superset of anchor.
        1 => {
            if rng.next() & 1 == 0 {
                let sub_lo = rng.range(alo as u64, ahi as u64);
                let sub_hi = rng.range(sub_lo + 1, ahi as u64 + 1);
                let off = rng.range(0, P / 2);
                let max_span = (sub_hi - sub_lo) * P - off;
                let span = rng.range(1, max_span + 1);
                (BASE + sub_lo * P + off, span)
            } else {
                let new_lo = (alo as u64).saturating_sub(rng.range(1, 4));
                let new_hi = (ahi as u64 + rng.range(1, 4)).min(N as u64);
                let off = rng.range(0, P / 2);
                let span = ((new_hi - new_lo) * P).saturating_sub(P / 2).max(1);
                (BASE + new_lo * P + off, span)
            }
        }
        // Adjacent range touching anchor on left or right boundary.
        2 => {
            if alo > 0 && (ahi >= N || rng.next() & 1 == 0) {
                let left_pages = rng.range(1, 4).min(alo as u64);
                let off = rng.range(0, P / 2);
                let start = (alo as u64 - left_pages) * P + off;
                let end = (alo as u64) * P;
                (BASE + start, end - start)
            } else if ahi < N {
                let right_pages = rng.range(1, 4).min((N - ahi) as u64);
                let off = rng.range(0, P / 2);
                let span = (right_pages * P).saturating_sub(P / 2).max(1);
                (BASE + (ahi as u64) * P + off, span)
            } else {
                (BASE, P)
            }
        }
        // Disjoint range separated from anchor by at least one page gap.
        3 => {
            if alo >= 2 {
                let gap = rng.range(1, (alo as u64).min(4));
                let end_p = alo as u64 - gap;
                let len_p = rng.range(1, end_p.min(4) + 1);
                (BASE + (end_p - len_p) * P, len_p * P)
            } else if ahi + 2 <= N {
                let gap = rng.range(1, ((N - ahi) as u64).min(4));
                let start_p = ahi as u64 + gap;
                let avail = N as u64 - start_p;
                let len_p = rng.range(1, avail.min(4) + 1);
                (BASE + start_p * P, len_p * P)
            } else {
                (BASE, P)
            }
        }
        // Repeat anchor directly.
        _ => anchor,
    }
}

#[test]
fn randomized_small_page_reference_model() {
    const MODEL_PAGES: usize = 40;
    let time_steps = [
        Duration::ZERO,
        Duration::from_millis(250),
        RETRY_AFTER / 2,
        RETRY_AFTER - Duration::from_nanos(1),
        RETRY_AFTER,
        RETRY_AFTER + Duration::from_millis(100),
    ];

    let mut rng = XorShift64(0x5eed_cafe_1234_5678);
    let mut q = Queue::default();
    let mut model = [PageState::Idle; MODEL_PAGES];
    let mut now = Instant::now();
    let mut anchor = (BASE + 8 * P, 4 * P);
    let mut in_flight: Vec<Vec<(u64, u64)>> = Vec::new();

    for cycle in 0..240 {
        let pushes = rng.range(1, 7);
        for _ in 0..pushes {
            let (addr, span) = gen_range::<MODEL_PAGES>(&mut rng, anchor);
            let (lo, hi) = ref_pages(addr, span);
            assert!(hi <= MODEL_PAGES);

            let mut expected_added = false;
            for p in &mut model[lo..hi] {
                if !p.is_live_held(now) && *p != PageState::Pending {
                    *p = PageState::Pending;
                    expected_added = true;
                }
            }
            let expected = Asked {
                added: expected_added,
                dropped: false,
            };
            assert_eq!(q.push(addr, span, now), expected);
            assert_queue_matches_model(&q, &model, now);
            if rng.next() % 3 == 0 {
                anchor = (addr, span);
            }
        }

        if rng.next() % 4 != 0 {
            let mut expected_batch = Vec::new();
            let mut run_start = None;
            for (page, state) in model.iter_mut().enumerate() {
                match (*state == PageState::Pending, run_start) {
                    (true, None) => {
                        *state = PageState::InFlight;
                        run_start = Some(page);
                    }
                    (true, Some(_)) => *state = PageState::InFlight,
                    (false, Some(start)) => {
                        expected_batch
                            .push((BASE + (start as u64) * P, ((page - start) as u64) * P));
                        run_start = None;
                    }
                    (false, None) => {}
                }
            }
            if let Some(start) = run_start {
                expected_batch
                    .push((BASE + (start as u64) * P, ((MODEL_PAGES - start) as u64) * P));
            }
            let batch = q.take();
            assert_eq!(batch, expected_batch);
            if !batch.is_empty() {
                in_flight.push(batch);
            }
            assert_queue_matches_model(&q, &model, now);
        }

        if !in_flight.is_empty() && (in_flight.len() >= 3 || cycle % 2 == 0) {
            now += time_steps[rng.range(0, time_steps.len() as u64) as usize];
            let idx = rng.range(0, in_flight.len() as u64) as usize;
            let batch = in_flight.swap_remove(idx);
            for &(addr, len) in &batch {
                let lo = ((addr - BASE) / P) as usize;
                let hi = lo + (len / P) as usize;
                for p in &mut model[lo..hi] {
                    assert_eq!(*p, PageState::InFlight);
                    *p = PageState::Cooling(now);
                }
            }
            q.finish(&batch, now);
            assert_queue_matches_model(&q, &model, now);
        }

        now += time_steps[rng.range(0, time_steps.len() as u64) as usize];
        assert_queue_matches_model(&q, &model, now);
    }

    for batch in in_flight.drain(..) {
        for &(addr, len) in &batch {
            let lo = ((addr - BASE) / P) as usize;
            let hi = lo + (len / P) as usize;
            for p in &mut model[lo..hi] {
                assert_eq!(*p, PageState::InFlight);
                *p = PageState::Cooling(now);
            }
        }
        q.finish(&batch, now);
        assert_queue_matches_model(&q, &model, now);
    }

    now += RETRY_AFTER;
    assert_eq!(
        q.push(BASE, (MODEL_PAGES as u64) * P, now),
        if model.iter().all(|&s| s == PageState::Pending) {
            NOTHING
        } else {
            ADDED
        }
    );
}
