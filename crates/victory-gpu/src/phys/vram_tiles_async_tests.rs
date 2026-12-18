use std::time::Instant;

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
