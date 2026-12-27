//! The once-unsound case of the steady shadows: a list that names the range by its old address, issued while the range moves.

use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

use super::*;

const R: (u64, u64) = (0x5000, 0x9000);
const MS: fn(u64) -> Duration = Duration::from_millis;

fn names(host: u64) -> impl Fn(u64, u64) -> bool {
    move |s, e| s <= host && host < e
}

/// A move beside a submission that adds 1 to the range, through the copy that is current when it is issued. Returns what the shadow holds.
fn moved(sealed: bool, round: u64) -> u64 {
    let (gate, host, shadow, live) = (Gate::new(), AtomicU64::new(40), AtomicU64::new(0), AtomicU64::new(0));
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|s| {
        s.spawn(|| {
            start.wait();
            if sealed {
                gate.close(&[R], HOLD);
                assert!(gate.drained(MS(5_000)));
            }
            shadow.store(host.load(SeqCst), SeqCst);
            // Copied, not published yet: the window of the race.
            std::thread::sleep(Duration::from_micros(200));
            if sealed {
                assert!(gate.commit());
            }
            live.store(1, SeqCst);
            if sealed {
                gate.open();
            }
        });
        s.spawn(|| {
            start.wait();
            std::thread::sleep(Duration::from_micros(round * 20));
            let id = gate.enter(names(0x6000), MS(5_000), MS(5_000));
            let to = if live.load(SeqCst) == 1 { &shadow } else { &host };
            to.fetch_add(1, SeqCst);
            gate.issued(id);
        });
    });
    shadow.load(SeqCst)
}

#[test]
fn a_list_issued_during_the_move_loses_nothing_behind_the_seal() {
    for round in 0..40 {
        assert_eq!(moved(true, round % 20), 41, "round {round}");
    }
    assert!((0..40).any(|r| moved(false, r % 20) == 40), "without the seal the write goes to the old copy");
}

#[test]
fn only_a_submission_that_names_the_range_waits() {
    let g = Gate::new();
    g.close(&[R], HOLD);
    let began = Instant::now();
    for host in [0x4fff, 0x9000] {
        let id = g.enter(names(host), MS(5_000), MS(5_000));
        g.issued(id);
    }
    assert!(began.elapsed() < MS(1_000));
    assert!(g.drained(MS(0)) && g.commit());
}

#[test]
fn a_submission_held_too_long_breaks_the_seal_and_the_move_gives_up() {
    let g = Gate::new();
    g.close(&[R], HOLD);
    let id = g.enter(names(0x5000), MS(5), MS(5_000));
    assert!(!g.drained(MS(0)) && !g.commit(), "nothing may be published");
    g.issued(id);
    assert!(!g.commit(), "nor later");
    g.open();
    g.close(&[R], HOLD);
    assert!(g.commit(), "the next move starts anew");
}

#[test]
fn the_move_waits_for_what_passed_before_the_seal_and_not_for_what_came_after() {
    let g = Gate::new();
    let before = g.enter(names(0x5000), MS(5), MS(5));
    g.close(&[R], HOLD);
    let after = g.enter(names(0x1000), MS(5), MS(5));
    assert!(!g.drained(MS(5)));
    g.issued(before);
    assert!(g.drained(MS(5)));
    g.issued(after);
}

#[test]
fn a_committed_move_is_not_broken_but_does_not_hold_for_ever() {
    let g = Gate::new();
    g.close(&[R], HOLD);
    assert!(g.commit());
    let id = g.enter(names(0x5000), MS(1), MS(10));
    assert_eq!(g.book.lock().phase, Phase::Committed);
    g.issued(id);
    g.open();
}

#[test]
fn a_seal_over_several_ranges_holds_a_submission_that_names_any_of_them() {
    let g = Gate::new();
    g.close(&[R, (0x20000, 0x21000)], HOLD);
    for free in [0x9000, 0x1ffff, 0x21000] {
        g.issued(g.enter(names(free), MS(5_000), MS(5_000)));
    }
    assert!(g.holds() && g.drained(MS(0)));
    let held = g.enter(names(0x20800), MS(5), MS(5_000));
    assert!(!g.holds() && !g.commit(), "no member may be published");
    g.issued(held);
    g.open();
    g.close(&[(0x20000, 0x21000)], HOLD);
    g.issued(g.enter(names(0x6000), MS(5_000), MS(5_000)));
    assert!(g.commit(), "a range of the seal before is free again");
}

#[test]
fn a_move_that_asks_for_a_short_hold_lets_the_submission_go_then() {
    let g = Gate::new();
    g.close(&[R], MS(10));
    let began = Instant::now();
    let id = g.enter(names(0x5000), MS(5_000), MS(5_000));
    assert!(began.elapsed() >= MS(10) && began.elapsed() < MS(2_000));
    assert!(!g.holds() && !g.commit(), "the move gives up");
    g.issued(id);
}

#[test]
fn the_look_before_the_seal_sees_a_submission_that_is_stuck_and_holds_nobody() {
    let g = Gate::new();
    assert!(g.passed(MS(0)), "none on its way");
    let stuck = g.enter(names(0x5000), HOLD, LATE);
    assert!(!g.passed(MS(5)));
    let other = g.enter(names(0x5000), MS(0), LATE);
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(MS(5));
            g.issued(stuck);
            g.issued(other);
        });
        assert!(g.passed(MS(5_000)));
    });
}
