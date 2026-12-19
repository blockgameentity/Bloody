//! The backlog a fault answer waits for (`devmem::backlog`) on the model: it stands still behind a hold, and
//! only the title thread that would make the fence reach its value (the one parked in the fault) moves it.
//! `VICTORY_DEVMEM_BACKLOG_STALL_MS` ends the wait at that point instead of at the 2 s bound.

use super::model::{Admit, Model, Next};
use crate::record::submit2::QueueLane::Graphics;
use crate::devmem::backlog::{Outcome, Probe, wait_with};
use std::cell::{Cell, RefCell};
use std::time::Duration;

#[test]
fn a_backlog_behind_a_hold_does_not_move_until_the_parked_thread_signals() {
    let m = RefCell::new(Model::<u32>::new());
    // The title queue waits for label 7 >= 6548 that a later compute submission (a thread that is parked in a
    // fault now) writes: its next submission is held.
    assert!(m.borrow_mut().wait(1, 7, 6548, 6547, true));
    assert!(matches!(m.borrow_mut().submit(1, Graphics, false, 1), Admit::Held));
    let gate = m.borrow().gate();
    assert_ne!(gate, 0);
    assert!(m.borrow_mut().next().is_none(), "held: nothing to issue");

    // The fault answer's wait, on a clock of 1 ms a step: the oldest epoch never moves, a hold is open.
    let t = Cell::new(0u64);
    let probe = || {
        let m = m.borrow();
        Probe { passed: m.passed(gate), oldest: m.oldest_outstanding(), holding: !m.holds().is_empty() }
    };
    let ms = Duration::from_millis;
    let out = wait_with(probe, || ms(t.get()), || t.set(t.get() + 1), ms(2000), Some(ms(250)));
    assert_eq!(out, Outcome::Stalled);
    assert!(t.get() < 300, "cut at {} ms, not at the 2 s bound", t.get());

    // The thread resumes after the answer, signals, and the backlog issues: the same wait would have passed.
    m.borrow_mut().cpu_reached(7, 6548);
    let Some(Next::Issue(ticket)) = m.borrow_mut().next() else { panic!("the hold ended: the submission is ready") };
    m.borrow_mut().issued(ticket.queue, ticket.lane, ticket.epoch, ticket.waits, Some(1));
    assert!(m.borrow().passed(gate));
}
