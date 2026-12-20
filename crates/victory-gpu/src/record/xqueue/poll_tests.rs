//! The hold poll on its own thread (`live/poll.rs`) and the present's deferral test.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::Live;
use super::model::{Model, Ticket};
use crate::record::submit2::QueueLane::Graphics;

static LIVE: OnceLock<&'static Live<u32>> = OnceLock::new();
static ISSUED: Mutex<Vec<u32>> = Mutex::new(Vec::new());
static OPEN: AtomicBool = AtomicBool::new(false);
static WORDS: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];

/// A slot wait: submission 1 sits in its issue until the test opens the gate.
fn issue(t: Ticket<u32>) {
    ISSUED.lock().push(t.payload);
    if t.payload == 1 {
        while !OPEN.load(SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    LIVE.get().unwrap().issued(t.queue, t.lane, t.epoch, t.waits, Some(u64::from(t.payload)));
}

fn live() -> &'static Live<u32> {
    LIVE.get_or_init(|| Box::leak(Box::new(Live::new(true, issue, |_, _, _| {}))))
}

fn label(i: usize) -> usize {
    crate::list::label_fence(WORDS[i].as_ptr() as u64, false)
}

fn wait_until(what: &str, mut f: impl FnMut() -> bool) -> Duration {
    let began = Instant::now();
    while !f() {
        assert!(began.elapsed() < Duration::from_secs(5), "timed out: {what}");
        std::thread::sleep(Duration::from_micros(100));
    }
    began.elapsed()
}

/// A hold on a label the title writes without telling anyone ends within the poll period while the
/// release worker is stuck inside another queue's submission (the slot wait): before the poll had a
/// thread of its own, it was not read until that submission was issued.
#[test]
fn a_held_label_is_read_while_the_release_worker_sits_in_a_submission() {
    let l = live();
    l.wait(1, label(0), 1, 0);
    assert!(l.submit(1, Graphics, false, 1).is_none());
    l.wait(2, label(1), 1, 0);
    assert!(l.submit(2, Graphics, false, 2).is_none());
    assert_eq!(super::holding(), 2);

    // Queue 1's hold ends by a call; the worker issues its submission and sits in it.
    WORDS[0].store(1, SeqCst);
    l.cpu_reached(label(0), 1);
    wait_until("the worker is in submission 1", || ISSUED.lock().contains(&1));

    // Queue 2's label moves with nothing told: only the poll can see it.
    WORDS[1].store(1, SeqCst);
    let took = wait_until("the poll ends the hold", || { if super::holding() == 0 { return true; } eprintln!("holding {} counts {:?}", super::holding(), super::counts().iter().filter(|(n,_)| n.starts_with("poll") || *n=="holds" || *n=="max_hold_us").collect::<Vec<_>>()); false });
    assert!(took < Duration::from_millis(100), "{took:?}");
    assert!(!ISSUED.lock().contains(&2), "the worker is still in submission 1");

    OPEN.store(true, SeqCst);
    wait_until("both issued", || *ISSUED.lock() == vec![1, 2]);
    let polled: u64 = super::counts().iter().filter(|(n, _)| *n == "poll_resolved").map(|&(_, v)| v).sum();
    assert_eq!(polled, 1, "queue 2's hold was the poll's, queue 1's the call's");
}

#[test]
fn a_present_is_deferrable_only_behind_work_that_is_not_issued() {
    let l: &'static Live<u32> = Box::leak(Box::new(Live::new(true, |_| {}, |_, _, _| {})));
    assert!(!l.present_deferrable(1), "an idle queue presents in place");
    l.wait(1, 0x5000, 1, 0);
    assert!(l.present_deferrable(1), "held: the present rides the queue");
    assert!(!l.present_deferrable(9), "another queue is idle");
}

#[test]
fn a_queued_submission_counts_its_slices_until_it_issues() {
    let mut m = Model::<u32>::new();
    assert!(m.wait(1, 7, 2, 1, true));
    assert!(matches!(m.submit_weighted(1, Graphics, false, 10, 300), super::model::Admit::Held));
    assert_eq!(m.unissued(), (1, 300));
    assert!(m.over_cap(1, 64, 200), "300 slices over a cap of 200");
    assert!(!m.over_cap(1, 64, 400));
    m.cpu_reached(7, 2);
    let Some(super::model::Next::Issue(t)) = m.next() else { panic!("the hold ended") };
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
    assert_eq!(m.unissued(), (0, 0));
    // An unweighted submission (the switch off) is not counted.
    assert!(m.wait(1, 7, 5, 2, true));
    let _ = m.submit(1, Graphics, false, 11);
    assert_eq!(m.unissued(), (0, 0));
}
