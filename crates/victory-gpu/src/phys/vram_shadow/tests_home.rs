use std::sync::atomic::Ordering::SeqCst;
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use super::*;

// ---- the lock-free state ----

#[test]
fn a_creation_goes_live_once_and_a_touch_that_came_first_wins_for_good() {
    let l = Life::new();
    assert!(l.go_live());
    assert!(!l.go_live(), "live is not entered twice");
    assert!(!l.abort_creating(), "a live shadow is demoted, not aborted");
    assert!(l.is_live());

    let l = Life::new();
    assert!(l.abort_creating());
    assert!(!l.abort_creating(), "only the first touch wins the abort");
    assert!(!l.go_live(), "the creator finds the abort when it tries to go live");
    assert!(l.is_aborted() && !l.is_live());
}

#[test]
fn a_demotion_needs_a_live_shadow() {
    let l = Life::new();
    assert!(!l.begin_demote(), "still being made");
    assert!(l.go_live());
    assert!(l.begin_demote());
    assert!(!l.begin_demote(), "one demotion at a time");
    l.gone();
    assert!(!l.is_live());
}

/// The creator and a touch race for the state: exactly one wins, whoever it is.
#[test]
fn the_creator_and_a_touch_never_both_win() {
    for _ in 0..300 {
        let l = Arc::new(Life::new());
        let go = Arc::new(Barrier::new(2));
        let (l2, g2) = (l.clone(), go.clone());
        let t = std::thread::spawn(move || {
            g2.wait();
            l2.go_live()
        });
        go.wait();
        let aborted = l.abort_creating();
        let live = t.join().unwrap();
        assert_ne!(aborted, live, "exactly one of the creator and the touch decides the shadow");
        assert_eq!(l.is_live(), live);
        assert_eq!(l.is_aborted(), aborted);
    }
}

// ---- a touch during a creation never waits for it (w131 side 3) ----

#[test]
fn a_touch_during_a_creation_answers_while_the_creator_still_holds_the_gate() {
    let gate = Arc::new(parking_lot::Mutex::new(()));
    let life = Arc::new(Life::new());
    let (g2, l2) = (gate.clone(), life.clone());
    let held = Arc::new(Barrier::new(2));
    let h2 = held.clone();
    // The creator: gate held through "the GPU idle wait and the upload" (here 400 ms), then tries to go live.
    let creator = std::thread::spawn(move || {
        let _g = g2.lock();
        h2.wait();
        std::thread::sleep(Duration::from_millis(400));
        l2.go_live()
    });
    held.wait();
    let t0 = Instant::now();
    let answer = entry(&life);
    assert_eq!(answer, Entry::Abort { first: true });
    assert!(t0.elapsed() < Duration::from_millis(100), "the answer did not wait for the gate ({:?})", t0.elapsed());
    assert!(gate.is_locked(), "the creator still holds it");
    assert!(!creator.join().unwrap(), "and finds the abort when it is done");
    assert_eq!(entry(&life), Entry::Abort { first: false }, "a second touch only opens the pages again");
}

#[test]
fn a_live_shadow_takes_the_demotion_path() {
    let l = Life::new();
    assert!(l.go_live());
    assert_eq!(entry(&l), Entry::Demote);
}

// ---- the bounded wait ----

#[test]
fn a_fast_job_is_waited_for_and_a_stuck_one_is_given_up_on() {
    let t0 = Instant::now();
    assert_eq!(bounded("t-fast", Some(Duration::from_secs(5)), || 7), Bounded::Done(7));
    assert!(t0.elapsed() < Duration::from_secs(1));

    let stuck = Arc::new(AtomicBool::new(false));
    let s2 = stuck.clone();
    let t0 = Instant::now();
    let r = bounded("t-stuck", Some(Duration::from_millis(60)), move || {
        std::thread::sleep(Duration::from_millis(600));
        s2.store(true, SeqCst);
        1
    });
    assert_eq!(r, Bounded::TimedOut);
    assert!(t0.elapsed() < Duration::from_millis(400), "the waiter was released at the limit ({:?})", t0.elapsed());
    assert!(!stuck.load(SeqCst), "the job was still running when the waiter left");
}

#[test]
fn without_a_limit_the_job_runs_on_the_calling_thread() {
    let me = std::thread::current().id();
    assert_eq!(bounded("t-inline", None, move || std::thread::current().id() == me), Bounded::Done(true));
}

// ---- the pieces of a readback ----

fn check_tiling(total: u64, edges: &[(u64, u64)], piece: u64) {
    let list = pieces(total, edges, piece);
    let mut at = 0;
    for &(off, n) in &list {
        assert_eq!(off, at, "no gap, no overlap");
        assert!(n >= 1 && n <= piece);
        for &(eo, en) in edges {
            for cut in [eo, eo + en] {
                assert!(!(off < cut && cut < off + n), "a piece [{off}, {}) crosses the edge boundary {cut}", off + n);
            }
        }
        at += n;
    }
    assert_eq!(at, total);
}

#[test]
fn pieces_tile_the_range_and_stop_at_every_edge() {
    check_tiling(182_452_224, &[(0, 0xe00), (182_452_224 - 0x100, 0x100)], 16 << 20);
    check_tiling(1000, &[], 64);
    check_tiling(1000, &[(0, 1000)], 64);
    check_tiling(100, &[(3, 5), (90, 10)], 7);
    check_tiling(16 << 20, &[], 16 << 20);
    assert!(pieces(0, &[], 8).is_empty());
}

#[test]
fn an_edge_is_one_whole_piece_when_it_is_shorter_than_the_piece() {
    let list = pieces(64 << 20, &[(0, 0xe00), ((64 << 20) - 0x200, 0x200)], 16 << 20);
    assert_eq!(list.first(), Some(&(0, 0xe00)));
    assert_eq!(list.last(), Some(&((64 << 20) - 0x200, 0x200)));
    assert_eq!(list.len(), 2 + 4, "the edge, 16 MiB pieces for the middle (the last one short), the edge");
}

// ---- the readback loop ----

#[test]
fn a_readback_copies_every_piece_in_order_and_names_each_step() {
    let home = Home::default();
    let steps = std::cell::RefCell::new(Vec::new());
    let wrote = std::cell::RefCell::new(Vec::new());
    let list = pieces(40, &[], 16);
    let r = copy_pieces(&list, &home, &|p| steps.borrow_mut().push(p), |off, n| Ok(vec![off as u8; n as usize]), |off, b| {
        wrote.borrow_mut().push((off, b.len()));
        Ok(())
    });
    assert!(r.is_ok());
    assert_eq!(*wrote.borrow(), vec![(0, 16), (16, 16), (32, 8)]);
    assert_eq!(steps.borrow().len(), 6);
    assert_eq!(steps.borrow()[0], Phase::ReadbackCopy);
    assert_eq!(steps.borrow()[1], Phase::ReadbackWrite);
    assert_eq!(home.step.load(SeqCst), 0);
}

#[test]
fn an_abandoned_readback_writes_nothing_more() {
    let home = Home::default();
    let wrote = std::cell::RefCell::new(0u32);
    let list = pieces(100, &[], 10);
    // The waiter gives up while piece 3 is being read (the Vulkan copy): that piece is not written either.
    let r = copy_pieces(
        &list,
        &home,
        &|_| {},
        |off, n| {
            if off == 30 {
                home.abandon.store(true, SeqCst);
            }
            Ok(vec![0; n as usize])
        },
        |_, _| {
            *wrote.borrow_mut() += 1;
            Ok(())
        },
    );
    assert_eq!(r, Err("abandoned".to_string()));
    assert_eq!(*wrote.borrow(), 3, "pieces 0..3 were written, nothing after the abandon");
    assert_eq!(home.piece.load(SeqCst), 3);
}

#[test]
fn an_error_of_the_copy_ends_the_readback_with_its_text() {
    let home = Home::default();
    let r = copy_pieces(&pieces(30, &[], 10), &home, &|_| {}, |off, _| if off == 10 { Err("the transfer queue stayed locked".into()) } else { Ok(vec![0; 10]) }, |_, _| Ok(()));
    assert_eq!(r, Err("the transfer queue stayed locked".to_string()));
}

// ---- an overtaken creation gives the title its edge bytes back ----

#[test]
fn an_overtaken_creation_restores_the_edges_except_the_bytes_the_cpu_wrote_meanwhile() {
    use super::super::coherence::{poison_bytes, readback_bytes};
    let orig = vec![1u8, 2, 3, 4, 5, 6];
    let poison = poison_bytes(orig.len());
    let mut now = poison.clone();
    now[2] = 0x99; // the CPU stored a byte on the edge page after the poison went in
    let back = readback_bytes(&orig, true, &[(0, poison.as_slice(), now.as_slice())]);
    assert_eq!(back, vec![1, 2, 0x99, 4, 5, 6]);
    let untouched = readback_bytes(&orig, true, &[(0, poison.as_slice(), poison.as_slice())]);
    assert_eq!(untouched, orig, "a creation nobody wrote over leaves the title's bytes exactly");
}
