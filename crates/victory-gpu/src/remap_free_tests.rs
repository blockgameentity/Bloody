use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc;
use std::thread::ThreadId;
use std::time::Duration;

use parking_lot::Mutex;

use super::Freer;

/// Reports the thread it was dropped on; a gate, when present, is waited for first.
struct Thing {
    gate: Option<mpsc::Receiver<()>>,
    dropped: mpsc::Sender<(usize, ThreadId)>,
    id: usize,
}

impl Drop for Thing {
    fn drop(&mut self) {
        if let Some(g) = &self.gate {
            let _ = g.recv_timeout(Duration::from_secs(10));
        }
        let _ = self.dropped.send((self.id, std::thread::current().id()));
    }
}

fn free(batch: Vec<Thing>) {
    drop(batch);
}

fn thing(id: usize, dropped: &mpsc::Sender<(usize, ThreadId)>) -> Thing {
    Thing { gate: None, dropped: dropped.clone(), id }
}

#[test]
fn a_hand_returns_before_a_slow_free_and_frees_in_order_on_another_thread() {
    let freer = Freer::start(16, free).expect("thread");
    let (tx, rx) = mpsc::channel();
    let (open, gate) = mpsc::channel();
    let slow = Thing { gate: Some(gate), dropped: tx.clone(), id: 0 };
    freer.hand(vec![slow, thing(1, &tx)]);
    freer.hand(vec![thing(2, &tx)]);
    // The caller is here while the first free still waits.
    assert!(rx.try_recv().is_err());
    open.send(()).unwrap();
    freer.drain();
    let got: Vec<(usize, ThreadId)> = rx.try_iter().collect();
    assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), [0, 1, 2]);
    assert!(got.iter().all(|g| g.1 != std::thread::current().id()));
}

#[test]
fn past_the_cap_the_caller_frees_its_own_batch() {
    let freer = Freer::start(2, free).expect("thread");
    let (tx, rx) = mpsc::channel();
    let (open, gate) = mpsc::channel();
    freer.hand(vec![Thing { gate: Some(gate), dropped: tx.clone(), id: 0 }, thing(1, &tx)]);
    freer.hand(vec![thing(2, &tx)]);
    let (id, on) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!((id, on), (2, std::thread::current().id()));
    open.send(()).unwrap();
    freer.drain();
    assert_eq!(rx.try_iter().count(), 2);
}

#[test]
fn drain_waits_for_everything_handed_over() {
    static FREED: AtomicUsize = AtomicUsize::new(0);
    fn slow(batch: Vec<usize>) {
        std::thread::sleep(Duration::from_millis(2));
        FREED.fetch_add(batch.len(), SeqCst);
    }
    let freer = Freer::start(1024, slow).expect("thread");
    for i in 0..20 {
        freer.hand(vec![i, i]);
    }
    freer.hand(Vec::new());
    freer.drain();
    assert_eq!(FREED.load(SeqCst), 40);
    // Idle: returns at once.
    Arc::new(freer).drain();
}

/// The decision is `take_due`'s, the drop is only moved: what is due is dropped exactly once, what is not due stays.
#[test]
fn what_an_issue_found_due_is_freed_once_and_the_rest_waits() {
    let _serial = crate::test_serial::lock();
    super::super::reset_for_test();
    let (tx, rx) = mpsc::channel();
    super::super::note_issued(100);
    super::super::retire(Box::new(thing(0, &tx)));
    super::super::note_issued(900);
    super::super::retire(Box::new(thing(1, &tx)));
    // The GPU is past the first retire only.
    super::super::take_due_with_compute(100 + super::super::margin(), u64::MAX).free_later();
    super::drain();
    assert_eq!(rx.try_iter().map(|g| g.0).collect::<Vec<_>>(), [0]);
    assert_eq!(super::super::deferred().2, 1);
    super::super::release_all();
    assert_eq!(rx.try_iter().map(|g| g.0).collect::<Vec<_>>(), [1]);
}

/// A GPU that finishes what was issued when it pleases: the two completed values only rise.
static DONE_GFX: AtomicU64 = AtomicU64::new(0);
static DONE_COMPUTE: AtomicU64 = AtomicU64::new(0);

/// Memory that submissions up to `need` may name. Dropping it is freeing it.
struct Memory {
    need: (u64, u64),
    /// What had been issued when it left the guard table (unlisted memory only).
    unlisted: Arc<Mutex<Option<(u64, u64)>>>,
    listed: bool,
    freed: Arc<AtomicUsize>,
    early: Arc<AtomicUsize>,
}

impl Drop for Memory {
    fn drop(&mut self) {
        let done = (DONE_GFX.load(SeqCst), DONE_COMPUTE.load(SeqCst));
        let gone = |n: (u64, u64)| done.0 >= n.0 && done.1 >= n.1;
        let table_ok = !self.listed || self.unlisted.lock().is_some_and(gone);
        if !gone(self.need) || !table_ok {
            self.early.fetch_add(1, SeqCst);
        }
        self.freed.fetch_add(1, SeqCst);
    }
}

/// [`Memory`] that the guard table admits until `unlist`.
struct Import {
    memory: Memory,
}

impl super::super::Unlist for Import {
    fn unlist(&self) -> bool {
        *self.memory.unlisted.lock() = Some((super::super::ISSUED.load(SeqCst), super::super::COMPUTE_ISSUED.load(SeqCst)));
        true
    }
}

/// The rule: retired memory is freed only once the GPU is the margin past what had been issued at retire, however
/// late the free runs, on both timelines; memory the guard table admitted, also with every submission issued before
/// it left the table.
#[test]
fn nothing_is_freed_while_the_gpu_may_still_read_it() {
    let _serial = crate::test_serial::lock();
    super::super::reset_for_test();
    DONE_GFX.store(0, SeqCst);
    DONE_COMPUTE.store(0, SeqCst);
    let (mut gfx, mut compute) = (0, 0);
    let (freed, early) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let mut made = 0;
    let mut seed = 0x9e37_79b9_u64;
    let mut pick = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for _ in 0..40_000 {
        match pick(6) {
            0 => {
                gfx += 1 + pick(40);
                super::super::note_issued(gfx);
            }
            1 => {
                compute += 1 + pick(20);
                super::super::note_compute_issued(compute);
            }
            2 => {
                // The rule: the margin past what was issued (lists recorded and not yet submitted), and all compute.
                let need = (super::super::ISSUED.load(SeqCst) + super::super::margin(), super::super::COMPUTE_ISSUED.load(SeqCst));
                let listed = pick(2) == 0;
                let memory = Memory { need, unlisted: Arc::default(), listed, freed: freed.clone(), early: early.clone() };
                made += 1;
                if listed {
                    super::super::retire_unlisted(Import { memory }, 1);
                } else {
                    super::super::retire(Box::new(memory));
                }
            }
            3 => {
                let (at, to) = (DONE_GFX.load(SeqCst), super::super::ISSUED.load(SeqCst));
                DONE_GFX.store(at + pick((to - at.min(to)) + 1), SeqCst);
            }
            4 => {
                let (at, to) = (DONE_COMPUTE.load(SeqCst), super::super::COMPUTE_ISSUED.load(SeqCst));
                DONE_COMPUTE.store(at + pick((to - at.min(to)) + 1), SeqCst);
            }
            _ => {
                super::super::take_due_with_compute(DONE_GFX.load(SeqCst), DONE_COMPUTE.load(SeqCst)).free_later();
                // Checked before the GPU moves on: a late free would hide an early decision (later is only safer).
                super::drain();
            }
        }
    }
    super::drain();
    let during = freed.load(SeqCst);
    assert!(during > made / 4, "the run freed too little to say anything: {during} of {made}");
    assert_eq!(early.load(SeqCst), 0);
    // The queues go on until everything is due: each thing is freed exactly once.
    for _ in 0..3 {
        let end = (super::super::ISSUED.load(SeqCst) + super::super::margin() + 1, super::super::COMPUTE_ISSUED.load(SeqCst));
        super::super::note_issued(end.0);
        DONE_GFX.store(end.0, SeqCst);
        DONE_COMPUTE.store(end.1, SeqCst);
        super::super::take_due_with_compute(end.0, end.1).free_later();
    }
    super::drain();
    assert_eq!((freed.load(SeqCst), early.load(SeqCst)), (made, 0));
}

struct SharedImport(Arc<()>);

impl super::super::Unlist for SharedImport {
    fn unlist(&self) -> bool {
        Arc::strong_count(&self.0) == 1
    }
}

/// A retired part of memory that a live owner still holds is let go before the issue returns, not behind a busy free
/// thread: otherwise the owner's own retirement would find it "shared", skip the table and free it listed.
#[test]
fn a_shared_owner_is_let_go_by_the_caller_even_while_the_free_thread_is_busy() {
    let _serial = crate::test_serial::lock();
    super::super::reset_for_test();
    let (tx, _rx) = mpsc::channel();
    let (open, gate) = mpsc::channel();
    super::super::retire(Box::new(Thing { gate: Some(gate), dropped: tx.clone(), id: 0 }));
    super::super::take_due_with_compute(super::super::margin(), u64::MAX).free_later();
    let live = Arc::new(());
    super::super::retire_unlisted(SharedImport(Arc::clone(&live)), 1);
    super::super::take_due_with_compute(super::super::margin(), u64::MAX).free_later();
    assert_eq!(Arc::strong_count(&live), 1);
    open.send(()).unwrap();
    super::drain();
}

struct Counted(Arc<AtomicUsize>);

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.fetch_add(1, SeqCst);
    }
}

impl super::super::Unlist for Counted {
    fn unlist(&self) -> bool {
        true
    }
}

/// Each bound to the exact value, which random progress seldom lands on: one short on either timeline frees nothing.
#[test]
fn one_step_short_of_any_bound_frees_nothing() {
    let _serial = crate::test_serial::lock();
    let freed = Arc::new(AtomicUsize::new(0));
    let after = |gfx: u64, compute: u64| {
        super::super::take_due_with_compute(gfx, compute).free_later();
        super::drain();
        freed.load(SeqCst)
    };
    let margin = super::super::margin();

    super::super::reset_for_test();
    super::super::note_issued(100);
    super::super::note_compute_issued(50);
    super::super::retire(Box::new(Counted(freed.clone())));
    assert_eq!(after(100 + margin - 1, 50), 0, "graphics one short");
    assert_eq!(after(100 + margin, 49), 0, "compute one short");
    assert_eq!(after(100 + margin, 50), 1);

    // Guard-table memory waits again, for what had been issued when it left the table.
    super::super::reset_for_test();
    super::super::note_issued(100);
    super::super::note_compute_issued(50);
    super::super::retire_unlisted(Counted(freed.clone()), 1);
    super::super::note_issued(900);
    super::super::note_compute_issued(70);
    assert_eq!(after(100 + margin, 50), 1, "this take only unlists");
    assert_eq!(after(899, 70), 1, "graphics one short of the unlist");
    assert_eq!(after(900, 69), 1, "compute one short of the unlist");
    assert_eq!(after(900, 70), 2);
}
