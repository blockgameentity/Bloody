//! Several ranges through one move, beside submissions that write them. The members are stand-ins; the seal and the order of steps are the real ones.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};

use super::*;

/// A range of one word: its host copy, its copy in VRAM, and whether lists are turned to the latter.
struct Word {
    at: u64,
    gate: Mutex<State>,
    host: AtomicU64,
    vram: AtomicU64,
    known: AtomicBool,
    aborted: AtomicBool,
    fails: bool,
    made: AtomicBool,
}

const LEN: u64 = 0x1000;

impl Word {
    fn new(i: u64) -> Word {
        Word { at: 0x6c00_0000_0000 + i * 0x10_0000, gate: Mutex::new(State::Creating), host: 100.into(), vram: 0.into(), known: false.into(), aborted: false.into(), fails: false, made: false.into() }
    }

    fn write(&self) {
        let at = self.at + 64;
        let _issuing = seal::enter(|s, e| s <= at && at < e);
        // The repair at issue: to the shadow if its address is known.
        let to = if self.known.load(SeqCst) { &self.vram } else { &self.host };
        std::thread::yield_now();
        to.fetch_add(1, SeqCst);
    }

    /// What the title finds in the range now.
    fn truth(&self) -> u64 {
        if *self.gate.lock() == State::Live { self.vram.load(SeqCst) } else { self.host.load(SeqCst) }
    }
}

impl Member for Word {
    fn gate(&self) -> &Mutex<State> {
        &self.gate
    }

    fn range(&self) -> (u64, u64) {
        (self.at, self.at + LEN)
    }

    fn aborted(&self) -> bool {
        self.aborted.load(SeqCst)
    }

    fn fill(&self) -> Result<(), Why> {
        assert!(self.gate.try_lock().is_none(), "a loader must wait from here on");
        if self.fails {
            return Err(Why::Slow);
        }
        self.vram.store(self.host.load(SeqCst), SeqCst);
        std::thread::sleep(Duration::from_micros(200));
        Ok(())
    }

    fn go_live(&self) -> Result<(), Why> {
        assert!(self.gate.try_lock().is_none());
        if self.aborted() { Err(Why::Aborted) } else { Ok(()) }
    }

    fn give_up(&self, gate: &mut State, why: Why) -> Why {
        *gate = State::Gone;
        why
    }

    fn publish(&self) {
        assert!(self.gate.try_lock().is_some(), "no gate is held while the import table is waited for");
        self.known.store(true, SeqCst);
    }

    fn is_live(&self) -> bool {
        *self.gate.lock() == State::Live
    }

    fn retract(&self) {
        self.known.store(false, SeqCst);
    }

    fn made(&self) {
        self.made.store(true, SeqCst);
    }
}

/// The GPU wait: the backlog, the seal, the lanes. The gates are open meanwhile.
fn idle(gates: &mut [MutexGuard<'_, State>], seal: &mut dyn FnMut() -> bool) -> bool {
    std::thread::sleep(Duration::from_millis(1));
    super::super::gpu_wait::tests::with_open(gates, seal) && {
        std::thread::sleep(Duration::from_millis(1));
        true
    }
}

/// `words` moved beside four threads that write them; every write must be in the copy that counts afterwards.
fn beside_writers(words: &[Word], sealed: bool, copy_most: Duration) -> (Settled, bool) {
    let (stop, written) = (AtomicBool::new(false), words.iter().map(|_| AtomicU64::new(100)).collect::<Vec<_>>());
    let done = std::thread::scope(|s| {
        for t in 0..4usize {
            let (stop, written) = (&stop, &written);
            s.spawn(move || {
                let mut i = t;
                while !stop.load(SeqCst) {
                    i = (i * 5 + 3) % words.len();
                    words[i].write();
                    written[i].fetch_add(1, SeqCst);
                    i += t;
                }
            });
        }
        let done = settle(words, sealed, seal::HOLD, copy_most, idle);
        std::thread::sleep(Duration::from_millis(1));
        stop.store(true, SeqCst);
        done
    });
    let whole = words.iter().zip(&written).all(|(w, n)| w.truth() == n.load(SeqCst));
    (done, whole)
}

#[test]
fn no_write_is_lost_while_several_ranges_move_behind_one_wait() {
    let _serial = crate::test_serial::lock();
    for round in 0..20 {
        let mut words: Vec<Word> = (0..7).map(Word::new).collect();
        words[2].fails = true;
        words[4].aborted = AtomicBool::new(true);
        let (done, whole) = beside_writers(&words, true, Duration::MAX);
        assert!(!done.broke && whole, "round {round}");
        for (i, (w, r)) in words.iter().zip(&done.results).enumerate() {
            let made = i != 2 && i != 4;
            assert_eq!((r.is_ok(), w.known.load(SeqCst), w.made.load(SeqCst)), (made, made, made), "member {i}");
        }
        assert!(matches!((&done.results[2], &done.results[4]), (Err(Why::Slow), Err(Why::Aborted))));
    }
    // The model sees the hole that the seal closes.
    assert!((0..40).any(|_| !beside_writers(&(0..7).map(Word::new).collect::<Vec<_>>(), false, Duration::MAX).1));
}

#[test]
fn no_write_is_lost_when_a_batch_puts_members_off() {
    let _serial = crate::test_serial::lock();
    for round in 0..40 {
        let words: Vec<Word> = (0..7).map(Word::new).collect();
        let (done, whole) = beside_writers(&words, true, Duration::ZERO);
        assert!(!done.broke && whole, "round {round}");
        assert!(done.results.iter().any(|r| matches!(r, Err(Why::Later))), "round {round}");
    }
}

#[test]
fn a_broken_seal_leaves_every_member_where_it_was() {
    let _serial = crate::test_serial::lock();
    let words: Vec<Word> = (0..3).map(Word::new).collect();
    let done = std::thread::scope(|s| {
        settle(&words, true, seal::HOLD, Duration::MAX, |gates, seal| {
            let ok = idle(gates, seal);
            // The GPU waits for a point that only the held submission makes.
            s.spawn(|| words[1].write()).join().unwrap();
            ok
        })
    });
    assert!(done.broke && done.results.iter().all(|r| matches!(r, Err(Why::Aborted))));
    assert_eq!(words.iter().map(Word::truth).collect::<Vec<_>>(), [100, 101, 100]);
    assert!(words.iter().all(|w| !w.known.load(SeqCst) && *w.gate.lock() == State::Gone));
}

#[test]
fn a_gpu_that_does_not_idle_gives_all_back() {
    let words: Vec<Word> = (0..3).map(Word::new).collect();
    let done = settle(&words, false, seal::HOLD, Duration::MAX, |_, seal| {
        assert!(seal());
        false
    });
    assert!(!done.broke && done.results.iter().all(|r| matches!(r, Err(Why::Device(_)))));
    assert!(words.iter().all(|w| *w.gate.lock() == State::Gone));
}

/// A range that a touch brings home as soon as its gate opens: before its own window is in.
struct Touched<'a> {
    word: Word,
    goes_home: bool,
    /// All of them.
    windows: &'a [AtomicBool],
    me: usize,
}

impl Member for Touched<'_> {
    fn gate(&self) -> &Mutex<State> {
        self.word.gate()
    }

    fn range(&self) -> (u64, u64) {
        self.word.range()
    }

    fn aborted(&self) -> bool {
        false
    }

    fn fill(&self) -> Result<(), Why> {
        self.word.fill()
    }

    fn go_live(&self) -> Result<(), Why> {
        self.word.go_live()
    }

    fn give_up(&self, gate: &mut State, why: Why) -> Why {
        self.word.give_up(gate, why)
    }

    fn publish(&self) {
        // The window of a range that went home must not wait for the others' (each may wait for the import table): a list recorded meanwhile
        // writes a buffer nobody reads.
        assert!(!self.windows[0].load(SeqCst) || self.me == 0, "the first one's dead window is still in");
        if self.goes_home {
            *self.word.gate.lock() = State::Gone;
        }
        self.windows[self.me].store(true, SeqCst);
    }

    fn is_live(&self) -> bool {
        *self.word.gate.lock() == State::Live
    }

    fn retract(&self) {
        self.windows[self.me].store(false, SeqCst);
    }

    fn made(&self) {
        self.word.made();
    }
}

#[test]
fn a_member_that_went_home_before_its_window_was_in_leaves_none_behind() {
    let _serial = crate::test_serial::lock();
    let windows: Vec<AtomicBool> = (0..3).map(|_| AtomicBool::new(false)).collect();
    let members: Vec<Touched> = (0..3).map(|me| Touched { word: Word::new(me as u64), goes_home: me == 0, windows: &windows, me }).collect();
    let done = settle(&members, true, seal::HOLD, Duration::MAX, idle);
    assert!(!done.broke && done.results.iter().all(Result::is_ok));
    assert_eq!(windows.iter().map(|w| w.load(SeqCst)).collect::<Vec<_>>(), [false, true, true]);
}

#[test]
fn a_copy_that_takes_too_long_leaves_the_rest_for_the_next_batch() {
    let _serial = crate::test_serial::lock();
    let words: Vec<Word> = (0..4).map(Word::new).collect();
    let done = settle(&words, true, seal::HOLD, Duration::ZERO, idle);
    assert!(!done.broke && done.results[0].is_ok(), "one is always copied");
    for (w, r) in words.iter().zip(&done.results).skip(1) {
        assert!(matches!(r, Err(Why::Later)));
        assert!(*w.gate.lock() == State::Gone && !w.known.load(SeqCst), "where it was");
    }
    assert!(copied().0 >= LEN);
}

#[test]
fn a_submission_that_is_stuck_ahead_of_the_seal_is_not_the_batchs_size() {
    let _serial = crate::test_serial::lock();
    let words: Vec<Word> = (0..2).map(Word::new).collect();
    let stuck = seal::enter(|_, _| false);
    let done = settle(&words, true, seal::HOLD, Duration::MAX, idle);
    assert!(done.broke && !done.held_out);
    drop(stuck);
    let done = settle(&(2..4).map(Word::new).collect::<Vec<_>>(), true, Duration::from_millis(1), Duration::MAX, |gates, seal| {
        idle(gates, seal) && {
            drop(seal::enter(|_, _| true));
            true
        }
    });
    assert!(done.broke && done.held_out);
}

/// Copied together: no member fills by itself.
struct Shared(Word);

impl Member for Shared {
    fn gate(&self) -> &Mutex<State> {
        self.0.gate()
    }

    fn range(&self) -> (u64, u64) {
        self.0.range()
    }

    fn aborted(&self) -> bool {
        self.0.aborted()
    }

    fn fill(&self) -> Result<(), Why> {
        unreachable!("the shared copy did it")
    }

    fn fill_all(members: &[Self], _: Duration, stop: &(dyn Fn() -> bool + Sync)) -> Option<Vec<Result<(), Why>>> {
        assert!(!stop());
        let fates = [|| Ok(()), || Err(Why::Later), || Err(Why::Device("lost".into())), || Ok(())];
        Some(members.iter().zip(fates).map(|(m, r)| r().and_then(|()| m.0.fill())).collect())
    }

    fn go_live(&self) -> Result<(), Why> {
        self.0.go_live()
    }

    fn give_up(&self, gate: &mut State, why: Why) -> Why {
        self.0.give_up(gate, why)
    }

    fn publish(&self) {
        self.0.publish();
    }

    fn is_live(&self) -> bool {
        self.0.is_live()
    }

    fn retract(&self) {
        self.0.retract();
    }

    fn made(&self) {
        self.0.made();
    }
}

#[test]
fn what_a_shared_copy_says_of_each_member_is_what_becomes_of_it() {
    let _serial = crate::test_serial::lock();
    let words: Vec<Shared> = (0..4).map(|i| Shared(Word::new(i))).collect();
    let done = settle(&words, true, seal::HOLD, Duration::ZERO, idle);
    assert!(!done.broke && matches!(done.results[..], [Ok(()), Err(Why::Later), Err(Why::Device(_)), Ok(())]));
    for (i, w) in words.iter().enumerate() {
        let live = i == 0 || i == 3;
        assert_eq!((w.is_live(), w.0.known.load(SeqCst), w.0.vram.load(SeqCst)), (live, live, if live { 100 } else { 0 }), "member {i}");
    }
}
