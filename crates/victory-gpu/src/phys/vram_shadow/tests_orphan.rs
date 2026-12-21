//! Two shadows of one title buffer whose starts differ by a few hundred bytes have the *same* whole pages (their
//! interiors are `[roundup(start), rounddown(end))`), so they share every page and every trap count. w222 had exactly
//! that churn over `0xfae6a000..0xfaf6a000` (starts `0xa410`, `0xa370`, ...: the title moves the buffer a little each
//! frame) and then an access violation on a page nobody held.
//!
//! The literal reading ("two live shadows share pages") cannot happen: [`Snapshot::with`] refuses overlapping bytes
//! (`table.rs`), so only *consecutive* shadows share pages, A first, B after A left the book. What can go wrong is a
//! late step of A's life landing on B's pages. This model runs the real [`Life`] and [`Hold`] against a page table and
//! real [`Trap`] counts and enumerates every interleaving of A's creator, a faulting thread that is descheduled between
//! winning the abort and acting on it, and B's creation, checking after each step that no page is closed with no count
//! (an orphan: the fast path of the SIGSEGV handler answers "not ours") and that B's pages stay closed while B lives.

use std::cell::RefCell;
use std::collections::BTreeSet;

use victory_devmem::GRANULE;
use victory_devmem::park::Trap;

use super::hold::Hold;
use super::home::{Entry, Life, entry};

const PAGE: u64 = 4096;
/// The shared interior of both shadows: whole pages `[0xfae6b000, 0xfaf6a000)` (A starts at 0xfae6a410, B at 0xfae6a370).
const LO: u64 = 0xfae6_b000;
const N: u64 = 0xfaf6_a000 - LO;

/// The page table and the trap's counts, as `vram_host::protect` / `unprotect` drive them: counts first then `mprotect`
/// to close, `mprotect` first then counts to open.
struct Sim {
    trap: Trap,
    none: RefCell<BTreeSet<u64>>,
}

fn each_granule(lo: u64, n: u64, mut f: impl FnMut(u64)) {
    for g in lo / GRANULE..(lo + n).div_ceil(GRANULE) {
        f(g * GRANULE);
    }
}

impl Sim {
    fn new() -> Sim {
        Sim { trap: Trap::new().expect("eventfd"), none: RefCell::new(BTreeSet::new()) }
    }
    fn protect(&self) -> Result<(), String> {
        each_granule(LO, N, |g| self.trap.protected(g));
        self.none.borrow_mut().extend((LO..LO + N).step_by(PAGE as usize));
        Ok(())
    }
    fn unprotect(&self) {
        self.none.borrow_mut().retain(|p| !(LO..LO + N).contains(p));
        each_granule(LO, N, |g| self.trap.unprotected(g));
    }
    /// Closed pages no count covers: the next write there is an unhandled access violation.
    fn orphans(&self) -> usize {
        self.none.borrow().iter().filter(|&&p| !self.trap.is_watched(p)).count()
    }
    fn closed(&self) -> usize {
        self.none.borrow().len()
    }
}

struct World {
    sim: Sim,
    once: bool,
    a_life: Life,
    a_hold: Hold,
    a_unlisted: bool,
    b_hold: Hold,
    b_live: bool,
    /// What the faulting thread decided at its first step.
    t1: Option<Entry>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// A's creator: the protect.
    AArm,
    /// A's creator: the checks after it (aborted: bail and give the pages back; else A goes live and later goes home by a fault).
    ACheck,
    /// The faulting thread: wins (or loses) the race for A's state.
    T1Entry,
    /// The faulting thread, after it was descheduled: acts on what it decided.
    T1Act,
    /// B's creator, once A has left the book.
    BArm,
}

impl World {
    fn new(once: bool) -> World {
        World { sim: Sim::new(), once, a_life: Life::new(), a_hold: Hold::default(), a_unlisted: false, b_hold: Hold::default(), b_live: false, t1: None }
    }

    fn enabled(&self, s: Step) -> bool {
        s != Step::BArm || self.a_unlisted
    }

    fn release_a(&self) {
        self.a_hold.release_with(self.once, || self.sim.unprotect());
    }

    fn run(&mut self, s: Step) {
        match s {
            Step::AArm => {
                self.a_hold.arm(|| self.sim.protect()).unwrap();
            }
            Step::ACheck => {
                if self.a_life.is_aborted() {
                    // `finish_aborted`: the creator's own cleanup, then off the books.
                    self.release_a();
                    self.a_unlisted = true;
                } else {
                    assert!(self.a_life.go_live());
                }
            }
            Step::T1Entry => self.t1 = Some(entry(&self.a_life)),
            Step::T1Act => match self.t1.take().unwrap() {
                Entry::Abort { .. } => self.release_a(),
                Entry::Demote => {
                    // `demote` of a live shadow: readback, pages open, off the books.
                    assert!(self.a_life.begin_demote());
                    self.release_a();
                    self.a_unlisted = true;
                }
            },
            Step::BArm => {
                self.b_hold.arm(|| self.sim.protect()).unwrap();
                self.b_live = true;
            }
        }
    }

    /// What must hold after every step; `Err` names the first violation.
    fn check(&self) -> Result<(), String> {
        if self.sim.orphans() != 0 {
            return Err(format!("{} pages closed with no count", self.sim.orphans()));
        }
        if self.b_live && self.sim.closed() != (N / PAGE) as usize {
            return Err(format!("B is live but only {} of {} pages are closed: A's late release opened them", self.sim.closed(), N / PAGE));
        }
        Ok(())
    }
}

const CREATOR: [Step; 3] = [Step::AArm, Step::ACheck, Step::BArm];
const FAULTER: [Step; 2] = [Step::T1Entry, Step::T1Act];

/// A fresh world after `prefix`, and the first violation seen on the way.
fn replay(prefix: &[Step], once: bool) -> (World, Result<(), String>) {
    let mut w = World::new(once);
    let mut verdict = Ok(());
    for &s in prefix {
        assert!(w.enabled(s), "{prefix:?}: {s:?} is not enabled");
        w.run(s);
        verdict = verdict.and(w.check().map_err(|e| format!("after {s:?} in {prefix:?}: {e}")));
    }
    (w, verdict)
}

/// Every schedule of the creator `[AArm, ACheck, BArm]` and the faulting thread `[T1Entry, T1Act]` (each thread in its
/// own order, any interleaving; the creator cannot start B before A is off the books), each run to the end and then
/// B's demotion, which must open every page and empty the bucket.
fn explore(once: bool) -> (usize, Vec<String>) {
    fn dfs(prefix: &mut Vec<Step>, once: bool, runs: &mut usize, failures: &mut Vec<String>) {
        let c = prefix.iter().filter(|s| CREATOR.contains(s)).count();
        let f = prefix.len() - c;
        if c == CREATOR.len() && f == FAULTER.len() {
            let (w, verdict) = replay(prefix, once);
            *runs += 1;
            let mut verdict = verdict;
            w.b_hold.release_with(once, || w.sim.unprotect());
            let counted = w.sim.trap.any_watched(LO, LO + N);
            if verdict.is_ok() && (w.sim.closed() != 0 || counted) {
                verdict = Err(format!("after B went home in {prefix:?}: {} pages closed, bucket counted: {counted}", w.sim.closed()));
            }
            if let Err(e) = verdict {
                failures.push(e);
            }
            return;
        }
        let (w, _) = replay(prefix, once);
        for next in [CREATOR.get(c), FAULTER.get(f)].into_iter().flatten() {
            if w.enabled(*next) {
                prefix.push(*next);
                dfs(prefix, once, runs, failures);
                prefix.pop();
            }
        }
    }
    let (mut runs, mut failures) = (0, Vec::new());
    dfs(&mut Vec::new(), once, &mut runs, &mut failures);
    (runs, failures)
}

#[test]
fn consecutive_shadows_with_other_starts_share_their_pages_and_their_counts() {
    use super::plan::Plan;
    let a = Plan::of(0xfae6_a410, 1 << 20, 4096, 1 << 30, 1).unwrap();
    let b = Plan::of(0xfae6_a370, 1 << 20, 4096, 1 << 30, 1).unwrap();
    assert_eq!(a.interior(), b.interior(), "same whole pages: every page and every count is shared");
    assert_eq!(a.interior(), (LO, N));
    // Both span the same 2 MiB bucket of the trap: one holder's release is every other holder's loss.
    assert_eq!(a.lo >> 21, (a.hi - 1) >> 21);
    // ...and they can never be live together: the book refuses overlapping bytes.
    let snap = super::table::Snapshot::default().with(a, 1).unwrap();
    assert_eq!(snap.with(b, 2), Err(super::table::Overlap(1)));
}

#[test]
fn no_interleaving_of_an_aborted_creation_and_the_next_shadow_leaves_an_orphan_page() {
    let (runs, failures) = explore(true);
    assert!(runs >= 8, "{runs} schedules");
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The same enumeration with the pre-`VICTORY_SHADOW_TRAP_ONCE` release (every abort gives the counts back again): the
/// model sees the steal (B live with open pages, bucket counts gone), so a pass above is not an empty check.
#[test]
fn the_old_release_every_time_is_caught_by_the_same_model() {
    let (runs, failures) = explore(false);
    assert!(runs >= 8, "{runs} schedules");
    assert!(!failures.is_empty(), "the model must see the steal of the old behaviour");
    assert!(failures.iter().any(|f| f.contains("A's late release opened them")), "{failures:#?}");
}
