//! The list-record hooks: a guard around each call, and the cuts that name the parts of a long one.
//!
//! A hook's time is added to this thread's burst of its family when the guard drops, less the stage spans
//! that ran inside it. [`record_part`] cuts a stretch out of the open hook and names it: the time since the
//! hook began (or since the last cut) is the part's, and is no longer the hook's. The parts are held until
//! the guard drops and then join bursts over the hook's own interval, so a hook and its parts are charged in
//! the walk exactly as the uncut hook was: they only divide its time.
//!
//! Cost while the recorder is on: two clock reads a hook and one a cut. Events are one per family per burst,
//! not per call. `VICTORY_CRIT_PARTS=0` leaves the cuts out (default on): the hooks keep their totals and calls, the
//! parts have no rows, and a cut costs two relaxed loads. Use it for a run whose frame rate is the claim. It leaves the
//! small hooks ([`record_small`]: barriers, copies, dynamic state, descriptors, table fills) out as well: their time is
//! then in the title's row, as it was for every run before 2026-12-26.

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use super::event::{self, FAM_RECORD_OTHER};
use super::{LOCAL, burst_add_local, flush_bursts, now_ns, on};
use crate::hook_pmc;

/// Parts one hook call can name; a further one stays in the hook's own time.
const PARTS: usize = 8;

/// The open hook of a thread.
pub(super) struct Open {
    /// `(time, nested stage ns)` at the last cut; time 0 = no hook is open.
    mark: Cell<(u64, u64)>,
    parts: [Cell<(u16, u64)>; PARTS],
    used: Cell<usize>,
}

impl Open {
    pub(super) const fn new() -> Open {
        Open { mark: Cell::new((0, 0)), parts: [const { Cell::new((0, 0)) }; PARTS], used: Cell::new(0) }
    }
}

/// A list-record hook call (`event::FAM_RECORD_*`, `FAM_OTHER_*`): its own time, less the stage spans that ran
/// inside it, is added to this thread's burst of that family.
pub struct RecGuard {
    family: u16,
    begin: u64,
    nested0: u64,
    /// This guard holds the thread's open hook (a hook inside a hook does not: the parts stay the outer one's).
    holds: bool,
    /// `VICTORY_HOOK_PMC` runs: its hook ends with this one.
    pmc: bool,
}

#[inline]
pub fn record_hook(family: u16) -> RecGuard {
    let mut guard = if on() { open(family) } else { RecGuard { family, begin: 0, nested0: 0, holds: false, pmc: false } };
    guard.pmc = hook_pmc::hook_begin(family);
    guard
}

/// [`record_hook`] for a call so short that the two clock reads are a good part of it: left out with
/// `VICTORY_CRIT_PARTS=0`.
#[inline]
pub fn record_small(family: u16) -> RecGuard {
    let mut guard = if on() && parts_on() { open(family) } else { RecGuard { family, begin: 0, nested0: 0, holds: false, pmc: false } };
    guard.pmc = hook_pmc::hook_begin(family);
    guard
}

fn open(family: u16) -> RecGuard {
    let begin = now_ns();
    let (nested0, holds) = LOCAL
        .try_with(|l| {
            let nested = l.nested.get();
            let holds = l.hook.mark.get().0 == 0;
            if holds {
                l.hook.mark.set((begin, nested));
                l.hook.used.set(0);
            }
            (nested, holds)
        })
        .unwrap_or((0, false));
    let family = if family < event::FAMILY_OWN { FAM_RECORD_OTHER } else { family };
    RecGuard { family, begin, nested0, holds, pmc: false }
}

/// `VICTORY_CRIT_PARTS`: 0 = not read yet, 1 = off, 2 = on.
pub(super) static PARTS_ON: AtomicU8 = AtomicU8::new(0);

#[inline]
fn parts_on() -> bool {
    match PARTS_ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init_parts(),
    }
}

#[cold]
fn init_parts() -> bool {
    let on = std::env::var("VICTORY_CRIT_PARTS").map_or(true, |v| !matches!(v.trim(), "0" | "off"));
    PARTS_ON.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Gives the time since the open hook's begin, or its last cut, to `part` (nothing while the recorder is off,
/// outside a hook, or with `VICTORY_CRIT_PARTS=0`).
#[inline]
pub fn record_part(part: u16) {
    let pmc = hook_pmc::part_end(part);
    if on() && parts_on() {
        cut(part);
    }
    if pmc {
        hook_pmc::part_done();
    }
}

fn cut(part: u16) {
    let _ = LOCAL.try_with(|l| {
        let (at, nested_at) = l.hook.mark.get();
        if at == 0 {
            return;
        }
        let now = now_ns();
        let nested = l.nested.get();
        let ns = now.saturating_sub(at).saturating_sub(nested.saturating_sub(nested_at));
        let used = l.hook.used.get();
        match l.hook.parts[..used].iter().find(|p| p.get().0 == part) {
            Some(p) => p.set((part, p.get().1 + ns)),
            None if used < PARTS => {
                l.hook.parts[used].set((part, ns));
                l.hook.used.set(used + 1);
            }
            None => return,
        }
        // Taken out of the hook's own time, as a stage span inside it is.
        l.nested.set(nested + ns);
        l.hook.mark.set((now, nested + ns));
    });
}

impl Drop for RecGuard {
    #[inline]
    fn drop(&mut self) {
        if self.begin != 0 {
            let end = now_ns();
            let _ = LOCAL.try_with(|l| {
                if self.holds {
                    l.hook.mark.set((0, 0));
                    let used = l.hook.used.get();
                    if used != 0 {
                        l.hook.used.set(0);
                        for p in &l.hook.parts[..used] {
                            let (part, ns) = p.get();
                            burst_add_local(l, part, self.begin, end, ns);
                        }
                    }
                }
                let inner = l.nested.get().saturating_sub(self.nested0);
                burst_add_local(l, self.family, self.begin, end, end.saturating_sub(self.begin).saturating_sub(inner));
            });
        }
        if self.pmc {
            hook_pmc::hook_end();
        }
    }
}

/// The title closed a list: the record bursts end here.
pub fn list_closed() {
    if on() {
        flush_bursts();
    }
}
