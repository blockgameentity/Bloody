//! `VICTORY_SHADOW_LARGE_REPAIR` (default on, `=0` = old; runtime, no warm): a list recorded before a *large* range moved into VRAM and issued
//! after it loses nothing.
//!
//! **The hole.** A list names a range by the device address it had when it was recorded. Small ranges are watched for a second before they move and
//! their lists are turned to the shadow at issue (`counters.rs`, `stamp_trace.rs`, `args.rs`, `seal.rs`). Ranges of 256 KiB and more moved at once: a list
//! on its way wrote the host copy behind the shadow, and read there what the GPU no longer writes.
//!
//! **The rule.** The same, but only for a move that is due. A ripe large range that a creation would not refuse at once ([`step`]) enters the watch
//! and stays a candidate; the next tick that finds its lists looked at for `counters::LOOK_MS` moves it, under the seal. The trace is
//! disarmed `AFTER_MS` later: a settled scene pays the one load of a word it paid before. A range that is refused all the same waits longer
//! each time ([`Tries`]), so that none keeps the trace armed (w332).
//!
//! **What is repaired at issue:** slots of root tables (also slots stamped shorter than their view: they keep their length), root pointers (the word in the list's
//! parameter slice), indirect arguments, both sides of buffer copies, index buffers. Bindless heap records are stamped again by the
//! publish (`heap_roots::on_import_retired`) and the recorder's flush, which runs behind the seal.
//!
//! **What stays open:** a list held longer than the look between recording and issue; a range whose lists could not be looked at for [`GIVE_UP`]
//! moves as before (`forced`), and so does one whose seal broke twice (`unsealed`). Both must be 0. A vertex buffer bound before the move is read
//! from the old copy once. A move *home* is not covered. A view or a copy that reaches past an end of the range is neither noted nor counted: a list on
//! its way uses the host copy for it once (the next one sends the shadow home). A list submitted again without a new recording is
//! repaired in its commands only, not in its tables and root pointers (`stamp_trace::take` keeps no sample).
//!
//! Counters `vram_shadow.large_move.{looks,moved,forced,unsealed,backed_off,roots}` (`roots` = root pointers turned to a shadow).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::counters::{self, Moving};

/// A move whose lists could not be looked at for this long goes ahead: a range in system memory costs more than one frame's hole.
const GIVE_UP: Duration = Duration::from_secs(10);
/// The wait after a refused creation, four times as long after each further one.
const BACK_OFF_MS: u64 = 4_000;
/// Refused ranges remembered.
const TRIES_MOST: usize = 256;

static LOOKS: AtomicU64 = AtomicU64::new(0);
static MOVED: AtomicU64 = AtomicU64::new(0);
static FORCED: AtomicU64 = AtomicU64::new(0);
static UNSEALED: AtomicU64 = AtomicU64::new(0);
static BACKED_OFF: AtomicU64 = AtomicU64::new(0);
static ROOTS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Tests: off or on whatever the environment says, on this thread only.
    pub(super) static TEST_OFF: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn on() -> bool {
    #[cfg(test)]
    if let Some(off) = TEST_OFF.with(std::cell::Cell::get) {
        return !off && counters::enabled();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADOW_LARGE_REPAIR").map_or(true, |v| v.trim() != "0") && counters::enabled())
}

/// Whether a range of `len` bytes moves by the rule here.
pub(crate) fn watches(len: u64) -> bool {
    len >= counters::LONGEST && on()
}

/// A large range on its way.
struct Look {
    range: (u64, u64),
    since: Instant,
}

/// Refused creations: `(start, len)`, how many, and until when (ms) it is not tried.
#[derive(Default)]
struct Tries(Vec<((u64, u64), u32, u64)>);

impl Tries {
    fn waits(&self, range: (u64, u64), now: u64) -> bool {
        self.0.iter().any(|t| t.0 == range && now < t.2)
    }

    fn refused(&mut self, range: (u64, u64), now: u64) {
        let until = |n: u32| now + (BACK_OFF_MS << (2 * n.min(6)));
        if let Some(t) = self.0.iter_mut().find(|t| t.0 == range) {
            (t.1, t.2) = (t.1 + 1, until(t.1));
            return;
        }
        let cap = super::knobs::promote_v4::large_tries_most(TRIES_MOST);
        if self.0.len() >= cap {
            self.0.remove(0);
        }
        self.0.push((range, 1, until(0)));
    }
}

static LOOKING: Mutex<Vec<Look>> = Mutex::new(Vec::new());
static TRIES: Mutex<Tries> = Mutex::new(Tries(Vec::new()));

/// What the worker does with a ripe range now.
pub(super) enum Step {
    /// Asked for again next tick.
    Wait,
    /// Not now: it leaves the candidates, and comes back with its next hits.
    Drop,
    /// To the creation, which refuses it at once and says why (it moves nothing unwatched, [`unwatched`]).
    Refuse,
    Move(Moving),
}

/// The step for `[start, start + len)`; no lock is held.
pub(super) fn step(start: u64, len: u64) -> Step {
    let range = (start, len);
    if super::life::obstructed(start, len, false) {
        LOOKING.lock().retain(|l| l.range != range);
        return Step::Refuse;
    }
    if TRIES.lock().waits(range, super::bans::now_ms()) {
        BACKED_OFF.fetch_add(1, Relaxed);
        return Step::Drop;
    }
    let since = {
        let mut looking = LOOKING.lock();
        match looking.iter().find(|l| l.range == range) {
            Some(l) => l.since,
            None => {
                LOOKS.fetch_add(1, Relaxed);
                let since = Instant::now();
                looking.push(Look { range, since });
                since
            }
        }
    };
    if let Some(moving) = counters::begin(start, len) {
        LOOKING.lock().retain(|l| l.range != range);
        return Step::Move(moving);
    }
    if since.elapsed() >= GIVE_UP {
        LOOKING.lock().retain(|l| l.range != range);
        FORCED.fetch_add(1, Relaxed);
        tracing::warn!(start = format_args!("{start:#x}"), len, "VICTORY_SHADOW_LARGE_REPAIR: the lists of this range could not be looked at; it moves all the same");
        return Step::Move(counters::begin_unseen());
    }
    counters::look_at_large(start, len);
    Step::Wait
}

/// The creation of a range that [`step`] let go ended.
pub(super) fn ended(start: u64, len: u64, made: bool) {
    if made {
        MOVED.fetch_add(1, Relaxed);
        // Its lists are looked at and repaired for as long as one recorded before may come.
        counters::look_at_large(start, len);
    } else {
        TRIES.lock().refused((start, len), super::bans::now_ms());
    }
}

/// Whether a creation of `len` bytes must not go on: nobody looked at its lists.
pub(super) fn unwatched(len: u64) -> bool {
    watches(len) && !counters::is_moving()
}

/// Whether the move of `[start, start + len)` is sealed.
pub(super) fn sealed(start: u64, len: u64) -> bool {
    if !watches(len) || !super::wide::sealed(true) {
        return false;
    }
    let ok = !super::wide::gave_up(start);
    UNSEALED.fetch_add(u64::from(!ok), Relaxed);
    ok
}

/// A root pointer was turned to its shadow.
pub(crate) fn note_root() {
    ROOTS.fetch_add(1, Relaxed);
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("looks", &LOOKS), ("moved", &MOVED), ("forced", &FORCED), ("unsealed", &UNSEALED), ("backed_off", &BACKED_OFF), ("roots", &ROOTS)] {
        out.push((format!("vram_shadow.large_move.{n}"), v.load(Relaxed)));
    }
}

/// Tests: a live shadow without a device.
#[cfg(test)]
pub(crate) mod stand_in {
    /// Range, its buffer and its device address.
    pub(crate) static SHADOW: parking_lot::Mutex<Option<((u64, u64), u64, u64)>> = parking_lot::Mutex::new(None);

    /// `((buffer, offset), device address)` of a range inside it; `watched`: only as `moves_watched` has it.
    pub(crate) fn serves(at: u64, len: u64, watched: bool) -> Option<((u64, u64), u64)> {
        let ((start, all), buffer, device) = (*SHADOW.lock())?;
        let inside = at >= start && at + len <= start + all && (!watched || all < super::counters::LONGEST || super::watches(all));
        inside.then(|| ((buffer, at - start), device + (at - start)))
    }
}

#[cfg(test)]
#[path = "tests_large_move.rs"]
pub(crate) mod tests;
