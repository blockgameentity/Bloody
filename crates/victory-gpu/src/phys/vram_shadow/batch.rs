//! `VICTORY_SHADOW_BATCH` (default 64 members, `=0` = old: one at a time; runtime, no warm): ripe ranges move into VRAM together, behind one GPU wait.
//!
//! **Why.** Every creation waits until the GPU has finished what was issued. At the start of the world ~240 ranges are ripe at once and moved one
//! after the other, each behind a wait of its own: 9.8 s of waits in w403, 12.1 in w404, 11.0 in w381. Until its ranges had their turn, in the random order of a hash
//! map, a kernel wrote over PCIe (`19f092b5`: 20 ms a dispatch against 0.1), and the slow frames made the waits long.
//!
//! **What may share a wait.** Only ranges that are watched and can be sealed ([`may_share`]). A shared move takes longer than a single one, and the seal is what
//! makes that harmless: no list that names a member is issued between the wait and the moment the new address is known. *Every* member is sealed, also the
//! small ones that move unsealed by themselves. The rest (nobody looks at their lists, or their seal broke twice) moves alone, as before.
//!
//! **Bounds.** A batch is at most [`BYTES`] and the switch's number of members, and takes no further member once its preparation took [`PREPARE`]. A submission waits
//! at most `seal::HOLD`; then the whole batch gives up with nothing moved, its members stay candidates, and from then on batches are half as large. A batch of one that breaks counts
//! against the range (`wide::broke`), so this ends after a few tries. The budget is asked for each member, and counts those before it.
//!
//! Counters `vram_shadow.batch.{moves,members,most,broken,longest_us}`.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::counters::{self, Moving};
use super::large_move::{self, Step};
use super::life::{By, Why, create, prepare};
use super::{gpu_wait, is_medium_len, is_small_len, making, notes, verdict, wide};

/// The most bytes of one batch (a longer range is a batch of its own): ~20 ms of copies.
const BYTES: u64 = 64 << 20;
/// The pages of the first member stay trapped while the others are prepared.
const PREPARE: Duration = Duration::from_millis(100);
/// Breaks after which a batch is not halved further (64 members: one is left).
const HALVED_MOST: u32 = 6;

static MOVES: AtomicU64 = AtomicU64::new(0);
static MEMBERS: AtomicU64 = AtomicU64::new(0);
static MOST: AtomicU64 = AtomicU64::new(0);
static BROKEN: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);
static HALVED: AtomicU32 = AtomicU32::new(0);

/// `(start, len, wide)`.
type Range = (u64, u64, bool);

/// The members of a batch; 0: off.
fn members() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("VICTORY_SHADOW_BATCH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64).min(64))
}

/// Whether the lists of the range are looked at before it moves, small and medium ones.
fn watched(len: u64, wide: bool) -> bool {
    (wide || is_small_len(len)) && counters::enabled() || is_medium_len(len) && counters::watches_medium(len)
}

fn may_share((start, len, wide): Range) -> bool {
    (large_move::watches(len) || watched(len, wide)) && wide::sealed(true) && !wide::gave_up(start)
}

/// How far a batch may go.
#[derive(Clone, Copy)]
struct Bounds {
    members: usize,
    bytes: u64,
}

impl Bounds {
    fn halved(members: usize, times: u32) -> Bounds {
        Bounds { members: (members >> times).max(1), bytes: BYTES >> times }
    }

    /// Whether a batch of `n` members and `bytes`, begun `since` ago, takes one of `len` more.
    fn takes(&self, n: usize, bytes: u64, len: u64, since: Duration) -> bool {
        n == 0 || n < self.members && bytes + len <= self.bytes && since < PREPARE
    }
}

/// What becomes of a ripe range now.
enum Go {
    /// Not now.
    No,
    /// To the creation, which refuses it.
    Refuse,
    Move(Option<Moving>),
}

fn go((start, len, wide): Range) -> Go {
    if wide && wide::refused(start, len) {
        return Go::No;
    }
    if large_move::watches(len) {
        return match large_move::step(start, len) {
            Step::Wait => {
                notes::keep(start, len);
                Go::No
            }
            Step::Drop => Go::No,
            Step::Refuse => Go::Refuse,
            Step::Move(moving) => Go::Move(Some(moving)),
        };
    }
    if watched(len, wide) {
        // Lists recorded while nobody looked (or a range the full table does not hold) could not be repaired: the next
        // sighting starts the watch again.
        return counters::begin(start, len).map_or(Go::No, |m| Go::Move(Some(m)));
    }
    Go::Move(None)
}

fn by(wide: bool) -> By {
    if wide { By::Wide } else { By::Lists }
}

/// A creation ended; `moved`: it was let go, not refused beforehand.
fn ended((start, len, _): Range, moved: bool, result: &Result<(), Why>) {
    if moved && large_move::watches(len) {
        large_move::ended(start, len, result.is_ok());
    }
    verdict::attempt(start, len, result);
    match result {
        Ok(()) => counters::moving(),
        Err(why) => {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 24 {
                tracing::info!(start = format_args!("{start:#x}"), len, ?why, "VICTORY_VRAM_SHADOW: no shadow for this range");
            }
        }
    }
}

fn alone(r: Range) {
    let (moved, held) = match go(r) {
        Go::No => return,
        Go::Refuse => (false, None),
        Go::Move(held) => (true, held),
    };
    let result = create(r.0, r.1, by(r.2));
    ended(r, moved, &result);
    drop(held);
}

/// The ripe ranges of this tick.
pub(super) fn take(ripe: Vec<Range>) {
    let (mut shared, single): (Vec<Range>, Vec<Range>) = ripe.into_iter().partition(|r| members() > 0 && may_share(*r));
    // The long ones first: they are what the slow kernels write.
    shared.sort_by_key(|r| (std::cmp::Reverse(r.1), r.0));
    let mut rest = VecDeque::from(shared);
    while !rest.is_empty() {
        together(&mut rest, Bounds::halved(members(), HALVED.load(Relaxed)));
    }
    single.into_iter().for_each(alone);
}

/// One batch off the front of `rest`.
fn together(rest: &mut VecDeque<Range>, most: Bounds) {
    let began = Instant::now();
    // Dropped together at the end: the first one dropped says that no move is under way.
    let mut held = Vec::new();
    let (mut ranges, mut members, mut refused, mut bytes) = (Vec::new(), Vec::new(), Vec::new(), 0);
    while let Some(&r) = rest.front() {
        if !most.takes(members.len(), bytes, r.1, began.elapsed()) {
            break;
        }
        rest.pop_front();
        match go(r) {
            Go::No => continue,
            // Not while another range's move is under way: the creation asks for that.
            Go::Refuse => refused.push(r),
            Go::Move(m) => {
                held.push(m);
                match prepare(r.0, r.1, by(r.2)) {
                    Ok(sh) => {
                        bytes += r.1;
                        ranges.push(r);
                        members.push(sh);
                    }
                    Err(why) => ended(r, true, &Err(why)),
                }
            }
        }
    }
    if !members.is_empty() {
        let began = Instant::now();
        let done = making::settle(&members, true, gpu_wait::idle_ungated);
        LONGEST_US.fetch_max(began.elapsed().as_micros() as u64, Relaxed);
        MOVES.fetch_add(1, Relaxed);
        MOST.fetch_max(members.len() as u64, Relaxed);
        if done.broke {
            broke(&ranges);
        } else {
            MEMBERS.fetch_add(done.results.iter().filter(|r| r.is_ok()).count() as u64, Relaxed);
            for (r, result) in ranges.iter().zip(&done.results) {
                ended(*r, true, result);
            }
        }
    }
    drop(held);
    for r in refused {
        ended(r, false, &create(r.0, r.1, by(r.2)));
    }
}

/// A batch gave up with nothing moved: its ranges stay candidates, and looked at.
fn broke(ranges: &[Range]) {
    BROKEN.fetch_add(1, Relaxed);
    if let [(start, ..)] = ranges {
        wide::broke(*start);
    }
    let _ = HALVED.try_update(Relaxed, Relaxed, |n| (n < HALVED_MOST).then_some(n + 1));
    for &(start, len, wide) in ranges {
        notes::keep_as(start, len, wide);
        if large_move::watches(len) {
            counters::look_at_large(start, len);
        } else {
            counters::still_waiting(start, len);
        }
    }
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("moves", &MOVES), ("members", &MEMBERS), ("most", &MOST), ("broken", &BROKEN), ("longest_us", &LONGEST_US)] {
        out.push((format!("vram_shadow.batch.{n}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "tests_batch.rs"]
mod tests;
