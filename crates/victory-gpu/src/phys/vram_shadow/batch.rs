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
//! **Bounds** (w407: one batch held the title for 500 ms). A batch has at most the switch's number of members and [`BYTES`], or what the copies so far say
//! takes [`Pace::aim`]; past [`Pace::most`] of copying the rest waits for the next batch (`Why::Later`). It takes no further member once its preparation took [`PREPARE`].
//! It starts in a calm moment (`calm.rs`), and between two batches the title has [`GAP`] to itself. A submission waits at most [`Pace::hold`] for a
//! batch, `seal::HOLD` for a batch of one; then the whole batch gives up with nothing moved, its members stay candidates, and the next one is half as large; each that goes
//! through doubles them again. While one batch moves, the lists of the ranges behind it go on being looked at ([`keep_looked`]). A batch of one that breaks counts against the range (`wide::broke`), so this ends after a few tries. The budget is asked for each member, and counts those before it.
//!
//! **A long queue goes in long batches** ([`Pace`]). Until the last range has moved the GPU runs at a third of its speed, so many short holds cost more than a few long ones: w411
//! moved ~370 MB in 2 s and held submissions 0.54 s in all (125 ms at most), w421 the same in 10 s at 80-90 ms of GPU a frame, 1.25 s of holds.
//!
//! **Few and small ones are gathered**: under [`FEW`] ranges, none of them large, wait up to [`GATHER`] for company, as every batch costs the GPU a drain
//! (w407: 13 of the first 17 batches had one to eight members).
//!
//! Counters `vram_shadow.batch.{moves,members,most,broken,later,gathered,longest_us,copy_bytes,copy_us,copy_max_us}`.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

#[path = "pool_v4.rs"]
pub(super) mod pool_v4;

use super::counters::{self, Moving};
use super::knobs::promote_v4;
use super::large_move::{self, Step};
use super::life::{By, Why, create, live_bytes, obstructed, prepare, standing_blocked};
use super::{calm, gpu_wait, is_medium_len, is_small_len, making, notes, seal, standing, verdict, wide};

/// The most bytes of one batch (a longer range is a batch of its own): ~20 ms of copies.
const BYTES: u64 = 64 << 20;
/// The pages of the first member stay trapped while the others are prepared.
const PREPARE: Duration = Duration::from_millis(100);

/// What the copy of a batch should take, by the rate of those before it, what it may, and the longest a submission waits for a batch of several.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Pace {
    pub(super) aim: Duration,
    most: Duration,
    hold: Duration,
}

/// A few ranges in the middle of a scene: a hitch is what one sees of it.
const SHORT: Pace = Pace { aim: Duration::from_millis(40), most: Duration::from_millis(60), hold: Duration::from_millis(150) };
/// The start of a scene. w419: 12 and 25 ms (460 MB/s) cut 600 MB into 83 batches, w421: 40 and 60 ms into 66, and the GPU ran at 60-90 ms a frame for 15 and 10 s instead of 5.
const LONG: Pace = Pace { aim: Duration::from_millis(130), most: Duration::from_millis(180), hold: seal::HOLD };
/// From this many bytes still to move.
const LONG_FROM: u64 = 48 << 20;

impl Pace {
    pub(super) fn of(left: u64) -> Pace {
        if left >= LONG_FROM { LONG } else { SHORT }
    }
}

/// The least a batch may hold whatever the rate.
const BYTES_LEAST: u64 = 2 << 20;
/// Between two batches of a tick.
const GAP: Duration = Duration::from_millis(10);
/// Fewer ranges than this wait [`GATHER`] for others.
const FEW: usize = 8;
const GATHER: Duration = Duration::from_millis(900);
/// Breaks after which a batch is not halved further (64 members: one is left).
const HALVED_MOST: u32 = 6;

static MOVES: AtomicU64 = AtomicU64::new(0);
static MEMBERS: AtomicU64 = AtomicU64::new(0);
static MOST: AtomicU64 = AtomicU64::new(0);
static BROKEN: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);
static LATER: AtomicU64 = AtomicU64::new(0);
static GATHERED: AtomicU64 = AtomicU64::new(0);
/// Since when few ranges wait for others.
static FEW_SINCE: Mutex<Option<Instant>> = Mutex::new(None);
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
pub(super) struct Bounds {
    members: usize,
    bytes: u64,
}

impl Bounds {
    pub(super) fn halved(members: usize, times: u32, aim: Duration, (bytes, us): (u64, u64)) -> Bounds {
        // Under a few MiB the calls are timed, not the bytes.
        let by_rate = if bytes < BYTES_LEAST { BYTES } else { (u128::from(bytes) * aim.as_micros() / u128::from(us.max(1))) as u64 };
        Bounds { members: (members >> times).max(1), bytes: by_rate.clamp(BYTES_LEAST, BYTES) >> times }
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
    /// Large, and its lists are not looked at for long enough yet: the next tick asks again.
    Wait,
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
                Go::Wait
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
    if !matches!(result, Err(Why::Later)) {
        crate::phys::pool_promote::finish_priority(start, len, false);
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
    if standing_blocked(r.0, r.1, r.2) {
        standing::note_pre_gated();
        return;
    }
    let v4 = promote_v4::enabled();
    let frame = crate::frame::current();
    let now = Instant::now();
    if v4 {
        let cfg = pool_v4::PreGateConfig::from_promote_v4();
        let live = live_bytes();
        let cap = promote_v4::shadow_cap_bytes();
        if pool_v4::PRE_GATE.check(&cfg, frame, 1, r.1, live, cap, r.1, now) != pool_v4::PreDecision::Proceed {
            again(r);
            return;
        }
    }
    let (moved, held) = match go(r) {
        Go::No | Go::Wait => return,
        Go::Refuse => (false, None),
        Go::Move(held) => (true, held),
    };
    let result = create(r.0, r.1, by(r.2));
    if v4 && moved {
        let admitted = !matches!(result, Err(Why::Later));
        let was_tiny = 1 < promote_v4::MIN_BATCH_SHADOWS && r.1 < promote_v4::MIN_BATCH_BYTES;
        let budget_ok = live_bytes().saturating_add(r.1) <= promote_v4::shadow_cap_bytes();
        pool_v4::PRE_GATE.note_settled(frame, now, admitted, was_tiny, budget_ok);
    }
    ended(r, moved, &result);
    drop(held);
}

/// The short ones first. w421: 8 s of ranges of 37 to 4 MB, the longest first, left the GPU at 80-90 ms a frame; `19f092b5` went from 23 ms a dispatch to 0.1 when those
/// of 2 to 4 MB had their turn (its ray lists have 3.7 MB). All ranges up to 4 MB are ~70 MB of the 600.
pub(super) fn in_turn(shared: &mut [Range]) {
    let pv4 = pool_v4::enabled();
    let v3 = crate::phys::pcie_slim_v3::enabled();
    if pv4 {
        let boosted = shared
            .iter()
            .filter(|r| crate::phys::pool_promote::is_priority(r.0, r.1) || pool_v4::is_hot_pool(r.0, r.1))
            .count() as u64;
        if boosted > 1 {
            pool_v4::note_reordered(boosted);
        }
    } else if v3 {
        let prio = shared.iter().filter(|r| crate::phys::pool_promote::is_priority(r.0, r.1)).count() as u64;
        if prio > 1 {
            crate::phys::pcie_slim_v3::note_pool_batch_reordered(prio);
        }
    }
    shared.sort_by_key(|r| {
        let prio = crate::phys::pool_promote::is_priority(r.0, r.1);
        let hot_pool = pv4 && pool_v4::is_hot_pool(r.0, r.1);
        pool_v4::sort_key(pv4, v3, prio, hot_pool, r.1, r.0)
    });
}

/// Pre-gates standing-blocked ranges out of `ripe` before `go()` / `life::prepare()`.
/// Returns `(kept, standing_skipped)`.
pub(super) fn filter_standing(ranges: Vec<Range>) -> (Vec<Range>, usize) {
    let mut kept = Vec::with_capacity(ranges.len());
    let mut skipped = 0usize;
    for r in ranges {
        if standing_blocked(r.0, r.1, r.2) {
            standing::note_pre_gated();
            skipped += 1;
        } else {
            kept.push(r);
        }
    }
    (kept, skipped)
}

/// The ripe ranges of this tick.
pub(super) fn take(ripe: Vec<Range>) {
    let (ripe, _) = filter_standing(ripe);
    let (mut shared, single): (Vec<Range>, Vec<Range>) = ripe.into_iter().partition(|r| members() > 0 && may_share(*r));
    in_turn(&mut shared);
    let pv4 = pool_v4::enabled();
    let large = shared.iter().any(|r| {
        large_move::watches(r.1)
            || crate::phys::pool_promote::is_priority(r.0, r.1)
            || (pv4 && pool_v4::is_hot_pool(r.0, r.1))
            || crate::phys::vram_tiles::written::ring::fast_track(r.0, r.1)
    });
    if waits_for_more(&mut FEW_SINCE.lock(), shared.len(), large, Instant::now()) {
        GATHERED.fetch_add(shared.len() as u64, Relaxed);
        shared.drain(..).for_each(again);
    }
    let mut rest = VecDeque::from(shared);
    let (mut first, mut waiting) = (true, Vec::new());
    while !rest.is_empty() {
        // Pre-gate cooloff / tiny-coalesce / budget BEFORE calm::wait(), go(), or life::prepare()
        // so skipped batches allocate 0 VRAM bytes and bump 0 shadow epochs.
        if promote_v4::enabled() {
            let cfg = pool_v4::PreGateConfig::from_promote_v4();
            let frame = crate::frame::current();
            let live = live_bytes();
            let cap = promote_v4::shadow_cap_bytes();
            let viable: Vec<Range> = rest.iter().copied().filter(|r| !obstructed(r.0, r.1, r.2)).collect();
            if !viable.is_empty() {
                let total_bytes: u64 = viable.iter().chain(&waiting).map(|r| r.1).sum();
                let min_len = viable.iter().map(|r| r.1).min().unwrap_or(0);
                if pool_v4::PRE_GATE.check(&cfg, frame, viable.len(), total_bytes, live, cap, min_len, Instant::now())
                    != pool_v4::PreDecision::Proceed
                {
                    rest.drain(..).for_each(again);
                    break;
                }
            }
        }
        if !std::mem::take(&mut first) {
            std::thread::sleep(GAP);
        }
        if !calm::wait() {
            rest.drain(..).for_each(again);
            break;
        }
        let pace = Pace::of(rest.iter().chain(&waiting).map(|r| r.1).sum());
        let bounds = Bounds::halved(members(), HALVED.load(Relaxed), pace.aim, making::copied());
        if !together(&mut rest, &mut waiting, pace, bounds) {
            rest.drain(..).for_each(again);
            break;
        }
        keep_looked(rest.iter().chain(&waiting));
    }
    single.into_iter().for_each(alone);
}

/// The ranges still to come in this tick, and those that wait for the next, stay in the watch: it forgets one nobody asked for in 4 s, and a tick of many batches takes longer
/// (w419: 34 large ranges fell out, were not let go for 10 s and then moved unseen, `large_move.forced`).
fn keep_looked<'a>(rest: impl Iterator<Item = &'a Range>) {
    for &(start, len, _) in rest {
        look(start, len);
    }
}

fn look(start: u64, len: u64) {
    if large_move::watches(len) {
        counters::look_at_large(start, len);
    } else {
        counters::still_waiting(start, len);
    }
}

/// Whether `n` ranges stay candidates for now; `since`: when the first such few came.
fn waits_for_more(since: &mut Option<Instant>, n: usize, large: bool, now: Instant) -> bool {
    if n == 0 {
        return false;
    }
    let wait = n < FEW && !large && now.duration_since(*since.get_or_insert(now)) < GATHER;
    if !wait {
        *since = None;
    }
    wait
}

/// The range stays a candidate, and looked at.
fn again((start, len, wide): Range) {
    notes::keep_as(start, len, wide);
    look(start, len);
}

/// One batch off the front of `rest`; `waiting` gets the ranges that wait for the next tick.
/// Returns `false` if pre-gating deferred the batch (cooloff / tiny-wait / budget full) so the
/// caller stops draining `rest` for this tick with 0 allocations and 0 shadow epoch bumps.
pub(super) fn together(rest: &mut VecDeque<Range>, waiting: &mut Vec<Range>, pace: Pace, most: Bounds) -> bool {
    let v4 = promote_v4::enabled();
    let pv4 = pool_v4::enabled();
    let frame = crate::frame::current();
    let began = Instant::now();
    let live = live_bytes();
    let cap = if v4 { promote_v4::shadow_cap_bytes() } else { super::budget() };
    let max_members = if v4 { most.members.min(promote_v4::MAX_BATCH_SHADOWS) } else { most.members };
    let max_bytes = if v4 { most.bytes.min(promote_v4::MAX_BATCH_BYTES) } else { most.bytes };
    let room_bytes = cap.saturating_sub(live);
    let picked = if v4 || pv4 {
        pool_v4::pop_selected(rest, pv4, max_members, max_bytes, room_bytes)
    } else {
        let mut out = Vec::new();
        let mut bytes = 0u64;
        while let Some(&r) = rest.front() {
            if !most.takes(out.len(), bytes, r.1, began.elapsed()) {
                break;
            }
            bytes += r.1;
            out.push(rest.pop_front().expect("checked front"));
        }
        out
    };
    if picked.is_empty() {
        return false;
    }
    if v4 {
        let cfg = pool_v4::PreGateConfig::from_promote_v4();
        let viable: Vec<Range> = picked.iter().copied().filter(|r| !obstructed(r.0, r.1, r.2)).collect();
        if !viable.is_empty() {
            let total_bytes: u64 = viable.iter().map(|r| r.1).sum();
            let min_len = viable.iter().map(|r| r.1).min().unwrap_or(0);
            if pool_v4::PRE_GATE.check(&cfg, frame, viable.len(), total_bytes, live, cap, min_len, began)
                != pool_v4::PreDecision::Proceed
            {
                picked.into_iter().for_each(again);
                return false;
            }
        }
    }
    // Dropped together at the end: the first one dropped says that no move is under way.
    let mut held = Vec::new();
    let (mut ranges, mut members, mut refused, mut bytes) = (Vec::new(), Vec::new(), Vec::new(), 0u64);
    for r in picked {
        if !most.takes(members.len(), bytes, r.1, began.elapsed()) {
            again(r);
            continue;
        }
        if standing_blocked(r.0, r.1, r.2) {
            standing::note_pre_gated();
            continue;
        }
        match go(r) {
            Go::No => continue,
            Go::Wait => waiting.push(r),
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
    let mut keep_going = true;
    if !members.is_empty() {
        let settle_began = Instant::now();
        let done = making::settle(&members, true, if members.len() > 1 { pace.hold } else { seal::HOLD }, pace.most, gpu_wait::idle_ungated);
        LONGEST_US.fetch_max(settle_began.elapsed().as_micros() as u64, Relaxed);
        MOVES.fetch_add(1, Relaxed);
        MOST.fetch_max(members.len() as u64, Relaxed);
        let all_later = !done.broke && !done.results.is_empty() && done.results.iter().all(|r| matches!(r, Err(Why::Later)));
        if v4 {
            let was_tiny = members.len() < promote_v4::MIN_BATCH_SHADOWS && bytes < promote_v4::MIN_BATCH_BYTES;
            let budget_ok = live.saturating_add(bytes) <= cap;
            pool_v4::PRE_GATE.note_settled(frame, settle_began, !all_later, was_tiny, budget_ok);
        }
        if done.broke {
            broke(&ranges, done.held_out);
        } else {
            MEMBERS.fetch_add(done.results.iter().filter(|r| r.is_ok()).count() as u64, Relaxed);
            #[allow(deprecated)]
            let _ = HALVED.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1));
            for (r, result) in ranges.iter().zip(&done.results) {
                if matches!(result, Err(Why::Later)) {
                    LATER.fetch_add(1, Relaxed);
                    again(*r);
                } else {
                    ended(*r, true, result);
                }
            }
            if all_later {
                keep_going = false;
            }
        }
    }
    drop(held);
    for r in refused {
        ended(r, false, &create(r.0, r.1, by(r.2)));
    }
    keep_going
}

/// A batch gave up with nothing moved: its ranges stay candidates. `held_out`: a submission waited for it as long as it could, so the next is smaller.
fn broke(ranges: &[Range], held_out: bool) {
    BROKEN.fetch_add(1, Relaxed);
    if held_out {
        if let [(start, ..)] = ranges {
            wide::broke(*start);
        }
        #[allow(deprecated)]
        let _ = HALVED.fetch_update(Relaxed, Relaxed, |n| (n < HALVED_MOST).then_some(n + 1));
    }
    ranges.iter().copied().for_each(again);
}

pub(super) fn counts(out: &mut Vec<(String, u64)>) {
    for (n, v) in [("moves", &MOVES), ("members", &MEMBERS), ("most", &MOST), ("broken", &BROKEN), ("later", &LATER), ("gathered", &GATHERED), ("longest_us", &LONGEST_US)] {
        out.push((format!("vram_shadow.batch.{n}"), v.load(Relaxed)));
    }
    for (n, v) in making::counts() {
        out.push((format!("vram_shadow.batch.{n}"), v));
    }
    pool_v4::counts(out);
}

#[cfg(test)]
#[path = "tests_batch.rs"]
mod tests;
