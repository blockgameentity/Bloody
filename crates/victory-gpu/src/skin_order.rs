//! With `VICTORY_SKIN_ALLOC=1`: whether each pre-skinned ped draw reads the skinning output made
//! for it, judged on the CPU for every frame (no image readback).
//!
//! The recording side notes, per list and in order, every skinning dispatch's output range
//! (`crate::skin_alloc`) and every `*PreSkin*` draw's selected allocation (draw record word +84:
//! bits 24-25 the view, bits 0-23 the offset in 16-byte units). [`issued`] replays them in the order
//! the submissions really go to the lane, as writes and reads of title addresses. A read is
//! - `ok`: the newest write that touched its start is the allocation that starts there
//!   (`age` = presents between the two recordings; 2 or more is an old frame's output: `stale`);
//! - `clobbered`: that allocation was there and a later dispatch wrote over it before the draw;
//! - `missing`: nothing issued so far wrote it (`late`: a dispatch issued *after* the draw did);
//! - `unrun`: its dispatch was recorded with no pipeline bound.
//!
//! Counters `skin_order.*`; log lines `skin order` (one per submission with bad reads, first 200).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

use crate::object::This;

#[derive(Clone, Debug)]
pub(crate) enum Event {
    Write { start: u64, end: u64, count: u32, hash: [u8; 8], present: u64, ran: bool },
    Read { start: u64, present: u64 },
}

#[derive(Clone, Copy, Debug)]
struct Live {
    end: u64,
    count: u32,
    present: u64,
    sub: u64,
    ran: bool,
}

/// Who wrote over an allocation, and what it had been.
#[derive(Clone, Copy, Debug)]
struct Dead {
    was: Live,
    by: Live,
    by_start: u64,
    by_hash: [u8; 8],
}

#[derive(Default)]
struct Model {
    live: BTreeMap<u64, Live>,
    dead: HashMap<u64, Dead>,
    /// Reads that found nothing, by start: the submission that read.
    missed: HashMap<u64, u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Verdict {
    Ok,
    Stale,
    Clobbered,
    Missing,
    Unrun,
}

impl Model {
    fn write(&mut self, start: u64, now: Live, hash: [u8; 8]) -> bool {
        let late = self.missed.remove(&start).is_some_and(|sub| now.sub.saturating_sub(sub) <= 64);
        // Ranges that begin before `start` reach over it only if they are live: at most a few.
        let hit: Vec<u64> = self.live.range(..now.end).rev().take(64).filter(|(s, l)| **s >= start || l.end > start).map(|(s, _)| *s).collect();
        for s in hit {
            if let Some(was) = self.live.remove(&s) {
                if s != start {
                    self.dead.insert(s, Dead { was, by: now, by_start: start, by_hash: hash });
                }
            }
        }
        self.dead.remove(&start);
        self.live.insert(start, now);
        late
    }

    fn read(&mut self, start: u64, present: u64, sub: u64) -> Verdict {
        if let Some(l) = self.live.get(&start) {
            return match () {
                () if !l.ran => Verdict::Unrun,
                () if present.saturating_sub(l.present) >= 2 => Verdict::Stale,
                () => Verdict::Ok,
            };
        }
        if self.dead.contains_key(&start) {
            return Verdict::Clobbered;
        }
        self.missed.insert(start, sub);
        Verdict::Missing
    }
}

static EVENTS: Mutex<Option<HashMap<usize, Vec<Event>>>> = Mutex::new(None);
static MODEL: Mutex<Option<Model>> = Mutex::new(None);

static OK: AtomicU64 = AtomicU64::new(0);
static STALE: AtomicU64 = AtomicU64::new(0);
static CLOBBERED: AtomicU64 = AtomicU64::new(0);
static MISSING: AtomicU64 = AtomicU64::new(0);
static UNRUN: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static WRITES: AtomicU64 = AtomicU64::new(0);
static BAD_SUBS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn fields(out: &mut Vec<(String, u64)>) {
    for (name, n) in [
        ("ok", &OK),
        ("stale", &STALE),
        ("clobbered", &CLOBBERED),
        ("missing", &MISSING),
        ("unrun", &UNRUN),
        ("late", &LATE),
        ("writes", &WRITES),
        ("bad_submissions", &BAD_SUBS),
    ] {
        out.push((format!("skin_order.{name}"), n.load(Relaxed)));
    }
}

pub(crate) fn record(list: usize, event: Event) {
    EVENTS.lock().get_or_insert_with(HashMap::new).entry(list).or_default().push(event);
}

/// A list reset: its events go with the recording.
pub(crate) fn forget(list: This) {
    if let Some(m) = EVENTS.lock().as_mut() {
        m.remove(&(list as usize));
    }
}

/// The events of `list`, at its submission.
pub(crate) fn take(list: This) -> Vec<Event> {
    EVENTS.lock().as_mut().and_then(|m| m.remove(&(list as usize))).unwrap_or_default()
}

/// Bytes a vertex takes past its position differ by job (16, or 8 without the history half), and the
/// recording side states the most. Allocations of one submission live together, so each ends where the
/// next one starts at the latest.
fn clip(events: &mut [Event]) {
    let mut starts: Vec<u64> = events.iter().filter_map(|e| if let Event::Write { start, .. } = e { Some(*start) } else { None }).collect();
    starts.sort_unstable();
    for e in events {
        if let Event::Write { start, end, .. } = e
            && let Some(&next) = starts.get(starts.partition_point(|s| s <= start))
        {
            *end = next.min(*end);
        }
    }
}

/// A submission with `events` was issued as `sub` on its lane.
pub(crate) fn issued(mut events: Vec<Event>, sub: u64) {
    if events.is_empty() {
        return;
    }
    clip(&mut events);
    let mut guard = MODEL.lock();
    let model = guard.get_or_insert_with(Model::default);
    let mut bad: Vec<String> = Vec::new();
    let mut tally: BTreeMap<Verdict, u32> = BTreeMap::new();
    let (mut writes, mut late) = (0u32, 0u32);
    for e in events {
        match e {
            Event::Write { start, end, count, hash, present, ran } => {
                writes += 1;
                late += u32::from(model.write(start, Live { end, count, present, sub, ran }, hash));
            }
            Event::Read { start, present } => {
                let v = model.read(start, present, sub);
                *tally.entry(v).or_default() += 1;
                if v != Verdict::Ok && bad.len() < 4 {
                    bad.push(match model.dead.get(&start) {
                        Some(d) if v == Verdict::Clobbered => format!(
                            "{start:#x} read@p{present}: was n={} p{} s{}, written over by {} {:#x} n={} p{} s{}",
                            d.was.count, d.was.present, d.was.sub, String::from_utf8_lossy(&d.by_hash), d.by_start, d.by.count, d.by.present, d.by.sub
                        ),
                        _ => format!("{start:#x} read@p{present}: {v:?} {:?}", model.live.get(&start)),
                    });
                }
            }
        }
    }
    drop(guard);
    let of = |v: Verdict| u64::from(tally.get(&v).copied().unwrap_or(0));
    for (v, n) in [(Verdict::Ok, &OK), (Verdict::Stale, &STALE), (Verdict::Clobbered, &CLOBBERED), (Verdict::Missing, &MISSING), (Verdict::Unrun, &UNRUN)] {
        n.fetch_add(of(v), Relaxed);
    }
    WRITES.fetch_add(u64::from(writes), Relaxed);
    LATE.fetch_add(u64::from(late), Relaxed);
    if !bad.is_empty() || late > 0 {
        let n = BAD_SUBS.fetch_add(1, Relaxed) + 1;
        if n <= 200 {
            tracing::info!(sub, writes, late, ?tally, bad = ?bad, "skin order");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn live(end: u64, present: u64, sub: u64) -> Live {
        Live { end, count: 1, present, sub, ran: true }
    }

    #[test]
    fn allocations_of_one_submission_do_not_reach_into_each_other() {
        let write = |start, end| Event::Write { start, end, count: 1, hash: [0; 8], present: 0, ran: true };
        let mut events = vec![write(0x200, 0x400), Event::Read { start: 0x210, present: 0 }, write(0x100, 0x280)];
        clip(&mut events);
        let ends: Vec<u64> = events.iter().filter_map(|e| if let Event::Write { end, .. } = e { Some(*end) } else { None }).collect();
        assert_eq!(ends, [0x400, 0x200]);
    }

    #[test]
    fn reads_are_judged_in_issue_order() {
        let mut m = Model::default();
        m.write(0x100, live(0x200, 5, 1), [0; 8]);
        assert_eq!(m.read(0x100, 5, 2), Verdict::Ok);
        assert_eq!(m.read(0x100, 7, 2), Verdict::Stale);
        // A later allocation that begins inside it.
        m.write(0x180, live(0x280, 6, 3), [0; 8]);
        assert_eq!(m.read(0x100, 5, 4), Verdict::Clobbered);
        assert_eq!(m.read(0x180, 6, 4), Verdict::Ok);
        // One that begins before and reaches over it.
        m.write(0x100, live(0x190, 7, 5), [0; 8]);
        assert_eq!(m.read(0x180, 6, 6), Verdict::Clobbered);
        assert_eq!(m.read(0x100, 7, 6), Verdict::Ok);
    }

    #[test]
    fn a_dispatch_issued_after_its_draw_is_late() {
        let mut m = Model::default();
        assert_eq!(m.read(0x40, 1, 10), Verdict::Missing);
        assert!(m.write(0x40, live(0x80, 1, 12), [0; 8]));
        assert!(!m.write(0x40, live(0x80, 2, 20), [0; 8]));
    }

    #[test]
    fn a_dispatch_with_no_pipeline_is_unrun() {
        let mut m = Model::default();
        m.write(0x40, Live { ran: false, ..live(0x80, 1, 1) }, [0; 8]);
        assert_eq!(m.read(0x40, 1, 2), Verdict::Unrun);
    }
}
