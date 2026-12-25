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
//!
//! The one line to read is **`skin verdict`**, every 5 s, about the reads since the line before (so
//! the warm-up's unrun dispatches do not colour a later window): `yes` = every pre-skinned draw read
//! its own frame's (or the previous frame's) skinning output in issue order, `no` = at least one did
//! not, `unknown` = nothing to judge, or more than 1 % of the dispatches and draws could not be read.
//! It judges the CPU issue order only, not the contents or the GPU's execution order.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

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

const LATE_WINDOW: u64 = 64;

#[derive(Default)]
struct Model {
    live: BTreeMap<u64, Live>,
    dead: HashMap<u64, Dead>,
    /// Reads that found nothing, by start: the monotonic `issue_seq` that read.
    missed: HashMap<u64, u64>,
    /// Maximum byte length among allocations inserted into `live` so overlap checks never miss
    /// an older large range buried behind more than 64 smaller allocations.
    max_len: u64,
    /// Last `issue_seq` used for periodic pruning of stale `missed` entries.
    last_prune: u64,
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
    fn write(&mut self, start: u64, now: Live, hash: [u8; 8], issue_seq: u64) -> bool {
        let late = self.missed.remove(&start).is_some_and(|seq| issue_seq.saturating_sub(seq) <= LATE_WINDOW);
        let lo = start.saturating_sub(self.max_len).min(now.end);
        let hit: Vec<u64> = self
            .live
            .range(lo..now.end)
            .filter(|&(&s, l)| s >= start || l.end > start)
            .map(|(&s, _)| s)
            .collect();
        for s in hit {
            if let Some(was) = self.live.remove(&s)
                && s != start
            {
                self.dead.insert(s, Dead { was, by: now, by_start: start, by_hash: hash });
            }
        }
        self.dead.remove(&start);
        self.max_len = self.max_len.max(now.end.saturating_sub(start));
        self.live.insert(start, now);
        self.prune_missed(issue_seq);
        late
    }

    fn read(&mut self, start: u64, present: u64, issue_seq: u64) -> Verdict {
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
        self.missed.insert(start, issue_seq);
        self.prune_missed(issue_seq);
        Verdict::Missing
    }

    /// Returns a live allocation strictly containing `start`, exposing misaligned selector reads.
    fn containing(&self, start: u64) -> Option<(u64, Live)> {
        let lo = start.saturating_sub(self.max_len);
        self.live.range(lo..start).rev().find(|&(_, l)| l.end > start).map(|(&s, &l)| (s, l))
    }

    fn prune_missed(&mut self, issue_seq: u64) {
        if self.missed.len() > 256 && issue_seq.saturating_sub(self.last_prune) >= LATE_WINDOW {
            self.last_prune = issue_seq;
            self.missed.retain(|_, &mut seq| issue_seq.saturating_sub(seq) <= LATE_WINDOW);
        }
    }
}

static EVENTS: Mutex<Option<HashMap<usize, Vec<Event>>>> = Mutex::new(None);
static EVENTS_NONEMPTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MODEL: Mutex<Option<Model>> = Mutex::new(None);
static ISSUE_SEQ: AtomicU64 = AtomicU64::new(0);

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

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Totals {
    ok: u64,
    stale: u64,
    clobbered: u64,
    missing: u64,
    unrun: u64,
    late: u64,
    writes: u64,
    unread: u64,
}

impl Totals {
    fn since(self, then: Totals) -> Totals {
        Totals {
            ok: self.ok - then.ok,
            stale: self.stale - then.stale,
            clobbered: self.clobbered - then.clobbered,
            missing: self.missing - then.missing,
            unrun: self.unrun - then.unrun,
            late: self.late - then.late,
            writes: self.writes - then.writes,
            unread: self.unread - then.unread,
        }
    }

    fn reads(self) -> u64 {
        self.ok + self.stale + self.clobbered + self.missing + self.unrun
    }

    fn answer(self) -> &'static str {
        let reads = self.reads();
        match () {
            () if reads == 0 || self.unread * 100 > reads + self.writes => "unknown",
            () if reads > self.ok => "no",
            () => "yes",
        }
    }
}

/// A title present; `unread` is the running count of dispatches and draws nothing could be read of.
pub(crate) fn tick(unread: u64) {
    static LAST: Mutex<Option<(Instant, Totals)>> = Mutex::new(None);
    let mut last = LAST.lock();
    let now = Instant::now();
    if last.is_some_and(|(at, _)| now.duration_since(at).as_secs() < 5) {
        return;
    }
    let of = |n: &AtomicU64| n.load(Relaxed);
    let total = Totals {
        ok: of(&OK),
        stale: of(&STALE),
        clobbered: of(&CLOBBERED),
        missing: of(&MISSING),
        unrun: of(&UNRUN),
        late: of(&LATE),
        writes: of(&WRITES),
        unread,
    };
    let w = total.since(last.map_or_else(Totals::default, |(_, t)| t));
    *last = Some((now, total));
    tracing::info!(
        reads = w.reads(),
        ok = w.ok,
        stale = w.stale,
        clobbered = w.clobbered,
        missing = w.missing,
        unrun = w.unrun,
        late = w.late,
        writes = w.writes,
        unread = w.unread,
        "skin verdict: {}",
        w.answer()
    );
}

pub(crate) fn record(list: usize, event: Event) {
    EVENTS.lock().get_or_insert_with(HashMap::new).entry(list).or_default().push(event);
    EVENTS_NONEMPTY.store(true, std::sync::atomic::Ordering::Release);
}

/// A list reset: its events go with the recording.
pub(crate) fn forget(list: This) {
    if !EVENTS_NONEMPTY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    if let Some(m) = EVENTS.lock().as_mut() {
        m.remove(&(list as usize));
        if m.is_empty() {
            EVENTS_NONEMPTY.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

/// The events of `list`, at its submission.
pub(crate) fn take(list: This) -> Vec<Event> {
    if !EVENTS_NONEMPTY.load(std::sync::atomic::Ordering::Acquire) {
        return Vec::new();
    }
    let mut guard = EVENTS.lock();
    let Some(m) = guard.as_mut() else {
        return Vec::new();
    };
    let out = m.remove(&(list as usize)).unwrap_or_default();
    if m.is_empty() {
        EVENTS_NONEMPTY.store(false, std::sync::atomic::Ordering::Release);
    }
    out
}

/// A submission with `events` was issued as `sub` on its lane.
pub(crate) fn issued(events: Vec<Event>, sub: u64) {
    if events.is_empty() {
        return;
    }
    let issue_seq = ISSUE_SEQ.fetch_add(1, Relaxed) + 1;
    let mut guard = MODEL.lock();
    let model = guard.get_or_insert_with(Model::default);
    let mut bad: Vec<String> = Vec::new();
    let mut tally: BTreeMap<Verdict, u32> = BTreeMap::new();
    let (mut writes, mut late) = (0u32, 0u32);
    for e in events {
        match e {
            Event::Write { start, end, count, hash, present, ran } => {
                writes += 1;
                late += u32::from(model.write(start, Live { end, count, present, sub, ran }, hash, issue_seq));
            }
            Event::Read { start, present } => {
                let v = model.read(start, present, issue_seq);
                *tally.entry(v).or_default() += 1;
                if v != Verdict::Ok && bad.len() < 4 {
                    bad.push(match v {
                        Verdict::Clobbered => match model.dead.get(&start) {
                            Some(d) => format!(
                                "{start:#x} read@p{present}: was n={} p{} s{}, written over by {} {:#x} n={} p{} s{}",
                                d.was.count,
                                d.was.present,
                                d.was.sub,
                                String::from_utf8_lossy(&d.by_hash),
                                d.by_start,
                                d.by.count,
                                d.by.present,
                                d.by.sub
                            ),
                            None => format!("{start:#x} read@p{present}: {v:?}"),
                        },
                        Verdict::Missing => match model.containing(start) {
                            Some((s, l)) => format!(
                                "{start:#x} read@p{present}: Missing (inside [{s:#x}, {:#x}) +{:#x} n={} p{} s{})",
                                l.end,
                                start - s,
                                l.count,
                                l.present,
                                l.sub
                            ),
                            None => format!("{start:#x} read@p{present}: Missing"),
                        },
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
            tracing::info!(sub, issue_seq, writes, late, ?tally, bad = ?bad, "skin order");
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
    fn reads_are_judged_in_issue_order() {
        let mut m = Model::default();
        m.write(0x100, live(0x200, 5, 1), [0; 8], 1);
        assert_eq!(m.read(0x100, 5, 2), Verdict::Ok);
        assert_eq!(m.read(0x100, 7, 2), Verdict::Stale);
        // A later allocation that begins inside it.
        m.write(0x180, live(0x280, 6, 3), [0; 8], 3);
        assert_eq!(m.read(0x100, 5, 4), Verdict::Clobbered);
        assert_eq!(m.read(0x180, 6, 4), Verdict::Ok);
        // One that begins before and reaches over it.
        m.write(0x100, live(0x190, 7, 5), [0; 8], 5);
        assert_eq!(m.read(0x180, 6, 6), Verdict::Clobbered);
        assert_eq!(m.read(0x100, 7, 6), Verdict::Ok);
    }

    #[test]
    fn overlap_detection_catches_older_ranges_beyond_64_entries() {
        let mut m = Model::default();
        // Large allocation at 0x1000..0x9000 with 80 higher-start live entries sitting before
        // `now.end` so a reverse `take(64)` scan would miss it.
        m.max_len = 0x8000;
        m.live.insert(0x1000, live(0x9000, 1, 1));
        for i in 0..80u64 {
            let s = 0x9100 + i * 0x10;
            m.live.insert(s, live(s + 0x10, 1, 2));
        }
        // New write overlaps only 0x1000..0x9000, while 80 newer-start entries sit before now.end.
        m.write(0x8800, live(0xa000, 2, 3), *b"clobber!", 3);
        assert_eq!(m.read(0x1000, 1, 4), Verdict::Clobbered);
        assert_eq!(m.read(0x8800, 2, 4), Verdict::Ok);
    }

    #[test]
    fn a_dispatch_issued_after_its_draw_is_late_across_lanes() {
        let mut m = Model::default();
        // Graphics lane `sub = 500`, compute lane `sub = 2`, but monotonic `issue_seq` is 10 -> 12.
        assert_eq!(m.read(0x40, 1, 10), Verdict::Missing);
        assert!(m.write(0x40, live(0x80, 1, 2), [0; 8], 12));
        assert!(!m.write(0x40, live(0x80, 2, 3), [0; 8], 20));
        // Outside LATE_WINDOW.
        assert_eq!(m.read(0x100, 1, 100), Verdict::Missing);
        assert!(!m.write(0x100, live(0x140, 1, 4), [0; 8], 100 + LATE_WINDOW + 1));
    }

    #[test]
    fn stale_missed_entries_are_pruned_and_containing_exposes_misaligned_reads() {
        let mut m = Model::default();
        for i in 0..300u64 {
            assert_eq!(m.read(0x1000 + i * 0x10, 1, 1), Verdict::Missing);
        }
        assert!(m.missed.len() >= 300);
        assert_eq!(m.read(0x9000, 2, 200), Verdict::Missing);
        assert!(m.missed.len() <= 2, "stale missed entries pruned: {}", m.missed.len());

        m.write(0x2000, live(0x2400, 2, 10), [0; 8], 201);
        assert_eq!(m.read(0x2100, 2, 202), Verdict::Missing);
        assert_eq!(m.containing(0x2100).map(|(s, l)| (s, l.end)), Some((0x2000, 0x2400)));
        assert!(m.containing(0x2400).is_none());
    }

    #[test]
    fn the_verdict_is_yes_only_when_every_judged_read_was_ok() {
        let good = Totals { ok: 500, writes: 100, unread: 6, ..Totals::default() };
        assert_eq!(good.answer(), "yes");
        assert_eq!(Totals { missing: 1, ..good }.answer(), "no");
        assert_eq!(Totals { stale: 1, ..good }.answer(), "no");
        assert_eq!(Totals::default().answer(), "unknown", "nothing drawn is no evidence");
        assert_eq!(Totals { unread: 7, ..good }.answer(), "unknown", "over 1 % unread");
        let later = Totals { ok: 700, writes: 140, unrun: 3, ..good };
        assert_eq!(later.since(Totals { unrun: 3, ..good }).answer(), "yes", "old failures stay in their window");
    }

    #[test]
    fn a_dispatch_with_no_pipeline_is_unrun() {
        let mut m = Model::default();
        m.write(0x40, Live { ran: false, ..live(0x80, 1, 1) }, [0; 8], 1);
        assert_eq!(m.read(0x40, 1, 2), Verdict::Unrun);
    }
}
