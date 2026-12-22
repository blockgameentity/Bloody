//! `VICTORY_LABEL_JOIN` (`model::labels`, `live/labels.rs`): the hold on a label ends when its writer is
//! *issued*, the waiter carries a GPU wait on the writer's point, a label no writer is known for is
//! still the poll's, and a title's random queue calls give a legal order in every mode.

use std::collections::HashMap;

use super::model::{Admit, Model, Next};
use super::sim::Rng;
use crate::record::QueueLane::{self, Compute, Graphics};

const LABEL: usize = 1 << 63 | 0x9000;

fn model(precise: bool, wait: bool) -> Model<u32> {
    let mut m = Model::new();
    m.set_precise(precise);
    m.set_label_wait(wait);
    m
}

fn issue_now(m: &mut Model<u32>, queue: usize, lane: QueueLane, value_wait: bool, value: u64) -> [u64; 2] {
    let Admit::Now(t) = m.submit(queue, lane, value_wait, 0) else { panic!("held") };
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(value));
    t.waits
}

#[test]
fn the_waiter_carries_a_gpu_wait_on_the_writers_point_even_on_one_lane() {
    for (precise, wait, expect) in [(true, true, [4, 0]), (true, false, [0, 0]), (false, true, [0, 0])] {
        let mut m = model(precise, wait);
        // Queue 1 issues work and a label write at value 4, then unrelated work (5, 6).
        for v in 1..=3 {
            issue_now(&mut m, 1, Graphics, false, v);
        }
        issue_now(&mut m, 1, Graphics, false, 4);
        m.label_issued(LABEL, 7, [4, 0]);
        issue_now(&mut m, 1, Graphics, false, 5);
        issue_now(&mut m, 1, Graphics, false, 6);
        // Queue 2 waits for the label (met: the writer is issued) and submits.
        assert!(!m.wait(2, LABEL, 7, 7, true));
        assert_eq!(issue_now(&mut m, 2, Graphics, true, 7), expect, "precise {precise}, gpu wait {wait}");
    }
}

#[test]
fn a_wait_an_earlier_submission_made_covers_the_later_ones() {
    let mut m = model(true, true);
    issue_now(&mut m, 1, Graphics, false, 1);
    m.label_issued(LABEL, 1, [1, 0]);
    issue_now(&mut m, 1, Graphics, false, 2);
    m.label_issued(LABEL + 1, 1, [2, 0]);
    issue_now(&mut m, 1, Graphics, false, 3);
    assert!(!m.wait(2, LABEL, 1, 1, true));
    assert_eq!(issue_now(&mut m, 2, Graphics, true, 4), [1, 0]);
    assert_eq!(m.labels.gpu_waits, 1);
    // The same queue again, and another queue waiting for the same label: nothing new to wait for.
    assert!(!m.wait(2, LABEL, 1, 1, true));
    assert_eq!(issue_now(&mut m, 2, Graphics, true, 5), [0, 0]);
    assert!(!m.wait(3, LABEL, 1, 1, true));
    assert_eq!(issue_now(&mut m, 3, Graphics, true, 6), [0, 0], "the lane waited for value 1 already");
    // A later writer raises it.
    assert!(!m.wait(3, LABEL + 1, 1, 1, true));
    assert_eq!(issue_now(&mut m, 3, Graphics, true, 7), [2, 0]);
    assert_eq!(m.labels.gpu_waits, 2);
}

#[test]
fn a_hold_ends_at_the_writers_issue_with_the_writers_point() {
    let mut m = model(true, true);
    assert!(m.wait(2, LABEL, 9, 0, true));
    assert!(matches!(m.submit(2, Graphics, true, 7), Admit::Held));
    for v in 1..=2 {
        issue_now(&mut m, 1, Graphics, false, v);
    }
    assert!(m.next().is_none(), "the writer is not issued yet: the waiter stays behind its hold");
    assert_eq!(m.label_issued(LABEL, 9, [2, 0]), 1, "one hold ended at the issue");
    issue_now(&mut m, 1, Graphics, false, 3);
    let Some(Next::Issue(t)) = m.next() else { panic!("the released waiter") };
    assert_eq!(t.payload, 7);
    assert_eq!(t.waits, [2, 0], "its GPU wait names the writer's value, not the later graphics work");
    assert_eq!((m.stats.resolved_by_signal, m.stats.resolved_by_cpu), (1, 0));
}

#[test]
fn a_label_no_writer_is_known_for_stays_the_polls_and_says_why() {
    let mut m = model(true, true);
    assert!(m.wait(2, LABEL, 3, 0, true));
    assert!(matches!(m.submit(2, Graphics, true, 1), Admit::Held));
    assert_eq!(m.labels.holds_no_writer, 1);
    issue_now(&mut m, 1, Graphics, false, 1);
    assert!(m.next().is_none());
    assert_eq!(m.cpu_reached(LABEL, 3), 1, "the poll saw the CPU's write");
    let Some(Next::Issue(t)) = m.next() else { panic!("released") };
    assert_eq!(t.waits, [0, 0], "a CPU write has no GPU order to follow");
    assert_eq!((m.stats.resolved_by_signal, m.stats.resolved_by_cpu), (0, 1));
    // A label written to a lower value only: the writer of the wanted one is not issued yet.
    m.label_issued(LABEL + 8, 2, [1, 0]);
    assert!(m.wait(3, LABEL + 8, 5, 0, true));
    assert_eq!(m.labels.holds_value_pending, 1);
    // An ordinary fence, and a label with the switch off, are counted apart.
    assert!(m.wait(4, 0x1234, 1, 0, true));
    assert_eq!(m.labels.holds_fence, 1);
    let mut off = model(false, false);
    assert!(off.wait(2, LABEL, 3, 0, true));
    assert_eq!(off.labels.holds_off, 1);
}

#[test]
fn a_known_write_answers_label_known_and_resolves_at_the_wait() {
    let mut m = model(true, true);
    assert!(!m.label_known(LABEL, 4));
    m.label_issued(LABEL, 5, [1, 0]);
    assert!(m.label_known(LABEL, 4) && m.label_known(LABEL, 5));
    assert!(!m.label_known(LABEL, 6));
    // Memory does not show it (cpu 0): the recorded point still resolves the wait, no hold.
    assert!(!m.wait(2, LABEL, 5, 0, true));
    assert_eq!(m.labels.resolved_at_wait, 1);
    assert!(!model(false, false).label_known(LABEL, 1), "off: nothing is known");
}

/// A held waiter is never issued before its writer and a late write meets the older holds of several
/// labels at once, each with its own point.
#[test]
fn several_labels_and_queues_keep_their_order() {
    let mut m = model(true, true);
    // Queues 2, 3, 4 wait for labels 0, 1, 2 (values 1), nothing is written yet.
    for q in 2..=4usize {
        assert!(m.wait(q, LABEL + 8 * (q - 2), 1, 0, true));
        assert!(matches!(m.submit(q, if q == 4 { Compute } else { Graphics }, true, q as u32), Admit::Held));
    }
    issue_now(&mut m, 1, Graphics, false, 1);
    // The writer of label 1 comes first: only queue 3 is released, with that point.
    assert_eq!(m.label_issued(LABEL + 8, 1, [1, 0]), 1);
    issue_now(&mut m, 1, Graphics, false, 2);
    let Some(Next::Issue(t)) = m.next() else { panic!("queue 3") };
    assert_eq!((t.payload, t.waits), (3, [1, 0]));
    assert!(m.next().is_none(), "queues 2 and 4 still wait for their writers");
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(3));
    assert_eq!(m.label_issued(LABEL, 1, [2, 0]), 1);
    assert_eq!(m.label_issued(LABEL + 16, 1, [3, 0]), 1);
    let mut got = Vec::new();
    while let Some(Next::Issue(t)) = m.next() {
        got.push((t.payload, t.waits));
        m.issued(t.queue, t.lane, t.epoch, t.waits, Some(10 + u64::from(t.payload)));
    }
    got.sort();
    // Queue 2 (graphics) waits for graphics value 2 on its own lane, queue 4 (compute) for graphics 3.
    assert_eq!(got, vec![(2, [2, 0]), (4, [3, 0])]);
}

// ---- A title's random calls, in every mode ------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Who {
    Sub(usize),
    Cpu,
}

struct Sub {
    queue: usize,
    needs: Vec<(usize, u64)>,
    writes: Vec<(usize, u64)>,
    at: Option<(usize, u64)>,
}

struct Run {
    m: Model<usize>,
    precise: bool,
    wait: bool,
    two_lanes: bool,
    mem: HashMap<usize, u64>,
    subs: Vec<Sub>,
    planned: Vec<(usize, u64, Who, bool)>,
    next_value: [u64; 6],
    lane_values: [u64; 2],
    covered: [[u64; 2]; 2],
    last_of_queue: HashMap<usize, usize>,
    violations: Vec<String>,
    holds_seen: u64,
}

const LABELS: usize = 6;

fn fence(label: usize) -> usize {
    LABEL + 8 * label
}

impl Run {
    fn new(precise: bool, wait: bool, two_lanes: bool) -> Run {
        Run {
            m: {
                let mut m = Model::new();
                m.set_precise(precise);
                m.set_label_wait(wait);
                m
            },
            precise,
            wait,
            two_lanes,
            mem: HashMap::new(),
            subs: Vec::new(),
            planned: Vec::new(),
            next_value: [0; LABELS],
            lane_values: [0; 2],
            covered: [[0; 2]; 2],
            last_of_queue: HashMap::new(),
            violations: Vec::new(),
            holds_seen: 0,
        }
    }

    fn lane(&self, queue: usize) -> QueueLane {
        if self.two_lanes && queue >= 3 { Compute } else { Graphics }
    }

    /// Labels 0-3 belong to queue 1-4 (written in order by its submissions), 4 and 5 to the CPU.
    fn submit(&mut self, rng: &mut Rng) {
        let queue = 1 + rng.below(4) as usize;
        let id = self.subs.len();
        let mut needs = Vec::new();
        for _ in 0..rng.below(3) {
            if self.planned.is_empty() {
                break;
            }
            let (label, value, _, _) = self.planned[rng.below(self.planned.len() as u64) as usize];
            needs.push((label, value));
        }
        for &(label, value) in &needs {
            let cpu = self.mem.get(&label).copied().unwrap_or(0);
            // `value_hold`: a met wait is joined with label points on and skipped without; an unmet one holds.
            if cpu < value || self.precise {
                if self.m.wait(queue, fence(label), value, cpu, true) {
                    self.holds_seen += 1;
                }
            }
        }
        let mut writes = Vec::new();
        if rng.chance(45) {
            let label = queue - 1;
            self.next_value[label] += 1;
            let v = self.next_value[label];
            writes.push((label, v));
            self.planned.push((label, v, Who::Sub(id), true));
        }
        let vw = !needs.is_empty();
        self.subs.push(Sub { queue, needs, writes, at: None });
        let lane = self.lane(queue);
        if let Admit::Now(t) = self.m.submit(queue, lane, vw, id) {
            self.issue(t.queue, t.lane, t.epoch, t.waits, t.payload);
        }
    }

    fn issue(&mut self, queue: usize, lane: QueueLane, epoch: u64, waits: [u64; 2], id: usize) {
        let l = lane.index();
        self.lane_values[l] += 1;
        let value = self.lane_values[l];
        for x in 0..2 {
            self.covered[l][x] = self.covered[l][x].max(waits[x]);
        }
        if waits[1 - l] > self.lane_values[1 - l] || waits[l] >= value {
            self.violations.push(format!("sub {id} waits on an unissued value {waits:?} (own {value})"));
        }
        if self.last_of_queue.insert(queue, id).is_some_and(|p| p > id) {
            self.violations.push(format!("queue {queue} issued out of order at {id}"));
        }
        for (label, v) in self.subs[id].needs.clone() {
            if self.mem.get(&label).copied().unwrap_or(0) < v {
                self.violations.push(format!("sub {id} issued before label {label} reached {v}"));
            }
            let Some(&(_, _, Who::Sub(w), _)) = self.planned.iter().find(|p| p.0 == label && p.1 == v) else { continue };
            let (Some((lw, vw)), wq) = (self.subs[w].at, self.subs[w].queue) else {
                self.violations.push(format!("sub {id} issued before writer {w}"));
                continue;
            };
            if wq == queue {
                continue;
            }
            let required = lw != l || (self.precise && self.wait);
            if required && self.covered[l][lw] < vw {
                self.violations.push(format!("sub {id} (lane {l}) not ordered after writer {w} (lane {lw} value {vw}): {:?}", self.covered[l]));
            }
        }
        self.m.issued(queue, lane, epoch, waits, Some(value));
        self.subs[id].at = Some((l, value));
        let point = if l == 0 { [value, 0] } else { [0, value] };
        for (label, v) in self.subs[id].writes.clone() {
            self.mem.insert(label, v);
            self.m.label_issued(fence(label), v, point);
            self.m.cpu_reached(fence(label), v);
        }
    }

    fn worker(&mut self, rng: &mut Rng, all: bool) {
        loop {
            match self.m.next() {
                Some(Next::Issue(t)) => self.issue(t.queue, t.lane, t.epoch, t.waits, t.payload),
                Some(_) => {}
                None => break,
            }
            if !all && rng.chance(40) {
                break;
            }
        }
    }

    fn poll(&mut self) {
        for (_, f, v) in self.m.holds() {
            let label = (f - LABEL) / 8;
            let cur = self.mem.get(&label).copied().unwrap_or(0);
            if cur >= v {
                self.m.cpu_reached(f, cur);
            }
        }
    }

    fn plan_cpu(&mut self, rng: &mut Rng) {
        let label = 4 + rng.below(2) as usize;
        self.next_value[label] += 1;
        self.planned.push((label, self.next_value[label], Who::Cpu, false));
    }

    /// The CPU performs the oldest planned write of a CPU label (in value order), told or not.
    fn fire_cpu(&mut self, rng: &mut Rng) {
        let Some(i) = self.planned.iter().position(|p| p.2 == Who::Cpu && !p.3) else { return };
        let (label, v, _, _) = self.planned[i];
        if self.planned.iter().any(|p| p.0 == label && p.2 == Who::Cpu && !p.3 && p.1 < v) {
            return;
        }
        self.planned[i].3 = true;
        self.mem.insert(label, v);
        if rng.chance(50) {
            self.m.cpu_reached(fence(label), v);
        }
    }
}

fn run(precise: bool, wait: bool, two_lanes: bool, seed: u64) -> Run {
    let mut rng = Rng(seed);
    let mut r = Run::new(precise, wait, two_lanes);
    for _ in 0..500 {
        match rng.below(100) {
            0..=44 => r.submit(&mut rng),
            45..=54 => r.plan_cpu(&mut rng),
            55..=64 => r.fire_cpu(&mut rng),
            65..=84 => r.worker(&mut rng, false),
            _ => r.poll(),
        }
    }
    // Drain: the CPU finishes its writes, the poll and the worker run until nothing is left.
    for _ in 0..10_000 {
        while r.planned.iter().any(|p| p.2 == Who::Cpu && !p.3) {
            r.fire_cpu(&mut rng);
        }
        r.poll();
        r.worker(&mut rng, true);
        if !r.m.any_backlog() {
            break;
        }
    }
    r
}

#[test]
fn random_title_calls_give_a_legal_order_in_every_mode() {
    let mut holds = 0;
    for two_lanes in [false, true] {
        for (precise, wait) in [(false, false), (true, false), (true, true)] {
            for seed in 1..=60u64 {
                let r = run(precise, wait, two_lanes, seed * 0x9E37 + u64::from(two_lanes));
                let mode = format!("two lanes {two_lanes}, precise {precise}, gpu wait {wait}, seed {seed}");
                assert!(r.violations.is_empty(), "{mode}: {:?}", &r.violations[..r.violations.len().min(3)]);
                assert!(!r.m.any_backlog(), "{mode}: a hold or a backlog is left (deadlock)");
                assert!(r.subs.iter().all(|s| s.at.is_some()), "{mode}: a submission never issued");
                holds += r.holds_seen;
            }
        }
    }
    assert!(holds > 500, "the runs must hold queues to mean anything: {holds}");
}

/// With label points on, the holds a writer's issue ends outnumber the ones the poll has to end, and the
/// poll's are the CPU-written labels.
#[test]
fn with_label_points_the_polls_holds_are_only_cpu_written_labels() {
    let (mut by_signal, mut by_cpu_on, mut no_writer) = (0, 0, 0);
    for seed in 1..=60u64 {
        let r = run(true, true, true, seed * 77);
        by_signal += r.m.stats.resolved_by_signal;
        by_cpu_on += r.m.stats.resolved_by_cpu;
        no_writer += r.m.labels.holds_no_writer;
        assert_eq!(r.m.labels.holds_value_pending + r.m.labels.holds_no_writer + r.m.labels.holds_fence + r.m.labels.holds_off, r.m.stats.holds, "every hold has a reason");
    }
    assert!(by_signal > 0 && by_cpu_on > 0 && no_writer > 0, "{by_signal} {by_cpu_on} {no_writer}");
}

// ---- The process's queue: a 32-bit write and a 64-bit wait ---------------------------------------

mod width {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
    use std::time::{Duration, Instant};

    use parking_lot::Mutex;

    use super::super::Live;
    use super::super::model::Ticket;
    use crate::record::QueueLane::Graphics;

    static LIVE: OnceLock<&'static Live<u32>> = OnceLock::new();
    static ISSUED: Mutex<Vec<(u32, [u64; 2])>> = Mutex::new(Vec::new());

    fn issue(t: Ticket<u32>) {
        ISSUED.lock().push((t.payload, t.waits));
        LIVE.get().unwrap().issued(t.queue, t.lane, t.epoch, t.waits, Some(10 + u64::from(t.payload)));
    }

    fn counter(name: &str) -> u64 {
        super::super::counts().into_iter().find(|(n, _)| *n == name).map_or(0, |(_, v)| v)
    }

    fn wait_for(what: &str, mut f: impl FnMut() -> bool) {
        let began = Instant::now();
        while !f() {
            assert!(began.elapsed() < Duration::from_secs(5), "timed out: {what}");
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    /// w198: every label wait the title makes is 64-bit and its label writes are mostly 32-bit; the two
    /// were different fences, so a hold on `label64` ended only when the poll read memory. The write now
    /// ends it at the writer's issue, with the writer's point as the waiter's GPU wait.
    #[test]
    fn a_32_bit_write_ends_the_hold_a_64_bit_wait_made_at_the_writers_issue() {
        let l: &'static Live<u32> = LIVE.get_or_init(|| Box::leak(Box::new(Live::new(true, issue, |_, _, _| {}))));
        assert!(l.precise(), "label join is on by default");
        let word: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(0)));
        let at = word.as_ptr() as u64;
        l.wait(2, crate::list::label_fence(at, true), 5, 0);
        assert!(l.submit(2, Graphics, true, 1).is_none(), "the label is not written: held");
        assert_eq!(super::super::holding(), 1);
        // The writer's list ran at issue: the title's 32-bit write of 5 (memory first, as `issue` does), then its
        // point (graphics value 3).
        let publishing = super::super::Publishing::begin();
        word.store(5, SeqCst);
        // The poll (every 250 us) reads the 5 now and must not end the hold: no writer is known yet.
        std::thread::sleep(Duration::from_millis(20));
        assert!(ISSUED.lock().is_empty(), "released before the writer's point was recorded");
        l.label_written(at, 4, 5, Some([3, 0]));
        drop(publishing);
        wait_for("the waiter is issued", || !ISSUED.lock().is_empty());
        assert_eq!(*ISSUED.lock(), vec![(1, [3, 0])], "released with a GPU wait on the writer's value");
        assert_eq!(counter("label_cross_released"), 1, "ended through the other width's fence");
        assert_eq!(counter("poll_resolved"), 0, "not by the poll");
        assert_eq!(counter("resolved_by_signal"), 1);
        assert_eq!(counter("label_gpu_waits"), 1);
        assert_eq!(counter("label_writes"), 1);
        // A 64-bit write of the same label tells a 32-bit waiter its low half.
        let narrow = crate::list::label_fence(at, false);
        l.wait(3, narrow, 0x11, 0x5);
        assert!(l.submit(3, Graphics, true, 2).is_none());
        let publishing = super::super::Publishing::begin();
        word.store(0x1_0000_0011, SeqCst);
        // A wait that arrives now, already reading the value, is held for the point as well.
        l.wait(4, narrow, 0x11, 0x11);
        assert!(l.submit(4, Graphics, true, 3).is_none(), "met without its writer's point");
        l.label_written(at, 8, 0x1_0000_0011, Some([4, 0]));
        drop(publishing);
        wait_for("both waiters are issued", || ISSUED.lock().len() == 3);
        let mut last = ISSUED.lock()[1..].to_vec();
        last.sort_unstable();
        // One lane: the first of the two carries the wait, and it covers the other.
        assert_eq!(last.iter().filter(|(_, p)| *p == [4, 0]).count(), 1, "{last:?}");
        assert_eq!(ISSUED.lock()[1].1, [4, 0], "the first one issued");
        assert_eq!([last[0].0, last[1].0], [2, 3]);
        // A value no submission published (a CPU write) still ends a hold by the poll.
        l.wait(5, narrow, 0x12, 0x11);
        assert!(l.submit(5, Graphics, true, 4).is_none());
        word.store(0x1_0000_0012, SeqCst);
        wait_for("the poll ends the hold", || ISSUED.lock().len() == 4);
        assert_eq!(counter("poll_resolved"), 1);
        assert!(l.label_known(narrow, 0x11) && !l.label_known(narrow, 0x13));
    }
}
