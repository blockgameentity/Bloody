//! Unit and ordering tests for `VICTORY_SUBMIT_FUSE`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use victory_vulkan::stream::{Command, Stream};

use super::fuse::{StopReason, fuse_pending, setting};
use super::live::Live;
use super::model::{Callback, Model, Next, Point, Ticket};
use crate::queue::Written;
use crate::queue_issue::Pending;
use crate::record::submit2::QueueLane::{Compute, Graphics};

const Q1: usize = 0x4100;
const Q2: usize = 0x4200;
const F1: usize = 0xE100;
const F2: usize = 0xE200;
const LABEL: usize = (1usize << 63) | 0x9000;

fn dispatch_pending(lists: usize, tag: u32, slice_off: u64, write_val: Option<u64>) -> Pending {
    let streams = (0..lists)
        .map(|i| {
            Stream::from_commands(vec![Command::Dispatch {
                x: tag,
                y: i as u32 + 1,
                z: 1,
            }])
        })
        .collect();
    let writes = write_val
        .into_iter()
        .map(|v| (0x1000 + u64::from(tag) * 8, Written::Value(v), 8))
        .collect();
    Pending {
        streams,
        lists,
        queue_kind: 3,
        slices: vec![(0, slice_off)],
        tables: None,
        heap_writes: Default::default(),
        enter_us: None,
        between_us: 0,
        planned_us: 0,
        writes,
        skin: vec![],
        tile_writes: None,
        stamp_ticket: 0,
        ahead: None,
        called: Default::default(),
    }
}

fn empty_pending(slice_off: u64, write_val: Option<u64>) -> Pending {
    let writes = write_val
        .into_iter()
        .map(|v| (0x2000 + slice_off * 8, Written::Value(v), 8))
        .collect();
    Pending {
        streams: vec![],
        lists: 0,
        queue_kind: 3,
        slices: vec![(0, slice_off)],
        tables: None,
        heap_writes: Default::default(),
        enter_us: None,
        between_us: 0,
        planned_us: 0,
        writes,
        skin: vec![],
        tile_writes: None,
        stamp_ticket: 0,
        ahead: None,
        called: Default::default(),
    }
}

fn dispatch_tags(p: &Pending) -> Vec<u32> {
    p.streams
        .iter()
        .flat_map(|s| {
            s.commands().iter().filter_map(|c| match c {
                Command::Dispatch { x, .. } => Some(*x),
                _ => None,
            })
        })
        .collect()
}

fn write_values(p: &Pending) -> Vec<(u64, u64)> {
    p.writes
        .iter()
        .filter_map(|&(at, w, _)| match w {
            Written::Value(v) => Some((at, v)),
            _ => None,
        })
        .collect()
}

#[test]
fn switch_defaults_on_and_accepts_explicit_off() {
    for off in [Some("0"), Some(" 0 "), Some("off"), Some("OFF"), Some("false"), Some(" False ")] {
        assert!(!setting(off), "expected OFF for {off:?}");
    }
    for on in [None, Some(""), Some("1"), Some(" 1 "), Some("on"), Some("ON"), Some("true"), Some(" True ")] {
        assert!(setting(on), "expected ON for {on:?}");
    }
}

#[test]
fn fuses_across_signals_and_writes_and_updates_fence_points_and_waiters() {
    let mut m: Model<Pending> = Model::new();
    m.set_precise(true);

    // Simulate s60-emit-slim-v2 burst: [Submit(1 list + write), Signal, ...] x 12 on Q1.
    for i in 1..=12u32 {
        m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, i, u64::from(i), Some(u64::from(i) * 10)), 2);
        m.signal(Q1, F1, u64::from(i));
    }
    let gate_q1 = m.gate();
    // Q2 waits on F1 >= 5 (held before Q1 issues anything).
    assert!(m.wait(Q2, F1, 5, 0, true));
    m.submit_deferred(Q2, Graphics, false, dispatch_pending(1, 99, 99, None), 1);
    let gate_q2 = m.gate();
    assert!(gate_q2 > gate_q1);

    let Some(Next::Issue(mut first)) = m.next() else {
        panic!("expected Q1 first ticket");
    };
    let st = fuse_pending(&mut m, &mut first, 24, 16, true);
    assert_eq!(st.submits, 11, "12 submits collapsed into 1");
    assert_eq!(st.lists, 11);
    assert_eq!(st.signals, 11, "signals 1..=11 crossed and deferred");
    assert_eq!(st.writes, 11, "all writes carried forward in order");
    assert_eq!(first.payload.lists, 12);
    assert_eq!(dispatch_tags(&first.payload), (1..=12u32).collect::<Vec<_>>());
    assert_eq!(
        write_values(&first.payload),
        (1..=12u64).map(|i| (0x1000 + i * 8, i * 10)).collect::<Vec<_>>()
    );
    assert_eq!(first.payload.slices, (1..=12u64).map(|i| (0, i)).collect::<Vec<_>>());

    // Before issue finishes: epochs outstanding, Q2 still held, trailing Signal(F1, 12) untouched.
    assert!(!m.passed(gate_q1));
    assert!(m.is_held(Q2));
    assert!(matches!(m.peek_front(Q1), Some(super::model::Item::Signal { fence: F1, value: 12 })));

    // Issue finishes at timeline value 7: Q1 epochs settle, deferred signals fire at [7, 0], Q2 releases.
    let tells = m.issued_with_tells(first.queue, first.lane, first.epoch, first.waits, Some(7));
    assert!(m.passed(gate_q1));
    assert!(!m.passed(gate_q2));
    assert_eq!(m.unissued(), (1, 1), "only Q2 remains unissued");
    assert_eq!(tells.len(), 11);
    assert!(tells.iter().all(|&(f, _, p)| f == F1 && p == [7, 0]), "exact merged point: {tells:?}");
    assert_eq!(
        tells.iter().map(|&(_, v, _)| v).collect::<Vec<_>>(),
        (1..=11u64).collect::<Vec<_>>()
    );
    assert!(!m.is_held(Q2), "Q2 must be released by deferred Signal(F1, 5)");

    // Trailing Signal(F1, 12) comes out at [7, 0].
    let mut saw_trailing_sig = false;
    let mut saw_q2 = false;
    while let Some(next) = m.next() {
        match next {
            Next::Tell { fence: F1, value: 12, point } => {
                assert_eq!(point, [7, 0]);
                saw_trailing_sig = true;
            }
            Next::Issue(t) if t.queue == Q2 => {
                assert_eq!(dispatch_tags(&t.payload), vec![99]);
                m.issued_with_tells(t.queue, t.lane, t.epoch, t.waits, Some(8));
                saw_q2 = true;
            }
            _ => panic!("unexpected next item"),
        }
    }
    assert!(saw_trailing_sig && saw_q2);
    assert_eq!(m.unissued(), (0, 0));
}

#[test]
fn stops_at_present_callback_and_leaves_trailing_signal_in_backlog() {
    let mut m: Model<Pending> = Model::new();
    m.set_precise(true);
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, 1, 1, Some(1)), 1);
    m.signal(Q1, F1, 1);
    assert!(m.run_after(Q1, Callback::new(|_| {})).is_none());
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, 2, 2, Some(2)), 1);

    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    let st = fuse_pending(&mut m, &mut t, 24, 16, true);
    assert_eq!((st.submits, st.signals, st.stop), (0, 0, StopReason::Run));
    assert_eq!(dispatch_tags(&t.payload), vec![1]);
    let tells = m.issued_with_tells(t.queue, t.lane, t.epoch, t.waits, Some(1));
    assert!(tells.is_empty());

    assert!(matches!(m.next(), Some(Next::Tell { fence: F1, value: 1, point: [1, 0] })));
    assert!(matches!(m.next(), Some(Next::Run(_, [1, 0]))));
    let Some(Next::Issue(t2)) = m.next() else { panic!("second submit after present") };
    assert_eq!(dispatch_tags(&t2.payload), vec![2]);
    let _ = m.issued_with_tells(t2.queue, t2.lane, t2.epoch, t2.waits, Some(2));
}

#[test]
fn self_satisfied_signal_wait_fuses_and_higher_or_label_wait_stops() {
    // 1. Signal(F1, 10) -> Wait(F1, 10) -> Submit(2) fuses cleanly.
    let mut m: Model<Pending> = Model::new();
    m.set_precise(true);
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, 1, 1, None), 1);
    m.signal(Q1, F1, 10);
    m.wait(Q1, F1, 10, 0, true);
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, 2, 2, None), 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    let st = fuse_pending(&mut m, &mut t, 24, 16, true);
    assert_eq!((st.submits, st.signals, st.waits), (1, 1, 1));
    assert_eq!(dispatch_tags(&t.payload), vec![1, 2]);
    let tells = m.issued_with_tells(t.queue, t.lane, t.epoch, t.waits, Some(3));
    assert_eq!(tells.as_slice(), &[(F1, 10, [3, 0])]);

    // 2. Signal(F1, 10) -> Wait(F1, 11) -> Submit(2) MUST stop.
    let mut m: Model<Pending> = Model::new();
    m.set_precise(true);
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, 1, 1, None), 1);
    m.signal(Q1, F1, 10);
    m.wait(Q1, F1, 11, 0, true);
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, 2, 2, None), 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    let st = fuse_pending(&mut m, &mut t, 24, 16, true);
    assert_eq!((st.submits, st.signals, st.stop), (0, 0, StopReason::Wait));
    let _ = m.issued_with_tells(t.queue, t.lane, t.epoch, t.waits, Some(1));
    assert!(matches!(m.next(), Some(Next::Tell { fence: F1, value: 10, .. })));
    assert!(m.next().is_none(), "held on Wait(F1, 11)");

    // 3. Label wait needing a new GPU wait stops fusion even across signals.
    let mut m: Model<Pending> = Model::new();
    m.set_precise(true);
    m.set_label_wait(true);
    m.label_issued(LABEL, 3, [5, 0]);
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, 1, 1, None), 1);
    m.wait(Q1, LABEL, 3, 0, true);
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, 2, 2, None), 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    let st = fuse_pending(&mut m, &mut t, 24, 16, true);
    assert_eq!((st.submits, st.stop), (0, StopReason::Wait));
    let _ = m.issued_with_tells(t.queue, t.lane, t.epoch, t.waits, Some(1));
    let Some(Next::Issue(t2)) = m.next() else { panic!() };
    assert_eq!(t2.waits, [5, 0]);
}

#[test]
fn folds_empty_submits_with_writes_past_max_lists_and_respects_caps() {
    let mut m: Model<Pending> = Model::new();
    m.set_precise(true);
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(2, 1, 1, Some(1)), 1);
    m.signal(Q1, F1, 1);
    m.submit_deferred(Q1, Graphics, false, empty_pending(2, Some(2)), 1);
    m.signal(Q1, F1, 2);
    m.submit_deferred(Q1, Graphics, false, empty_pending(3, Some(3)), 1);
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, 2, 4, None), 1);

    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    let st = fuse_pending(&mut m, &mut t, 2, 16, true);
    assert_eq!((st.submits, st.empty, st.signals, st.writes, st.stop), (2, 2, 2, 2, StopReason::MaxLists));
    assert_eq!(t.payload.lists, 2);
    assert_eq!(write_values(&t.payload), vec![(0x1008, 1), (0x2010, 2), (0x2018, 3)]);
    let tells = m.issued_with_tells(t.queue, t.lane, t.epoch, t.waits, Some(4));
    assert_eq!(tells.as_slice(), &[(F1, 1, [4, 0]), (F1, 2, [4, 0])]);

    // max_submits cap stops non-empty merges.
    let mut m: Model<Pending> = Model::new();
    m.set_precise(true);
    for i in 1..=5u32 {
        m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, i, u64::from(i), None), 1);
    }
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    let st = fuse_pending(&mut m, &mut t, 24, 2, true);
    assert_eq!((st.submits, st.stop), (2, StopReason::MaxSubmits));
    assert_eq!(dispatch_tags(&t.payload), vec![1, 2, 3]);
    let _ = m.issued_with_tells(t.queue, t.lane, t.epoch, t.waits, Some(1));
}

#[test]
fn refuses_lane_kind_skin_and_tile_write_mismatches_and_settles_on_failure() {
    let mut m: Model<Pending> = Model::new();
    m.set_precise(true);
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, 1, 1, None), 1);
    m.signal(Q1, F1, 1);
    m.submit_deferred(Q1, Compute, false, dispatch_pending(1, 2, 2, None), 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    assert_eq!(fuse_pending(&mut m, &mut t, 24, 16, true).stop, StopReason::Other);
    let _ = m.issued_with_tells(t.queue, t.lane, t.epoch, t.waits, Some(1));

    let mut m: Model<Pending> = Model::new();
    m.set_precise(true);
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, 1, 1, None), 1);
    let mut tiled = dispatch_pending(1, 2, 2, None);
    tiled.tile_writes = Some(crate::phys::vram_tiles_wait::Writes::Opaque);
    m.submit_deferred(Q1, Graphics, false, tiled, 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    assert_eq!(fuse_pending(&mut m, &mut t, 24, 16, true).stop, StopReason::Other);
    let _ = m.issued_with_tells(t.queue, t.lane, t.epoch, t.waits, Some(1));

    // Failed fused submission still settles coalesced epochs and returns deferred tells.
    let mut m: Model<Pending> = Model::new();
    m.set_precise(true);
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, 1, 1, None), 1);
    m.signal(Q1, F2, 7);
    m.submit_deferred(Q1, Graphics, false, dispatch_pending(1, 2, 2, None), 1);
    let gate = m.gate();
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    assert_eq!(fuse_pending(&mut m, &mut t, 24, 16, true).submits, 1);
    let tells = m.issued_with_tells(t.queue, t.lane, t.epoch, t.waits, None);
    assert!(m.passed(gate));
    assert_eq!(m.unissued(), (0, 0));
    assert_eq!(tells.as_slice(), &[(F2, 7, [0, 0])]);
}

#[test]
fn live_worker_fires_deferred_signals_after_releasing_state_lock() {
    static NEXT_VAL: AtomicU64 = AtomicU64::new(1);
    static LIVE: OnceLock<&'static Live<Pending>> = OnceLock::new();
    static ISSUED: Mutex<Vec<(u64, Vec<u32>, Vec<(u64, u64)>)>> = Mutex::new(Vec::new());
    static TOLD: Mutex<Vec<(usize, u64, Point)>> = Mutex::new(Vec::new());

    fn fuse_hook(model: &mut Model<Pending>, ticket: &mut Ticket<Pending>) {
        let _ = fuse_pending(model, ticket, 24, 16, true);
    }

    fn issue_stub(t: Ticket<Pending>) {
        let val = NEXT_VAL.fetch_add(1, Relaxed);
        ISSUED.lock().push((val, dispatch_tags(&t.payload), write_values(&t.payload)));
        LIVE.get().unwrap().issued(t.queue, t.lane, t.epoch, t.waits, Some(val));
    }

    fn tell_stub(fence: usize, value: u64, point: Point) {
        TOLD.lock().push((fence, value, point));
        LIVE.get().unwrap().cpu_reached(fence, value);
    }

    let l = LIVE.get_or_init(|| {
        let l = Box::leak(Box::new(Live::new(true, issue_stub, tell_stub)));
        l.drain_coalesce_with(fuse_hook);
        l
    });
    ISSUED.lock().clear();
    TOLD.lock().clear();

    // Hold Q1 first so the whole burst queues up deterministically before the worker pops it.
    let mode = super::live::Mode {
        asynchronous: true,
        copy_coalesce: false,
        merge: false,
        merge_value_wait: true,
        max_lists: 24,
    };
    let gate_fence = 0xCAFE_BABEu64 as usize;
    let sig_fence = 0xFACE_0001u64 as usize;
    l.wait(Q1, gate_fence, 1, 0);
    for i in 1..=6u32 {
        assert!(l.submit_pending_in(mode, Q1, Graphics, false, dispatch_pending(1, i, u64::from(i), Some(u64::from(i)))).is_none());
        let _ = l.signal(Q1, sig_fence, u64::from(i));
    }
    l.cpu_reached(gate_fence, 1);

    let start = Instant::now();
    while TOLD.lock().len() < 6 {
        assert!(start.elapsed() < Duration::from_secs(2), "deferred signals did not fire: {:?}", *TOLD.lock());
        std::thread::sleep(Duration::from_micros(100));
    }
    let issued = ISSUED.lock().clone();
    assert_eq!(issued.len(), 1, "expected 6 submits fused into 1: {issued:?}");
    let (v, tags, writes) = &issued[0];
    assert_eq!(tags, &(1..=6u32).collect::<Vec<_>>());
    assert_eq!(writes, &(1..=6u64).map(|i| (0x1000 + i * 8, i)).collect::<Vec<_>>());
    let told = TOLD.lock().clone();
    assert_eq!(told, (1..=6u64).map(|i| (sig_fence, i, [*v, 0])).collect::<Vec<_>>());
}
