//! Unit and reduction tests for `VICTORY_XQUEUE_DRAIN_COALESCE`.

use victory_vulkan::stream::{Command, Stream};

use super::drain::{coalesce_pending, setting};
use super::model::{Model, Next};
use crate::record::submit2::QueueLane::{Compute, Graphics};
use crate::queue_issue::Pending;

const Q: usize = 0x2000;
const Q2: usize = 0x3000;
const FENCE: usize = 0xF100;
const LABEL: usize = (1usize << 63) | 0x8000;

fn dispatch_pending(lists: usize, tag: u32, slice_off: u64) -> Pending {
    let streams = (0..lists)
        .map(|i| {
            Stream::from_commands(vec![Command::Dispatch {
                x: tag,
                y: i as u32 + 1,
                z: 1,
            }])
        })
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
        writes: vec![],
        skin: vec![],
        tile_writes: None,
        stamp_ticket: 0,
        ahead: None,
        called: Default::default(),
    }
}

fn empty_pending(slice_off: u64) -> Pending {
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
        writes: vec![],
        skin: vec![],
        tile_writes: None,
        stamp_ticket: 0,
        ahead: None,
        called: Default::default(),
    }
}

fn dispatch_tags(p: &Pending) -> Vec<(u32, u32)> {
    p.streams
        .iter()
        .flat_map(|s| {
            s.commands().iter().filter_map(|c| match c {
                Command::Dispatch { x, y, .. } => Some((*x, *y)),
                _ => None,
            })
        })
        .collect()
}

#[test]
fn switch_defaults_off_and_opts_in_explicitly() {
    assert!(!setting(None));
    assert!(!setting(Some("")));
    assert!(!setting(Some("0")));
    assert!(!setting(Some("off")));
    assert!(!setting(Some("false")));
    assert!(!setting(Some("2")));
    assert!(setting(Some("1")));
    assert!(setting(Some(" 1 ")));
    assert!(setting(Some("on")));
    assert!(setting(Some("true")));
}

#[test]
fn coalesces_adjacent_submits_preserving_order_slices_and_epochs() {
    let mut m: Model<Pending> = Model::new();
    for i in 1..=10u32 {
        m.submit_deferred(Q, Graphics, false, dispatch_pending(1, i, u64::from(i)), 2);
    }
    assert_eq!(m.unissued(), (10, 20));
    let gate = m.gate();
    assert_ne!(gate, 0);

    let Some(Next::Issue(mut first)) = m.next() else {
        panic!("expected first ticket");
    };
    let stats = coalesce_pending(&mut m, &mut first, 24, false);
    assert_eq!(stats.submits, 9, "10 submits collapsed into 1");
    assert_eq!(stats.lists, 9);
    assert_eq!(stats.empty, 0);
    assert_eq!(stats.waits, 0);
    assert_eq!(first.payload.lists, 10);
    assert_eq!(first.payload.streams.len(), 10);
    assert_eq!(
        dispatch_tags(&first.payload),
        (1..=10u32).map(|i| (i, 1)).collect::<Vec<_>>()
    );
    assert_eq!(
        first.payload.slices,
        (1..=10u64).map(|i| (0, i)).collect::<Vec<_>>()
    );

    // Every coalesced epoch stays outstanding until the merged ticket finishes issuing.
    assert_eq!(m.unissued(), (10, 20));
    assert!(!m.passed(gate));
    m.issued(first.queue, first.lane, first.epoch, first.waits, Some(1));
    assert_eq!(m.unissued(), (0, 0));
    assert!(m.passed(gate));
    assert!(m.next().is_none());
}

#[test]
fn folds_empty_submits_even_at_max_lists_cap() {
    let mut m: Model<Pending> = Model::new();
    m.submit_deferred(Q, Graphics, false, dispatch_pending(2, 1, 1), 1);
    m.submit_deferred(Q, Graphics, false, empty_pending(2), 1);
    m.submit_deferred(Q, Graphics, false, empty_pending(3), 1);
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 2, 4), 1);

    let Some(Next::Issue(mut first)) = m.next() else {
        panic!("expected first ticket");
    };
    let stats = coalesce_pending(&mut m, &mut first, 2, false);
    assert_eq!(stats.submits, 2, "both empty submits folded despite cap=2");
    assert_eq!(stats.empty, 2);
    assert_eq!(stats.lists, 0);
    assert_eq!(first.payload.lists, 2);
    assert_eq!(first.payload.slices, [(0, 1), (0, 2), (0, 3)]);
    m.issued(first.queue, first.lane, first.epoch, first.waits, Some(1));

    // Remaining non-empty submit past cap issues separately.
    let Some(Next::Issue(second)) = m.next() else {
        panic!("expected second ticket");
    };
    assert_eq!(dispatch_tags(&second.payload), vec![(2, 1)]);
    m.issued(second.queue, second.lane, second.epoch, second.waits, Some(2));
    assert_eq!(m.unissued(), (0, 0));
}

#[test]
fn stops_at_signals_callbacks_writes_skin_tile_writes_lane_and_kind() {
    // 1. Signal boundary
    let mut m: Model<Pending> = Model::new();
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 1, 1), 1);
    m.signal(Q, FENCE, 10);
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 2, 2), 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    assert_eq!(coalesce_pending(&mut m, &mut t, 24, false).submits, 0);
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
    assert!(matches!(m.next(), Some(Next::Tell { fence: FENCE, value: 10, .. })));

    // 2. Callback boundary
    let mut m: Model<Pending> = Model::new();
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 1, 1), 1);
    assert!(m.run_after(Q, super::model::Callback::new(|_| {})).is_none());
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 2, 2), 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    assert_eq!(coalesce_pending(&mut m, &mut t, 24, false).submits, 0);
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
    assert!(matches!(m.next(), Some(Next::Run(..))));

    // 3. Pending write on first stops further coalescing; write on second folds and then stops.
    let mut m: Model<Pending> = Model::new();
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 1, 1), 1);
    let mut with_write = dispatch_pending(1, 2, 2);
    with_write.writes.push((0x40, crate::queue::Written::Value(7), 8));
    m.submit_deferred(Q, Graphics, false, with_write, 1);
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 3, 3), 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    let st = coalesce_pending(&mut m, &mut t, 24, false);
    assert_eq!(st.submits, 1, "stopped after write-bearing submit");
    assert_eq!(dispatch_tags(&t.payload), vec![(1, 1), (2, 1)]);
    assert_eq!(t.payload.writes.len(), 1);
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
    let Some(Next::Issue(mut t2)) = m.next() else { panic!() };
    assert_eq!(coalesce_pending(&mut m, &mut t2, 24, false).submits, 0);
    assert_eq!(dispatch_tags(&t2.payload), vec![(3, 1)]);
    m.issued(t2.queue, t2.lane, t2.epoch, t2.waits, Some(2));

    // 4. Lane and queue_kind mismatch stop coalescing.
    let mut m: Model<Pending> = Model::new();
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 1, 1), 1);
    m.submit_deferred(Q, Compute, false, dispatch_pending(1, 2, 2), 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    assert_eq!(coalesce_pending(&mut m, &mut t, 24, false).submits, 0);
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));

    let mut m: Model<Pending> = Model::new();
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 1, 1), 1);
    let mut other_kind = dispatch_pending(1, 2, 2);
    other_kind.queue_kind = 9;
    m.submit_deferred(Q, Graphics, false, other_kind, 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    assert_eq!(coalesce_pending(&mut m, &mut t, 24, false).submits, 0);
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));

    // 5. skin and tile_writes stop coalescing.
    let mut m: Model<Pending> = Model::new();
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 1, 1), 1);
    let mut skinned = dispatch_pending(1, 2, 2);
    skinned.skin.push(crate::skin_order::Event::Read { start: 0, present: 0 });
    m.submit_deferred(Q, Graphics, false, skinned, 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    assert_eq!(coalesce_pending(&mut m, &mut t, 24, false).submits, 0);
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));

    let mut m: Model<Pending> = Model::new();
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 1, 1), 1);
    let mut tiled = dispatch_pending(1, 2, 2);
    tiled.tile_writes = Some(crate::phys::vram_tiles_wait::Writes::Opaque);
    m.submit_deferred(Q, Graphics, false, tiled, 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    assert_eq!(coalesce_pending(&mut m, &mut t, 24, false).submits, 0);
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
}

#[test]
fn folds_covered_waits_and_stops_at_unresolved_or_extra_gpu_waits() {
    // 1. CPU-reached wait (point = [0, 0]) is covered: folds through and coalesces.
    let mut m: Model<Pending> = Model::new();
    m.set_precise(true);
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 1, 1), 1);
    m.wait(Q, FENCE, 5, 5, true);
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 2, 2), 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    let st = coalesce_pending(&mut m, &mut t, 24, true);
    assert_eq!(st.waits, 1);
    assert_eq!(st.submits, 1);
    assert_eq!(dispatch_tags(&t.payload), vec![(1, 1), (2, 1)]);
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
    assert_eq!(m.unissued(), (0, 0));

    // 2. Unresolved wait stops coalescing.
    let mut m: Model<Pending> = Model::new();
    m.set_precise(true);
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 1, 1), 1);
    m.wait(Q, FENCE, 99, 0, true);
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 2, 2), 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    let st = coalesce_pending(&mut m, &mut t, 24, true);
    assert_eq!((st.waits, st.submits), (0, 0));
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
    assert!(m.next().is_none(), "queue is now held on unresolved wait");

    // 3. Label wait needing a new GPU wait on own lane stops coalescing.
    let mut m: Model<Pending> = Model::new();
    m.set_precise(true);
    m.set_label_wait(true);
    m.label_issued(LABEL, 3, [4, 0]);
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 1, 1), 1);
    m.wait(Q, LABEL, 3, 0, true);
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 2, 2), 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    let st = coalesce_pending(&mut m, &mut t, 24, true);
    assert_eq!((st.waits, st.submits), (0, 0), "wait needs GPU timeline wait [4, 0]");
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
    let Some(Next::Issue(t2)) = m.next() else { panic!() };
    assert_eq!(t2.waits, [4, 0], "second submission still gets exact GPU label wait");
    m.issued(t2.queue, t2.lane, t2.epoch, t2.waits, Some(2));
}

#[test]
fn value_wait_and_list_cap_and_multi_queue_reduction() {
    // Non-precise value_wait blocks coalescing on both sides.
    let mut m: Model<Pending> = Model::new();
    m.set_precise(false);
    m.submit_deferred(Q, Graphics, true, dispatch_pending(1, 1, 1), 1);
    m.submit_deferred(Q, Graphics, false, dispatch_pending(1, 2, 2), 1);
    let Some(Next::Issue(mut t)) = m.next() else { panic!() };
    assert_eq!(coalesce_pending(&mut m, &mut t, 24, true).submits, 0);
    m.issued(t.queue, t.lane, t.epoch, t.waits, Some(1));
    let Some(Next::Issue(t2)) = m.next() else { panic!() };
    m.issued(t2.queue, t2.lane, t2.epoch, t2.waits, Some(2));

    // Precise + allow_vw coalesces value_wait submissions across 2 queues while keeping exact order.
    let mut ref_m: Model<Pending> = Model::new();
    let mut tst_m: Model<Pending> = Model::new();
    ref_m.set_precise(true);
    tst_m.set_precise(true);
    for i in 1..=12u32 {
        let q = if i % 2 == 1 { Q } else { Q2 };
        let vw = i % 3 == 0;
        ref_m.submit_deferred(q, Graphics, vw, dispatch_pending(1, i, u64::from(i)), 1);
        tst_m.submit_deferred(q, Graphics, vw, dispatch_pending(1, i, u64::from(i)), 1);
    }
    let drain_all = |m: &mut Model<Pending>, coalesce: bool| -> (usize, Vec<(u32, u32)>) {
        let mut submits = 0usize;
        let mut out = Vec::new();
        let mut next_val = 1u64;
        while let Some(Next::Issue(mut t)) = m.next() {
            if coalesce {
                let _ = coalesce_pending(m, &mut t, 24, true);
            }
            submits += 1;
            out.extend(dispatch_tags(&t.payload));
            m.issued(t.queue, t.lane, t.epoch, t.waits, Some(next_val));
            next_val += 1;
        }
        (submits, out)
    };
    let (ref_subs, ref_ops) = drain_all(&mut ref_m, false);
    let (tst_subs, tst_ops) = drain_all(&mut tst_m, true);
    assert_eq!(ref_subs, 12);
    assert_eq!(tst_subs, 2, "12 queued submits across 2 queues reduced to 2 (6.0x fewer submits)");
    assert_eq!(tst_m.unissued(), (0, 0));
    let mut ref_sorted = ref_ops.clone();
    let mut tst_sorted = tst_ops.clone();
    ref_sorted.sort();
    tst_sorted.sort();
    assert_eq!(tst_sorted, ref_sorted);
    // Per-queue order preserved exactly.
    let odd = |ops: &[(u32, u32)]| ops.iter().copied().filter(|(x, _)| x % 2 == 1).collect::<Vec<_>>();
    let even = |ops: &[(u32, u32)]| ops.iter().copied().filter(|(x, _)| x % 2 == 0).collect::<Vec<_>>();
    assert_eq!(odd(&tst_ops), odd(&ref_ops));
    assert_eq!(even(&tst_ops), even(&ref_ops));
}
