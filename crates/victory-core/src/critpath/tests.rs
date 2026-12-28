use super::*;
use crate::critpath::event::{Kind, unpack_site, wait_flags};

/// Tests share one process-wide recorder only when run in one process; nextest gives each its own.
fn started() -> PathBuf {
    let path = std::env::temp_dir().join(format!("critpath-test-{}-{:?}.bin", std::process::id(), std::thread::current().id()));
    assert!(start(path.clone(), true));
    path
}

#[test]
fn a_ring_that_wraps_keeps_the_newest_events_and_counts_the_rest_lost() {
    let ring = Ring::new(8);
    for i in 0..21u64 {
        let mut e = Event::new(Kind::Present, i + 1);
        e.a = i;
        ring.push(&e);
    }
    let read = ring.read_from(0);
    // Capacity 8, one slot kept clear of the writer: indices 14..21 survive.
    assert_eq!(read.next, 21);
    assert_eq!(read.lost, 14);
    assert_eq!(read.events.len(), 7);
    assert_eq!(read.events.first().unwrap().a, 14);
    assert_eq!(read.events.last().unwrap().a, 20);
    // Reading on from `next` after one more event gets exactly that one.
    let mut e = Event::new(Kind::Present, 99);
    e.a = 21;
    ring.push(&e);
    let more = ring.read_from(read.next);
    assert_eq!((more.events.len(), more.lost), (1, 0));
}

#[test]
fn a_reader_racing_a_writer_never_sees_a_torn_event() {
    let ring = std::sync::Arc::new(Ring::new(64));
    let w = ring.clone();
    let writer = std::thread::spawn(move || {
        for i in 1..=200_000u64 {
            let mut e = Event::new(Kind::Span, i);
            (e.a, e.b, e.c, e.d) = (i, i, i, i);
            w.push(&e);
        }
    });
    let mut from = 0;
    let mut seen = 0u64;
    while seen < 150_000 {
        let r = ring.read_from(from);
        for e in &r.events {
            assert!(e.a == e.t && e.b == e.t && e.c == e.t && e.d == e.t, "torn: {e:?}");
        }
        seen += r.events.len() as u64;
        from = r.next;
        if ring.written() >= 200_000 && r.events.is_empty() {
            break;
        }
    }
    writer.join().unwrap();
}

#[test]
fn waits_spans_and_bursts_reach_the_file_and_a_burst_is_cut_before_a_wait() {
    let path = started();
    let b = wait_begin();
    std::thread::sleep(std::time::Duration::from_millis(2));
    let other = Stamp { ns: now_ns(), tid: 7, fence: true };
    wait_end(b, 0x1004, 0xabc, other, 0, 0);
    // Two table-stamp style bursts then a wait: one burst event, before the wait.
    let t0 = stage_begin();
    stage_end(23, t0, StageMode::Burst);
    let t1 = stage_begin();
    stage_end(23, t1, StageMode::Burst);
    let b = wait_begin();
    std::thread::sleep(std::time::Duration::from_millis(1));
    wait_end(b, 0x1008, 0, Stamp::default(), 258, wait_flags::TIMEOUT);
    let t2 = stage_begin();
    stage_end(14, t2, StageMode::Exact);
    present(5);
    poll(3, 4, 0x77);
    poll(3, 4, 0x77);
    flush();
    let trace = file::parse(&std::fs::read(&path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    let th = trace.threads.iter().find(|t| !t.events.is_empty()).unwrap();
    // The scheduler checkpoints of the two waits sit beside them: left out here, read in `tests_hle`.
    let events: Vec<&Event> = th.events.iter().filter(|e| e.kind() != Some(Kind::Sched)).collect();
    let kinds: Vec<Kind> = events.iter().map(|e| e.kind().unwrap()).collect();
    assert_eq!(kinds, vec![Kind::Wait, Kind::Span, Kind::Wait, Kind::Span, Kind::Present, Kind::Poll], "{kinds:?}");
    let w = events[0];
    assert_eq!((w.b, w.x, w.c != 0), (0x1004, 7, true));
    assert_ne!(w.flags & wait_flags::FENCE, 0);
    let burst = events[1];
    assert_eq!((burst.c, burst.flags), (2, span_flags::APPORTION));
    let timeout = events[2];
    assert_eq!((timeout.x, timeout.c, timeout.e), (NO_THREAD, 0, 258));
    assert!(trace.family_name(event::FAM_RECORD_OTHER).starts_with("list_record"));
}

#[test]
fn a_record_hook_does_not_count_the_stage_spans_that_ran_inside_it() {
    let _ = started();
    {
        let _g = record_hook(event::FAM_RECORD_DISPATCH);
        let t = stage_begin();
        std::thread::sleep(std::time::Duration::from_millis(3));
        stage_end(23, t, StageMode::Burst);
    }
    let busy = LOCAL
        .with(|l| (0..NB).map(|i| l.bursts[i].get()).find(|b| b.family == event::FAM_RECORD_DISPATCH).map(|b| b.busy))
        .unwrap();
    assert!(busy < 1_000_000, "the 3 ms inside belongs to the stage span, not the hook: {busy} ns");
}

fn burst(family: u16) -> Option<Burst> {
    LOCAL.with(|l| (0..NB).map(|i| l.bursts[i].get()).find(|b| b.count > 0 && b.family == family))
}

fn run_for(ms: u64) {
    std::thread::sleep(std::time::Duration::from_millis(ms));
}

#[test]
fn the_parts_of_a_hook_and_what_is_left_of_it_add_up_to_its_time() {
    let _ = started();
    flush_bursts();
    record_part(event::FAM_DISPATCH_ROOTS);
    {
        let _g = record_hook(event::FAM_RECORD_PIPELINE);
        run_for(2);
        record_part(event::FAM_PIPELINE_BOOKS);
        let t = stage_begin();
        run_for(3);
        stage_end(23, t, StageMode::Burst);
        run_for(1);
        record_part(event::FAM_PIPELINE_ROOTS);
        // A hook inside a hook leaves the outer one's parts alone.
        drop(record_hook(event::FAM_OTHER_TOPOLOGY));
        run_for(1);
        record_part(event::FAM_PIPELINE_BOOKS);
    }
    record_part(event::FAM_DISPATCH_ROOTS);
    assert!(burst(event::FAM_DISPATCH_ROOTS).is_none(), "a cut outside a hook is nothing");
    let hook = burst(event::FAM_RECORD_PIPELINE).unwrap();
    let books = burst(event::FAM_PIPELINE_BOOKS).unwrap();
    let roots = burst(event::FAM_PIPELINE_ROOTS).unwrap();
    let stage = burst(23).unwrap();
    assert_eq!((books.count, roots.count, hook.count), (1, 1, 1), "one call each, however many cuts");
    assert!(books.busy >= 3_000_000 && roots.busy >= 1_000_000, "{} {}", books.busy, roots.busy);
    assert_eq!((books.first, books.last, roots.first, roots.last), (hook.first, hook.last, hook.first, hook.last));
    assert_eq!(hook.busy + books.busy + roots.busy + stage.busy, hook.last - hook.first, "nothing is counted twice or lost");
}

thread_local! {
    /// `(time, reads so far)` of this thread's clock while a test drives it by hand.
    static FAKE: Cell<Option<(u64, u32)>> = const { Cell::new(None) };
}

/// The driven clock's time, counting the read; `None` = the real clock.
pub(super) fn fake_clock() -> Option<u64> {
    FAKE.with(|f| {
        let (t, reads) = f.get()?;
        f.set(Some((t, reads + 1)));
        Some(t)
    })
}

type BurstRow = (u16, u64, u64, u64, u64);

/// Two hook calls with cuts, a stage span and a hook inside, on a driven clock: every live burst as
/// `(family, calls, busy, first, last)`, and how often the clock was read.
fn hooks_on_a_driven_clock(parts: bool) -> (Vec<BurstRow>, u32) {
    record::PARTS_ON.store(if parts { 2 } else { 1 }, Relaxed);
    flush_bursts();
    FAKE.set(Some((1_000, 0)));
    let pass = |ns: u64| FAKE.with(|f| f.set(f.get().map(|(t, reads)| (t + ns, reads))));
    for _ in 0..2 {
        let _g = record_hook(event::FAM_RECORD_PIPELINE);
        pass(20);
        record_part(event::FAM_PIPELINE_BOOKS);
        let t = stage_begin();
        pass(300);
        stage_end(23, t, StageMode::Burst);
        pass(7);
        record_part(event::FAM_PIPELINE_ROOTS);
        {
            let _inner = record_hook(event::FAM_OTHER_TOPOLOGY);
            pass(11);
        }
        pass(5);
        record_part(event::FAM_PIPELINE_BOOKS);
        pass(2);
    }
    let reads = FAKE.take().unwrap().1;
    let mut rows: Vec<_> = LOCAL.with(|l| {
        (0..NB).map(|i| l.bursts[i].get()).filter(|b| b.count > 0).map(|b| (b.family, b.count, b.busy, b.first, b.last)).collect()
    });
    rows.sort_unstable();
    flush_bursts();
    (rows, reads)
}

#[test]
fn hooks_keep_their_totals_and_calls_without_their_parts() {
    let _ = started();
    let (with, with_reads) = hooks_on_a_driven_clock(true);
    let (without, without_reads) = hooks_on_a_driven_clock(false);
    let is_part = |f: u16| matches!(f, event::FAM_PIPELINE_BOOKS | event::FAM_PIPELINE_ROOTS);
    let parts: u64 = with.iter().filter(|r| is_part(r.0)).map(|r| r.2).sum();
    // The inner hook's 11 ns are in its own row and in the outer hook's part (or the outer hook, uncut).
    assert_eq!(parts, 2 * (20 + 7 + 11 + 5), "the cuts were made");
    // The hook with what its parts took is the uncut hook; every other row is the same row.
    let whole: Vec<_> = with
        .iter()
        .filter(|r| !is_part(r.0))
        .map(|&(f, calls, busy, first, last)| (f, calls, if f == event::FAM_RECORD_PIPELINE { busy + parts } else { busy }, first, last))
        .collect();
    assert_eq!(without, whole);
    assert_eq!(without.iter().map(|r| r.0).collect::<Vec<_>>(), [23, event::FAM_RECORD_PIPELINE, event::FAM_OTHER_TOPOLOGY], "no part has a row");
    assert_eq!(with_reads - without_reads, 6, "a cut left out reads no clock");
}

#[test]
fn every_hook_family_has_its_own_burst_slot() {
    let _ = started();
    flush_bursts();
    for &(family, _) in event::OWN_FAMILIES {
        drop(record_hook(family));
    }
    for &(family, _) in event::OWN_FAMILIES {
        assert_eq!(burst(family).map(|b| b.count), Some(1), "family {family} was evicted");
        assert!((event::FAMILY_OWN..event::FAMILY_OWN + event::OWN_SLOTS).contains(&family));
    }
    list_closed();
    assert!(LOCAL.with(|l| l.live.get()) == 0 && burst(event::FAM_RECORD_PIPELINE).is_none());
}

#[test]
fn small_hooks_go_with_the_parts() {
    let _ = started();
    flush_bursts();
    let was = record::PARTS_ON.swap(1, Relaxed);
    drop(record_small(event::FAM_RECORD_BARRIER));
    assert!(burst(event::FAM_RECORD_BARRIER).is_none(), "left out with VICTORY_CRIT_PARTS=0");
    record::PARTS_ON.store(2, Relaxed);
    drop(record_small(event::FAM_RECORD_BARRIER));
    assert_eq!(burst(event::FAM_RECORD_BARRIER).map(|b| b.count), Some(1));
    flush_bursts();
    record::PARTS_ON.store(was, Relaxed);
}

#[test]
fn off_by_default_and_a_wait_before_start_records_nothing() {
    assert!(!on() || std::env::var_os("VICTORY_CRIT_PATH").is_some());
    assert_eq!(wait_begin() == 0, !on());
}

#[cfg(target_os = "linux")]
#[test]
fn an_exact_span_carries_the_cpu_it_ran_and_a_blocked_one_does_not() {
    let path = started();
    if sched::thread_sched().is_none() {
        return;
    }
    // Busy for 20 ms, then asleep for 20 ms, inside one exact span.
    let t = stage_begin_exact();
    sched::spin_cpu(20);
    std::thread::sleep(std::time::Duration::from_millis(20));
    stage_end(300, t, StageMode::Exact);
    // A span closed as exact without `stage_begin_exact` has no CPU figure.
    let t = stage_begin();
    stage_end(301, t, StageMode::Exact);
    {
        let _g = span(302);
    }
    flush();
    let trace = file::parse(&std::fs::read(&path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    let th = trace.threads.iter().find(|t| !t.events.is_empty()).unwrap();
    let by = |fam: u64| th.events.iter().find(|e| e.b == fam).unwrap();
    let busy_then_asleep = by(300);
    assert_ne!(busy_then_asleep.flags & span_flags::CPU, 0);
    let wall = busy_then_asleep.t - busy_then_asleep.a;
    assert!(wall >= 38_000_000, "{wall}");
    assert!(busy_then_asleep.e >= 15_000_000, "ran the spin: {}", busy_then_asleep.e);
    assert!(busy_then_asleep.e <= wall - 15_000_000, "did not run while asleep: cpu {} wall {wall}", busy_then_asleep.e);
    assert_eq!(by(301).flags & span_flags::CPU, 0);
    assert_ne!(by(302).flags & span_flags::CPU, 0);
}

#[test]
fn nested_exact_spans_keep_their_own_scheduler_readings() {
    let path = started();
    let outer = stage_begin_exact();
    let burst = stage_begin();
    let inner = stage_begin_exact();
    stage_end(311, inner, StageMode::Exact);
    stage_end(310, burst, StageMode::Burst);
    stage_end(312, outer, StageMode::Exact);
    flush();
    let trace = file::parse(&std::fs::read(&path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    let th = trace.threads.iter().find(|t| !t.events.is_empty()).unwrap();
    let outer_ev = th.events.iter().find(|e| e.b == 312).unwrap();
    let inner_ev = th.events.iter().find(|e| e.b == 311).unwrap();
    assert_eq!(outer_ev.flags & span_flags::CPU, inner_ev.flags & span_flags::CPU);
    assert!(inner_ev.a >= outer_ev.a && inner_ev.t <= outer_ev.t);
}

#[test]
fn a_fault_wait_names_its_family_the_faulting_instruction_and_the_service_thread() {
    let path = started();
    register_image(0x7000_0000, 0x100_0000, "title");
    let b = wait_begin();
    std::thread::sleep(std::time::Duration::from_millis(2));
    // The service thread's stamp sits inside the wait.
    fault_end(b, 321, 0x7000_1234, Stamp { ns: now_ns(), tid: 9, fence: false }, true);
    // A fault that never began (the recorder was off when it parked) writes nothing.
    fault_end(0, 321, 0x7000_1234, Stamp::default(), true);
    flush();
    let trace = file::parse(&std::fs::read(&path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    let th = trace.threads.iter().find(|t| !t.events.is_empty()).unwrap();
    let waits: Vec<&Event> = th.events.iter().filter(|e| e.kind() == Some(Kind::Wait)).collect();
    assert_eq!(waits.len(), 1);
    let w = waits[0];
    assert_eq!((w.b, w.x, w.e), (321, 9, 1));
    assert_ne!(w.flags & wait_flags::FAULT, 0);
    assert_eq!(w.flags & wait_flags::FENCE, 0);
    assert!(w.c >= w.a && w.c <= w.t, "the answer's stamp lies inside the park");
    assert_eq!(unpack_site(w.d as u32), (0, 0x1234));
}

/// A lazy ring gives what a written one gives, wrapped or not.
#[test]
fn a_lazy_ring_reads_like_a_written_one() {
    let (a, b) = (Ring::new(64), Ring::lazy(64));
    for n in 0..200u64 {
        for r in [&a, &b] {
            r.push(&Event::from_words([n, n * 3, 0, n, 0, 0, 0, 0]));
        }
        let (x, y) = (a.read_from(n / 2), b.read_from(n / 2));
        assert_eq!((x.lost, x.next, x.events.len()), (y.lost, y.next, y.events.len()));
        assert!(x.events.iter().zip(&y.events).all(|(x, y)| x.words() == y.words()));
    }
    assert_eq!((a.capacity(), b.capacity()), (64, 64));
}

/// The point of it: a ring few events went into holds the pages of those events.
#[cfg(target_os = "linux")]
#[test]
fn a_lazy_ring_holds_only_the_pages_written() {
    let ring = Ring::lazy(RING_EVENTS);
    assert_eq!(ring.resident_pages(), 0);
    for n in 0..100u64 {
        ring.push(&Event::from_words([n; 8]));
    }
    assert_eq!((ring.resident_pages(), ring.resident()), (2, 8192));
    assert_eq!(Ring::new(RING_EVENTS).resident(), 1 << 20);
}
