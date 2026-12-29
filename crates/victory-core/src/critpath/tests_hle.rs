//! The scheduler checkpoints of waits and the HLE import spans (`hle`).

use super::*;
use crate::critpath::event::{Kind, pack_site, span_flags, unpack_site};
use crate::critpath::hle::{HleMode, force_mode};

fn started() -> PathBuf {
    let path = std::env::temp_dir().join(format!("critpath-hle-{}-{:?}.bin", std::process::id(), std::thread::current().id()));
    assert!(start(path.clone(), false));
    force_mode(HleMode::All);
    path
}

fn read(path: &PathBuf) -> file::Trace {
    flush();
    let trace = file::parse(&std::fs::read(path).unwrap()).unwrap();
    let _ = std::fs::remove_file(path);
    trace
}

#[test]
fn a_wait_leaves_a_checkpoint_pair_and_the_sleep_inside_it_ran_no_cpu() {
    let path = started();
    if sched::thread_sched().is_none() {
        return;
    }
    sched::spin_cpu(5);
    let b = wait_begin();
    std::thread::sleep(std::time::Duration::from_millis(15));
    wait_end(b, 0x10, 0x20, Stamp::default(), 258, event::wait_flags::TIMEOUT);
    let trace = read(&path);
    let th = trace.threads.iter().find(|t| !t.events.is_empty()).unwrap();
    let s = th.events.iter().find(|e| e.kind() == Some(Kind::Sched)).expect("a checkpoint event");
    let w = th.events.iter().find(|e| e.kind() == Some(Kind::Wait)).unwrap();
    assert_eq!((s.a, s.t), (w.a, w.t), "the pair is the wait's own begin and end");
    assert!(s.d >= s.b && s.e >= s.c, "cumulative readings do not go backwards");
    assert!(s.d - s.b < 5_000_000, "blocked 15 ms, ran {} ns", s.d - s.b);
    assert!(s.b >= 3_000_000, "the 5 ms spin before it is in the cumulative reading: {}", s.b);
}

#[test]
fn a_cum_span_carries_its_begin_readings_so_the_end_reading_is_begin_plus_delta() {
    let path = started();
    if sched::thread_sched().is_none() {
        return;
    }
    sched::spin_cpu(5);
    std::thread::yield_now();
    let t = stage_begin_exact();
    sched::spin_cpu(10);
    stage_end(400, t, StageMode::Exact);
    let trace = read(&path);
    let th = trace.threads.iter().find(|t| !t.events.is_empty()).unwrap();
    let e = th.events.iter().find(|e| e.b == 400).unwrap();
    assert_eq!(e.flags & (span_flags::CPU | span_flags::CUM), span_flags::CPU | span_flags::CUM);
    assert!(e.e >= 7_000_000, "ran the spin: {}", e.e);
    assert!(e.c > 0, "cumulative CPU at the begin");
}

#[test]
fn short_calls_to_one_import_from_one_site_are_one_run_and_a_wait_cuts_it() {
    let path = started();
    let fam = hle_family("hle.test.dll!HeapAlloc");
    assert!(fam >= event::FAMILY_HLE);
    hle::add_image(0x1_4000_0000, 0x100_0000).unwrap();
    let site = 0x1_4000_0000 + 0x1234;
    let wait_tick = |after: u64| {
        while now_ns() <= after {
            std::hint::spin_loop();
        }
    };
    for _ in 0..5 {
        let b = hle_begin(false);
        std::hint::black_box(0);
        // Windows QPC can return equal timestamps for back-to-back empty calls;
        // `hle::record` drops zero-duration calls (`end <= from`).
        wait_tick(b.ns);
        hle_end(fam, b, site);
    }
    // Another site of the same import is its own entry.
    let b = hle_begin(false);
    wait_tick(b.ns);
    hle_end(fam, b, 0x1_4000_0000 + 0x99);
    let b = wait_begin();
    std::thread::sleep(std::time::Duration::from_millis(2));
    wait_end(b, 1, 0, Stamp::default(), 258, event::wait_flags::TIMEOUT);
    let trace = read(&path);
    let th = trace.threads.iter().find(|t| !t.events.is_empty()).unwrap();
    let hle: Vec<&Event> = th.events.iter().filter(|e| e.flags & span_flags::HLE != 0).collect();
    assert_eq!(hle.len(), 2, "{hle:?}");
    let main = hle.iter().find(|e| e.c == 5).expect("five calls in one run");
    assert_eq!(main.flags, span_flags::HLE | span_flags::APPORTION);
    assert_eq!(unpack_site(main.x), (0, 0x1234));
    assert_eq!(hle.iter().map(|e| e.c).sum::<u64>(), 6);
    let wait_at = th.events.iter().position(|e| e.kind() == Some(Kind::Wait)).unwrap();
    assert!(th.events.iter().position(|e| e.flags & span_flags::HLE != 0).unwrap() < wait_at, "the run is written before the wait");
    assert_eq!(trace.family_name(fam), "hle.test.dll!HeapAlloc");
}

#[test]
fn a_slow_call_is_a_span_of_its_own_and_an_exact_call_splits_into_run_and_blocked() {
    let path = started();
    let fam = hle_family("hle.test.dll!ReadFile");
    // Slow aggregated call: 25 ms of sleep, one event, count 1, the whole interval busy.
    let b = hle_begin(false);
    std::thread::sleep(std::time::Duration::from_millis(25));
    hle_end(fam, b, 0);
    // Exact call: 10 ms of CPU then 20 ms asleep.
    let b = hle_begin(true);
    sched::spin_cpu(10);
    std::thread::sleep(std::time::Duration::from_millis(20));
    hle_end(fam, b, 0);
    let trace = read(&path);
    let th = trace.threads.iter().find(|t| !t.events.is_empty()).unwrap();
    let hle: Vec<&Event> = th.events.iter().filter(|e| e.flags & span_flags::HLE != 0).collect();
    assert_eq!(hle.len(), 2);
    let slow = hle[0];
    assert_eq!((slow.c, slow.flags & span_flags::APPORTION != 0, slow.d >= 24_000_000), (1, true, true));
    let exact = hle[1];
    if sched::thread_sched().is_some() {
        assert_eq!(exact.flags & span_flags::APPORTION, 0);
        assert_eq!(exact.flags & (span_flags::CPU | span_flags::CUM), span_flags::CPU | span_flags::CUM);
        assert!(exact.e >= 7_000_000 && exact.e < 20_000_000, "{}", exact.e);
    } else {
        // Without per-thread scheduler accounting (non-Unix), long calls fall back to apportioned spans.
        assert_ne!(exact.flags & span_flags::APPORTION, 0);
    }
}

#[test]
fn a_call_that_contained_a_recorded_wait_counts_only_from_the_waits_end() {
    let path = started();
    let fam = hle_family("hle.test.dll!WaitForSingleObject");
    let b = hle_begin(true);
    let w = wait_begin();
    std::thread::sleep(std::time::Duration::from_millis(30));
    let tail = std::time::Instant::now();
    wait_end(w, 1, 0, Stamp::default(), 258, event::wait_flags::TIMEOUT);
    std::thread::sleep(std::time::Duration::from_millis(1));
    hle_end(fam, b, 0);
    let tail = tail.elapsed();
    let trace = read(&path);
    let th = trace.threads.iter().find(|t| !t.events.is_empty()).unwrap();
    let wait = th.events.iter().find(|e| e.kind() == Some(Kind::Wait)).unwrap();
    let call = th.events.iter().find(|e| e.flags & span_flags::HLE != 0).unwrap();
    assert!(call.a >= wait.t, "starts after the wait ended: {} < {}", call.a, wait.t);
    // No longer than the time since the wait's end as the test saw it (a sleep can overshoot by much).
    assert!(u128::from(call.t - call.a) <= tail.as_nanos(), "{} ns of a tail of {tail:?}", call.t - call.a);
}

#[test]
fn off_and_cold_modes_record_nothing_and_a_nested_call_inside_the_recorder_is_skipped() {
    let path = started();
    force_mode(HleMode::Off);
    assert_eq!(hle_begin(false).ns, 0);
    force_mode(HleMode::All);
    let fam = hle_family("hle.test.dll!X");
    LOCAL.with(|l| l.busy.set(true));
    assert_eq!(hle_begin(false).ns, 0, "no recording from inside the recorder");
    LOCAL.with(|l| l.busy.set(false));
    let b = hle_begin(false);
    assert_ne!(b.ns, 0);
    hle_end(0, b, 0);
    let trace = read(&path);
    assert!(trace.threads.iter().all(|t| t.events.iter().all(|e| e.flags & span_flags::HLE == 0)), "family 0 and the off mode leave nothing");
    assert!(fam >= event::FAMILY_HLE);
}

#[test]
fn a_site_outside_every_image_is_zero_and_the_packing_round_trips() {
    assert_eq!(hle::site_of(0x5), 0);
    assert_eq!(unpack_site(pack_site(3, 0xabc_def)), (3, 0xabc_def));
    assert_eq!(pack_site(20, 5), 0);
    assert_eq!(pack_site(1, 1 << 30), 0);
}
