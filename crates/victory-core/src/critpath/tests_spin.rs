//! `Sleep(0)` spin runs and value writes (`spin`).

use super::*;
use crate::critpath::event::{Kind, value_flags};

fn started() -> PathBuf {
    let path = std::env::temp_dir().join(format!("critpath-spin-{}-{:?}.bin", std::process::id(), std::thread::current().id()));
    assert!(start(path.clone(), false));
    path
}

fn events(path: &PathBuf) -> Vec<Event> {
    flush();
    let trace = file::parse(&std::fs::read(path).unwrap()).unwrap();
    let _ = std::fs::remove_file(path);
    trace.threads.iter().flat_map(|t| t.events.iter().copied()).filter(|e| !matches!(e.kind(), Some(Kind::Sched))).collect()
}

/// `n` calls one microsecond apart from `t0` with the given words.
fn calls(t0: u64, n: u64, caller: u64, addr: u64, target: u64) -> u64 {
    for i in 0..n {
        assert!(!spin_call(t0 + i * 1000, caller, addr, target));
    }
    t0 + n * 1000
}

#[test]
fn a_run_of_calls_at_one_site_with_the_same_words_is_one_spin_event() {
    let path = started();
    let t0 = now_ns();
    let end = calls(t0, 50, 0x1_4fb0_c27, 0x7f00_1000, 41);
    assert_eq!(spin::pending(), Some((0x7f00_1000, 41, 50)));
    present(1);
    let ev = events(&path);
    let spins: Vec<&Event> = ev.iter().filter(|e| e.kind() == Some(Kind::Spin)).collect();
    assert_eq!(spins.len(), 1, "{ev:?}");
    let s = spins[0];
    assert_eq!((s.a, s.b, s.c, s.d), (t0, 0x7f00_1000, 41, 50));
    assert_eq!(s.t, end - 1000, "ends at the last call");
    assert_eq!(ev.iter().position(|e| e.kind() == Some(Kind::Spin)), Some(0), "written before the present that cut it");
}

#[test]
fn a_new_target_or_a_new_site_starts_a_new_run_and_a_lone_call_is_not_a_spin() {
    let path = started();
    let t = now_ns();
    let t = calls(t, 5, 0x100, 0x2000, 7);
    // The counter moved on: same loop, next target.
    let t = calls(t, 4, 0x100, 0x2000, 8);
    // Another loop (site).
    let t = calls(t, 3, 0x200, 0x2000, 8);
    // One call from yet another place.
    calls(t, 1, 0x300, 0x2000, 8);
    present(1);
    let ev = events(&path);
    let got: Vec<(u64, u64, u64)> = ev.iter().filter(|e| e.kind() == Some(Kind::Spin)).map(|e| (e.c, e.d, e.b)).collect();
    assert_eq!(got, vec![(7, 5, 0x2000), (8, 4, 0x2000), (8, 3, 0x2000)], "{ev:?}");
}

#[test]
fn a_pause_longer_than_the_gap_splits_the_run() {
    let path = started();
    let t = now_ns();
    let t = calls(t, 6, 0x100, 0x2000, 7);
    calls(t + SPIN_GAP_NS + 5_000, 6, 0x100, 0x2000, 7);
    present(1);
    let ev = events(&path);
    let n: Vec<u64> = ev.iter().filter(|e| e.kind() == Some(Kind::Spin)).map(|e| e.d).collect();
    assert_eq!(n, vec![6, 6]);
}

#[test]
fn a_recorded_wait_ends_the_run_before_it_and_an_exact_import_call_does_not() {
    let path = started();
    let t = calls(now_ns(), 4, 0x100, 0x2000, 7);
    // A `SwitchToThread`-style exact HLE call in the middle of the loop.
    hle::force_mode(hle::HleMode::All);
    if sched::thread_sched().is_some() {
        let b = hle_begin(true);
        hle_end(1100, b, 0x100);
    }
    calls(t, 4, 0x100, 0x2000, 7);
    let b = wait_begin();
    std::thread::sleep(std::time::Duration::from_millis(2));
    wait_end(b, 0x10, 0, Stamp::default(), 258, event::wait_flags::TIMEOUT);
    let ev = events(&path);
    let kinds: Vec<Kind> = ev.iter().filter(|e| e.kind() != Some(Kind::Span)).map(|e| e.kind().unwrap()).collect();
    assert_eq!(kinds, vec![Kind::Spin, Kind::Wait], "{ev:?}");
    assert_eq!(ev.iter().find(|e| e.kind() == Some(Kind::Spin)).unwrap().d, 8, "one run across the exact call");
}

#[test]
fn a_value_write_is_recorded_with_its_address_and_value_and_marked_when_the_gpu_published_it() {
    let path = started();
    value_write(0x7f00_1000, 41, 8, value_flags::FENCE);
    fence_publication(|| value_write(0x7f00_1000, 42, 8, value_flags::FENCE));
    value_write(0x7f00_2000, 3, 4, 0);
    let ev = events(&path);
    let w: Vec<(u64, u64, u64, u8)> = ev.iter().filter(|e| e.kind() == Some(Kind::ValueWrite)).map(|e| (e.a, e.b, e.c, e.flags)).collect();
    assert_eq!(w, vec![(0x7f00_1000, 41, 8, 2), (0x7f00_1000, 42, 8, 3), (0x7f00_2000, 3, 4, 0)]);
}

#[test]
fn nothing_is_recorded_or_parked_while_off() {
    assert!(!on());
    assert!(!spin_call(0, 0x100, 0x2000, 7));
    assert!(!spin_call(0, 0x100, 0x2000, 7));
    assert_eq!(spin::pending(), None);
    value_write(0x2000, 1, 8, 0);
}
