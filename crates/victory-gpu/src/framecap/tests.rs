use super::*;

fn frame(pipes: &[(u64, bool)], work: u64) -> Frame {
    Frame { pipes: pipes.iter().copied().collect(), passes: [(64, 64, 1)].into(), work, ..Default::default() }
}

fn label(p: u64) -> String {
    format!("vertex:V+pixel:{}", if p == 1 { "PS_Sky" } else { "PS_Other" })
}

#[test]
fn the_latches_pick_frames() {
    let busy = frame(&[(1, false)], 250);
    assert!(Latch::Busy.matches(1, &busy).is_some());
    assert!(Latch::Busy.matches(1, &frame(&[], 199)).is_none());
    assert!(Latch::Frame(10).matches(8, &busy).is_none());
    assert!(Latch::Frame(10).matches(9, &busy).is_some());
    assert!(Latch::Frame(10).matches(9, &frame(&[], 0)).is_none(), "an empty frame is never taken");
    assert!(Latch::Needle("PS_Sky".into()).matches_with(1, &busy, &label).unwrap().contains("PS_Sky"));
    assert!(Latch::Needle("PS_Water".into()).matches_with(1, &busy, &label).is_none());
}

/// With no `VICTORY_CAPTURE` every hook is one load of a cached flag: no state
/// is created, no pipeline kept, nothing allocated.
#[test]
fn the_hooks_do_nothing_when_off() {
    assert!(!armed());
    let stages = vec![("vertex".to_owned(), "ab".to_owned(), vec![1u8; 1 << 20])];
    let t = std::time::Instant::now();
    for i in 0..1_000_000u64 {
        pipes::note_graphics(i, 3, "state", &stages, "label");
        pipes::note_compute(i, "ab", &stages[0].2);
        on_submission(0, false, &[]);
        on_present(i, None);
    }
    assert!(t.elapsed() < std::time::Duration::from_secs(2), "{:?}", t.elapsed());
    assert!(pipes::with(0, |_| ()).is_none(), "no pipeline was kept");
    assert!(STATE.lock().is_none(), "no capture state was created");
}
