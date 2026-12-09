use super::*;

fn frame(lines: &[&str], work: u64) -> Frame {
    Frame { lines: lines.iter().map(|s| (*s).to_owned()).collect(), work, ..Default::default() }
}

#[test]
fn the_latches_pick_frames() {
    let busy = frame(&["draw vertex:V+pixel:PS_Sky", "pass 64x64 colour=1"], 250);
    assert!(Latch::Busy.matches(1, &busy).is_some());
    assert!(Latch::Busy.matches(1, &frame(&[], 199)).is_none());
    assert!(Latch::Frame(10).matches(8, &busy).is_none());
    assert!(Latch::Frame(10).matches(9, &busy).is_some());
    assert!(Latch::Frame(10).matches(9, &frame(&[], 0)).is_none(), "an empty frame is never taken");
    assert!(Latch::Needle("PS_Sky".into()).matches(1, &busy).unwrap().contains("PS_Sky"));
    assert!(Latch::Needle("PS_Water".into()).matches(1, &busy).is_none());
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
