use super::*;

fn frame(lines: &[&str], work: u64) -> Frame {
    Frame { lines: lines.iter().map(|s| (*s).to_owned()).collect(), work, ..Default::default() }
}

#[test]
fn the_latches_pick_frames() {
    let busy = frame(&["draw vertex:V+pixel:PS_Sky", "pass 64x64 colour=1"], 250);
    assert!(Latch::Busy.matches(1, &busy).is_some());
    assert!(Latch::Busy.matches(1, &frame(&[], 199)).is_none());
    assert!(Latch::Frame(10).matches(9, &busy).is_none());
    assert!(Latch::Frame(10).matches(11, &busy).is_some());
    assert!(Latch::Frame(10).matches(11, &frame(&[], 0)).is_none(), "an empty frame is never taken");
    assert!(Latch::Needle("PS_Sky".into()).matches(1, &busy).unwrap().contains("PS_Sky"));
    assert!(Latch::Needle("PS_Water".into()).matches(1, &busy).is_none());
}
