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

#[test]
fn the_ring_is_kept_for_every_way_a_draw_reads_it() {
    use super::collect::reads_ring;
    use victory_vulkan::capture::CmdRec;
    let offsets = CmdRec::SetDescriptorOffsets { compute: false, layout: 1, first_set: 0, slots: vec![0], offsets: vec![4096] };
    let dynamic = CmdRec::BindDescriptorSets { compute: false, layout: 1, first_set: 0, sets: vec![2], dynamic_offsets: vec![64] };
    let static_sets = CmdRec::BindDescriptorSets { compute: false, layout: 1, first_set: 0, sets: vec![2], dynamic_offsets: vec![] };
    let draw = CmdRec::DrawMeshTasks { x: 1, y: 1, z: 1 };
    assert!(reads_ring(&[vec![offsets, draw.clone()]]), "SetDescriptorOffsets alone must keep the ring");
    assert!(reads_ring(&[vec![dynamic]]), "dynamic offsets alone must keep the ring");
    assert!(!reads_ring(&[vec![static_sets, draw]]), "no push and no offsets: no ring");
    assert!(!reads_ring(&[]));
}

#[test]
fn ring_reads_name_each_slice_the_commands_use() {
    use super::collect::ring_reads;
    use victory_vulkan::capture::CmdRec;
    let a = CmdRec::SetDescriptorOffsets { compute: false, layout: 1, first_set: 0, slots: vec![0], offsets: vec![4096, 4096, 8192] };
    let b = CmdRec::BindDescriptorSets { compute: false, layout: 1, first_set: 0, sets: vec![], dynamic_offsets: vec![64] };
    assert_eq!(ring_reads(&[vec![a, b]]), vec![(64, 1), (4096, 1), (8192, 1)]);
}
