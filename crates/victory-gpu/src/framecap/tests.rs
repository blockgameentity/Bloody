use super::*;

fn frame(pipes: &[(u64, bool)], work: u64) -> Frame {
    Frame { pipes: pipes.iter().copied().collect(), passes: [(64, 64, 1)].into(), work, ..Default::default() }
}

fn label(p: u64) -> String {
    format!("vertex:V+pixel:{}", if p == 1 { "PS_Sky" } else { "PS_Other" })
}

#[test]
fn the_latches_pick_frames() {
    let _serial = crate::test_serial::lock();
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
    let _serial = crate::test_serial::lock();
    assert!(!armed());
    let stages = vec![("vertex".to_owned(), "ab".to_owned(), std::sync::Arc::<[u8]>::from(vec![1u8; 1 << 20]))];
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
    let _serial = crate::test_serial::lock();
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
    let _serial = crate::test_serial::lock();
    use super::collect::ring_reads;
    use victory_vulkan::capture::CmdRec;
    let a = CmdRec::SetDescriptorOffsets { compute: false, layout: 1, first_set: 0, slots: vec![0], offsets: vec![4096, 4096, 8192] };
    let b = CmdRec::BindDescriptorSets { compute: false, layout: 1, first_set: 0, sets: vec![], dynamic_offsets: vec![64] };
    assert_eq!(ring_reads(&[vec![a, b]]), vec![(64, 1), (4096, 1), (8192, 1)]);
}

mod twins {
    use std::collections::BTreeSet;

    use ash::vk;
    use victory_vulkan::capture::model::{ImageRec, Meta, ViewRec};
    use victory_vulkan::capture::{CmdRec, twins, validate};
    use victory_vulkan::depth_copy::DepthCopyMode;

    use crate::target::TwinParts;

    const DEPTH: u64 = 0x100;
    const DEPTH_VIEW: u64 = 0x101;
    const TWIN: u64 = 0x200;
    const READ: u64 = 0x201;
    const FLOAT: u64 = 0x202;
    const UINT: u64 = 0x203;

    /// A 512x512 `R16_UNORM` twin as `Image::depth_twin_spec` makes it for a `D16_UNORM` target.
    fn parts() -> TwinParts {
        TwinParts {
            key: 0x2004_5388_000,
            depth: DEPTH,
            image: TWIN,
            format: vk::Format::R16_UNORM.as_raw(),
            description: victory_vulkan::image::Description {
                image_type: vk::ImageType::TYPE_2D,
                format: vk::Format::R16_UNORM,
                width: 512,
                height: 512,
                depth: 1,
                mips: 1,
                layers: 1,
                usage: vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                prefers_dedicated: false,
                block_view_compatible: false,
                mutable_format: true,
            },
            mode: DepthCopyMode::Steps16,
            views: [READ, FLOAT, UINT],
        }
    }

    fn depth_meta() -> Meta {
        let mut meta = Meta::default();
        meta.images.push(ImageRec {
            handle: DEPTH,
            format: vk::Format::D16_UNORM.as_raw(),
            width: 512,
            height: 512,
            mips: 1,
            layers: 1,
            label: "target".into(),
            ..Default::default()
        });
        meta.views.push(ViewRec { handle: DEPTH_VIEW, image: DEPTH, role: "whole".into(), mips: 1, layers: 1, ..Default::default() });
        meta.complete = true;
        meta
    }

    /// The copy `target::depth_uav_twin_copy` records on a UAV barrier exit.
    fn copy() -> CmdRec {
        CmdRec::CopyDepthFromImage {
            src_image: TWIN,
            src_view: READ,
            src_format: vk::Format::R16_UNORM.as_raw(),
            dst_image: DEPTH,
            dst_view: DEPTH_VIEW,
            dst_format: vk::Format::D16_UNORM.as_raw(),
            src_offset: [0, 0],
            dst_offset: [0, 0],
            extent: [512, 512],
            mode: 1,
        }
    }

    #[test]
    fn a_twin_named_by_a_storage_slot_or_a_copy_is_described_with_its_three_views() {
        let _serial = crate::test_serial::lock();
        let p = parts();
        assert!(p.records(&BTreeSet::new(), &BTreeSet::new()).is_none(), "nothing names it: not described");
        let (image, views) = p.records(&BTreeSet::new(), &BTreeSet::from([FLOAT])).expect("a storage slot's view names it");
        assert!(p.records(&BTreeSet::from([TWIN]), &BTreeSet::new()).is_some(), "a copy's source image names it");
        assert_eq!((image.handle, image.width, image.height, image.mips), (TWIN, 512, 512, 1));
        assert!(image.label.starts_with(twins::LABEL), "{}", image.label);
        assert_ne!(image.usage & vk::ImageUsageFlags::TRANSFER_SRC.as_raw(), 0, "a capture reads it back");
        let got: Vec<(u64, &str, i32)> = views.iter().map(|v| (v.handle, v.role.as_str(), v.format)).collect();
        assert_eq!(
            got,
            vec![
                (READ, "cast", vk::Format::R16_UINT.as_raw()),
                (FLOAT, "cast", vk::Format::R16_UNORM.as_raw()),
                (UINT, "cast", vk::Format::R16_UINT.as_raw()),
            ]
        );
        assert!(views.iter().all(|v| v.image == TWIN));
    }

    /// A capture that describes the twin replays its copy as is: nothing to repair, nothing missing.
    #[test]
    fn a_described_twin_makes_the_depth_copy_replayable() {
        let _serial = crate::test_serial::lock();
        let mut meta = depth_meta();
        let (image, views) = parts().records(&BTreeSet::from([TWIN]), &BTreeSet::from([READ])).unwrap();
        meta.images.push(image);
        meta.views.extend(views);
        meta.storage_slots.push((7, FLOAT));
        let subs = vec![vec![copy()]];
        assert!(twins::recreate(&mut meta, &subs).is_empty(), "nothing to recreate");
        let report = validate::validate(&meta, &subs, &|_| true);
        assert!(report.ok(), "{:?}", report.problems);
    }

    /// `wcap-1`: the copies named twins no table held; opening recreates them from the copy and the
    /// depth image, drops the writer's "commands name unknown handles" gaps and says the twins'
    /// in-frame writes are not wired.
    #[test]
    fn an_older_capture_gets_its_twins_back_from_the_copies() {
        let _serial = crate::test_serial::lock();
        let mut meta = depth_meta();
        meta.complete = false;
        meta.not_captured = vec![
            "1 image(s) the commands name are not title targets (first 0x200)".into(),
            "1 view(s) the commands name are unknown (first 0x201)".into(),
        ];
        let subs = vec![vec![copy(), copy()]];
        assert!(!validate::validate(&meta, &subs, &|_| true).ok());
        let notes = twins::recreate(&mut meta, &subs);
        assert!(notes[0].contains("recreated 1 depth twin image(s) and 1 view(s)"), "{notes:?}");
        assert!(notes.iter().any(|n| n.contains("WARNING") && n.contains("not replayed")), "{notes:?}");
        let twin = meta.images.iter().find(|i| i.handle == TWIN).unwrap();
        assert_eq!((twin.format, twin.width, twin.height), (vk::Format::R16_UNORM.as_raw(), 512, 512));
        let read = meta.views.iter().find(|v| v.handle == READ).unwrap();
        assert_eq!((read.role.as_str(), read.format, read.image), ("cast", vk::Format::R16_UINT.as_raw(), TWIN));
        assert!(meta.complete && meta.not_captured.is_empty(), "{:?}", meta.not_captured);
        assert!(validate::validate(&meta, &subs, &|_| true).ok());
        assert!(twins::recreate(&mut meta, &subs).is_empty(), "a second open finds nothing to do");
    }

    /// Other gaps keep a repaired capture incomplete.
    #[test]
    fn a_repair_keeps_unrelated_gaps() {
        let _serial = crate::test_serial::lock();
        let mut meta = depth_meta();
        meta.complete = false;
        meta.not_captured = vec![
            "1 image(s) the commands name are not title targets (first 0x200)".into(),
            "contents of 1 image(s) not captured: the staging budget (VICTORY_CAPTURE_STAGING_MIB) was used up (first 0x9)".into(),
        ];
        twins::recreate(&mut meta, &[vec![copy()]]);
        assert!(!meta.complete);
        assert_eq!(meta.not_captured.len(), 1, "{:?}", meta.not_captured);
    }

    #[test]
    fn staging_in_flight_is_bounded_by_the_ram_budget_not_the_frame() {
        let _serial = crate::test_serial::lock();
        if std::env::var_os("VICTORY_CAPTURE_STAGING_MIB").is_none() && std::env::var_os("VICTORY_CAPTURE_RAM_MIB").is_none() {
            // A world frame's 2 GiB of targets stream through this window to disk.
            assert_eq!(super::super::snap::staging_budget(), 256 << 20);
            assert_eq!(super::super::spill::ram_budget(), 512 << 20);
        }
    }
}

/// Indirect records are kept as the title's memory held them at submission; the comparison with
/// the later read says how many moved (`wcap-2`: the transient ring was reused before the capture read it).
#[test]
fn host_written_arguments_are_kept_at_submission_and_their_later_change_is_counted() {
    let _serial = crate::test_serial::lock();
    use std::cell::RefCell;
    use std::collections::HashMap;

    use super::hostargs::{Taken, compare, note, title_of};
    use crate::resource::ImportRange;
    use victory_vulkan::capture::CmdRec;

    let ranges = [ImportRange { base: 0xfbf0_0000, len: 0x10_0000, buffer: 9, device: 0x5_0000_0000, offset: 0x2000 }];
    assert_eq!(title_of(&ranges, 9, 0x2010), Some(0xfbf0_0010));
    assert_eq!(title_of(&ranges, 8, 0x2010), None, "another buffer");
    assert_eq!(title_of(&ranges, 9, 0x10), None, "before the range");

    let sane: Vec<u8> = [36u32, 2, 0, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    let memory: RefCell<HashMap<u64, Vec<u8>>> = RefCell::new(HashMap::from([(0xfbf0_0010, sane.clone()), (0xfbf0_1000, vec![7; 64])]));
    let read = |at: u64, len: u64| memory.borrow().get(&at).map(|b| b[..len as usize].to_vec());
    let mut taken = Taken::default();
    note(&mut taken, 68, 288, &CmdRec::DrawIndirect { buffer: 9, offset: 0x2010, count: 1, indexed: true }, &ranges, &read);
    note(&mut taken, 68, 1, &CmdRec::BindVertexBuffers { first: 0, buffers: vec![(9, 0x3000)] }, &ranges, &|a, _| read(a, 64));
    note(&mut taken, 68, 2, &CmdRec::DrawIndirect { buffer: 4, offset: 0, count: 1, indexed: false }, &ranges, &read);
    assert_eq!((taken.args.len(), taken.samples.len(), taken.unread), (1, 1, 1));
    assert_eq!((taken.args[0].submission, taken.args[0].command, taken.args[0].stride), (68, 288, 20));
    assert_eq!(taken.args[0].bytes, sane);

    // The ring moves on: floats where the record was.
    let floats: Vec<u8> = [1_217_943_553u32, 1_097_859_072, 1, 1, 1].iter().flat_map(|w| w.to_le_bytes()).collect();
    memory.borrow_mut().insert(0xfbf0_0010, floats);
    memory.borrow_mut().insert(0xfbf0_1000, vec![8; 64]);
    let lines = compare(&taken, &|a, l| read(a, l.min(64)));
    assert!(lines[0].contains("1 commands kept") && lines[0].contains("1 read differently") && lines[0].contains("1 absurd then, 0 absurd at submission"), "{lines:?}");
    assert!(lines[1].contains("1 binds sampled") && lines[1].contains("1 read differently"), "{lines:?}");
}
