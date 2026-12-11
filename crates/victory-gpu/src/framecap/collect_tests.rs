use super::*;
use crate::framecap::spill::Spill;

fn job(dir: &Path) -> Job {
    let cmd = CmdRec::Dispatch { x: 1, y: 1, z: 1 };
    let mut meta = Meta::default();
    meta.frame = 9;
    Job {
        dir: dir.to_owned(),
        n: 9,
        meta,
        subs: vec![vec![cmd; 2000]],
        spirv: vec![("spirv/a.spv".into(), vec![3, 2, 35, 7]), ("spirv/a.spv".into(), vec![3, 2, 35, 7])],
        ring: Some(vec![7u8; 1 << 20]),
        initial: Reading::default(),
        finals: Reading::default(),
        ranges: Vec::new(),
        cleared: BTreeSet::new(),
        known_images: BTreeSet::new(),
        referenced_buffers: BTreeSet::new(),
        gaps: Vec::new(),
        host: Default::default(),
    }
}

#[test]
fn the_worker_writes_a_partial_and_renames_it_when_whole() {
    let _serial = crate::test_serial::lock();
    let dir = tempfile::tempdir().unwrap();
    let report = job(dir.path()).run_with_limit(1 << 30).unwrap();
    assert!(report.contains("frame-9.vcap"), "{report}");
    let vcap = dir.path().join("frame-9.vcap");
    assert!(vcap.exists() && !partial_path(&vcap).exists());
    let mut open = victory_vulkan::capture::Opened::open(std::fs::File::open(&vcap).unwrap()).unwrap();
    assert_eq!(open.meta.frame, 9);
    assert!(open.meta.complete, "{:?}", open.meta.not_captured);
    assert_eq!(open.submissions[0].len(), 2000);
    assert_eq!(open.blob("ring.bin").unwrap().len(), 1 << 20);
    assert_eq!(open.blob("spirv/a.spv").unwrap(), [3, 2, 35, 7]);
    assert_eq!(open.meta.ring.len(), 1);
}

#[test]
fn a_failed_write_leaves_no_vcap_and_no_partial() {
    let _serial = crate::test_serial::lock();
    let dir = tempfile::tempdir().unwrap();
    let e = job(dir.path()).run_with_limit(1000).unwrap_err();
    assert!(e.contains("bound") || e.contains("MiB"), "{e}");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0, "nothing is left behind");
}

#[test]
fn a_killed_writer_leaves_only_a_partial_that_does_not_open() {
    let _serial = crate::test_serial::lock();
    let dir = tempfile::tempdir().unwrap();
    let vcap = dir.path().join("frame-1.vcap");
    let partial = partial_path(&vcap);
    assert_eq!(partial.file_name().unwrap(), "frame-1.vcap.partial");
    std::fs::write(&partial, b"VICTCAP\0half a file").unwrap();
    assert!(!vcap.exists(), "no .vcap until the rename");
    assert!(victory_vulkan::capture::Opened::open(std::fs::File::open(&partial).unwrap()).is_err());
}

#[test]
fn spirv_names_tell_equal_hashes_with_different_bytes_apart() {
    let _serial = crate::test_serial::lock();
    assert_ne!(spirv_name("rect", "", &[1]), spirv_name("rect", "", &[2]));
    assert_eq!(spirv_name("vertex", "ab", &[1]), spirv_name("vertex", "ab", &[1]));
}

#[test]
fn images_and_root_data_stream_from_disk_into_the_vcap_and_read_back() {
    let _serial = crate::test_serial::lock();
    let dir = tempfile::tempdir().unwrap();
    let spill = std::sync::Arc::new(Spill::create(dir.path()).unwrap());
    // 24 MiB of "image" in three pieces, more than one section_stream piece.
    let img: Vec<u8> = (0..24u32 << 20).map(|i| (i % 251) as u8).collect();
    spill.put_image(0x77, 4, &img);
    let mut j = job(dir.path());
    j.meta.images.push(ImageRec { handle: 0x77, ..Default::default() });
    j.known_images.insert(0x77);
    j.initial = Reading::default();
    let root = Spill::create(dir.path()).unwrap();
    let off = root.append(&[5u8; 100]).unwrap();
    j.host.roots.recs.push(HostData { submission: 0, buffer: 1, offset: 0, title: 0x1000, len: 100, at: off });
    j.host.roots.len = 100;
    j.host.roots.store = Some(root);
    j.finals = snap::with_spill(spill);
    let report = j.run_with_limit(1 << 30).unwrap();
    assert!(report.contains("1 image contents"), "{report}");
    let mut open = victory_vulkan::capture::Opened::open(std::fs::File::open(dir.path().join("frame-9.vcap")).unwrap()).unwrap();
    assert_eq!(open.blob("img/77.bin").unwrap(), img);
    assert_eq!(open.blob("host-data.bin").unwrap(), vec![5u8; 100]);
    assert_eq!(open.meta.images[0].layout, 4);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "only the .vcap remains");
}

#[test]
fn root_data_over_the_bound_is_dropped_and_counted_not_fatal() {
    let _serial = crate::test_serial::lock();
    let dir = tempfile::tempdir().unwrap();
    let mut j = job(dir.path());
    j.ring = None;
    let root = Spill::create(dir.path()).unwrap();
    root.append(&vec![1u8; 4 << 20]).unwrap();
    j.host.roots.len = 4 << 20;
    j.host.roots.store = Some(root);
    j.host.roots.recs.push(HostData { submission: 0, buffer: 1, offset: 0, title: 1, len: 4 << 20, at: 0 });
    j.run_with_limit(1 << 20).unwrap();
    let open = victory_vulkan::capture::Opened::open(std::fs::File::open(dir.path().join("frame-9.vcap")).unwrap()).unwrap();
    assert!(open.meta.host_data.is_empty() && !open.meta.complete);
    assert!(open.meta.not_captured.iter().any(|g| g.contains("did not fit")), "{:?}", open.meta.not_captured);
}
