use super::*;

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
    let dir = tempfile::tempdir().unwrap();
    let e = job(dir.path()).run_with_limit(1000).unwrap_err();
    assert!(e.contains("bound") || e.contains("MiB"), "{e}");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0, "nothing is left behind");
}

#[test]
fn a_killed_writer_leaves_only_a_partial_that_does_not_open() {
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
    assert_ne!(spirv_name("rect", "", &[1]), spirv_name("rect", "", &[2]));
    assert_eq!(spirv_name("vertex", "ab", &[1]), spirv_name("vertex", "ab", &[1]));
}
