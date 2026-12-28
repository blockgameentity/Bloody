//! `submit`: what may join a batch.

use super::*;

fn bottom(publish: Option<AccelCommand>) -> Prepared {
    let build = Build {
        top: false,
        mode: vk::BuildAccelerationStructureModeKHR::BUILD,
        flags: vk::BuildAccelerationStructureFlagsKHR::empty(),
        src: vk::AccelerationStructureKHR::null(),
        dst: vk::AccelerationStructureKHR::null(),
        geometries: Vec::new(),
        primitives: Vec::new(),
        scratch: 0,
    };
    let publish = publish.map(|c| (c, Arc::new(Publication::new(0, None))));
    Prepared { publish, ..Prepared::only(AccelCommand::Build(vec![build])) }
}

/// A bottom level built where a top level was clears that top level's cell:
/// joining the batch before it must not lose the write.
#[test]
fn a_build_that_unnames_a_top_level_keeps_its_cell_write() {
    let clear = AccelCommand::Publish { buffer: vk::Buffer::null(), offset: 8, value: 0 };
    assert!(bottom(None).combine(&mut bottom(None)));
    let mut next = bottom(Some(clear.clone()));
    assert!(!bottom(None).combine(&mut next));
    assert!(next.publish.is_some());
    let mut first = bottom(Some(clear));
    assert!(first.combine(&mut bottom(None)));
    assert!(first.publish.is_some());
}

/// A top-level build or copy carries its cell write and must never merge into
/// an earlier batch, so same-submission shaders observe it via the cell.
#[test]
fn a_top_level_build_keeps_its_publish_separate_from_earlier_builds() {
    let publish = AccelCommand::Publish { buffer: vk::Buffer::null(), offset: 16, value: 0x1000 };
    let top_build = Build {
        top: true,
        mode: vk::BuildAccelerationStructureModeKHR::BUILD,
        flags: vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
        src: vk::AccelerationStructureKHR::null(),
        dst: vk::AccelerationStructureKHR::null(),
        geometries: Vec::new(),
        primitives: Vec::new(),
        scratch: 0,
    };
    let mut top = Prepared {
        publish: Some((publish, Arc::new(Publication::new(0x2000, None)))),
        ..Prepared::only(AccelCommand::Build(vec![top_build]))
    };
    assert!(!bottom(None).combine(&mut top));
    assert!(top.publish.is_some());
}

#[test]
fn release_helpers_are_safe_when_state_is_empty() {
    let _serial = crate::test_serial::lock();
    assert_eq!(release_range(0x1000, 0x2000), 0);
    assert_eq!(release_ranges(&[(0x1000, 0x2000)]), 0);
    assert_eq!(release_unmapped(|_| false), 0);
}
