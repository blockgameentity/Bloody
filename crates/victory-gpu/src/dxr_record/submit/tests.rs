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
