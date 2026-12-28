//! `accel.rs` on the CPU: the geometry structs carry what the plan said, by
//! value, and the stream names each command.

use super::*;

fn triangles() -> Geometry {
    Geometry::Triangles {
        flags: vk::GeometryFlagsKHR::OPAQUE,
        vertex_format: vk::Format::R32G32B32_SFLOAT,
        vertex_data: 0x1_0000_0100,
        vertex_stride: 12,
        max_vertex: 99,
        index_type: vk::IndexType::UINT16,
        index_data: 0x2_0000_0000,
        transform_data: 0x3_0000_0010,
    }
}

#[test]
fn triangle_geometry_holds_the_plan_by_value() {
    let made = vk_geometries(&[triangles()]);
    assert_eq!(made.len(), 1);
    let g = &made[0];
    assert_eq!(g.geometry_type, vk::GeometryTypeKHR::TRIANGLES);
    assert_eq!(g.flags, vk::GeometryFlagsKHR::OPAQUE);
    // SAFETY: the union member the geometry type names.
    let t = unsafe { g.geometry.triangles };
    assert_eq!(t.vertex_format, vk::Format::R32G32B32_SFLOAT);
    // SAFETY: device addresses were written into these unions.
    unsafe {
        assert_eq!(t.vertex_data.device_address, 0x1_0000_0100);
        assert_eq!(t.index_data.device_address, 0x2_0000_0000);
        assert_eq!(t.transform_data.device_address, 0x3_0000_0010);
    }
    assert_eq!((t.vertex_stride, t.max_vertex, t.index_type), (12, 99, vk::IndexType::UINT16));
    assert!(t.p_next.is_null());
}

#[test]
fn aabb_and_instance_geometry() {
    let made = vk_geometries(&[
        Geometry::Aabbs { flags: vk::GeometryFlagsKHR::empty(), data: 0x4000, stride: 24 },
        Geometry::Instances { flags: vk::GeometryFlagsKHR::empty(), data: 0x8000 },
    ]);
    assert_eq!(made[0].geometry_type, vk::GeometryTypeKHR::AABBS);
    // SAFETY: the members the geometry types name.
    unsafe {
        assert_eq!(made[0].geometry.aabbs.data.device_address, 0x4000);
        assert_eq!(made[0].geometry.aabbs.stride, 24);
        assert_eq!(made[1].geometry.instances.data.device_address, 0x8000);
        assert_eq!(made[1].geometry.instances.array_of_pointers, vk::FALSE);
    }
    assert_eq!(made[1].geometry_type, vk::GeometryTypeKHR::INSTANCES);
}

#[test]
fn every_command_has_a_name_and_a_stream_slot() {
    let commands = [
        AccelCommand::Build(vec![Build {
            top: false,
            flags: vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
            mode: vk::BuildAccelerationStructureModeKHR::BUILD,
            src: vk::AccelerationStructureKHR::null(),
            dst: vk::AccelerationStructureKHR::null(),
            scratch: 0x10_0000,
            geometries: vec![triangles()],
            primitives: vec![33],
        }]),
        AccelCommand::Copy {
            src: vk::AccelerationStructureKHR::null(),
            dst: vk::AccelerationStructureKHR::null(),
            mode: vk::CopyAccelerationStructureModeKHR::COMPACT,
        },
        AccelCommand::Publish { buffer: vk::Buffer::null(), offset: 8, value: 0 },
        AccelCommand::CompactedSizes {
            structures: vec![],
            pool: vk::QueryPool::null(),
            first: 0,
            dst: vk::Buffer::null(),
            offset: 0,
            stride: 8,
        },
    ];
    let names: Vec<_> = commands.iter().map(AccelCommand::name).collect();
    assert_eq!(names, ["build_acceleration_structures", "copy_acceleration_structure", "publish_acceleration_structure", "write_compacted_sizes"]);
    let mut stream = crate::stream::Stream::new();
    for c in commands {
        stream.push(crate::stream::Command::Accel(c));
    }
    assert_eq!(stream.commands().len(), 4);
}

/// The barriers name the build stage on the side that touches structures.
#[test]
fn barriers_order_builds_against_everything_else() {
    let Barrier::MemoryScoped { dst_stage, dst_access, .. } = BEFORE else { panic!() };
    assert_eq!(dst_stage, vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR);
    assert!(dst_access.contains(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR));
    let Barrier::MemoryScoped { src_stage, src_access, dst_access, .. } = AFTER else { panic!() };
    assert_eq!(src_stage, vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR);
    assert_eq!(src_access, vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR);
    assert!(dst_access.contains(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR));
}

/// Whether `barrier` makes a write at `from` available and visible to an
/// access at `to` (the stages and accesses that stand for others included).
fn orders(barrier: &Barrier, from: (Stage, Access), to: (Stage, Access)) -> bool {
    let Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } = *barrier else { return false };
    let stage = |have: Stage, want: Stage| {
        crate::frame_graph::stages::expand_stages(have)
            .is_some_and(|exp| exp.contains(want))
            || have.contains(want)
    };
    let written = src_access.contains(Access::MEMORY_WRITE) || src_access.contains(from.1);
    let read = dst_access.contains(to.1)
        || (dst_access.contains(Access::MEMORY_READ) && to.1 != Access::TRANSFER_WRITE);
    stage(src_stage, from.0) && stage(dst_stage, to.0) && written && read
}

type Stage = vk::PipelineStageFlags2;
type Access = vk::AccessFlags2;

/// Build input written by a shader or a copy -> build -> ray query in any
/// consuming stage, and the cell the slot names between them. Each check is
/// also run against a barrier with that side taken away, which it must refuse.
#[test]
fn a_trace_is_ordered_after_the_build_and_the_build_after_its_inputs() {
    let built = (Stage::ACCELERATION_STRUCTURE_BUILD_KHR, Access::ACCELERATION_STRUCTURE_WRITE_KHR);
    let input = (Stage::ACCELERATION_STRUCTURE_BUILD_KHR, Access::SHADER_READ);
    for stage in [Stage::COMPUTE_SHADER, Stage::FRAGMENT_SHADER] {
        let trace = (stage, Access::ACCELERATION_STRUCTURE_READ_KHR);
        assert!(orders(&AFTER, built, trace), "{stage:?}");
        let cell = (Stage::ALL_TRANSFER, Access::TRANSFER_WRITE);
        assert!(orders(&after_publish_for(false), cell, (stage, Access::SHADER_READ)), "{stage:?}");
        assert!(orders(&after_publish_for(true), cell, (stage, Access::SHADER_READ)), "{stage:?}");
    }
    for writer in [(Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_WRITE), (Stage::ALL_TRANSFER, Access::TRANSFER_WRITE)] {
        assert!(orders(&BEFORE, writer, input), "{writer:?}");
    }
    // A shader of an earlier command is done before the cell changes.
    let reader = (Stage::COMPUTE_SHADER, Access::MEMORY_WRITE);
    assert!(orders(&before_publish_for(false), reader, (Stage::ALL_TRANSFER, Access::TRANSFER_WRITE)));
    assert!(orders(&before_publish_for(true), reader, (Stage::ALL_TRANSFER, Access::TRANSFER_WRITE)));

    let broken = |b: Barrier, f: fn(&mut Stage, &mut Access)| {
        let Barrier::MemoryScoped { src_stage, mut dst_stage, src_access, mut dst_access } = b else { panic!() };
        f(&mut dst_stage, &mut dst_access);
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access }
    };
    let trace = (Stage::COMPUTE_SHADER, Access::ACCELERATION_STRUCTURE_READ_KHR);
    let builds_only = broken(AFTER, |s, _| *s = Stage::ACCELERATION_STRUCTURE_BUILD_KHR);
    assert!(!orders(&builds_only, built, trace), "a consuming stage left out must be seen");
    let no_read = broken(AFTER, |_, a| *a = Access::ACCELERATION_STRUCTURE_WRITE_KHR);
    assert!(!orders(&no_read, built, trace), "a missing read access must be seen");
    assert!(!orders(&broken(BEFORE, |_, a| *a = Access::ACCELERATION_STRUCTURE_WRITE_KHR),
        (Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_WRITE), input));
}

/// Copies execute in `ACCELERATION_STRUCTURE_COPY_KHR`, not `BUILD_KHR`:
/// prove build -> copy -> shader trace and copy -> compacted-size query are
/// ordered in the same submission.
#[test]
fn a_copy_is_ordered_between_build_and_shader_reads() {
    let built = (Stage::ACCELERATION_STRUCTURE_BUILD_KHR, Access::ACCELERATION_STRUCTURE_WRITE_KHR);
    let copied = (Stage::ACCELERATION_STRUCTURE_COPY_KHR, Access::ACCELERATION_STRUCTURE_WRITE_KHR);
    let copy_read = (Stage::ACCELERATION_STRUCTURE_COPY_KHR, Access::ACCELERATION_STRUCTURE_READ_KHR);
    assert!(orders(&BEFORE_COPY, built, copy_read));
    assert!(orders(&BEFORE_COPY, copied, copy_read));
    for stage in [Stage::COMPUTE_SHADER, Stage::FRAGMENT_SHADER, Stage::ACCELERATION_STRUCTURE_BUILD_KHR] {
        let read = (stage, Access::ACCELERATION_STRUCTURE_READ_KHR);
        assert!(orders(&AFTER_COPY, copied, read), "{stage:?}");
        assert!(orders(&AFTER_BUILD_OR_COPY, built, read), "{stage:?}");
        assert!(orders(&AFTER_BUILD_OR_COPY, copied, read), "{stage:?}");
    }
    // `AFTER` alone must NOT claim to cover a `COPY_KHR` source.
    assert!(!orders(&AFTER, copied, (Stage::COMPUTE_SHADER, Access::ACCELERATION_STRUCTURE_READ_KHR)));
    // `BEFORE` alone must NOT claim to cover a `COPY_KHR` destination.
    assert!(!orders(&BEFORE, built, copy_read));
}
