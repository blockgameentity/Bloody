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
    assert_eq!(names, ["build_acceleration_structures", "copy_acceleration_structure", "write_compacted_sizes"]);
    let mut stream = crate::stream::Stream::new();
    for c in commands {
        stream.push(crate::stream::Command::Accel(c));
    }
    assert_eq!(stream.commands().len(), 3);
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
