//! Acceleration-structure commands: the stream side of `docs/rt-plan.md`
//! section 2.1 (phase A). A build, a copy and a compacted-size read back are
//! [`AccelCommand`]s on a list's stream, recorded in order with the list's
//! other work and outside any rendering pass (the replay closes and reopens a
//! pass around them as it does for a dispatch).
//!
//! Everything here is plain data until [`record`]: the geometry of a build is
//! held as device addresses and counts ([`Geometry`]), and the
//! `VkAccelerationStructureGeometryKHR` array is made at record time
//! ([`vk_geometries`]), so a stream can be cloned, captured and inspected
//! without lifetimes into the caller's memory. Sizes for a prebuild come from
//! [`build_sizes`], with the same conversion and stand-in addresses (Vulkan
//! reads no address there).
//!
//! Without `VK_KHR_acceleration_structure` the loader ([`Device::accel`])
//! is `None`: [`build_sizes`] answers `None` and [`record`] records nothing,
//! so a Pascal card runs the stream with ray tracing off.

use ash::vk;

use crate::command::{Barrier, CommandBuffer};
use crate::device::Device;

/// One geometry of a build, at device addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Geometry {
    Triangles {
        flags: vk::GeometryFlagsKHR,
        vertex_format: vk::Format,
        vertex_data: vk::DeviceAddress,
        vertex_stride: u64,
        max_vertex: u32,
        index_type: vk::IndexType,
        /// 0 with `NONE_KHR`.
        index_data: vk::DeviceAddress,
        /// 0: no transform; else 48 bytes of a 3x4 row-major matrix.
        transform_data: vk::DeviceAddress,
    },
    Aabbs {
        flags: vk::GeometryFlagsKHR,
        data: vk::DeviceAddress,
        stride: u64,
    },
    /// A top level's 64-byte `VkAccelerationStructureInstanceKHR` array.
    Instances {
        flags: vk::GeometryFlagsKHR,
        data: vk::DeviceAddress,
    },
}

/// One structure of a build command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Build {
    pub top: bool,
    pub flags: vk::BuildAccelerationStructureFlagsKHR,
    pub mode: vk::BuildAccelerationStructureModeKHR,
    /// The structure updated from (`UPDATE` mode), else null.
    pub src: vk::AccelerationStructureKHR,
    pub dst: vk::AccelerationStructureKHR,
    pub scratch: vk::DeviceAddress,
    pub geometries: Vec<Geometry>,
    /// `primitiveCount` per geometry (same length as `geometries`).
    pub primitives: Vec<u32>,
}

/// List-local work survives cloning and delayed submission. The title backend
/// resolves its pending requests in queue order before parallel recording.
pub trait Operation: std::any::Any + Send + Sync {
    fn record(&self, cb: &CommandBuffer<'_>) -> bool;
}

#[derive(Clone)]
pub struct Work(pub std::sync::Arc<dyn Operation>);

impl PartialEq for Work {
    fn eq(&self, other: &Self) -> bool { std::sync::Arc::ptr_eq(&self.0, &other.0) }
}
impl Eq for Work {}
impl std::fmt::Debug for Work {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("acceleration structure work")
    }
}

/// What a stream records for the title's builder calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AccelCommand {
    Work(Work),
    /// One `vkCmdBuildAccelerationStructuresKHR` of every structure of a
    /// batched build or rehydrate (Vulkan builds them in any order: the
    /// caller puts a structure that reads another's result in a later one).
    Build(Vec<Build>),
    /// `value` into the 8-byte cell at `offset` of `buffer` (`vkCmdUpdateBuffer`):
    /// what a structure view's slot names (`victory_gpu::dxr_cells`), written in
    /// stream order so earlier commands read the old structure, later the new one.
    Publish { buffer: vk::Buffer, offset: vk::DeviceSize, value: u64 },
    /// `vkCmdCopyAccelerationStructureKHR` (`CLONE` or `COMPACT`).
    Copy {
        src: vk::AccelerationStructureKHR,
        dst: vk::AccelerationStructureKHR,
        mode: vk::CopyAccelerationStructureModeKHR,
    },
    /// The compacted sizes of `structures` into `dst` at `offset`, 8 bytes
    /// each, `stride` apart: reset of the pool's queries, a
    /// `vkCmdWriteAccelerationStructuresPropertiesKHR`, and a
    /// `vkCmdCopyQueryPoolResults` (64-bit, wait) into the buffer that backs
    /// the title's slot. The title reads it after its fence, as on the console.
    CompactedSizes {
        structures: Vec<vk::AccelerationStructureKHR>,
        pool: vk::QueryPool,
        first: u32,
        dst: vk::Buffer,
        offset: vk::DeviceSize,
        stride: vk::DeviceSize,
    },
}

impl AccelCommand {
    /// What a stream dump calls it.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Work(_) => "acceleration_structure_work",
            Self::Build(_) => "build_acceleration_structures",
            Self::Publish { .. } => "publish_acceleration_structure",
            Self::Copy { .. } => "copy_acceleration_structure",
            Self::CompactedSizes { .. } => "write_compacted_sizes",
        }
    }
}

/// The `VkAccelerationStructureGeometryKHR` of each geometry. The structs
/// carry no pointer into `geometries`: the triangle and AABB data are
/// device addresses held by value.
pub fn vk_geometries(geometries: &[Geometry]) -> Vec<vk::AccelerationStructureGeometryKHR<'static>> {
    geometries
        .iter()
        .map(|g| match *g {
            Geometry::Triangles {
                flags,
                vertex_format,
                vertex_data,
                vertex_stride,
                max_vertex,
                index_type,
                index_data,
                transform_data,
            } => vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                .flags(flags)
                .geometry(vk::AccelerationStructureGeometryDataKHR {
                    triangles: vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                        .vertex_format(vertex_format)
                        .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: vertex_data })
                        .vertex_stride(vertex_stride)
                        .max_vertex(max_vertex)
                        .index_type(index_type)
                        .index_data(vk::DeviceOrHostAddressConstKHR { device_address: index_data })
                        .transform_data(vk::DeviceOrHostAddressConstKHR { device_address: transform_data }),
                }),
            Geometry::Aabbs { flags, data, stride } => vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::AABBS)
                .flags(flags)
                .geometry(vk::AccelerationStructureGeometryDataKHR {
                    aabbs: vk::AccelerationStructureGeometryAabbsDataKHR::default()
                        .data(vk::DeviceOrHostAddressConstKHR { device_address: data })
                        .stride(stride),
                }),
            Geometry::Instances { flags, data } => vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .flags(flags)
                .geometry(vk::AccelerationStructureGeometryDataKHR {
                    instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                        .array_of_pointers(false)
                        .data(vk::DeviceOrHostAddressConstKHR { device_address: data }),
                }),
        })
        .collect()
}

fn level(top: bool) -> vk::AccelerationStructureTypeKHR {
    if top {
        vk::AccelerationStructureTypeKHR::TOP_LEVEL
    } else {
        vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL
    }
}

/// What the device says a structure needs: (result, build scratch, update
/// scratch), in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sizes {
    pub result: u64,
    pub scratch: u64,
    pub update_scratch: u64,
}

/// `vkGetAccelerationStructureBuildSizesKHR` of a structure of `geometries`
/// with `primitives` each. `None` without the extension.
pub fn build_sizes(
    device: &Device,
    top: bool,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    geometries: &[Geometry],
    primitives: &[u32],
) -> Option<Sizes> {
    let loader = device.accel()?;
    if geometries.len() != primitives.len() {
        return None;
    }
    let geoms = vk_geometries(geometries);
    let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(level(top))
        .flags(flags)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geoms);
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    // SAFETY: the extension is enabled (the loader exists); `geoms` lives
    // through the call; the counts match the geometries (checked above).
    unsafe {
        loader.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &info,
            Some(primitives),
            &mut sizes,
        );
    }
    Some(Sizes {
        result: sizes.acceleration_structure_size,
        scratch: sizes.build_scratch_size,
        update_scratch: sizes.update_scratch_size,
    })
}

/// What ran before (any stage's writes: vertex data a shader wrote, an
/// instance array the copy pass made) made visible to the builds.
const BEFORE: Barrier = Barrier::MemoryScoped {
    src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
    dst_stage: vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
    src_access: vk::AccessFlags2::from_raw(
        vk::AccessFlags2::MEMORY_WRITE.as_raw()
            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw(),
    ),
    dst_access: vk::AccessFlags2::from_raw(
        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR.as_raw()
            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw()
            | vk::AccessFlags2::SHADER_READ.as_raw(),
    ),
};

/// Earlier builds, copies, and memory writes made visible to an
/// acceleration-structure copy (`ACCELERATION_STRUCTURE_COPY_KHR`).
const BEFORE_COPY: Barrier = Barrier::MemoryScoped {
    src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
    dst_stage: vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR,
    src_access: vk::AccessFlags2::from_raw(
        vk::AccessFlags2::MEMORY_WRITE.as_raw()
            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw(),
    ),
    dst_access: vk::AccessFlags2::from_raw(
        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR.as_raw()
            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw(),
    ),
};

/// The structures written, made visible to a ray query, a later build or copy
/// that reads them, and the compacted-size write.
const AFTER: Barrier = Barrier::MemoryScoped {
    src_stage: vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
    dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
    src_access: vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
    dst_access: vk::AccessFlags2::from_raw(
        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR.as_raw() | vk::AccessFlags2::MEMORY_READ.as_raw(),
    ),
};

/// A copied structure made visible to ray queries in compute/graphics shaders,
/// later builds/copies, and compacted-size queries.
const AFTER_COPY: Barrier = Barrier::MemoryScoped {
    src_stage: vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR,
    dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
    src_access: vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
    dst_access: vk::AccessFlags2::from_raw(
        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR.as_raw() | vk::AccessFlags2::MEMORY_READ.as_raw(),
    ),
};

/// Structures written by either a build or a copy, made visible to
/// compacted-size property writes and subsequent shaders.
const AFTER_BUILD_OR_COPY: Barrier = Barrier::MemoryScoped {
    src_stage: vk::PipelineStageFlags2::from_raw(
        vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()
            | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR.as_raw(),
    ),
    dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
    src_access: vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
    dst_access: vk::AccessFlags2::from_raw(
        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR.as_raw() | vk::AccessFlags2::MEMORY_READ.as_raw(),
    ),
};

fn all_gpu_stages_for(ray_tracing: bool) -> vk::PipelineStageFlags2 {
    use vk::PipelineStageFlags2 as S;
    let mut s = S::ALL_GRAPHICS
        | S::COMPUTE_SHADER
        | S::DRAW_INDIRECT
        | S::ALL_TRANSFER
        | S::ACCELERATION_STRUCTURE_BUILD_KHR
        | S::ACCELERATION_STRUCTURE_COPY_KHR;
    if ray_tracing {
        s |= S::RAY_TRACING_SHADER_KHR;
    }
    s
}

/// Earlier commands (their shaders read the cell and then the structure it
/// names) are done before the cell changes.
fn before_publish_for(ray_tracing: bool) -> Barrier {
    Barrier::MemoryScoped {
        src_stage: all_gpu_stages_for(ray_tracing),
        dst_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
        src_access: vk::AccessFlags2::MEMORY_WRITE,
        dst_access: vk::AccessFlags2::TRANSFER_WRITE,
    }
}

/// Later shaders read the new address.
fn after_publish_for(ray_tracing: bool) -> Barrier {
    Barrier::MemoryScoped {
        src_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
        dst_stage: all_gpu_stages_for(ray_tracing),
        src_access: vk::AccessFlags2::TRANSFER_WRITE,
        dst_access: vk::AccessFlags2::MEMORY_READ,
    }
}

fn before_publish(commands: &CommandBuffer<'_>) -> Barrier {
    before_publish_for(
        commands
            .backend_device()
            .extensions
            .ray_tracing
            .ray_tracing_pipeline,
    )
}

fn after_publish(commands: &CommandBuffer<'_>) -> Barrier {
    after_publish_for(
        commands
            .backend_device()
            .extensions
            .ray_tracing
            .ray_tracing_pipeline,
    )
}

/// Records `command` on `commands`. Nothing without the extension, or with a
/// pass open (a stream closes its pass first; a list replayed without that
/// drops the command rather than break the pass). Returns whether it was
/// recorded.
pub fn record(commands: &CommandBuffer<'_>, command: &AccelCommand) -> bool {
    let Some(loader) = commands.backend_device().accel() else {
        return false;
    };
    if commands.pass_is_open() {
        return false;
    }
    let raw = commands.raw();
    match command {
        AccelCommand::Work(op) => return op.0.record(commands),
        AccelCommand::Build(builds) => {
            if builds.is_empty() {
                return true;
            }
            let geoms: Vec<_> = builds.iter().map(|b| vk_geometries(&b.geometries)).collect();
            let infos: Vec<_> = builds
                .iter()
                .zip(&geoms)
                .map(|(b, g)| {
                    vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(level(b.top))
                        .flags(b.flags)
                        .mode(b.mode)
                        .src_acceleration_structure(b.src)
                        .dst_acceleration_structure(b.dst)
                        .geometries(g)
                        .scratch_data(vk::DeviceOrHostAddressKHR { device_address: b.scratch })
                })
                .collect();
            let ranges: Vec<Vec<_>> = builds
                .iter()
                .map(|b| {
                    b.primitives
                        .iter()
                        .map(|&n| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(n))
                        .collect()
                })
                .collect();
            let range_refs: Vec<Option<&[_]>> = ranges.iter().map(|r| Some(r.as_slice())).collect();
            commands.barrier(&[BEFORE]);
            // SAFETY: the loader's device recorded `raw`, no pass is open,
            // and every info's geometry array and range array live through
            // the call; the structures and scratch are the caller's, kept
            // alive until the submission retires.
            unsafe { loader.cmd_build_acceleration_structures(raw, &infos, &range_refs) };
            commands.barrier(&[AFTER]);
        }
        AccelCommand::Publish { buffer, offset, value } => {
            commands.barrier(&[before_publish(commands)]);
            // SAFETY: an 8-byte aligned cell of the caller's live buffer, outside
            // a pass (checked above).
            unsafe { commands.device().cmd_update_buffer(raw, *buffer, *offset, &value.to_le_bytes()) };
            commands.barrier(&[after_publish(commands)]);
        }
        AccelCommand::Copy { src, dst, mode } => {
            let info = vk::CopyAccelerationStructureInfoKHR::default().src(*src).dst(*dst).mode(*mode);
            commands.barrier(&[BEFORE_COPY]);
            // SAFETY: as above; both structures are the caller's.
            unsafe { loader.cmd_copy_acceleration_structure(raw, &info) };
            commands.barrier(&[AFTER_COPY]);
        }
        AccelCommand::CompactedSizes { structures, pool, first, dst, offset, stride } => {
            if structures.is_empty() {
                return true;
            }
            let n = structures.len() as u32;
            let device = commands.device();
            commands.barrier(&[AFTER_BUILD_OR_COPY]);
            // SAFETY: a pool of `ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR`
            // queries with `first + n` slots (the caller's), reset before it
            // is written, outside a pass; `dst` holds `n` results at `offset`.
            unsafe {
                device.cmd_reset_query_pool(raw, *pool, *first, n);
                loader.cmd_write_acceleration_structures_properties(
                    raw,
                    structures,
                    vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                    *pool,
                    *first,
                );
                device.cmd_copy_query_pool_results(
                    raw,
                    *pool,
                    *first,
                    n,
                    *dst,
                    *offset,
                    *stride,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                );
            }
            commands.barrier(&[after_publish(commands)]);
        }
    }
    true
}

#[cfg(test)]
#[path = "accel_tests.rs"]
mod tests;

/// A Vulkan structure placed inside a caller-owned slab. Its address can differ
/// from the buffer's address plus offset, so instance patching uses this value.
pub struct PlacedStructure<'a> {
    loader: &'a ash::khr::acceleration_structure::Device,
    pub handle: vk::AccelerationStructureKHR,
    pub address: vk::DeviceAddress,
}

impl Device {
    /// # Safety
    /// The bound AS storage buffer must contain the entire, exclusively
    /// reserved range. Keep it alive until the structure drops, and retire
    /// all GPU users (including referencing top levels) before dropping it.
    pub unsafe fn place_structure(
        &self,
        buffer: vk::Buffer,
        offset: u64,
        size: u64,
        top: bool,
    ) -> Result<PlacedStructure<'_>, vk::Result> {
        let loader = self.accel().ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
        if offset % 256 != 0 || size == 0 || offset.checked_add(size).is_none() {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        let info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buffer)
            .offset(offset)
            .size(size)
            .ty(level(top));
        // SAFETY: the caller reserves this range on this device.
        let handle = unsafe { loader.create_acceleration_structure(&info, None)? };
        let query =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
        // SAFETY: the newly created handle is live and backed by bound storage.
        let address = unsafe { loader.get_acceleration_structure_device_address(&query) };
        let structure = PlacedStructure {
            loader,
            handle,
            address,
        };
        if address == 0 {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        Ok(structure)
    }

    /// Alignment for the device address of each build's scratch range.
    pub fn accel_scratch_alignment(&self) -> Option<u64> {
        self.accel()?;
        let mut props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut info = vk::PhysicalDeviceProperties2 {
            p_next: std::ptr::from_mut(&mut props).cast(),
            ..Default::default()
        };
        // SAFETY: live adapter and a local chain of output structures.
        unsafe {
            self.instance()
                .get_physical_device_properties2(self.physical(), &mut info)
        };
        Some(
            props
                .min_acceleration_structure_scratch_offset_alignment
                .into(),
        )
    }
}

impl Drop for PlacedStructure<'_> {
    fn drop(&mut self) {
        // SAFETY: unique owner, retired before the slab as required at placement.
        unsafe {
            self.loader
                .destroy_acceleration_structure(self.handle, None)
        };
    }
}

/// Only host-RT sessions need the extra usage on title memory.
pub fn input_usage(device: &Device) -> vk::BufferUsageFlags {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let is_off = |var: &str| {
        std::env::var(var).is_ok_and(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false"
            )
        })
    };
    if *ON.get_or_init(|| !is_off("VICTORY_HOST_RT") && !is_off("VICTORY_RAYTRACING"))
        && device.extensions.ray_tracing.acceleration_structure
    {
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
    } else {
        vk::BufferUsageFlags::empty()
    }
}
