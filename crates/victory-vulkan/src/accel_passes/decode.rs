//! Reusable, descriptor-free pipelines for the pre-build passes. Record
//! independent decodes in a batch, then let accel::record's build barrier
//! make the results visible to the acceleration-structure builder.
use super::{ALL, InstancesArgs, PackedIndexArgs, QuantisedArgs, groups};
use crate::command::{Barrier, CommandBuffer};
use crate::device::Device;
use ash::vk;

#[derive(Clone, Copy, Debug)]
pub enum Decode {
    Indices(PackedIndexArgs),
    Positions(QuantisedArgs),
    Instances(InstancesArgs),
}

impl Decode {
    fn params(self) -> (usize, u32, [u64; 5]) {
        let pair = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
        match self {
            Self::Indices(a) => (
                0,
                groups(a.triangles.div_ceil(2)),
                [
                    a.src,
                    a.dst,
                    pair(a.bytes, a.triangles),
                    pair(a.vertices, a.swap),
                    0,
                ],
            ),
            Self::Positions(a) => (
                1,
                groups(a.vertices),
                [a.header, a.src, a.dst, pair(a.vertices, a.stride), 0],
            ),
            Self::Instances(a) => (
                2,
                groups(a.count),
                [a.src, a.dst, a.table, pair(a.count, a.entries), a.stats],
            ),
        }
    }
}

/// Keep alive until all submissions referencing these pipelines have retired.
pub struct Decoders<'a> {
    device: &'a Device,
    layout: vk::PipelineLayout,
    pipelines: [vk::Pipeline; 3],
    limit: u32,
}

impl<'a> Decoders<'a> {
    pub fn new(device: &'a Device) -> Result<Self, vk::Result> {
        device
            .accel()
            .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
        let dev = device.device();
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(40)];
        let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges);
        // SAFETY: the instance owns this adapter. Each pass has the same
        // scalar push range (the longest pass's) and uses no descriptor sets.
        let (limit, layout) = unsafe {
            let props = device
                .instance()
                .get_physical_device_properties(device.physical());
            (
                props.limits.max_compute_work_group_count[0],
                dev.create_pipeline_layout(&info, None)?,
            )
        };
        let mut result = Self {
            device,
            layout,
            pipelines: [vk::Pipeline::null(); 3],
            limit,
        };
        for (slot, pass) in result.pipelines.iter_mut().zip(ALL) {
            let info = vk::ShaderModuleCreateInfo::default().code(pass.words);
            // SAFETY: the checked-in pass words validate for this layout.
            // Pipeline creation consumes the module synchronously.
            unsafe {
                let module = dev.create_shader_module(&info, None)?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let info = vk::ComputePipelineCreateInfo::default()
                    .layout(layout)
                    .stage(stage);
                let made = dev.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
                dev.destroy_shader_module(module, None);
                *slot = match made {
                    Ok(pipelines) => pipelines[0],
                    Err((partial, e)) => {
                        for p in partial {
                            dev.destroy_pipeline(p, None);
                        }
                        return Err(e);
                    }
                };
            }
        }
        Ok(result)
    }

    pub fn supports(&self, batch: &[Decode]) -> bool {
        batch.iter().all(|op| op.params().1 <= self.limit)
    }

    /// # Safety
    /// All input and output ranges must be bound, aligned, in bounds and
    /// live through completion. Outputs must be disjoint from all other
    /// accesses in this batch. Rebind the title compute pipeline afterwards.
    /// Returns false without recording anything on an unsupported batch.
    pub unsafe fn record(&self, cb: &CommandBuffer<'_>, batch: &[Decode]) -> bool {
        if cb.pass_is_open()
            || !std::ptr::eq(cb.backend_device(), self.device)
            || !self.supports(batch)
        {
            return false;
        }
        let mut current = None;
        for &op in batch {
            let (index, x, words) = op.params();
            if x == 0 {
                continue;
            }
            if current.is_none() {
                cb.barrier(&[Barrier::MemoryScoped {
                    src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::MEMORY_WRITE,
                    dst_access: vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                }]);
            }
            if current != Some(index) {
                cb.bind_compute_pipeline(self.pipelines[index], self.layout);
                current = Some(index);
            }
            cb.push_constants(
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::cast_slice(&words[..ALL[index].push_bytes as usize / 8]),
            );
            // SAFETY: nonzero dispatch within device limits, valid pipeline
            // and addresses above. Internal builds must never inherit the
            // title dispatch skip or workgroup folding overrides.
            unsafe { cb.device().cmd_dispatch(cb.raw(), x, 1, 1) };
        }
        if batch.iter().any(|op| matches!(op, Decode::Instances(_))) {
            // The counts are read by the host once the submission retired.
            cb.barrier(&[Barrier::MemoryScoped {
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_stage: vk::PipelineStageFlags2::HOST,
                src_access: vk::AccessFlags2::SHADER_WRITE,
                dst_access: vk::AccessFlags2::HOST_READ,
            }]);
        }
        true
    }
}

impl Drop for Decoders<'_> {
    fn drop(&mut self) {
        // SAFETY: owned handles, including null slots after partial creation.
        unsafe {
            for p in self.pipelines {
                self.device.device().destroy_pipeline(p, None);
            }
            self.device
                .device()
                .destroy_pipeline_layout(self.layout, None);
        }
    }
}

#[test]
fn odd_triangles_and_per_vertex_groups_use_distinct_counts() {
    let indices = Decode::Indices(PackedIndexArgs {
        triangles: 129,
        vertices: 8,
        swap: 1,
        bytes: 400,
        ..Default::default()
    });
    assert_eq!(
        indices.params(),
        (0, 2, [0, 0, 400 | (129 << 32), 8 | (1 << 32), 0])
    );
    for n in [0, 1, 64, 65, 129] {
        let op = Decode::Positions(QuantisedArgs {
            vertices: n,
            ..Default::default()
        });
        assert_eq!(op.params().1, n.div_ceil(64));
        let op = Decode::Instances(InstancesArgs {
            count: n,
            ..Default::default()
        });
        assert_eq!(op.params().1, n.div_ceil(64));
    }
}
