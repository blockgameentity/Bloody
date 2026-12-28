//! G7 helpers: sparse buffers, `vkQueueBindSparse`, and the probe shader.

use std::time::{Duration, Instant};

use ash::vk;

use super::{Gate, glsl};

/// Reads `*(base + probes[i] + off)` into `out[i]`, then stores `0xAB00 + i`
/// at `base + probes[i] + 16`. Run twice (`off` 8, then 16) the second pass
/// reads back what the first stored.
const PROBE: &str = "#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 64) in;
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Words { uint64_t v[]; };
layout(push_constant) uniform P { uint64_t base; Words probes; Words out_; uint count; uint off; } pc;
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= pc.count) return;
  uint64_t at = pc.base + pc.probes.v[i];
  Words r = Words(at + uint64_t(pc.off));
  pc.out_.v[i] = r.v[0];
  Words w = Words(at + 16ul);
  w.v[0] = 0xAB00ul + uint64_t(i);
}
";

/// The sparse-related limits, printed by the gate.
pub(super) struct Limits {
    pub binding: bool,
    pub residency_buffer: bool,
    pub strict: bool,
    pub address_space: u64,
    pub max_buffer: u64,
    pub sparse_queue: bool,
}

impl Gate {
    pub(super) fn sparse_limits(&self) -> Limits {
        let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2 {
            p_next: std::ptr::from_mut(&mut v13).cast(),
            ..Default::default()
        };
        // SAFETY: locals outlive the call.
        unsafe {
            self.instance
                .get_physical_device_properties2(self.physical, &mut p2)
        };
        // SAFETY: a handle the instance listed.
        let feats = unsafe { self.instance.get_physical_device_features(self.physical) };
        // SAFETY: as above.
        let fam = unsafe {
            self.instance
                .get_physical_device_queue_family_properties(self.physical)
        };
        Limits {
            binding: feats.sparse_binding == vk::TRUE,
            residency_buffer: feats.sparse_residency_buffer == vk::TRUE,
            strict: p2
                .properties
                .sparse_properties
                .residency_non_resident_strict
                == vk::TRUE,
            address_space: p2.properties.limits.sparse_address_space_size,
            max_buffer: v13.max_buffer_size,
            sparse_queue: fam[self.family as usize]
                .queue_flags
                .contains(vk::QueueFlags::SPARSE_BINDING),
        }
    }

    /// A sparse-residency buffer of `size` with a device address: the buffer,
    /// its bind alignment and its memory type bits.
    pub(super) fn sparse_buffer(&self, size: u64) -> Result<(vk::Buffer, u64, u32), vk::Result> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::TRANSFER_DST,
            );
        // SAFETY: a valid create info on a live device.
        let buffer = unsafe { self.device.create_buffer(&info, None) }?;
        // SAFETY: as above.
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        Ok((buffer, req.alignment, req.memory_type_bits))
    }

    /// One `vkQueueBindSparse` of `binds` (a null `memory` unbinds); the wall
    /// time of the call and the wait for its fence.
    pub(super) fn bind_sparse(
        &self,
        buffer: vk::Buffer,
        binds: &[vk::SparseMemoryBind],
    ) -> Result<Duration, vk::Result> {
        let buffer_binds = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(buffer)
            .binds(binds)];
        let info = [vk::BindSparseInfo::default().buffer_binds(&buffer_binds)];
        // SAFETY: a live device; the fence is waited before it is destroyed.
        unsafe {
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)?;
            let start = Instant::now();
            let sent = self.device.queue_bind_sparse(self.queue, &info, fence);
            let waited =
                sent.and_then(|()| self.device.wait_for_fences(&[fence], true, 20_000_000_000));
            let took = start.elapsed();
            if waited.is_ok() {
                self.device.destroy_fence(fence, None);
            }
            waited.map(|()| took)
        }
    }

    /// Device memory of `size` from a type in `bits` with `want`, with a device address.
    pub(super) fn plain_memory(
        &self,
        size: u64,
        bits: u32,
        want: vk::MemoryPropertyFlags,
    ) -> Result<vk::DeviceMemory, String> {
        let ty = self
            .memory_type(bits, want)
            .ok_or_else(|| format!("no memory type in {bits:#x} with {want:?}"))?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(ty);
        alloc.p_next = std::ptr::from_mut(&mut flags).cast();
        // SAFETY: locals alive for the call.
        unsafe { self.device.allocate_memory(&alloc, None) }
            .map_err(|e| format!("vkAllocateMemory({size}): {e}"))
    }

    /// Runs the probe shader once. `probes` and `out` are device addresses of
    /// `count` u64 words each.
    pub(super) fn run_probe(&self, base: u64, probes: u64, out: u64, count: u32, off: u32) {
        let spv = glsl(PROBE, "comp").expect("glslangValidator on PATH");
        let (pipeline, layout) = self.compute(&spv, 40, &[], None);
        let mut push = [0_u8; 40];
        push[0..8].copy_from_slice(&base.to_le_bytes());
        push[8..16].copy_from_slice(&probes.to_le_bytes());
        push[16..24].copy_from_slice(&out.to_le_bytes());
        push[24..28].copy_from_slice(&count.to_le_bytes());
        push[28..32].copy_from_slice(&off.to_le_bytes());
        self.submit_wait(|cb| {
            // SAFETY: recording into a command buffer of this device.
            unsafe {
                self.device
                    .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                self.device
                    .cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                self.device.cmd_dispatch(cb, count.div_ceil(64), 1, 1);
            }
        })
        .expect("the probe ran");
        // SAFETY: the submission finished.
        unsafe {
            self.device.destroy_pipeline(pipeline, None);
            self.device.destroy_pipeline_layout(layout, None);
        }
    }
}
