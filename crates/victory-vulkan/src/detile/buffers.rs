//! Vulkan helper builders for the P5(b) GPU detile runner: compute pipeline
//! creation and persistently mapped BDA buffers for pattern tables and
//! scattered 64 KiB page tables.

use std::ffi::CStr;

use ash::vk;

use super::BufferPipes;
use super::record::BUF_PUSH_BYTES;
use crate::device::Device;
use crate::vram_ledger::Ledger as _;

/// A persistently mapped host-visible BDA buffer owned by `DetileRunner`.
pub(super) struct BdaBuffer {
    pub(super) _buf: vk::Buffer,
    pub(super) _mem: vk::DeviceMemory,
    pub(super) ptr: *mut u8,
    pub(super) bda: u64,
}

// SAFETY: accessed exclusively under `RUNNER`'s `parking_lot::Mutex`.
unsafe impl Send for BdaBuffer {}

pub(super) fn make_compute_pipeline(
    dev: &ash::Device,
    layout: vk::PipelineLayout,
    spirv: &[u8],
) -> Result<vk::Pipeline, String> {
    let words: &[u32] = bytemuck::try_cast_slice(spirv)
        .map_err(|e| format!("detile SPIR-V alignment: {e}"))?;
    let sm_info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` is valid SPIR-V (verified by `spirv-val` unit test).
    let module = unsafe { dev.create_shader_module(&sm_info, None) }
        .map_err(|e| format!("vkCreateShaderModule (detile): {e}"))?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(CStr::from_bytes_with_nul(b"main\0").unwrap());
    let cp_info = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout)];
    // SAFETY: `module` and `layout` are valid on `dev`.
    let res = unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None) };
    // SAFETY: shader module is no longer needed once pipeline is created.
    unsafe { dev.destroy_shader_module(module, None) };
    match res {
        Ok(pipes) => Ok(pipes[0]),
        Err((_, e)) => Err(format!("vkCreateComputePipelines (detile): {e}")),
    }
}

pub(super) fn alloc_bda_buffer(
    device: &Device,
    size: u64,
    label: &str,
) -> Result<BdaBuffer, String> {
    let dev = device.device();
    let buf_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: valid create info on live device.
    let buf = unsafe { dev.create_buffer(&buf_info, None) }
        .map_err(|e| format!("vkCreateBuffer ({label}): {e}"))?;
    // SAFETY: `buf` was just created on `dev`.
    let req = unsafe { dev.get_buffer_memory_requirements(buf) };
    // SAFETY: `physical()` belongs to `instance()`.
    let props = unsafe {
        device
            .instance()
            .get_physical_device_memory_properties(device.physical())
    };
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mem_type = (0..props.memory_type_count)
        .find(|&i| {
            (req.memory_type_bits & (1 << i)) != 0
                && props.memory_types[i as usize].property_flags.contains(want)
        })
        .ok_or_else(|| format!("no HOST_VISIBLE|HOST_COHERENT memory type for {label}"))?;
    let mut flags = vk::MemoryAllocateFlagsInfo::default()
        .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    alloc.p_next = std::ptr::from_mut(&mut flags).cast();
    // SAFETY: valid allocate info with DEVICE_ADDRESS flag.
    let mem = unsafe { dev.allocate_counted(&alloc) }
        .map_err(|e| format!("vkAllocateMemory ({label}): {e}"))?;
    // SAFETY: `mem` satisfies `req` for `buf`.
    unsafe { dev.bind_buffer_memory(buf, mem, 0) }
        .map_err(|e| format!("vkBindBufferMemory ({label}): {e}"))?;
    // SAFETY: `mem` is HOST_VISIBLE.
    let ptr = unsafe { dev.map_memory(mem, 0, size, vk::MemoryMapFlags::empty()) }
        .map_err(|e| format!("vkMapMemory ({label}): {e}"))?
        .cast::<u8>();
    let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buf);
    // SAFETY: `buf` was created with `SHADER_DEVICE_ADDRESS` and bound to `DEVICE_ADDRESS` memory.
    let bda = unsafe { dev.get_buffer_device_address(&bda_info) };
    Ok(BdaBuffer {
        _buf: buf,
        _mem: mem,
        ptr,
        bda,
    })
}

/// The buffer path's pipelines (`shaders` by element width 1, 2, 4, 8, 16):
/// push constants only.
pub(super) fn make_buffer_pipelines(
    dev: &ash::Device,
    shaders: [&[u8]; 5],
) -> Result<BufferPipes, String> {
    let range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(BUF_PUSH_BYTES as u32)];
    let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range);
    // SAFETY: valid create info on a live device.
    let layout = unsafe { dev.create_pipeline_layout(&info, None) }
        .map_err(|e| format!("vkCreatePipelineLayout (detile buffer): {e}"))?;
    let mut pipes = [vk::Pipeline::null(); 5];
    for (slot, spirv) in pipes.iter_mut().zip(shaders) {
        match make_compute_pipeline(dev, layout, spirv) {
            Ok(p) => *slot = p,
            Err(e) => {
                // SAFETY: nothing uses them; destroying a null handle is allowed.
                unsafe {
                    for p in pipes {
                        dev.destroy_pipeline(p, None);
                    }
                    dev.destroy_pipeline_layout(layout, None);
                }
                return Err(e);
            }
        }
    }
    Ok(BufferPipes { layout, pipes })
}
