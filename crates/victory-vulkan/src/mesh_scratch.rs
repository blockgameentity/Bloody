//! The scratch memory and the stream commands of the compute mesh fallback
//! (`VICTORY_MESH_FALLBACK=compute`, `victory-gpu`'s `mesh_fallback`): one
//! device-local buffer the compute form of a mesh program writes its vertices,
//! primitives and draw commands into and the pull vertex shader and the
//! indexed indirect draw read back, a zeroed host buffer to clear the command
//! area from, and the barriers between those uses.
//!
//! Every mesh draw reuses the one region, so each use is fenced both ways:
//! the previous draw's reads finish before the next dispatch writes, and the
//! dispatch's writes are visible to the index fetch, the vertex pull and the
//! indirect-argument read.

use std::sync::OnceLock;

use ash::vk;
use ash::vk::Handle as _;

use crate::command::Barrier;
use crate::device::Device;
use crate::resource::Class;
use crate::stream::Command;

/// The scratch buffer, its device address and the zero source, all raw handles.
#[derive(Clone, Copy, Debug)]
pub struct Scratch {
    pub buffer: u64,
    pub address: u64,
    pub bytes: u64,
    /// A host buffer of zeros, `zero_bytes` long.
    pub zero: u64,
    pub zero_bytes: u64,
}

/// Most workgroups one draw's scratch ever holds (and so the zero source's reach).
pub const MAX_GROUPS: u64 = 65_536;

/// Scratch bytes (`VICTORY_MESH_SCRATCH_MIB`, default 256).
pub fn wanted_bytes() -> u64 {
    std::env::var("VICTORY_MESH_SCRATCH_MIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&m| m >= 1)
        .unwrap_or(256)
        << 20
}

static SCRATCH: OnceLock<Option<Scratch>> = OnceLock::new();

/// The scratch, made on first use (never freed: addresses of it sit in published slices).
pub fn scratch(device: &Device) -> Option<Scratch> {
    *SCRATCH.get_or_init(|| match make(device) {
        Ok(s) => {
            tracing::warn!(bytes = s.bytes, address = format_args!("{:#x}", s.address), "mesh fallback scratch made");
            Some(s)
        }
        Err(e) => {
            tracing::error!(%e, "mesh fallback scratch not made: mesh draws are dropped");
            None
        }
    })
}

fn make(device: &Device) -> Result<Scratch, String> {
    if !device.extensions.buffer_device_address {
        return Err("no bufferDeviceAddress".to_owned());
    }
    let bytes = wanted_bytes();
    let zero_bytes = MAX_GROUPS * 20;
    // SAFETY: the device is live and the heaps are leaked, so they outlive every use.
    let (heap, zero) = unsafe { (device.heap(Class::Device, bytes)?, device.heap(Class::Upload, zero_bytes)?) };
    let buffer = heap.buffer().ok_or("scratch heap has no buffer")?.as_raw();
    let address = heap.address().ok_or("scratch heap has no address")?;
    let zero_buffer = zero.buffer().ok_or("zero heap has no buffer")?.as_raw();
    let at = zero.pointer().ok_or("zero heap is not host-visible")?;
    // SAFETY: `zero_bytes` mapped bytes, never freed.
    unsafe { std::ptr::write_bytes(at.as_ptr(), 0, zero_bytes as usize) };
    std::mem::forget(heap);
    std::mem::forget(zero);
    Ok(Scratch { buffer, address, bytes, zero: zero_buffer, zero_bytes })
}

/// Which side of the scratch's use a barrier closes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hazard {
    /// Everything that read or wrote the scratch finishes before a transfer or compute writes it.
    BeforeWrite,
    /// The zeroing copy lands before the dispatch stores into the same area.
    BeforeDispatch,
    /// The dispatch's stores are visible to the index fetch, indirect read and vertex pull.
    BeforeRead,
}

/// The barrier command for `hazard`.
pub fn barrier(hazard: Hazard) -> Command {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let (src_stage, dst_stage, src_access, dst_access) = match hazard {
        Hazard::BeforeWrite => (
            S::VERTEX_SHADER | S::INDEX_INPUT | S::DRAW_INDIRECT | S::COMPUTE_SHADER | S::ALL_TRANSFER,
            S::COMPUTE_SHADER | S::ALL_TRANSFER,
            A::SHADER_STORAGE_READ | A::INDEX_READ | A::INDIRECT_COMMAND_READ | A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE,
            A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE | A::SHADER_STORAGE_READ,
        ),
        Hazard::BeforeDispatch => (S::ALL_TRANSFER, S::COMPUTE_SHADER, A::TRANSFER_WRITE, A::SHADER_STORAGE_WRITE | A::SHADER_STORAGE_READ),
        Hazard::BeforeRead => (
            S::COMPUTE_SHADER | S::ALL_TRANSFER,
            S::VERTEX_SHADER | S::INDEX_INPUT | S::DRAW_INDIRECT,
            A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE,
            A::SHADER_STORAGE_READ | A::INDEX_READ | A::INDIRECT_COMMAND_READ,
        ),
    };
    Command::Barrier(vec![Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access }])
}

/// `BindIndexBuffer` over the scratch's 32-bit index area.
pub fn bind_index(buffer: u64, offset: u64, size: u64) -> Command {
    Command::BindIndexBuffer { buffer: vk::Buffer::from_raw(buffer), offset, index_type: vk::IndexType::UINT32, size }
}

/// One indexed indirect draw per command slot (`count` of them, stride 20).
pub fn draw_indirect(buffer: u64, offset: u64, count: u32) -> Command {
    Command::DrawIndexedIndirect { buffer: vk::Buffer::from_raw(buffer), offset, count }
}

/// Zeroes `bytes` of `dst` from the zero source.
pub fn zero(dst: u64, dst_offset: u64, src: u64, bytes: u64) -> Command {
    Command::CopyBuffer {
        src: vk::Buffer::from_raw(src),
        src_offset: 0,
        dst: vk::Buffer::from_raw(dst),
        dst_offset,
        size: bytes,
    }
}

/// Whether `command` binds a real pipeline (not the null "no pipeline" bind).
pub fn is_bound(command: &Command) -> bool {
    matches!(command, Command::BindPipeline { pipeline, .. } if *pipeline != vk::Pipeline::null())
}
