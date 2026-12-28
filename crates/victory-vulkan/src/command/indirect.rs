//! Indirect execution: draws and dispatches whose arguments are in memory,
//! several draws in one call, and draws predicated on a buffer value.
//!
//! Four console shapes live here, and three of them are Vulkan features this
//! backend negotiates rather than assumes:
//!
//! - **Indirect, counted.** `vkCmdDrawIndirectCount` and its indexed twin are
//!   core in 1.2, and a console's `ExecuteIndirect` with a count buffer is
//!   exactly that call. The arguments are clamped by the *device* through the
//!   count buffer, so a console count that exceeds the argument buffer's real
//!   length cannot read past it.
//! - **Multi-draw.** `VK_EXT_multi_draw` puts several non-indexed draws behind
//!   one call. A console command signature that concatenates draw arguments
//!   has no 1:1 Vulkan form; this is it, and the alternative is one call per
//!   draw.
//! - **Conditional rendering.** `VK_EXT_conditional_rendering` makes every
//!   draw or dispatch between `begin_conditional` and `end_conditional`
//!   depend on a 32-bit word the GPU reads. A console signature's predication
//!   on a *fence value* has no equivalent: a fence value is resolved by the
//!   CPU before recording, and a predicated-on-memory draw is this.
//! - **Dispatch indirect.** Core, and the compute half of the same idea.
//!
//! Two extension entry points are not wrapped by this fork of `ash`, so they
//! are resolved through `vkGetDeviceProcAddr` once per process and reused.
//! Resolving is not the same as being allowed to call them: every function
//! here checks the device's `Extensions` flags first and refuses with a
//! reason, because calling an unenabled extension entry point is undefined
//! behaviour rather than an error.

use std::ffi::CStr;
use std::sync::OnceLock;

use ash::vk;

use super::record::CommandBuffer;
use crate::device::Device;

/// `VkMultiDrawInfoEXT`: one non-indexed draw's two words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MultiDraw {
    /// The first vertex the draw reads.
    pub first_vertex: u32,
    /// How many vertices it draws.
    pub vertex_count: u32,
}

/// `VkMultiDrawIndexedInfoEXT`: one indexed draw's three words plus the
/// per-draw vertex offset the extension keeps in a separate array.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MultiDrawIndexed {
    /// The first index.
    pub first_index: u32,
    /// How many indices.
    pub index_count: u32,
    /// The vertex offset, added to every index read.
    pub vertex_offset: i32,
}

/// `VkConditionalRenderingBeginInfoEXT`, spelled out because this fork's
/// `ash` has no module for the extension.
///
/// `s_type` is not optional: the driver dispatches on it, so a struct built
/// without it is a crash inside the loader rather than an error.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct ConditionalBegin {
    s_type: vk::StructureType,
    p_next: *const std::ffi::c_void,
    buffer: vk::Buffer,
    offset: u64,
    flags: vk::ConditionalRenderingFlagsEXT,
}

// Draws, instance count, first instance, bytes from one draw to the next.
type DrawMulti = unsafe extern "system" fn(vk::CommandBuffer, u32, *const MultiDraw, u32, u32, u32);
// The same, then one vertex offset for every draw, or null for each draw's own.
type DrawIndexedMulti =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const MultiDrawIndexed, u32, u32, u32, *const i32);
type BeginConditional = unsafe extern "system" fn(vk::CommandBuffer, *const ConditionalBegin);
type EndConditional = unsafe extern "system" fn(vk::CommandBuffer);

/// The extension entry points, resolved once.
#[derive(Clone, Copy)]
struct Entry {
    draw_multi: DrawMulti,
    draw_indexed_multi: DrawIndexedMulti,
    begin_conditional: BeginConditional,
    end_conditional: EndConditional,
}

/// The process's resolved entry points, or why there are none.
static ENTRY: OnceLock<Result<Entry, String>> = OnceLock::new();

/// Resolves `name` on `device`, or `None` when the driver has no such entry
/// point.
fn resolve(device: &Device, name: &CStr) -> Option<*const std::ffi::c_void> {
    // SAFETY: the instance and device are live (both are borrowed from a
    // `Device` this call holds), and `name` is a NUL-terminated literal that
    // outlives the call.
    let raw = unsafe {
        device
            .instance()
            .get_device_proc_addr(device.device().handle(), name.as_ptr())
    }?;
    Some(raw as *const std::ffi::c_void)
}

/// The entry points for `device`, resolved on first use.
fn entry(device: &Device) -> Result<Entry, String> {
    ENTRY
        .get_or_init(|| {
            let want = |name: &CStr| {
                let pointer = resolve(device, name)
                    .ok_or_else(|| format!("the driver has no {}", name.to_string_lossy()))?;
                // SAFETY: a resolved `vkCmd*` pointer has exactly the
                // signature the type below names — it is the extension's own
                // prototype — and it is valid for the driver every device in
                // this process comes from.
                tracing::debug!(?name, "resolved an extension entry point");
                Ok::<*const std::ffi::c_void, String>(pointer)
            };
            Ok(Entry {
                draw_multi: unsafe {
                    std::mem::transmute::<*const std::ffi::c_void, DrawMulti>(want(
                        c"vkCmdDrawMultiEXT",
                    )?)
                },
                draw_indexed_multi: unsafe {
                    std::mem::transmute::<*const std::ffi::c_void, DrawIndexedMulti>(want(
                        c"vkCmdDrawMultiIndexedEXT",
                    )?)
                },
                begin_conditional: unsafe {
                    std::mem::transmute::<*const std::ffi::c_void, BeginConditional>(want(
                        c"vkCmdBeginConditionalRenderingEXT",
                    )?)
                },
                end_conditional: unsafe {
                    std::mem::transmute::<*const std::ffi::c_void, EndConditional>(want(
                        c"vkCmdEndConditionalRenderingEXT",
                    )?)
                },
            })
        })
        .clone()
}

impl CommandBuffer<'_> {
    /// The device this buffer was allocated on, as the backend's type.
    fn backend(&self) -> &Device {
        self.backend_device()
    }

    /// Draws indexed geometry whose arguments are read from `buffer`.
    pub fn draw_indexed_indirect(&self, buffer: vk::Buffer, offset: vk::DeviceSize, count: u32) {
        let ok = self.can_draw() && count > 0 && self.ensure_index_buffer();
        crate::command::issued::note(ok, false);
        if !ok {
            return;
        }
        // SAFETY: recording is open; `buffer` holds `count` valid
        // `VkDrawIndexedIndirectCommand` at `offset`, and the stride is the
        // command's own size.
        unsafe {
            self.device().cmd_draw_indexed_indirect(
                self.raw(),
                buffer,
                offset,
                count,
                std::mem::size_of::<vk::DrawIndexedIndirectCommand>() as u32,
            )
        };
    }

    /// Draws `count` draws whose arguments are read from `buffer`, where
    /// `count` itself is a word in `count_buffer`.
    ///
    /// This is a console `ExecuteIndirect` with a count buffer, and the
    /// clamp is the device's: a count larger than the argument buffer holds
    /// is the caller's bug, but a count of zero draws nothing rather than
    /// reading an argument.
    pub fn draw_indirect_count(
        &self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        count_buffer: vk::Buffer,
        count_offset: vk::DeviceSize,
        max_count: u32,
    ) {
        let ok = self.can_draw() && max_count > 0;
        crate::command::issued::note(ok, false);
        if !ok {
            return;
        }
        // SAFETY: recording is open; both buffers hold what their names say
        // and the strides are the commands' own sizes.
        unsafe {
            self.device().cmd_draw_indirect_count(
                self.raw(),
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_count,
                std::mem::size_of::<vk::DrawIndirectCommand>() as u32,
            )
        };
    }

    /// Draws `count` indirect mesh-shader tasks from `buffer` (stride 12).
    pub fn draw_mesh_tasks_indirect(
        &self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        count: u32,
    ) {
        let ext = self.backend_device().mesh_shader_ext();
        let ok = self.can_draw_mesh() && count > 0 && ext.is_some();
        crate::command::issued::note(ok, false);
        let (true, Some(ext)) = (ok, ext) else {
            return;
        };
        // SAFETY: recording is open, `buffer` holds `count` valid
        // `VkDrawMeshTasksIndirectCommandEXT` at `offset`.
        unsafe {
            ext.cmd_draw_mesh_tasks_indirect(
                self.raw(),
                buffer,
                offset,
                count,
                std::mem::size_of::<vk::DrawMeshTasksIndirectCommandEXT>() as u32,
            )
        };
    }

    /// Draws indirect mesh-shader tasks whose count is in `count_buffer` (stride 12).
    pub fn draw_mesh_tasks_indirect_count(
        &self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        count_buffer: vk::Buffer,
        count_offset: vk::DeviceSize,
        max_count: u32,
    ) {
        let ext = self.backend_device().mesh_shader_ext();
        let ok = self.can_draw_mesh() && max_count > 0 && ext.is_some();
        crate::command::issued::note(ok, false);
        let (true, Some(ext)) = (ok, ext) else {
            return;
        };
        // SAFETY: recording is open; both buffers hold valid indirect structures.
        unsafe {
            ext.cmd_draw_mesh_tasks_indirect_count(
                self.raw(),
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_count,
                std::mem::size_of::<vk::DrawMeshTasksIndirectCommandEXT>() as u32,
            )
        };
    }

    /// The indexed form of [`draw_indirect_count`](Self::draw_indirect_count).
    pub fn draw_indexed_indirect_count(
        &self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        count_buffer: vk::Buffer,
        count_offset: vk::DeviceSize,
        max_count: u32,
    ) {
        let ok = self.can_draw() && max_count > 0 && self.ensure_index_buffer();
        crate::command::issued::note(ok, false);
        if !ok {
            return;
        }
        // SAFETY: as `draw_indirect_count`, for the indexed command.
        unsafe {
            self.device().cmd_draw_indexed_indirect_count(
                self.raw(),
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_count,
                std::mem::size_of::<vk::DrawIndexedIndirectCommand>() as u32,
            )
        };
    }

    /// Dispatches workgroups whose counts are read from `buffer`.
    ///
    /// A zero workgroup count in the arguments is legal and runs nothing, so
    /// there is nothing to clamp here.
    pub fn dispatch_indirect(&self, buffer: vk::Buffer, offset: vk::DeviceSize) {
        let ok = self.compute_pipeline.get();
        crate::command::issued::note(ok, true);
        if !ok {
            return;
        }
        if let Some(bound) = self.fold.get() {
            use crate::wg_fold::{INDIRECT_FOLDED, INDIRECT_UNFOLDED, V2_INDIRECT_QUEUED};
            if bound.binding.folded == vk::Pipeline::null() {
                if bound.binding.indirect && crate::wg_fold::queue_pending(bound.base) {
                    V2_INDIRECT_QUEUED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                self.use_folded(false);
                INDIRECT_UNFOLDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else if bound.binding.indirect {
                self.bind_folded(bound.layout, 0);
                INDIRECT_FOLDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.use_folded(false);
                INDIRECT_UNFOLDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        // SAFETY: recording is open with a compute pipeline bound and
        // `buffer` holds one `VkDispatchIndirectCommand` at `offset`.
        unsafe {
            self.device()
                .cmd_dispatch_indirect(self.raw(), buffer, offset)
        };
    }

    /// Draws every draw in `draws` with one call: `VK_EXT_multi_draw`.
    ///
    /// One instance count and one first instance cover the whole array, which
    /// is what a console command signature that concatenates draw arguments
    /// produces: the per-draw fields are the vertices, and instancing is the
    /// call's.
    pub fn draw_multi(
        &self,
        draws: &[MultiDraw],
        instance_count: u32,
        first_instance: u32,
    ) -> Result<(), String> {
        if draws.is_empty() {
            return Ok(());
        }
        let ok = self.can_draw();
        crate::command::issued::note(ok, false);
        if !ok {
            return Ok(());
        }
        let device = self.backend();
        if !device.extensions.multi_draw {
            return Err("VK_EXT_multi_draw is not enabled on this device".to_owned());
        }
        let entry = entry(device)?;
        // SAFETY: recording is open with a graphics pipeline bound; the
        // extension is enabled, the entry point resolved, and `draws` borrows
        // for the call.
        unsafe {
            (entry.draw_multi)(
                self.raw(),
                draws.len() as u32,
                draws.as_ptr(),
                instance_count,
                first_instance,
                std::mem::size_of::<MultiDraw>() as u32,
            )
        };
        Ok(())
    }

    /// The indexed form of [`draw_multi`](Self::draw_multi).
    ///
    /// `vertex_offset` is added to every index of every draw — the call's own
    /// field in the extension — while each [`MultiDrawIndexed`] keeps its own,
    /// which is how one array of draws states per-draw offsets.
    pub fn draw_indexed_multi(
        &self,
        draws: &[MultiDrawIndexed],
        instance_count: u32,
        vertex_offset: i32,
    ) -> Result<(), String> {
        if draws.is_empty() {
            return Ok(());
        }
        let ok = self.can_draw() && self.ensure_index_buffer();
        crate::command::issued::note(ok, false);
        if !ok {
            return Ok(());
        }
        let device = self.backend();
        if !device.extensions.multi_draw {
            return Err("VK_EXT_multi_draw is not enabled on this device".to_owned());
        }
        let entry = entry(device)?;
        // The driver takes a call's offset *instead of* the draws' own, so the sum goes into the draws.
        let draws: Vec<MultiDrawIndexed> = draws
            .iter()
            .map(|d| MultiDrawIndexed { vertex_offset: d.vertex_offset.wrapping_add(vertex_offset), ..*d })
            .collect();
        // SAFETY: as `draw_multi`; the index buffer is bound and `draws`
        // outlives the call.
        unsafe {
            (entry.draw_indexed_multi)(
                self.raw(),
                draws.len() as u32,
                draws.as_ptr(),
                instance_count,
                0,
                std::mem::size_of::<MultiDrawIndexed>() as u32,
                std::ptr::null(),
            )
        };
        Ok(())
    }

    /// Makes every draw and dispatch until [`end_conditional`] depend on a
    /// 32-bit word of `buffer`.
    ///
    /// The word is nonzero to draw, zero to skip — or the reverse with
    /// `inverted`. Returns `Err` when the extension is not enabled, because
    /// recording the call anyway is undefined behaviour.
    ///
    /// [`end_conditional`]: Self::end_conditional
    pub fn begin_conditional(
        &self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        inverted: bool,
    ) -> Result<(), String> {
        let device = self.backend();
        if !device.extensions.conditional_rendering {
            return Err("VK_EXT_conditional_rendering is not enabled on this device".to_owned());
        }
        let entry = entry(device)?;
        let flags = if inverted {
            vk::ConditionalRenderingFlagsEXT::INVERTED
        } else {
            vk::ConditionalRenderingFlagsEXT::empty()
        };
        let info = ConditionalBegin {
            s_type: vk::StructureType::CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
            p_next: std::ptr::null(),
            buffer,
            offset,
            flags,
        };
        // SAFETY: recording is open, the extension is enabled, and `info` is
        // a local that outlives the call.
        unsafe { (entry.begin_conditional)(self.raw(), &info) };
        Ok(())
    }

    /// Closes the conditional block [`begin_conditional`] opened.
    ///
    /// [`begin_conditional`]: Self::begin_conditional
    pub fn end_conditional(&self) -> Result<(), String> {
        let device = self.backend();
        if !device.extensions.conditional_rendering {
            return Err("VK_EXT_conditional_rendering is not enabled on this device".to_owned());
        }
        let entry = entry(device)?;
        // SAFETY: recording is open and a conditional block is open, which a
        // `begin_conditional` that returned `Ok` guarantees.
        unsafe { (entry.end_conditional)(self.raw()) };
        Ok(())
    }
}
