//! A [`Device`] with no driver behind it, for tests: every `vkCmd*` call the recorder makes is written into
//! a log of its command buffer, arguments and what they point at included. A call that has no stub here
//! ends the test process with ash's "Unable to load".

use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk::{self, Handle};
use parking_lot::Mutex;
use std::collections::HashMap;

use super::{Device, queue};
#[path = "mock_quiet.rs"]
mod quiet;
pub(crate) use quiet::quiet;
use crate::command::{MultiDraw, MultiDrawIndexed};
use crate::device::{Extensions, create::ngx, device_cache::DeviceCache};

static LOGS: Mutex<Option<HashMap<u64, Vec<String>>>> = Mutex::new(None);
static NEXT: AtomicU64 = AtomicU64::new(0x1000);

fn next() -> u64 {
    NEXT.fetch_add(1, Relaxed)
}

fn log(cb: vk::CommandBuffer, line: String) {
    LOGS.lock().get_or_insert_default().entry(cb.as_raw()).or_default().push(line);
}

/// What `cb` holds.
pub(crate) fn recorded(cb: vk::CommandBuffer) -> Vec<String> {
    LOGS.lock().get_or_insert_default().get(&cb.as_raw()).cloned().unwrap_or_default()
}

/// The slice a call names, as text.
///
/// # Safety
/// `p` is null or points at `n` values.
unsafe fn list<T: std::fmt::Debug>(p: *const T, n: u32) -> String {
    if p.is_null() || n == 0 {
        return "[]".to_owned();
    }
    // SAFETY: the caller's.
    format!("{:?}", unsafe { std::slice::from_raw_parts(p, n as usize) })
}

/// Stubs that log their arguments as they are.
macro_rules! plain {
    ($($name:ident($($arg:ident: $ty:ty),*);)*) => {
        $(unsafe extern "system" fn $name(cb: vk::CommandBuffer, $($arg: $ty),*) {
            if quiet::on() {
                return;
            }
            #[allow(unused_mut)]
            let mut line = stringify!($name).to_owned();
            $(line += &format!(" {:?}", $arg);)*
            log(cb, line);
        })*
        fn plain(name: &str) -> Option<*const c_void> {
            $(if name == stringify!($name) {
                return Some($name as unsafe extern "system" fn(vk::CommandBuffer, $($ty),*) as *const c_void);
            })*
            None
        }
    };
}

#[allow(non_snake_case)]
mod stubs {
    use super::*;

    plain! {
        vkCmdEndRendering();
        vkCmdBindPipeline(point: vk::PipelineBindPoint, pipeline: vk::Pipeline);
        vkCmdBindIndexBuffer(buffer: vk::Buffer, offset: u64, kind: vk::IndexType);
        vkCmdBindIndexBuffer2(buffer: vk::Buffer, offset: u64, size: u64, kind: vk::IndexType);
        vkCmdDispatch(x: u32, y: u32, z: u32);
        vkCmdDispatchIndirect(buffer: vk::Buffer, offset: u64);
        vkCmdDraw(vertices: u32, instances: u32, first: u32, first_instance: u32);
        vkCmdDrawIndexed(indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
        vkCmdDrawIndirect(buffer: vk::Buffer, offset: u64, count: u32, stride: u32);
        vkCmdDrawIndexedIndirect(buffer: vk::Buffer, offset: u64, count: u32, stride: u32);
        vkCmdDrawIndirectCount(buffer: vk::Buffer, offset: u64, count: vk::Buffer, at: u64, max: u32, stride: u32);
        vkCmdDrawIndexedIndirectCount(buffer: vk::Buffer, offset: u64, count: vk::Buffer, at: u64, max: u32, stride: u32);
        vkCmdDrawMeshTasksEXT(x: u32, y: u32, z: u32);
        vkCmdDrawMeshTasksIndirectEXT(buffer: vk::Buffer, offset: u64, count: u32, stride: u32);
        vkCmdDrawMeshTasksIndirectCountEXT(buffer: vk::Buffer, offset: u64, count: vk::Buffer, at: u64, max: u32, stride: u32);
        vkCmdEndConditionalRenderingEXT();
        vkCmdFillBuffer(buffer: vk::Buffer, offset: u64, size: u64, word: u32);
        vkCmdSetStencilReference(faces: vk::StencilFaceFlags, reference: u32);
        vkCmdSetStencilCompareMask(faces: vk::StencilFaceFlags, mask: u32);
        vkCmdSetStencilWriteMask(faces: vk::StencilFaceFlags, mask: u32);
        vkCmdSetCullMode(mode: vk::CullModeFlags);
        vkCmdSetFrontFace(face: vk::FrontFace);
        vkCmdSetPrimitiveTopology(topology: vk::PrimitiveTopology);
        vkCmdSetPrimitiveRestartEnable(on: u32);
        vkCmdSetDepthTestEnable(on: u32);
        vkCmdSetDepthWriteEnable(on: u32);
        vkCmdSetDepthCompareOp(op: vk::CompareOp);
        vkCmdSetDepthBiasEnable(on: u32);
        vkCmdSetDepthBoundsTestEnable(on: u32);
        vkCmdSetStencilTestEnable(on: u32);
        vkCmdResetQueryPool(pool: vk::QueryPool, first: u32, count: u32);
        vkCmdWriteTimestamp2(stage: vk::PipelineStageFlags2, pool: vk::QueryPool, at: u32);
    }

    unsafe extern "system" fn barrier2(cb: vk::CommandBuffer, d: *const vk::DependencyInfo<'_>) {
        if quiet::on() {
            return;
        }
        // SAFETY: the recorder's own structure, its lists as long as it says.
        let line = unsafe {
            let d = &*d;
            format!(
                "vkCmdPipelineBarrier2 {:?} {} {} {}",
                d.dependency_flags,
                list(d.p_memory_barriers, d.memory_barrier_count),
                list(d.p_buffer_memory_barriers, d.buffer_memory_barrier_count),
                list(d.p_image_memory_barriers, d.image_memory_barrier_count),
            )
        };
        log(cb, line);
    }

    unsafe extern "system" fn begin_rendering(cb: vk::CommandBuffer, r: *const vk::RenderingInfo<'_>) {
        if quiet::on() {
            return;
        }
        let one = |a: *const vk::RenderingAttachmentInfo<'_>, is_depth: bool| {
            // SAFETY: null or one attachment. Only read the active clear-value union member
            // (depth/stencil leaves bytes 8..16 uninitialized).
            unsafe { a.as_ref() }.map(|a| {
                let clear = if is_depth {
                    let ds = unsafe { a.clear_value.depth_stencil };
                    [ds.depth.to_bits(), ds.stencil, 0, 0]
                } else {
                    unsafe { a.clear_value.color.uint32 }
                };
                (a.image_view, a.image_layout, a.resolve_mode, a.load_op, a.store_op, clear)
            })
        };
        // SAFETY: as above.
        let r = unsafe { &*r };
        let colors: Vec<_> = (0..r.color_attachment_count as usize).map(|i| one(unsafe { r.p_color_attachments.add(i) }, false)).collect();
        let (depth, stencil) = (one(r.p_depth_attachment, true), one(r.p_stencil_attachment, true));
        log(cb, format!("vkCmdBeginRendering {:?} {:?} {} {colors:?} {depth:?} {stencil:?}", r.flags, r.render_area, r.layer_count));
    }

    // As `command::indirect` declares them.
    unsafe extern "system" fn multi(cb: vk::CommandBuffer, n: u32, d: *const MultiDraw, instances: u32, first: u32, _: u32) {
        if quiet::on() {
            return;
        }
        log(cb, format!("multi draw {} {instances} {first}", unsafe { list(d, n) }));
    }

    unsafe extern "system" fn multi_indexed(
        cb: vk::CommandBuffer,
        n: u32,
        d: *const MultiDrawIndexed,
        instances: u32,
        first: u32,
        _: u32,
        _: *const i32,
    ) {
        if quiet::on() {
            return;
        }
        log(cb, format!("multi draw indexed {} {instances} {first}", unsafe { list(d, n) }));
    }

    unsafe extern "system" fn viewport(cb: vk::CommandBuffer, first: u32, n: u32, v: *const vk::Viewport) {
        if quiet::on() {
            return;
        }
        log(cb, format!("vkCmdSetViewport {first} {}", unsafe { list(v, n) }));
    }

    unsafe extern "system" fn scissor(cb: vk::CommandBuffer, first: u32, n: u32, v: *const vk::Rect2D) {
        if quiet::on() {
            return;
        }
        log(cb, format!("vkCmdSetScissor {first} {}", unsafe { list(v, n) }));
    }

    unsafe extern "system" fn blend(cb: vk::CommandBuffer, v: *const f32) {
        if quiet::on() {
            return;
        }
        log(cb, format!("vkCmdSetBlendConstants {}", unsafe { list(v, 4) }));
    }

    unsafe extern "system" fn push(cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, at: u32, size: u32, v: *const u8) {
        if quiet::on() {
            return;
        }
        log(cb, format!("vkCmdPushConstants {layout:?} {stages:?} {at} {}", unsafe { list(v, size) }));
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "system" fn sets(
        cb: vk::CommandBuffer,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first: u32,
        n: u32,
        sets: *const vk::DescriptorSet,
        offsets: u32,
        at: *const u32,
    ) {
        if quiet::on() {
            return;
        }
        let (sets, at) = unsafe { (list(sets, n), list(at, offsets)) };
        log(cb, format!("vkCmdBindDescriptorSets {point:?} {layout:?} {first} {sets} {at}"));
    }

    unsafe extern "system" fn copy_buffer(cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, n: u32, r: *const vk::BufferCopy) {
        if quiet::on() {
            return;
        }
        log(cb, format!("vkCmdCopyBuffer {src:?} {dst:?} {}", unsafe { list(r, n) }));
    }

    unsafe extern "system" fn clear_color(
        cb: vk::CommandBuffer,
        image: vk::Image,
        layout: vk::ImageLayout,
        color: *const vk::ClearColorValue,
        n: u32,
        r: *const vk::ImageSubresourceRange,
    ) {
        if quiet::on() {
            return;
        }
        let (color, r) = unsafe { ((*color).uint32, list(r, n)) };
        log(cb, format!("vkCmdClearColorImage {image:?} {layout:?} {color:?} {r}"));
    }

    unsafe extern "system" fn clear_attachments(
        cb: vk::CommandBuffer,
        n: u32,
        a: *const vk::ClearAttachment,
        rects: u32,
        r: *const vk::ClearRect,
    ) {
        // SAFETY: the recorder's lists, as long as it says. The clear value is a union: its words.
        let (a, r) = unsafe { (std::slice::from_raw_parts(a, n as usize), list(r, rects)) };
        let a: Vec<_> = a.iter().map(|a| (a.aspect_mask, a.color_attachment, unsafe { a.clear_value.color.uint32 })).collect();
        log(cb, format!("vkCmdClearAttachments {a:?} {r}"));
    }

    unsafe extern "system" fn begin_conditional(cb: vk::CommandBuffer, b: *const vk::ConditionalRenderingBeginInfoEXT<'_>) {
        if quiet::on() {
            return;
        }
        log(cb, format!("vkCmdBeginConditionalRenderingEXT {:?}", unsafe { *b }));
    }

    unsafe extern "system" fn begin(cb: vk::CommandBuffer, i: *const vk::CommandBufferBeginInfo<'_>) -> vk::Result {
        if quiet::on() {
            return vk::Result::SUCCESS;
        }
        log(cb, format!("vkBeginCommandBuffer {:?}", unsafe { (*i).flags }));
        vk::Result::SUCCESS
    }

    unsafe extern "system" fn end(cb: vk::CommandBuffer) -> vk::Result {
        if quiet::on() {
            return vk::Result::SUCCESS;
        }
        log(cb, "vkEndCommandBuffer".to_owned());
        vk::Result::SUCCESS
    }

    unsafe extern "system" fn reset(cb: vk::CommandBuffer, _: vk::CommandBufferResetFlags) -> vk::Result {
        if quiet::on() {
            return vk::Result::SUCCESS;
        }
        LOGS.lock().get_or_insert_default().remove(&cb.as_raw());
        vk::Result::SUCCESS
    }

    unsafe extern "system" fn create(_: vk::Device, _: *const c_void, _: *const c_void, out: *mut u64) -> vk::Result {
        unsafe { *out = next() };
        vk::Result::SUCCESS
    }

    unsafe extern "system" fn allocate(_: vk::Device, i: *const vk::CommandBufferAllocateInfo<'_>, out: *mut vk::CommandBuffer) -> vk::Result {
        for at in 0..unsafe { (*i).command_buffer_count as usize } {
            unsafe { *out.add(at) = vk::CommandBuffer::from_raw(next()) };
        }
        vk::Result::SUCCESS
    }

    unsafe extern "system" fn destroy(_: vk::Device, _: u64, _: *const c_void) {}
    unsafe extern "system" fn destroy_device(_: vk::Device, _: *const c_void) {}
    unsafe extern "system" fn destroy_instance(_: vk::Instance, _: *const c_void) {}

    unsafe extern "system" fn properties(_: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties) {
        unsafe { *out = vk::PhysicalDeviceProperties::default() };
    }

    unsafe extern "system" fn device_proc(_: vk::Device, name: *const std::ffi::c_char) -> *const c_void {
        address(unsafe { CStr::from_ptr(name) })
    }

    /// The stub of `name`, or null.
    pub(super) fn address(name: &CStr) -> *const c_void {
        let name = name.to_str().unwrap_or_default();
        let name = name.strip_suffix("KHR").unwrap_or(name);
        match name {
            "vkCmdPipelineBarrier2" => barrier2 as *const c_void,
            "vkCmdBeginRendering" => begin_rendering as *const c_void,
            "vkCmdDrawMultiEXT" => multi as *const c_void,
            "vkCmdDrawMultiIndexedEXT" => multi_indexed as *const c_void,
            "vkCmdSetViewport" => viewport as *const c_void,
            "vkCmdSetScissor" => scissor as *const c_void,
            "vkCmdSetBlendConstants" => blend as *const c_void,
            "vkCmdPushConstants" => push as *const c_void,
            "vkCmdBindDescriptorSets" => sets as *const c_void,
            "vkCmdCopyBuffer" => copy_buffer as *const c_void,
            "vkCmdClearColorImage" => clear_color as *const c_void,
            "vkCmdClearAttachments" => clear_attachments as *const c_void,
            "vkCmdBeginConditionalRenderingEXT" => begin_conditional as *const c_void,
            "vkBeginCommandBuffer" => begin as *const c_void,
            "vkEndCommandBuffer" => end as *const c_void,
            "vkResetCommandBuffer" => reset as *const c_void,
            "vkCreateCommandPool" | "vkCreateQueryPool" => create as *const c_void,
            "vkAllocateCommandBuffers" => allocate as *const c_void,
            "vkDestroyCommandPool" | "vkDestroyQueryPool" => destroy as *const c_void,
            "vkDestroyDevice" => destroy_device as *const c_void,
            "vkDestroyInstance" => destroy_instance as *const c_void,
            "vkGetPhysicalDeviceProperties" => properties as *const c_void,
            "vkGetDeviceProcAddr" => device_proc as *const c_void,
            _ => plain(name).unwrap_or(std::ptr::null()),
        }
    }
}

/// A device that only writes down what is recorded. It has no buffer addresses, so the indirect clamp has
/// no pipeline and indirect commands are recorded as the title made them.
pub(crate) fn device() -> Device {
    let extensions = Extensions {
        synchronization2: true,
        dynamic_rendering: true,
        mesh_shader: true,
        multi_draw: true,
        conditional_rendering: true,
        extended_dynamic_state: true,
        extended_dynamic_state2: true,
        ..Extensions::default()
    };
    // SAFETY: each stub has the signature of the command it is returned for.
    let (instance, logical) = unsafe {
        (
            ash::Instance::load_with(stubs::address, vk::Instance::from_raw(1)),
            ash::Device::load_with(stubs::address, vk::Device::from_raw(2)),
        )
    };
    Device {
        executable_info: None,
        extensions,
        instance,
        device: std::sync::Arc::new(logical),
        physical: vk::PhysicalDevice::from_raw(3),
        queue_family: 0,
        queue: vk::Queue::from_raw(4),
        subgroup_size: 32,
        queue_access: parking_lot::Mutex::new(()),
        uploads: std::sync::OnceLock::new(),
        transfer: None,
        compute: None,
        transfer_sync: queue::TransferSync::default(),
        lane_order: Default::default(),
        device_cache: DeviceCache {
            memory_properties: Default::default(),
            buffer_image_granularity: 1,
            has_maintenance4: false,
            host_import_limits: None,
            get_host_ptr_props: None,
            format_features: Default::default(),
        },
        ngx: ngx::Offered::default(),
        accel: std::sync::OnceLock::new(),
    }
}
