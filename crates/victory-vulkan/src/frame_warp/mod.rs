//! NVIDIA Reflex 2 Frame Warp: lock-free late input sampling & Vulkan compute
//! reprojection pass.
//!
//! When Reflex 2 Frame Warp is active (`VICTORY_REFLEX=reflex2|reflex2_boost`
//! or `VICTORY_FRAME_WARP=auto|on`), raw mouse motion (`victory-window`) and
//! right-stick camera input (`ux_runtime`) accumulate into lock-free atomics
//! between render submission and display presentation. Right before the
//! swapchain blit (and strictly BEFORE the 2D HUD/overlay pass so menus stay
//! crisp and unwarped), [`FrameWarpPass`] samples the freshest look delta and
//! dispatches `frame_warp.comp` to reproject the rendered 3D scene and inpaint
//! disoccluded screen edges.
//!
//! Zero overhead when disabled: `Presenter::frame_warp` stays `None` (0 bytes
//! VRAM, 0 pipelines, 0 barriers, 0 dispatches).

mod spv;

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering::Relaxed};

use ash::vk;
use bytemuck::{Pod, Zeroable};

use crate::device::Device;
use crate::vram_ledger::Ledger as _;

/// Fixed-point scale for atomic micro-unit accumulation (`1e6` per unit).
const MICRO: f64 = 1_000_000.0;
/// Maximum UV shift per axis (`6%` of viewport width/height) to keep edge
/// inpainting clean on extreme camera flicks.
const MAX_UV_SHIFT: f32 = 0.06;

static DELTA_X_MICRO: AtomicI64 = AtomicI64::new(0);
static DELTA_Y_MICRO: AtomicI64 = AtomicI64::new(0);
/// Pixels-to-UV gain (defaults to `0.35`, tuned for standard desktop mouse DPI).
static MOUSE_GAIN_BITS: AtomicU32 = AtomicU32::new(0.35_f32.to_bits());
/// Stick angular rate in UV-fraction per second at full deflection (`0.45`).
static STICK_GAIN_BITS: AtomicU32 = AtomicU32::new(0.45_f32.to_bits());
static INPUT_SAMPLES: AtomicU64 = AtomicU64::new(0);
static PASS_COUNT: AtomicU64 = AtomicU64::new(0);
static BYPASS_COUNT: AtomicU64 = AtomicU64::new(0);

/// Records raw relative mouse motion (`dx`, `dy` in physical pixels) from the
/// window event loop for late pre-present Frame Warp reprojection.
#[inline]
pub fn push_mouse_motion(dx: f64, dy: f64) {
    if !dx.is_finite() || !dy.is_finite() || (dx == 0.0 && dy == 0.0) {
        return;
    }
    let mx = (dx.clamp(-4096.0, 4096.0) * MICRO).round() as i64;
    let my = (dy.clamp(-4096.0, 4096.0) * MICRO).round() as i64;
    DELTA_X_MICRO.fetch_add(mx, Relaxed);
    DELTA_Y_MICRO.fetch_add(my, Relaxed);
    INPUT_SAMPLES.fetch_add(1, Relaxed);
}

/// Records late right-stick look velocity (`rx`, `ry` in `-1.0..=1.0`) over
/// `dt_ms` milliseconds so gamepad players get Reflex 2 Frame Warp too.
#[inline]
pub fn push_stick_look(rx: f32, ry: f32, dt_ms: f64, viewport: (u32, u32)) {
    const DEADZONE: f32 = 0.12;
    let mag = rx.hypot(ry);
    if !mag.is_finite() || mag <= DEADZONE || !dt_ms.is_finite() || dt_ms <= 0.0 {
        return;
    }
    let scale = ((mag - DEADZONE) / (1.0 - DEADZONE)).min(1.0) / mag;
    let gain = f64::from(f32::from_bits(STICK_GAIN_BITS.load(Relaxed)));
    let dt_s = (dt_ms * 0.001).clamp(0.0, 0.05);
    let px_x = f64::from(rx * scale) * gain * dt_s * f64::from(viewport.0.max(1));
    let px_y = f64::from(ry * scale) * gain * dt_s * f64::from(viewport.1.max(1));
    // Invert mouse gain so `sample_and_consume_uv` recovers exact stick UV shift.
    let inv_mouse = 1.0 / f64::from(f32::from_bits(MOUSE_GAIN_BITS.load(Relaxed)).max(0.01));
    push_mouse_motion(px_x * inv_mouse, px_y * inv_mouse);
}

/// Adjusts Frame Warp mouse and stick reprojection sensitivity live.
pub fn set_gains(mouse_gain: f32, stick_gain: f32) {
    if mouse_gain.is_finite() && mouse_gain > 0.0 {
        MOUSE_GAIN_BITS.store(mouse_gain.clamp(0.05, 4.0).to_bits(), Relaxed);
    }
    if stick_gain.is_finite() && stick_gain > 0.0 {
        STICK_GAIN_BITS.store(stick_gain.clamp(0.05, 4.0).to_bits(), Relaxed);
    }
}

/// Atomically drains accumulated late look delta and converts it to a clamped
/// screen-space UV shift `[du, dv]` for the upcoming frame warp dispatch.
pub fn sample_and_consume_uv(extent: vk::Extent2D) -> [f32; 2] {
    let raw_x = DELTA_X_MICRO.swap(0, Relaxed);
    let raw_y = DELTA_Y_MICRO.swap(0, Relaxed);
    if raw_x == 0 && raw_y == 0 {
        return [0.0, 0.0];
    }
    let w = extent.width.max(1) as f64;
    let h = extent.height.max(1) as f64;
    let gain = f64::from(f32::from_bits(MOUSE_GAIN_BITS.load(Relaxed)));
    let du = ((raw_x as f64 / MICRO) * gain / w) as f32;
    let dv = ((raw_y as f64 / MICRO) * gain / h) as f32;
    [
        du.clamp(-MAX_UV_SHIFT, MAX_UV_SHIFT),
        dv.clamp(-MAX_UV_SHIFT, MAX_UV_SHIFT),
    ]
}

/// Clears any pending late look delta (e.g. when entering menus or losing focus).
pub fn clear_pending_delta() {
    DELTA_X_MICRO.store(0, Relaxed);
    DELTA_Y_MICRO.store(0, Relaxed);
}

/// Telemetry counters published alongside presenter/reflex stats.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameWarpStats {
    pub input_samples: u64,
    pub passes_dispatched: u64,
    pub passes_bypassed: u64,
}

pub fn stats() -> FrameWarpStats {
    FrameWarpStats {
        input_samples: INPUT_SAMPLES.load(Relaxed),
        passes_dispatched: PASS_COUNT.load(Relaxed),
        passes_bypassed: BYPASS_COUNT.load(Relaxed),
    }
}

/// Diagnostic switch `VICTORY_FRAME_WARP_FORCE=1`: forces dispatch even when
/// look delta is zero so soak/CI runs can verify the compute pass end-to-end.
pub fn force_dispatch_on() -> bool {
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCE.get_or_init(|| {
        std::env::var("VICTORY_FRAME_WARP_FORCE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
    })
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PushConstants {
    shift_uv: [f32; 2],
    extent: [u32; 2],
    edge_feather: f32,
    sharpen: f32,
    frame_idx: u32,
    flags: u32,
}

struct Targets {
    extent: vk::Extent2D,
    src_image: vk::Image,
    src_view: vk::ImageView,
    src_mem: vk::DeviceMemory,
    dst_image: vk::Image,
    dst_view: vk::ImageView,
    dst_mem: vk::DeviceMemory,
}

/// Lazily-initialized Vulkan compute pass executing `frame_warp.comp`.
pub struct FrameWarpPass {
    device: Arc<Device>,
    set_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    sampler: vk::Sampler,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    targets: Option<Targets>,
    frame_idx: u32,
}

// SAFETY: exclusively owned by `Presenter` behind its mutex.
unsafe impl Send for FrameWarpPass {}

impl FrameWarpPass {
    /// Creates the compute pipeline and descriptor infrastructure (no images
    /// until the first frame extent arrives).
    pub fn new(device: Arc<Device>) -> Result<Self, String> {
        let dev = device.device();
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        // SAFETY: valid device and binding descriptors.
        let set_layout = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| format!("frame_warp set layout: {e}"))?;

        let pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<PushConstants>() as u32);
        let set_layouts = [set_layout];
        let pc_ranges = [pc_range];
        // SAFETY: `set_layout` belongs to `dev`.
        let pipe_layout = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&pc_ranges),
                None,
            )
        }
        .map_err(|e| format!("frame_warp pipeline layout: {e}"))?;

        let shader = unsafe {
            dev.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(spv::COMP_SPV),
                None,
            )
        }
        .map_err(|e| format!("frame_warp shader module: {e}"))?;

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipe_layout);
        let pipeline = unsafe {
            dev.create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
        }
        .map_err(|(_, e)| format!("frame_warp compute pipeline: {e}"))?[0];
        // SAFETY: shader module no longer needed after pipeline creation.
        unsafe { dev.destroy_shader_module(shader, None) };

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        let sampler = unsafe { dev.create_sampler(&sampler_info, None) }
            .map_err(|e| format!("frame_warp sampler: {e}"))?;

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1),
        ];
        let desc_pool = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| format!("frame_warp descriptor pool: {e}"))?;
        let desc_set = unsafe {
            dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&set_layouts),
            )
        }
        .map_err(|e| format!("frame_warp descriptor set: {e}"))?[0];

        tracing::info!("NVIDIA Reflex 2 Frame Warp Vulkan compute pass initialized");
        Ok(Self {
            device,
            set_layout,
            pipe_layout,
            pipeline,
            sampler,
            desc_pool,
            desc_set,
            targets: None,
            frame_idx: 0,
        })
    }

    /// Ensures the intermediate `R8G8B8A8_UNORM` source and warped output
    /// images match `extent`, allocating via [`crate::vram_ledger::Ledger`].
    fn ensure_targets(&mut self, extent: vk::Extent2D) -> Result<&Targets, String> {
        if self.targets.as_ref().is_some_and(|t| t.extent == extent) {
            return Ok(self.targets.as_ref().expect("checked"));
        }
        self.destroy_targets();
        let dev = self.device.device();
        let make = |usage: vk::ImageUsageFlags| -> Result<(vk::Image, vk::ImageView, vk::DeviceMemory), String> {
            let img_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width: extent.width.max(1),
                    height: extent.height.max(1),
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let image = unsafe { dev.create_image(&img_info, None) }
                .map_err(|e| format!("frame_warp image: {e}"))?;
            let req = unsafe { dev.get_image_memory_requirements(image) };
            let mem_type = find_device_memory(&self.device, req.memory_type_bits)
                .ok_or_else(|| "frame_warp: no device-local memory type".to_owned())?;
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let mem = unsafe { dev.allocate_named(&alloc, "frame_warp") }
                .map_err(|e| format!("frame_warp memory: {e}"))?;
            unsafe { dev.bind_image_memory(image, mem, 0) }
                .map_err(|e| format!("frame_warp bind image: {e}"))?;
            let view = unsafe {
                dev.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(vk::Format::R8G8B8A8_UNORM)
                        .subresource_range(color_range()),
                    None,
                )
            }
            .map_err(|e| format!("frame_warp image view: {e}"))?;
            Ok((image, view, mem))
        };

        let (src_image, src_view, src_mem) = make(
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        )?;
        let (dst_image, dst_view, dst_mem) = make(
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;

        let src_info = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(src_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let dst_info = [vk::DescriptorImageInfo::default()
            .image_view(dst_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&src_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&dst_info),
        ];
        // SAFETY: views and descriptor set belong to `dev` and are not in flight.
        unsafe { dev.update_descriptor_sets(&writes, &[]) };

        self.targets = Some(Targets {
            extent,
            src_image,
            src_view,
            src_mem,
            dst_image,
            dst_view,
            dst_mem,
        });
        Ok(self.targets.as_ref().expect("set above"))
    }

    /// Records the pre-present Frame Warp compute pass from `source_image`
    /// (already in `src_layout`) into `swapchain_dst` (already in
    /// `TRANSFER_DST_OPTIMAL`) over destination rect `(x, y, w, h)`.
    ///
    /// Returns `Ok(true)` if the warp pass ran, or `Ok(false)` if bypassed
    /// (zero look delta and `VICTORY_FRAME_WARP_FORCE` off).
    #[allow(clippy::too_many_arguments)]
    pub fn record_into_swapchain(
        &mut self,
        buffer: vk::CommandBuffer,
        source_image: vk::Image,
        source_extent: vk::Extent2D,
        src_layout: vk::ImageLayout,
        filter: vk::Filter,
        swapchain_dst: vk::Image,
        dst_rect: (u32, u32, u32, u32),
        shift_uv: [f32; 2],
    ) -> Result<bool, String> {
        let (_, _, w, h) = dst_rect;
        if w == 0 || h == 0 {
            return Ok(false);
        }
        let mag = shift_uv[0].hypot(shift_uv[1]);
        if mag < 1e-6 && !force_dispatch_on() {
            BYPASS_COUNT.fetch_add(1, Relaxed);
            return Ok(false);
        }
        let out_ext = vk::Extent2D { width: w, height: h };
        let (src_img, dst_img) = {
            let t = self.ensure_targets(out_ext)?;
            (t.src_image, t.dst_image)
        };
        let dev = self.device.device();

        // 1. Transition `src_img` -> TRANSFER_DST and blit `source_image` -> `src_img`.
        barrier_one(
            dev,
            buffer,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            src_img,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
        );
        let to_src = vk::ImageBlit::default()
            .src_subresource(color_layers())
            .src_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: source_extent.width as i32,
                    y: source_extent.height as i32,
                    z: 1,
                },
            ])
            .dst_subresource(color_layers())
            .dst_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: w as i32,
                    y: h as i32,
                    z: 1,
                },
            ]);
        // SAFETY: both images are valid and in their stated layouts.
        unsafe {
            dev.cmd_blit_image(
                buffer,
                source_image,
                src_layout,
                src_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[to_src],
                filter,
            );
        }

        // 2. Prepare `src_img` (SHADER_READ_ONLY) and `dst_img` (GENERAL) for compute.
        let to_compute = [
            img_barrier(
                src_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
            ),
            img_barrier(
                dst_img,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::SHADER_WRITE,
            ),
        ];
        unsafe {
            dev.cmd_pipeline_barrier(
                buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_compute,
            );
        }

        // 3. Dispatch `frame_warp.comp` with the late-sampled `shift_uv`.
        self.frame_idx = self.frame_idx.wrapping_add(1);
        let pc = PushConstants {
            shift_uv,
            extent: [w, h],
            edge_feather: 0.015,
            sharpen: if mag > 1e-6 { 0.18 } else { 0.0 },
            frame_idx: self.frame_idx,
            flags: 0,
        };
        unsafe {
            dev.cmd_bind_pipeline(buffer, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            dev.cmd_bind_descriptor_sets(
                buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_layout,
                0,
                &[self.desc_set],
                &[],
            );
            dev.cmd_push_constants(
                buffer,
                self.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );
            dev.cmd_dispatch(buffer, w.div_ceil(16), h.div_ceil(16), 1);
        }

        // 4. Transition `dst_img` -> TRANSFER_SRC and copy into `swapchain_dst` at `(x, y)`.
        barrier_one(
            dev,
            buffer,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            dst_img,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        );
        let (x, y, w, h) = dst_rect;
        let to_swap = vk::ImageBlit::default()
            .src_subresource(color_layers())
            .src_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: w as i32,
                    y: h as i32,
                    z: 1,
                },
            ])
            .dst_subresource(color_layers())
            .dst_offsets([
                vk::Offset3D {
                    x: x as i32,
                    y: y as i32,
                    z: 0,
                },
                vk::Offset3D {
                    x: (x + w) as i32,
                    y: (y + h) as i32,
                    z: 1,
                },
            ]);
        unsafe {
            dev.cmd_blit_image(
                buffer,
                dst_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                swapchain_dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[to_swap],
                vk::Filter::NEAREST,
            );
        }
        PASS_COUNT.fetch_add(1, Relaxed);
        Ok(true)
    }

    fn destroy_targets(&mut self) {
        let Some(t) = self.targets.take() else { return };
        let dev = self.device.device();
        // SAFETY: caller ensures GPU is idle on presenter command buffers before destroy/resize.
        unsafe {
            dev.destroy_image_view(t.src_view, None);
            dev.destroy_image(t.src_image, None);
            dev.free_memory(t.src_mem, None);
            dev.destroy_image_view(t.dst_view, None);
            dev.destroy_image(t.dst_image, None);
            dev.free_memory(t.dst_mem, None);
        }
    }
}

impl Drop for FrameWarpPass {
    fn drop(&mut self) {
        self.destroy_targets();
        let dev = self.device.device();
        // SAFETY: owned by `FrameWarpPass` and presenter waits for idle before drop.
        unsafe {
            dev.destroy_descriptor_pool(self.desc_pool, None);
            dev.destroy_sampler(self.sampler, None);
            dev.destroy_pipeline(self.pipeline, None);
            dev.destroy_pipeline_layout(self.pipe_layout, None);
            dev.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}

fn color_layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1)
}

fn img_barrier(
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(color_range())
}

#[allow(clippy::too_many_arguments)]
fn barrier_one(
    dev: &ash::Device,
    buffer: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) {
    let b = [img_barrier(image, old, new, src_access, dst_access)];
    // SAFETY: valid recording buffer.
    unsafe {
        dev.cmd_pipeline_barrier(
            buffer,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &b,
        );
    }
}

fn find_device_memory(device: &Device, type_bits: u32) -> Option<u32> {
    // SAFETY: `physical` belongs to `instance`.
    let props = unsafe {
        device
            .instance()
            .get_physical_device_memory_properties(device.physical())
    };
    let find = |flags: vk::MemoryPropertyFlags| {
        (0..props.memory_type_count).find(|&i| {
            (type_bits & (1 << i)) != 0
                && props.memory_types[i as usize].property_flags.contains(flags)
        })
    };
    find(vk::MemoryPropertyFlags::DEVICE_LOCAL).or_else(|| find(vk::MemoryPropertyFlags::empty()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spv_header_is_valid_spirv_magic() {
        assert!(spv::COMP_SPV.len() > 32);
        assert_eq!(spv::COMP_SPV[0], 0x0723_0203);
    }

    #[test]
    fn mouse_and_stick_deltas_accumulate_clamp_and_consume_cleanly() {
        clear_pending_delta();
        set_gains(0.5, 0.5);
        push_mouse_motion(100.0, -50.0);
        push_mouse_motion(100.0, 0.0);
        let ext = vk::Extent2D {
            width: 2000,
            height: 1000,
        };
        let uv = sample_and_consume_uv(ext);
        assert!((uv[0] - 0.05).abs() < 1e-4, "got {}", uv[0]);
        assert!((uv[1] - (-0.025)).abs() < 1e-4, "got {}", uv[1]);
        // Second read after consume must be zero.
        assert_eq!(sample_and_consume_uv(ext), [0.0, 0.0]);

        // Extreme flick clamps to MAX_UV_SHIFT.
        push_mouse_motion(4000.0, -4000.0);
        let clamped = sample_and_consume_uv(ext);
        assert!((clamped[0] - MAX_UV_SHIFT).abs() < 1e-6);
        assert!((clamped[1] + MAX_UV_SHIFT).abs() < 1e-6);

        // Right-stick deadzone ignores drift, active tilt produces shift.
        push_stick_look(0.05, 0.05, 16.0, (1920, 1080));
        assert_eq!(sample_and_consume_uv(ext), [0.0, 0.0]);
        push_stick_look(1.0, 0.0, 16.0, (2000, 1000));
        let stick = sample_and_consume_uv(ext);
        assert!(stick[0] > 0.001 && stick[0] <= MAX_UV_SHIFT);
        assert!(stick[1].abs() < 1e-5);
        set_gains(0.35, 0.45);
    }
}
