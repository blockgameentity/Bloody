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
//! Format preservation: HDR10 (`A2B10G10R10_UNORM_PACK32`), 10-bit, and FP16
//! (`R16G16B16A16_SFLOAT`) swapchains dispatch the `rgba16f` shader variant on
//! `R16G16B16A16_SFLOAT` storage images when supported by the device, avoiding
//! 8-bit quantization and dark-crush. 8-bit UNORM/sRGB swapchains use the
//! `rgba8` variant on `R8G8B8A8_UNORM`.
//!
//! Zero overhead when disabled: `Presenter::frame_warp` stays `None` (0 bytes
//! VRAM, 0 pipelines, 0 barriers, 0 dispatches).

mod format;
mod input;
mod resources;
mod spv;
mod spv_hdr;

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use ash::vk;
use bytemuck::{Pod, Zeroable};

use crate::device::Device;
use resources::{Targets, barrier_one, color_layers, img_barrier};

pub use format::{WarpFormat, is_high_precision_swapchain_format, select_warp_format};
pub use input::{
    FrameWarpStats, clear_pending_delta, force_dispatch_on, push_mouse_motion, push_stick_look,
    sample_and_consume_uv, sanitize_shift_uv, set_gains, stats,
};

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

/// Lazily-initialized Vulkan compute pass executing `frame_warp.comp` (`rgba8`
/// for 8-bit UNORM/sRGB and `rgba16f` for HDR10 / 10-bit / FP16).
pub struct FrameWarpPass {
    device: Arc<Device>,
    fp16_storage_supported: bool,
    target_format: Option<vk::Format>,
    default_format: Option<vk::Format>,
    set_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    pipelines: [Option<vk::Pipeline>; 2],
    sampler: vk::Sampler,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    targets: Option<Targets>,
    frame_idx: u32,
}

// SAFETY: exclusively owned by `Presenter` behind its mutex.
unsafe impl Send for FrameWarpPass {}

impl FrameWarpPass {
    /// Creates descriptor and layout infrastructure; compute pipelines and
    /// intermediate images are created lazily on first use for the active
    /// swapchain format and extent.
    pub fn new(device: Arc<Device>) -> Result<Self, String> {
        let dev = device.device();
        let fp16_storage_supported = format::supports_fp16_warp(&device);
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

        tracing::info!(
            fp16_storage_supported,
            "NVIDIA Reflex 2 Frame Warp Vulkan compute pass initialized"
        );
        Ok(Self {
            device,
            fp16_storage_supported,
            target_format: None,
            default_format: None,
            set_layout,
            pipe_layout,
            pipelines: [None, None],
            sampler,
            desc_pool,
            desc_set,
            targets: None,
            frame_idx: 0,
        })
    }

    /// Explicitly configures the swapchain format used to choose between
    /// `rgba8` (`R8G8B8A8_UNORM`) and `rgba16f` (`R16G16B16A16_SFLOAT`).
    pub fn set_target_format(&mut self, format: vk::Format) {
        self.target_format = Some(format);
    }

    /// Returns the explicitly configured swapchain format, if any.
    pub fn target_format(&self) -> Option<vk::Format> {
        self.target_format
    }

    /// Returns the active intermediate [`WarpFormat`] once targets exist.
    pub fn active_warp_format(&self) -> Option<WarpFormat> {
        self.targets.as_ref().map(|t| t.format)
    }

    /// Lazily compiles and caches the compute pipeline for `format`.
    fn ensure_pipeline(&mut self, format: WarpFormat) -> Result<vk::Pipeline, String> {
        let slot = format.index();
        if let Some(pipeline) = self.pipelines[slot] {
            return Ok(pipeline);
        }
        let dev = self.device.device();
        let shader = unsafe {
            dev.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(format.spirv()),
                None,
            )
        }
        .map_err(|e| format!("frame_warp shader module ({format:?}): {e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.pipe_layout);
        let pipeline = unsafe {
            dev.create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
        }
        .map_err(|(_, e)| format!("frame_warp compute pipeline ({format:?}): {e}"))?[0];
        // SAFETY: shader module no longer needed after pipeline creation.
        unsafe { dev.destroy_shader_module(shader, None) };
        self.pipelines[slot] = Some(pipeline);
        tracing::info!(
            warp_format = ?format,
            vk_format = ?format.vk_format(),
            "Frame Warp compute pipeline compiled"
        );
        Ok(pipeline)
    }

    /// Ensures intermediate source and warped output images match `extent` and `format`.
    fn ensure_targets(
        &mut self,
        extent: vk::Extent2D,
        format: WarpFormat,
    ) -> Result<&mut Targets, String> {
        if self
            .targets
            .as_ref()
            .is_some_and(|t| t.extent == extent && t.format == format)
        {
            return Ok(self.targets.as_mut().expect("checked"));
        }
        if let Some(old) = self.targets.take() {
            resources::destroy_targets(self.device.device(), old);
        }
        let created =
            resources::create_targets(&self.device, self.sampler, self.desc_set, extent, format)?;
        self.targets = Some(created);
        Ok(self.targets.as_mut().expect("set above"))
    }

    /// Records the pre-present Frame Warp compute pass using the configured
    /// target format (or lazily detected HDR10 / SDR default when unset).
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
        let dst_format = match self.target_format {
            Some(fmt) => fmt,
            None => *self
                .default_format
                .get_or_insert_with(format::default_target_format),
        };
        self.record_into_swapchain_with_format(
            buffer,
            source_image,
            source_extent,
            src_layout,
            filter,
            swapchain_dst,
            dst_format,
            dst_rect,
            shift_uv,
        )
    }

    /// Records the pre-present Frame Warp compute pass matching `dst_format`
    /// (`R16G16B16A16_SFLOAT` for HDR10/10-bit/FP16 when supported,
    /// `R8G8B8A8_UNORM` for 8-bit UNORM/sRGB).
    #[allow(clippy::too_many_arguments)]
    pub fn record_into_swapchain_with_format(
        &mut self,
        buffer: vk::CommandBuffer,
        source_image: vk::Image,
        source_extent: vk::Extent2D,
        src_layout: vk::ImageLayout,
        filter: vk::Filter,
        swapchain_dst: vk::Image,
        dst_format: vk::Format,
        dst_rect: (u32, u32, u32, u32),
        shift_uv: [f32; 2],
    ) -> Result<bool, String> {
        let Some(swap_offsets) = format::checked_dst_offsets(dst_rect) else {
            return Ok(false);
        };
        if source_extent.width == 0 || source_extent.height == 0 {
            return Ok(false);
        }
        let shift_uv = sanitize_shift_uv(shift_uv);
        let mag = shift_uv[0].hypot(shift_uv[1]);
        if mag < input::MIN_SHIFT_MAG && !force_dispatch_on() {
            input::BYPASS_COUNT.fetch_add(1, Relaxed);
            return Ok(false);
        }
        let (_, _, w, h) = dst_rect;
        let out_ext = vk::Extent2D { width: w, height: h };
        let warp_format = select_warp_format(dst_format, self.fp16_storage_supported);
        let pipeline = self.ensure_pipeline(warp_format)?;
        let (src_img, dst_img, ever_used) = {
            let t = self.ensure_targets(out_ext, warp_format)?;
            let used = t.ever_used;
            t.ever_used = true;
            (t.src_image, t.dst_image, used)
        };
        let dev = self.device.device();

        // 1. Wait for any prior frame's compute read of `src_img` before overwriting.
        let (src_stage, src_old_layout, src_access) = format::src_pre_blit_barrier(ever_used);
        barrier_one(
            dev,
            buffer,
            src_stage,
            vk::PipelineStageFlags::TRANSFER,
            src_img,
            src_old_layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            src_access,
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
        //    `srcStageMask = TRANSFER` orders both this frame's `src_img` blit write
        //    and (when `ever_used`) the prior frame's `dst_img` `TRANSFER_READ` blit
        //    before this dispatch overwrites `dst_img` (WAR barrier).
        let (dst_old_layout, dst_access) = format::dst_pre_compute_barrier(ever_used);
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
                dst_old_layout,
                vk::ImageLayout::GENERAL,
                dst_access,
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
            edge_feather: input::DEFAULT_EDGE_FEATHER,
            sharpen: input::sharpen_for_shift(shift_uv, [w, h]),
            frame_idx: self.frame_idx,
            flags: warp_format.flags(),
        };
        unsafe {
            dev.cmd_bind_pipeline(buffer, vk::PipelineBindPoint::COMPUTE, pipeline);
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

        // 4. Transition `dst_img` -> TRANSFER_SRC and copy into `swapchain_dst`.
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
            .dst_offsets(swap_offsets);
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
        input::PASS_COUNT.fetch_add(1, Relaxed);
        Ok(true)
    }
}

impl Drop for FrameWarpPass {
    fn drop(&mut self) {
        if let Some(old) = self.targets.take() {
            resources::destroy_targets(self.device.device(), old);
        }
        let dev = self.device.device();
        // SAFETY: owned by `FrameWarpPass` and presenter waits for idle before drop.
        unsafe {
            dev.destroy_descriptor_pool(self.desc_pool, None);
            dev.destroy_sampler(self.sampler, None);
            for pipeline in self.pipelines.into_iter().flatten() {
                dev.destroy_pipeline(pipeline, None);
            }
            dev.destroy_pipeline_layout(self.pipe_layout, None);
            dev.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

#[cfg(test)]
mod tests;
