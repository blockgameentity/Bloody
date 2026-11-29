//! Pipelines: what a translated SPIR-V module becomes.
//!
//! A shader module is not runnable on its own: Vulkan needs a
//! `VkPipeline`, which fixes the stages together with the state a draw or a
//! dispatch uses. This module owns both halves of that — the [`Layout`]
//! (what a shader binds: the emitter's parameter block, set 0 binding 0) and
//! the [`Pipeline`] built from modules emitted for that same layout.
//!
//! Rendering is dynamic throughout, as [`crate::command`] records it: a
//! graphics pipeline is created with `VkRenderPass::null()` and a
//! `PipelineRenderingCreateInfo` in its `p_next` chain, naming the formats
//! its rendering pass will use. That is the device contract
//! `device/create.rs` states — `VK_KHR_dynamic_rendering` (core in 1.3) must
//! be enabled.
//!
//! Nothing here assumes a driver: creating a layout or a pipeline answers
//! `Err` naming what the driver refused, and the descriptions below are
//! plain data, so what a pipeline *is* can be tested with no device at all.

use ash::vk;

use crate::device::Device;
use crate::device::ShaderModule;

/// The one descriptor set every emitted module declares.
///
/// `victory-spirv-emit` writes a title's root parameters as a runtime array
/// of `u32` at set 0, binding 0 (`module::parameters`): a root parameter's
/// value on the console *is* the address of what it describes, so the block
/// carries addresses and the shader turns each into a physical pointer.
pub const PARAMETERS_SET: u32 = 0;

/// The binding of the parameter block within [`PARAMETERS_SET`].
pub const PARAMETERS_BINDING: u32 = 0;

/// The name every module `victory-spirv-emit` finishes is given.
pub const ENTRY_POINT: &std::ffi::CStr = c"main";

/// The bindings a pipeline layout offers: the parameter block.
///
/// A shader with no root parameters declares no block; an unused binding in
/// a layout is legal, so this is stated once rather than per module.
pub fn bindings() -> Vec<vk::DescriptorSetLayoutBinding<'static>> {
    vec![
        vk::DescriptorSetLayoutBinding::default()
            .binding(PARAMETERS_BINDING)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::ALL),
    ]
}

/// A pipeline layout: the descriptor sets and push constants a pipeline
/// binds.
pub struct Layout {
    device: ash::Device,
    layout: vk::PipelineLayout,
    sets: Vec<vk::DescriptorSetLayout>,
}

impl Layout {
    /// The layout every emitted module matches.
    ///
    /// The push-constant range is empty on purpose: the parameter block is a
    /// storage buffer because Vulkan only guarantees 128 bytes of push
    /// constant and a title's layouts are larger.
    pub fn new(device: &Device) -> Result<Layout, String> {
        let wanted = bindings();
        let set_info = [vk::DescriptorSetLayoutCreateInfo::default().bindings(&wanted)];
        // SAFETY: the create info borrows `wanted`, which lives for the
        // call, and the device outlives every set made here.
        let set = unsafe { device.device().create_descriptor_set_layout(&set_info[0], None) }
            .map_err(|e| format!("vkCreateDescriptorSetLayout: {e}"))?;
        let sets = vec![set];
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
        // SAFETY: both set layouts were created just above and live until
        // this layout's `Drop`; the create info borrows them for the call.
        let layout = match unsafe { device.device().create_pipeline_layout(&info, None) } {
            Ok(layout) => layout,
            Err(e) => {
                for set in sets {
                    // SAFETY: created above and owned here.
                    unsafe { device.device().destroy_descriptor_set_layout(set, None) };
                }
                return Err(format!("vkCreatePipelineLayout: {e}"));
            }
        };
        Ok(Layout {
            device: device.device().clone(),
            layout,
            sets,
        })
    }

    /// The handle a pipeline is created against.
    pub fn handle(&self) -> vk::PipelineLayout {
        self.layout
    }

    /// The descriptor set layouts, in set order.
    pub fn sets(&self) -> &[vk::DescriptorSetLayout] {
        &self.sets
    }
}

/// The descriptor sets a pipeline binds, and the pool they come from.
///
/// [`Layout`] says what a set looks like; this is a set that exists. One
/// pool per `Sets`, sized for exactly the sets it hands out: a console's
/// parameter block is one storage buffer, so a title's frame allocates one
/// set per in-flight frame and nothing else.
///
/// Updating a set is how a drawing caller hands the shader the console
/// memory it reads: the parameter block is a `VkBuffer` whose device address
/// `descriptor::Buffer` already writes, so pointing the set at it is the
/// whole of "bind the root parameters".
pub struct Sets {
    device: ash::Device,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
}

impl Sets {
    /// `count` sets of `layout`, from a pool made for them.
    ///
    /// The pool takes `layout`'s bindings as its limits, so asking for a set
    /// the pool cannot give fails here rather than at the first bind.
    pub fn new(device: &Device, layout: &Layout, count: u32) -> Result<Sets, String> {
        if count == 0 {
            return Err("a descriptor pool needs at least one set".to_owned());
        }
        let wanted = bindings();
        let sizes: Vec<vk::DescriptorPoolSize> = wanted
            .iter()
            .map(|b| {
                vk::DescriptorPoolSize::default()
                    .ty(b.descriptor_type)
                    .descriptor_count(b.descriptor_count * count)
            })
            .collect();
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(count)
            .pool_sizes(&sizes);
        // SAFETY: no set is allocated outside this pool, and the create info
        // borrows `sizes`, a local that outlives the call.
        let pool = unsafe { device.device().create_descriptor_pool(&info, None) }
            .map_err(|e| format!("vkCreateDescriptorPool: {e}"))?;
        // A freeable pool, so the sets are reusable: the frames of a run
        // reuse them rather than growing a pool per frame.
        // The *set* layouts, once per set: `Layout::handle` is the pipeline
        // layout, which is not what `vkAllocateDescriptorSets` takes.
        let layouts: Vec<vk::DescriptorSetLayout> = (0..count)
            .flat_map(|_| layout.sets().iter().copied())
            .collect();
        let allocate = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: every layout in `layouts` was created from this device and
        // the pool has room for `count` sets of it.
        let sets = match unsafe { device.device().allocate_descriptor_sets(&allocate) } {
            Ok(sets) => sets,
            Err(e) => {
                // SAFETY: the pool was created just above and owns nothing
                // else.
                unsafe { device.device().destroy_descriptor_pool(pool, None) };
                return Err(format!("vkAllocateDescriptorSets: {e}"));
            }
        };
        Ok(Sets {
            device: device.device().clone(),
            pool,
            sets,
        })
    }

    /// The sets, in the order they were allocated.
    pub fn all(&self) -> &[vk::DescriptorSet] {
        &self.sets
    }

    /// The set at `index`, for a frame that takes its own from a ring.
    pub fn get(&self, index: usize) -> Option<vk::DescriptorSet> {
        self.sets.get(index).copied()
    }

    /// How many sets the pool handed out.
    pub fn len(&self) -> usize {
        self.sets.len()
    }

    /// Whether there are no sets, which `new` never makes.
    pub fn is_empty(&self) -> bool {
        self.sets.is_empty()
    }

    /// Points `index`'s parameter block at `buffer`, whole.
    ///
    /// This is the one update the layout has a binding for, so it is named
    /// after the root parameters it carries rather than taking a generic
    /// `WriteDescriptorSet`: a caller cannot pass the wrong binding, and the
    /// range is the buffer's own.
    pub fn set_parameters(&self, index: usize, buffer: vk::Buffer, size: vk::DeviceSize) -> Result<(), String> {
        let Some(set) = self.get(index) else {
            return Err(format!(
                "no descriptor set at {index}: the pool holds {}",
                self.sets.len()
            ));
        };
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(0)
            .range(size)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(PARAMETERS_BINDING)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info)];
        // SAFETY: the write names a set this pool owns, a binding the layout
        // declares, and a buffer-info array that outlives the call.
        unsafe { self.device.update_descriptor_sets(&write, &[]) };
        Ok(())
    }
}

impl Drop for Sets {
    fn drop(&mut self) {
        // SAFETY: this object created the pool and holds the device clone
        // that keeps it valid; destroying a pool frees every set from it, so
        // the sets are not freed separately.
        unsafe { self.device.destroy_descriptor_pool(self.pool, None) };
    }
}

impl Drop for Layout {
    fn drop(&mut self) {
        // SAFETY: this object created both, in this order, and holds the
        // device clone that made them, so the device cannot be gone yet.
        unsafe {
            self.device.destroy_pipeline_layout(self.layout, None);
            for set in &self.sets {
                self.device.destroy_descriptor_set_layout(*set, None);
            }
        }
    }
}

/// A shader stage and the module that implements it.
pub struct Stage<'a> {
    pub stage: vk::ShaderStageFlags,
    pub module: &'a ShaderModule,
}

impl Stage<'_> {
    /// The `VkPipelineShaderStageCreateInfo` for this stage.
    fn info(&self) -> vk::PipelineShaderStageCreateInfo<'_> {
        vk::PipelineShaderStageCreateInfo::default()
            .stage(self.stage)
            .module(self.module.handle())
            .name(ENTRY_POINT)
    }
}

/// What a graphics pipeline draws.
///
/// A console vertex shader reads its attributes through fetched signature
/// rows rather than as Vulkan vertex inputs, so a pipeline declares no
/// vertex bindings and the draw is a plain whole-vertex one; a title whose
/// pipeline does want real buffers is a shape to add with it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Graphics {
    /// The primitive the draw assembles, `None` for the console's default.
    pub topology: Option<vk::PrimitiveTopology>,
    /// The depth comparison, `None` when the target has no depth attachment.
    pub depth: Option<vk::CompareOp>,
}

impl Graphics {
    /// The topology to record, with the console's default filled in.
    pub fn topology(&self) -> vk::PrimitiveTopology {
        self.topology.unwrap_or(vk::PrimitiveTopology::TRIANGLE_LIST)
    }

    /// The depth-stencil state for this description.
    ///
    /// A pipeline with a depth attachment tests and writes it; one without
    /// says so, which is what a pass over a colour target alone requires.
    pub fn depth_stencil(&self) -> vk::PipelineDepthStencilStateCreateInfo<'static> {
        match self.depth {
            Some(op) => vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(true)
                .depth_compare_op(op)
                .min_depth_bounds(0.0)
                .max_depth_bounds(1.0),
            None => vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(false)
                .depth_write_enable(false)
                .min_depth_bounds(0.0)
                .max_depth_bounds(1.0),
        }
    }
}

/// A created pipeline. Dropping it destroys the `VkPipeline` and nothing
/// else: the layout and the modules belong to their own owners.
pub struct Pipeline {
    device: ash::Device,
    pipeline: vk::Pipeline,
    /// The layout the pipeline was made against: binding a pipeline without
    /// its set is never what a caller means, so `bind` does both.
    layout: vk::PipelineLayout,
    /// Which set index the bind starts at: the parameter block is set 0.
    first_set: u32,
    /// Graphics or compute, decided once at creation.
    point: vk::PipelineBindPoint,
}

impl Pipeline {
    /// A graphics pipeline from `stages` into `color` targets and, when
    /// `state.depth` names one, a depth target.
    ///
    /// Created outside any render pass, so the formats are declared here and
    /// a mismatch with the attachments of a rendering pass is a validation
    /// error rather than a silently wrong frame.
    pub fn graphics(
        device: &Device,
        layout: &Layout,
        stages: &[Stage<'_>],
        color: &[vk::Format],
        depth: Option<vk::Format>,
        state: Graphics,
    ) -> Result<Pipeline, String> {
        if stages.is_empty() {
            return Err("a graphics pipeline needs a stage".to_owned());
        }
        let infos: Vec<vk::PipelineShaderStageCreateInfo<'_>> =
            stages.iter().map(Stage::info).collect();
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly =
            vk::PipelineInputAssemblyStateCreateInfo::default().topology(state.topology());
        // Viewport and scissor are dynamic: a title changes them per draw and
        // the recording layer sets them, so the pipeline only declares them.
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil = state.depth_stencil();
        let blends: Vec<vk::PipelineColorBlendAttachmentState> = color
            .iter()
            .map(|_| {
                vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA)
            })
            .collect();
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        // `p_next` is written by hand because this fork's `ash` has no
        // `push_next` (the same reason `device/create.rs` chains its feature
        // structs that way). `rendering` outlives the create call below.
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(color)
            .depth_attachment_format(depth.unwrap_or(vk::Format::UNDEFINED));
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&infos)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic_state)
            .layout(layout.handle())
            .render_pass(vk::RenderPass::null())
            .subpass(0);
        info.p_next = std::ptr::from_mut(&mut rendering).cast::<std::ffi::c_void>();
        // SAFETY: every pointer inside `info` is a local of this function
        // that outlives the call, the layout was made by this device, and
        // each stage borrows a live module.
        let created = unsafe {
            device
                .device()
                .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
        };
        match created {
            Ok(pipelines) => match pipelines.first() {
                Some(pipeline) => Ok(Pipeline {
                    device: device.device().clone(),
                    pipeline: *pipeline,
                    layout: layout.handle(),
                    point: vk::PipelineBindPoint::GRAPHICS,
                    first_set: PARAMETERS_SET,
                }),
                None => Err("vkCreateGraphicsPipelines made nothing".to_owned()),
            },
            Err((_, e)) => Err(format!("vkCreateGraphicsPipelines: {e}")),
        }
    }

    /// A compute pipeline from one module.
    pub fn compute(
        device: &Device,
        layout: &Layout,
        module: &ShaderModule,
    ) -> Result<Pipeline, String> {
        let stage = Stage {
            stage: vk::ShaderStageFlags::COMPUTE,
            module,
        };
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage.info())
            .layout(layout.handle());
        // SAFETY: the stage borrows a live module, the layout was made by
        // this device, and no pipeline cache is given.
        let created = unsafe {
            device
                .device()
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
        };
        match created {
            Ok(pipelines) => match pipelines.first() {
                Some(pipeline) => Ok(Pipeline {
                    device: device.device().clone(),
                    pipeline: *pipeline,
                    layout: layout.handle(),
                    point: vk::PipelineBindPoint::COMPUTE,
                    first_set: PARAMETERS_SET,
                }),
                None => Err("vkCreateComputePipelines made nothing".to_owned()),
            },
            Err((_, e)) => Err(format!("vkCreateComputePipelines: {e}")),
        }
    }

    /// The handle a bind call takes.
    pub fn handle(&self) -> vk::Pipeline {
        self.pipeline
    }

    /// Records a `vkCmdBindPipeline` plus the one descriptor set the layout
    /// has, so a caller cannot bind a pipeline without the parameters its
    /// shaders read.
    ///
    /// The bind point follows from the stages the pipeline was made for; a
    /// pipeline remembers which, so this needs no flag from the caller.
    pub fn bind(&self, buffer: vk::CommandBuffer, set: vk::DescriptorSet) {
        // SAFETY: `buffer` is recording (the caller records between begin and
        // end) and both handles were created on this pipeline's device.
        unsafe {
            self.device.cmd_bind_pipeline(buffer, self.point, self.pipeline);
            self.device.cmd_bind_descriptor_sets(
                buffer,
                self.point,
                self.layout,
                self.first_set,
                &[set],
                &[],
            );
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // SAFETY: this object created the pipeline on this device and holds
        // the clone that keeps the device alive until after this call.
        unsafe { self.device.destroy_pipeline(self.pipeline, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The layout must describe exactly what the emitter declares, or a
    /// shader this pipeline was built for binds nothing.
    #[test]
    fn the_layout_offers_the_parameter_block_the_emitter_declares() {
        let bindings = bindings();
        assert_eq!(bindings.len(), 1, "one binding: the parameter block");
        let binding = &bindings[0];
        assert_eq!(binding.binding, PARAMETERS_BINDING);
        assert_eq!(
            binding.descriptor_type,
            vk::DescriptorType::STORAGE_BUFFER,
            "root parameters are addresses in a dword array"
        );
        assert_eq!(binding.descriptor_count, 1);
        assert_eq!(binding.stage_flags, vk::ShaderStageFlags::ALL);
        assert_eq!(PARAMETERS_SET, 0);
    }

    #[test]
    fn a_graphics_description_defaults_to_a_triangle_list_and_no_depth() {
        let plain = Graphics::default();
        assert_eq!(plain.topology(), vk::PrimitiveTopology::TRIANGLE_LIST);
        let depth = plain.depth_stencil();
        assert_eq!(depth.depth_test_enable, vk::FALSE);
        assert_eq!(depth.depth_write_enable, vk::FALSE);
    }

    #[test]
    fn a_depth_comparison_turns_the_test_and_the_write_on() {
        let tested = Graphics {
            topology: Some(vk::PrimitiveTopology::TRIANGLE_STRIP),
            depth: Some(vk::CompareOp::GREATER_OR_EQUAL),
        };
        assert_eq!(tested.topology(), vk::PrimitiveTopology::TRIANGLE_STRIP);
        let depth = tested.depth_stencil();
        assert_eq!(depth.depth_test_enable, vk::TRUE);
        assert_eq!(depth.depth_write_enable, vk::TRUE);
        assert_eq!(depth.depth_compare_op, vk::CompareOp::GREATER_OR_EQUAL);
        assert_eq!(depth.min_depth_bounds, 0.0);
        assert_eq!(depth.max_depth_bounds, 1.0);
    }

    /// The stage name is the one the emitter gives its entry point; a
    /// different one would be a pipeline Vulkan refuses with no useful reason.
    #[test]
    fn the_entry_point_is_the_name_the_emitter_uses() {
        assert_eq!(ENTRY_POINT.to_str(), Ok("main"));
    }
}
