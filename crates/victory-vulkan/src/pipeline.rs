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

/// The descriptor set sampled images live in.
///
/// Set 0 is the root-parameter block, which carries *addresses*; a texture is
/// not an address, so a shader that samples one reads a combined image sampler
/// from set 1 instead of turning a number into a pointer.
pub const SAMPLED_SET: u32 = 1;

/// The binding of the sampled-image array within [`SAMPLED_SET`].
pub const SAMPLED_BINDING: u32 = 0;

/// How many sampled images a set offers: the largest index a shader can name.
pub const SAMPLED_COUNT: u32 = 256;

/// The bindings a pipeline layout offers: the parameter block, and the
/// sampled-image array a shader that samples a texture reads.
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
        vk::DescriptorSetLayoutBinding::default()
            .binding(SAMPLED_BINDING)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(SAMPLED_COUNT)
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
        // One *set per binding group*, not one set carrying both: the
        // parameter block is set 0 and the sampled images are set 1 (the
        // emitter declares them at `module::SAMPLED_SET`), and a single set
        // layout holding both put two bindings at binding 0
        // (`VUID-VkDescriptorSetLayoutCreateInfo-binding-00279`) while
        // offering the shader no set 1 at all, so every draw sampled a set
        // nobody had declared.
        let wanted = bindings();
        let mut sets = Vec::with_capacity(wanted.len());
        for binding in &wanted {
            let one = [*binding];
            let set_info = [vk::DescriptorSetLayoutCreateInfo::default().bindings(&one)];
            // SAFETY: the create info borrows `one`, which lives for the
            // call, and the device outlives every set made here.
            let set = match unsafe { device.device().create_descriptor_set_layout(&set_info[0], None) } {
                Ok(set) => set,
                Err(e) => {
                    for set in sets {
                        // SAFETY: created above and owned here.
                        unsafe { device.device().destroy_descriptor_set_layout(set, None) };
                    }
                    return Err(format!("vkCreateDescriptorSetLayout: {e}"));
                }
            };
            sets.push(set);
        }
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

    /// A layout from a translated root signature
    /// ([`crate::signature::Signature::lower`]): the bindings a title's
    /// parameters became, and the push-constant range its inline blocks
    /// asked for.
    ///
    /// This is where the translation stops being a description and becomes
    /// the object a pipeline is created against, which is the whole point of
    /// lowering a signature at all: the numbers a title wrote end up in a
    /// `VkDescriptorSetLayout`, with its inline constants as the push
    /// constant range.
    pub fn from_signature(device: &Device, lowered: &crate::signature::Lowered) -> Result<Layout, String> {
        let mut set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&lowered.bindings);
        // The heap form indexes a runtime-sized array, which is only legal
        // with this flag; the direct form has no array and is unaffected.
        if matches!(lowered.shape, crate::signature::Shape::Heap { .. }) {
            set_info = set_info.flags(
                vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT
                    | vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL,
            );
        }
        // SAFETY: the create info borrows `lowered.bindings`, which outlives
        // the call, and the device is live.
        let set = unsafe { device.device().create_descriptor_set_layout(&set_info, None) }
            .map_err(|e| format!("vkCreateDescriptorSetLayout (signature): {e}"))?;
        let sets = vec![set];
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::ALL)
            .offset(0)
            .size(lowered.push_constants)];
        let mut info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
        if lowered.push_constants > 0 {
            // Vulkan refuses a `size` of zero, so an empty range is omitted
            // rather than declared — which is also what a signature with no
            // inline blocks means.
            info = info.push_constant_ranges(&ranges);
        }
        // SAFETY: the set layout was created above and lives until this
        // layout's `Drop`; `ranges` outlives the call.
        let layout = match unsafe { device.device().create_pipeline_layout(&info, None) } {
            Ok(layout) => layout,
            Err(e) => {
                // SAFETY: created above and owned here.
                unsafe { device.device().destroy_descriptor_set_layout(set, None) };
                return Err(format!("vkCreatePipelineLayout (signature): {e}"));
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
    /// How the first colour target blends, already translated from the
    /// console's numbering ([`crate::translate::blends`]). `None` writes the
    /// target opaquely, which is what a title's default state block says.
    pub blend: Option<Blend>,
    /// Which faces the rasterizer drops, from the console's cull mode
    /// ([`crate::translate::cull`]).
    pub cull: Cull,
}

/// The console's cull mode, in Vulkan's terms.
///
/// D3D12's numbering: 1 none, 2 front, 3 back. The default here is "none",
/// which draws both faces — a pipeline that culled faces the title wanted
/// would lose geometry the title drew, which is the more visible failure of
/// the two.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cull {
    /// Both faces are drawn.
    #[default]
    None,
    /// Front faces are dropped.
    Front,
    /// Back faces are dropped.
    Back,
}

impl Cull {
    /// The Vulkan flags.
    ///
    /// Vulkan culls the face named, so the console's `FRONT` culls Vulkan's
    /// front and vice versa — the two enumerations name the same face, and
    /// the flag means the same thing, which is why this is a straight
    /// mapping and not a swap.
    pub fn to_vulkan(self) -> vk::CullModeFlags {
        match self {
            Cull::None => vk::CullModeFlags::NONE,
            Cull::Front => vk::CullModeFlags::FRONT,
            Cull::Back => vk::CullModeFlags::BACK,
        }
    }
}

/// One colour target's blend, in Vulkan's terms.
///
/// The console's description is four numbers; this is what they mean, which
/// is why it is built by [`crate::translate`] rather than here: a pipeline
/// created from a title's state block should carry the translated state, not
/// the numbers it came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blend {
    /// The source factor of the colour and the alpha channel.
    pub src: vk::BlendFactor,
    /// The destination factor of both.
    pub dst: vk::BlendFactor,
    /// How the two are combined.
    pub op: vk::BlendOp,
}

impl Blend {
    /// The attachment state this describes: colour and alpha the same, which
    /// is what the console's own default does and what a title that does not
    /// name separate alpha factors means.
    pub fn attachment(&self) -> vk::PipelineColorBlendAttachmentState {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(self.src)
            .dst_color_blend_factor(self.dst)
            .color_blend_op(self.op)
            .src_alpha_blend_factor(self.src)
            .dst_alpha_blend_factor(self.dst)
            .alpha_blend_op(self.op)
            // Every channel is written: a title's mask is a separate field,
            // and a pipeline that dropped channels would be a silently wrong
            // image rather than a visible one.
            .color_write_mask(vk::ColorComponentFlags::RGBA)
    }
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
    ///
    /// `cache` is the run's pipeline cache ([`crate::cache::Cache`]); pass
    /// `vk::PipelineCache::null()` for a run that wants none.
    pub fn graphics(
        device: &Device,
        layout: &Layout,
        stages: &[Stage<'_>],
        color: &[vk::Format],
        depth: Option<vk::Format>,
        state: Graphics,
        cache: vk::PipelineCache,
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
        // Culling is the console's: a title that culls back faces gets the
        // same winding rule it was compiled for, and one that culls nothing
        // (the default here) draws every triangle.
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(state.cull.to_vulkan())
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil = state.depth_stencil();
        // The first target carries the translated blend, and any further
        // target writes opaquely: a console state block describes one blend,
        // and inventing one for a second target would be a guess.
        let blends: Vec<vk::PipelineColorBlendAttachmentState> = color
            .iter()
            .enumerate()
            .map(|(index, _)| match state.blend {
                Some(blend) if index == 0 => blend.attachment(),
                _ => vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA),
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
                .create_graphics_pipelines(cache, &[info], None)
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
    ///
    /// `cache` is the run's pipeline cache ([`crate::cache::Cache`]): the
    /// driver's compiled code outlives the process through it, so a title's
    /// tens of thousands of pipelines cost their first run once. Pass
    /// `vk::PipelineCache::null()` for a run that wants none.
    pub fn compute(
        device: &Device,
        layout: &Layout,
        module: &ShaderModule,
        cache: vk::PipelineCache,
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
                .create_compute_pipelines(cache, &[info], None)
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

    /// This pipeline as the stream command that binds it.
    ///
    /// A caller that records into a stream (the console's list, replaying a
    /// title's bind) needs the command rather than the call: a stream is a
    /// value that can be built and replayed with no recording open, and the
    /// bind is what `CommandBuffer::can_draw` is waiting for.
    pub fn bind_command(&self) -> crate::stream::Command {
        crate::stream::Command::BindPipeline {
            point: self.point,
            pipeline: self.pipeline,
            layout: self.layout,
        }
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
        assert_eq!(bindings.len(), 2, "the parameter block and the sampled images");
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
        // A texture is not an address, so it is not in the parameter block:
        // the second set carries combined image samplers, and its length is
        // the largest index a shader can name.
        let sampled = &bindings[1];
        assert_eq!(sampled.binding, SAMPLED_BINDING);
        assert_eq!(
            sampled.descriptor_type,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            "a shader samples through a combined image sampler"
        );
        assert_eq!(sampled.descriptor_count, SAMPLED_COUNT);
        assert_eq!(sampled.stage_flags, vk::ShaderStageFlags::ALL);
        assert_eq!(SAMPLED_SET, 1);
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
            ..Graphics::default()
        };
        assert_eq!(tested.topology(), vk::PrimitiveTopology::TRIANGLE_STRIP);
        let depth = tested.depth_stencil();
        assert_eq!(depth.depth_test_enable, vk::TRUE);
        assert_eq!(depth.depth_write_enable, vk::TRUE);
        assert_eq!(depth.depth_compare_op, vk::CompareOp::GREATER_OR_EQUAL);
        assert_eq!(depth.min_depth_bounds, 0.0);
        assert_eq!(depth.max_depth_bounds, 1.0);
    }

    /// A translated signature becomes a set layout with the bindings its
    /// parameters named, and its inline constants become the push-constant
    /// range — checked here without a device, because the numbers are the
    /// whole of what a caller can get wrong.
    #[test]
    fn a_signature_lowers_to_the_layout_a_pipeline_takes() {
        use crate::signature::{Parameter, Shape, Signature};

        let direct = Signature::new(vec![
            Parameter::Constant {
                entry: 0,
                offset: 0,
                size: 256,
            },
            Parameter::Buffer {
                entry: 1,
                offset: 0,
                size: 4096,
            },
            Parameter::Constants { dwords: 4 },
        ])
        .lower(false)
        .expect("a direct signature");
        assert!(matches!(direct.shape, Shape::Direct { bindings: 2 }));
        assert_eq!(direct.bindings.len(), 2);
        assert_eq!(direct.push_constants, 16);

        let heap = Signature::new(vec![
            Parameter::Constant {
                entry: 0,
                offset: 0,
                size: 256,
            },
            Parameter::Sampled {
                entry: 2,
                sampler: Some(3),
            },
        ])
        .lower(true)
        .expect("a heap signature");
        assert!(matches!(heap.shape, Shape::Heap { parameters: 2 }));
        assert_eq!(heap.bindings.len(), 1, "one array, not one binding per parameter");
        assert_eq!(heap.push_constants, 0, "no inline block, so no range");
    }

    /// An opaque target is one with blending off, and a blending one carries
    /// the factors and the operation the console's numbers translated to.
    #[test]
    fn a_targets_blend_is_the_translated_state() {
        let blend = super::Blend {
            src: super::super::translate::blend_factor(5).unwrap(),
            dst: super::super::translate::blend_factor(6).unwrap(),
            op: super::super::translate::blend_op(1).unwrap(),
        };
        let attachment = blend.attachment();
        assert_eq!(attachment.blend_enable, vk::TRUE);
        assert_eq!(attachment.src_color_blend_factor, vk::BlendFactor::SRC_ALPHA);
        assert_eq!(
            attachment.dst_color_blend_factor,
            vk::BlendFactor::ONE_MINUS_SRC_ALPHA
        );
        assert_eq!(attachment.color_blend_op, vk::BlendOp::ADD);
        assert_eq!(attachment.color_write_mask, vk::ColorComponentFlags::RGBA);
    }

    /// The stage name is the one the emitter gives its entry point; a
    /// different one would be a pipeline Vulkan refuses with no useful reason.
    #[test]
    fn the_entry_point_is_the_name_the_emitter_uses() {
        assert_eq!(ENTRY_POINT.to_str(), Ok("main"));
    }
}
