//! Graphics pipelines.

use super::*;

/// A shader stage and the module that implements it.
pub struct Stage<'a> {
    pub stage: vk::ShaderStageFlags,
    pub module: &'a ShaderModule,
}

/// The rasterization state every title pipeline has: filled. The faces it culls, its front and its
/// depth bias are dynamic (`crate::raster_mode`, `crate::raster::bias`); what stands here for them is not used.
pub(crate) fn raster_state() -> vk::PipelineRasterizationStateCreateInfo<'static> {
    vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0)
}

impl Stage<'_> {
    /// The `VkPipelineShaderStageCreateInfo` for this stage.
    pub(crate) fn info(&self) -> vk::PipelineShaderStageCreateInfo<'_> {
        let info = vk::PipelineShaderStageCreateInfo::default()
            .stage(self.stage)
            .module(self.module.handle())
            .name(ENTRY_POINT);
        match self.module.specialization() {
            Some(spec) => info.specialization_info(spec),
            None => info,
        }
    }
}

/// What a graphics pipeline draws.
///
/// A console vertex shader reads its attributes through fetched signature
/// rows rather than as Vulkan vertex inputs, so a pipeline declares no
/// vertex bindings and the draw is a plain whole-vertex one; a title whose
/// pipeline does want real buffers is a shape to add with it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Graphics {
    /// The primitive the draw assembles, `None` for the console's default.
    pub topology: Option<vk::PrimitiveTopology>,
    /// The depth comparison, `None` when the target has no depth attachment.
    pub depth: Option<vk::CompareOp>,
    /// The title's own depth and stencil state, when its description
    /// named one: it replaces the default test of [`Self::depth`] (which
    /// still says whether there is a depth attachment at all).
    pub depth_stencil: Option<crate::depth_stencil::DepthStencil>,
    /// How the first colour target blends, already translated from the
    /// console's numbering ([`crate::translate::blends`]). `None` writes the
    /// target opaquely, which is what a title's default state block says.
    pub blend: Option<Blend>,
    /// Which faces the rasterizer drops, from the console's cull mode
    /// ([`crate::translate::cull`]).
    pub cull: Cull,
    /// The vertex attributes the shader declares: `(location, components)`,
    /// one per fetched row, and the stride of the vertex buffer they come
    /// from.
    ///
    /// A console vertex shader fetches its attributes itself; on this target
    /// the hardware does it, which means the pipeline has to describe exactly
    /// the locations the module declares (`VUID-VkGraphicsPipelineCreateInfo-
    /// Input-07904`) and the stride the title's `D3D12_VERTEX_BUFFER_VIEW`
    /// stated. Empty for a pipeline with no vertex inputs, and for a draw
    /// whose view the caller never saw.
    pub vertex: VertexInput,
}

/// What a graphics pipeline needs to know about its vertex data.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VertexInput {
    /// `(location, components, format bits, byte offset)` of each attribute, in
    /// the shader's order.
    ///
    /// `format` is a `DXGI_FORMAT` from the title's input layout, or 0 for a
    /// location it did not describe -- and then the attribute is a `vec4` at
    /// `location * 16`, which is what the emitter declares.
    pub attributes: Vec<(u32, u8, i32, u32)>,
    /// The bytes between two vertices in binding 0.
    pub stride: u32,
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
    /// The alpha channel's own `(src, dst, op)`, when the title names separate
    /// alpha factors; `None` blends alpha as colour.
    pub alpha: Option<(vk::BlendFactor, vk::BlendFactor, vk::BlendOp)>,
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
            .src_alpha_blend_factor(self.alpha.map_or(self.src, |a| a.0))
            .dst_alpha_blend_factor(self.alpha.map_or(self.dst, |a| a.1))
            .alpha_blend_op(self.alpha.map_or(self.op, |a| a.2))
            // Every channel is written: a title's mask is a separate field,
            // and a pipeline that dropped channels would be a silently wrong
            // image rather than a visible one.
            .color_write_mask(vk::ColorComponentFlags::RGBA)
    }
}

impl Graphics {
    /// The topology to record, with the console's default filled in.
    pub fn topology(&self) -> vk::PrimitiveTopology {
        self.topology
            .unwrap_or(vk::PrimitiveTopology::TRIANGLE_LIST)
    }

    /// The depth-stencil state for this description.
    ///
    /// A pipeline with a depth attachment tests and writes it; one without
    /// says so, which is what a pass over a colour target alone requires.
    pub fn depth_stencil(&self) -> vk::PipelineDepthStencilStateCreateInfo<'static> {
        if let (Some(_), Some(own)) = (self.depth, self.depth_stencil) {
            return own.state();
        }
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
    pub(super) device: crate::device::DeviceTable,
    pub(super) pipeline: vk::Pipeline,
    /// The layout the pipeline was made against: binding a pipeline without
    /// its set is never what a caller means, so `bind` does both.
    pub(super) layout: vk::PipelineLayout,
    /// Which set index the bind starts at: the parameter block is set 0.
    pub(super) first_set: u32,
    /// Graphics or compute, decided once at creation.
    pub(super) point: vk::PipelineBindPoint,
    /// What it is, for the live counts (`crate::pipeline_live`).
    pub(super) kind: crate::pipeline_live::LiveKind,
    /// Bytes of the stored binary it was imported from (0: compiled, or from the cache).
    pub(super) binary_bytes: u64,
    /// The driver object was destroyed ahead of the drop ([`Pipeline::destroy_early`]).
    pub(super) gone: std::sync::atomic::AtomicBool,
    /// Whether this pipeline's handle is registered in the mesh-pipeline set.
    pub(super) is_mesh: std::sync::atomic::AtomicBool,
}

/// Dynamic states for mesh-shader graphics pipelines: `PIPELINE_STATES` without
/// vertex-input / primitive-topology states.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const MESH_PIPELINE_STATES: [vk::DynamicState; 18] = [
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::COLOR_BLEND_ENABLE_EXT,
    vk::DynamicState::COLOR_BLEND_EQUATION_EXT,
    vk::DynamicState::COLOR_WRITE_MASK_EXT,
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::STENCIL_WRITE_MASK,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::BLEND_CONSTANTS,
];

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
        // Vulkan 1.4 `maintenance5`: keep inline `VkShaderModuleCreateInfo`
        // structs alive in a SmallVec so their pointers remain valid
        // across `vkCreateGraphicsPipelines` without heap-allocating for common stage counts.
        let mut inline_modules: smallvec::SmallVec<[Option<vk::ShaderModuleCreateInfo<'_>>; 4]> =
            stages
                .iter()
                .map(|s| {
                    s.module
                        .inline_code()
                        .map(|code| vk::ShaderModuleCreateInfo::default().code(code))
                })
                .collect();
        let infos: smallvec::SmallVec<[vk::PipelineShaderStageCreateInfo<'_>; 4]> = stages
            .iter()
            .zip(inline_modules.iter_mut())
            .map(|(s, inline)| {
                let mut info = s.info();
                if let Some(smci) = inline {
                    info.p_next = std::ptr::from_mut(smci).cast::<std::ffi::c_void>();
                }
                info
            })
            .collect();
        // Everything a title states per draw is dynamic state, set by the
        // recorder before the draw (`crate::dynamic`): vertex input (bindings,
        // attributes, strides), topology, blend enable and equation, depth
        // test/write/compare and the stencil test, ops, masks and reference.
        // What stays in the pipeline is what cannot move: the shaders, the
        // layout and the attachment formats (`docs/vulkan-dynamic-state.md`).
        let missing = crate::dynamic::missing(device);
        if !missing.is_empty() {
            return Err(format!(
                "a graphics pipeline needs dynamic state this device lacks: {}",
                missing.join(", ")
            ));
        }
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        // The topology here only names the class; the recorder sets the real
        // one (`vkCmdSetPrimitiveTopology`).
        let input_assembly =
            vk::PipelineInputAssemblyStateCreateInfo::default().topology(state.topology());
        // Viewport and scissor are dynamic: a title changes them per draw and
        // the recording layer sets them, so the pipeline only declares them.
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let has_mesh = stages
            .iter()
            .any(|s| s.stage == vk::ShaderStageFlags::MESH_EXT);
        let mut dynamic_vec = crate::dynamic::pipeline_states_for(device);
        if has_mesh {
            dynamic_vec.retain(|s| {
                !matches!(
                    *s,
                    vk::DynamicState::VERTEX_INPUT_EXT
                        | vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE
                        | vk::DynamicState::PRIMITIVE_TOPOLOGY
                        | vk::DynamicState::PRIMITIVE_RESTART_ENABLE
                )
            });
        }
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_vec);
        // Culling is the console's: a title that culls back faces gets the
        // same winding rule it was compiled for, and one that culls nothing
        // (the default here) draws every triangle.
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(state.cull.to_vulkan())
            // Clockwise: the console's default front face, which the flipped
            // viewport (`crate::stream::handles::viewport`) keeps clockwise
            // on the target.
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        // Test, write, compare and the stencil are dynamic; the bounds are not.
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .min_depth_bounds(0.0)
            .max_depth_bounds(1.0);
        // Blend enable and equation are dynamic; every channel is written.
        let blends: smallvec::SmallVec<[vk::PipelineColorBlendAttachmentState; 8]> = color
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
            .depth_attachment_format(depth.unwrap_or(vk::Format::UNDEFINED))
            // A combined depth-stencil target is the stencil attachment too
            // (`Command::BeginTarget`), and a pipeline must say so for its
            // stencil test to run.
            .stencil_attachment_format(
                depth
                    .filter(|f| crate::format::aspect(*f).contains(vk::ImageAspectFlags::STENCIL))
                    .unwrap_or(vk::Format::UNDEFINED),
            );
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .flags(layout.pipeline_create_flags() | crate::shader_stats::flags(device))
            .stages(&infos)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic_state)
            .layout(layout.handle())
            .render_pass(vk::RenderPass::null())
            .subpass(0);
        if !has_mesh {
            info = info
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly);
        }
        info.p_next = std::ptr::from_mut(&mut rendering).cast::<std::ffi::c_void>();
        let raw = device.device().clone();
        let original_p_next = std::ptr::from_ref(&rendering).cast::<std::ffi::c_void>();
        // Through the pipeline store (`crate::pipeline_binary`): with
        // `VICTORY_PIPELINE_STORE=binary` a stored binary is imported or the
        // compile is captured and stored; otherwise this is the plain create.
        let flags = info.flags;
        let pipeline_create = vk::PipelineCreateInfoKHR {
            p_next: std::ptr::from_ref(&info).cast::<std::ffi::c_void>().cast_mut(),
            ..Default::default()
        };
        let mut chained = info;
        let created = crate::pipeline_binary::create(device, &pipeline_create, flags, original_p_next, |p_next, cached| {
            chained.p_next = p_next;
            let cache = if cached { cache } else { vk::PipelineCache::null() };
            // SAFETY: every pointer inside `chained` is a local of this
            // function that outlives the call, the layout was made by this
            // device, and each stage borrows a live module.
            unsafe { raw.create_graphics_pipelines(cache, &[chained], None) }
                .map_err(|(_, e)| format!("vkCreateGraphicsPipelines: {e}"))
        });
        match created {
            Ok(pipelines) => match pipelines.first() {
                Some(pipeline) => {
                    crate::indirect_clamp::writes::register_many(
                        vk::Handle::as_raw(*pipeline),
                        stages.iter().map(|s| s.module.code()),
                    );
                    let built = Pipeline::new(
                        device,
                        *pipeline,
                        layout.handle(),
                        vk::PipelineBindPoint::GRAPHICS,
                        crate::pipeline_live::LiveKind::Whole,
                    );
                    if has_mesh {
                        built.mark_mesh();
                    }
                    Ok(built)
                }
                None => Err("vkCreateGraphicsPipelines made nothing".to_owned()),
            },
            Err(e) => Err(e),
        }
    }

    /// A graphics pipeline (or library) another module made: wraps the handle so
    /// it is destroyed with the object, like any other.
    pub(crate) fn from_raw(
        device: &Device,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        kind: crate::pipeline_live::LiveKind,
    ) -> Pipeline {
        Pipeline::new(device, pipeline, layout, vk::PipelineBindPoint::GRAPHICS, kind)
    }

    /// Records that this pipeline was built with `VK_EXT_mesh_shader`.
    pub(crate) fn mark_mesh(&self) {
        self.is_mesh.store(true, std::sync::atomic::Ordering::Relaxed);
        register_mesh_pipeline(self.pipeline);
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
            self.device
                .cmd_bind_pipeline(buffer, self.point, self.pipeline);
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
