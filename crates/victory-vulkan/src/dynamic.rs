//! Dynamic pipeline state as stream commands (`docs/vulkan-dynamic-state.md`,
//! migration step 2).
//!
//! A title's `IASetPrimitiveTopology`, `OMSetBlendFactor`, depth/stencil and
//! blend calls are, under a pipeline that declares them dynamic, exactly the
//! `vkCmdSet*` of the same name. [`DynamicState`] is one such call by value;
//! [`crate::stream::Command::Dynamic`] carries it through a stream, so it is
//! recorded, counted and replayed like any other command. Nothing here picks
//! a value: the caller decides when it appends the command.

use ash::vk;

/// One vertex binding of a dynamic vertex input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexBinding {
    pub binding: u32,
    pub stride: u32,
    /// Advance per instance (with `divisor`) instead of per vertex.
    pub per_instance: bool,
    /// The instance divisor; 1 for per-vertex bindings.
    pub divisor: u32,
}

/// One vertex attribute of a dynamic vertex input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexAttribute {
    pub location: u32,
    pub binding: u32,
    pub format: vk::Format,
    pub offset: u32,
}

/// One buffer of a `vkCmdBindVertexBuffers2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexBuffer {
    pub buffer: vk::Buffer,
    pub offset: vk::DeviceSize,
    /// `None` = to the end of the buffer.
    pub size: Option<vk::DeviceSize>,
    /// `None` = the pipeline's own stride (static); `Some` needs the
    /// pipeline to declare `VERTEX_INPUT_BINDING_STRIDE` dynamic.
    pub stride: Option<vk::DeviceSize>,
}

/// A blend equation of one attachment, in Vulkan's terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlendEquation {
    pub src_color: vk::BlendFactor,
    pub dst_color: vk::BlendFactor,
    pub color_op: vk::BlendOp,
    pub src_alpha: vk::BlendFactor,
    pub dst_alpha: vk::BlendFactor,
    pub alpha_op: vk::BlendOp,
}

impl BlendEquation {
    fn raw(&self) -> vk::ColorBlendEquationEXT {
        vk::ColorBlendEquationEXT::default()
            .src_color_blend_factor(self.src_color)
            .dst_color_blend_factor(self.dst_color)
            .color_blend_op(self.color_op)
            .src_alpha_blend_factor(self.src_alpha)
            .dst_alpha_blend_factor(self.dst_alpha)
            .alpha_blend_op(self.alpha_op)
    }
}

/// One dynamic-state call.
#[derive(Clone, Debug, PartialEq)]
pub enum DynamicState {
    CullMode(vk::CullModeFlags),
    FrontFace(vk::FrontFace),
    PrimitiveTopology(vk::PrimitiveTopology),
    PrimitiveRestart(bool),
    DepthTest(bool),
    DepthWrite(bool),
    DepthCompare(vk::CompareOp),
    DepthBoundsTest(bool),
    /// Dynamic `[min, max]` depth bounds (`vkCmdSetDepthBounds`, Vulkan 1.0 core; gated on `depthBounds`).
    DepthBounds {
        min: f32,
        max: f32,
    },
    DepthBiasEnable(bool),
    /// The bias on, with its three numbers (`raster::bias`); [`Self::DepthBiasEnable`]`(false)` is the bias off, so a
    /// block has one slot for both and a pipeline without a bias always undoes the one before it.
    DepthBias {
        constant: f32,
        clamp: f32,
        slope: f32,
    },
    /// D3D12 `DepthClipEnable` (`raster::depth_clip_pair`): `Some(clip)` applies
    /// both `depthClampEnable` and `depthClipEnable` as the device supports;
    /// `None` is the old host state (clip on, clamp off: `VICTORY_DEPTH_CLIP=0`).
    DepthClip(Option<bool>),
    StencilTest(bool),
    StencilOp {
        faces: vk::StencilFaceFlags,
        fail: vk::StencilOp,
        pass: vk::StencilOp,
        depth_fail: vk::StencilOp,
        compare: vk::CompareOp,
    },
    StencilCompareMask(u32),
    StencilWriteMask(u32),
    BlendConstants([f32; 4]),
    ColorBlendEnable {
        first: u32,
        enable: Vec<bool>,
    },
    ColorBlendEquation {
        first: u32,
        equations: Vec<BlendEquation>,
    },
    ColorWriteMask {
        first: u32,
        masks: Vec<vk::ColorComponentFlags>,
    },
    PolygonMode(vk::PolygonMode),
    LogicOpEnable(bool),
    VertexInput {
        bindings: Vec<VertexBinding>,
        attributes: Vec<VertexAttribute>,
    },
    BindVertexBuffers2 {
        first: u32,
        buffers: Vec<VertexBuffer>,
    },
}

impl DynamicState {
    /// The variant's name, the `vkCmd*` it records without the prefix.
    pub fn name(&self) -> &'static str {
        match self {
            DynamicState::CullMode(_) => "set_cull_mode",
            DynamicState::FrontFace(_) => "set_front_face",
            DynamicState::PrimitiveTopology(_) => "set_primitive_topology",
            DynamicState::PrimitiveRestart(_) => "set_primitive_restart",
            DynamicState::DepthTest(_) => "set_depth_test",
            DynamicState::DepthWrite(_) => "set_depth_write",
            DynamicState::DepthCompare(_) => "set_depth_compare",
            DynamicState::DepthBoundsTest(_) => "set_depth_bounds_test",
            DynamicState::DepthBounds { .. } => "set_depth_bounds",
            DynamicState::DepthBiasEnable(_) => "set_depth_bias_enable",
            DynamicState::DepthBias { .. } => "set_depth_bias",
            DynamicState::DepthClip(_) => "set_depth_clip",
            DynamicState::StencilTest(_) => "set_stencil_test",
            DynamicState::StencilOp { .. } => "set_stencil_op",
            DynamicState::StencilCompareMask(_) => "set_stencil_compare_mask",
            DynamicState::StencilWriteMask(_) => "set_stencil_write_mask",
            DynamicState::BlendConstants(_) => "set_blend_constants",
            DynamicState::ColorBlendEnable { .. } => "set_color_blend_enable",
            DynamicState::ColorBlendEquation { .. } => "set_color_blend_equation",
            DynamicState::ColorWriteMask { .. } => "set_color_write_mask",
            DynamicState::PolygonMode(_) => "set_polygon_mode",
            DynamicState::LogicOpEnable(_) => "set_logic_op_enable",
            DynamicState::VertexInput { .. } => "set_vertex_input",
            DynamicState::BindVertexBuffers2 { .. } => "bind_vertex_buffers2",
        }
    }

    /// Records this call.
    pub fn record(&self, commands: &crate::command::CommandBuffer<'_>) -> Result<(), String> {
        match self {
            DynamicState::CullMode(mode) => commands.set_cull_mode(*mode),
            DynamicState::FrontFace(face) => commands.set_front_face(*face),
            DynamicState::PrimitiveTopology(topology) => commands.set_primitive_topology(*topology),
            DynamicState::PrimitiveRestart(on) => commands.set_primitive_restart(*on),
            DynamicState::DepthTest(on) => commands.set_depth_test(*on),
            DynamicState::DepthWrite(on) => commands.set_depth_write(*on),
            DynamicState::DepthCompare(op) => commands.set_depth_compare(*op),
            DynamicState::DepthBoundsTest(on) => commands.set_depth_bounds_test(*on),
            DynamicState::DepthBounds { min, max } => {
                commands.set_depth_bounds(*min, *max);
                Ok(())
            }
            DynamicState::DepthBiasEnable(on) => commands.set_depth_bias_enable(*on),
            DynamicState::DepthBias { constant, clamp, slope } => {
                commands.set_depth_bias_enable(true)?;
                commands.set_depth_bias(*constant, *clamp, *slope);
                Ok(())
            }
            DynamicState::DepthClip(clip) => {
                let e = &commands.backend_device().extensions;
                let (clamp, clip) = crate::raster::depth_clip_pair(
                    *clip,
                    e.eds3.depth_clamp_enable,
                    e.depth_clamp,
                    e.eds3.depth_clip_enable,
                );
                if let Some(on) = clamp {
                    commands.set_depth_clamp_enable(on)?;
                }
                if let Some(on) = clip {
                    commands.set_depth_clip_enable(on)?;
                }
                Ok(())
            }
            DynamicState::StencilTest(on) => commands.set_stencil_test(*on),
            DynamicState::StencilOp {
                faces,
                fail,
                pass,
                depth_fail,
                compare,
            } => commands.set_stencil_op(*faces, *fail, *pass, *depth_fail, *compare),
            DynamicState::StencilCompareMask(mask) => {
                commands.set_stencil_compare_mask(*mask);
                Ok(())
            }
            DynamicState::StencilWriteMask(mask) => {
                commands.set_stencil_write_mask(*mask);
                Ok(())
            }
            DynamicState::BlendConstants(constants) => {
                commands.set_blend_constants(*constants);
                Ok(())
            }
            DynamicState::ColorBlendEnable { enable, .. } if enable.is_empty() => Ok(()),
            DynamicState::ColorBlendEnable { first, enable } => {
                commands.set_color_blend_enable(*first, enable)
            }
            DynamicState::ColorBlendEquation { equations, .. } if equations.is_empty() => Ok(()),
            DynamicState::ColorWriteMask { masks, .. } if masks.is_empty() => Ok(()),
            DynamicState::ColorBlendEquation { first, equations } => {
                let raw: Vec<_> = equations.iter().map(BlendEquation::raw).collect();
                commands.set_color_blend_equation(*first, &raw)
            }
            DynamicState::ColorWriteMask { first, masks } => {
                commands.set_color_write_mask(*first, masks)
            }
            DynamicState::PolygonMode(mode) => commands.set_polygon_mode(*mode),
            DynamicState::LogicOpEnable(on) => commands.set_logic_op_enable(*on),
            DynamicState::VertexInput {
                bindings,
                attributes,
            } => {
                let bindings: Vec<_> = bindings
                    .iter()
                    .map(|b| {
                        vk::VertexInputBindingDescription2EXT::default()
                            .binding(b.binding)
                            .stride(b.stride)
                            .input_rate(if b.per_instance {
                                vk::VertexInputRate::INSTANCE
                            } else {
                                vk::VertexInputRate::VERTEX
                            })
                            .divisor(b.divisor)
                    })
                    .collect();
                let attributes: Vec<_> = attributes
                    .iter()
                    .map(|a| {
                        vk::VertexInputAttributeDescription2EXT::default()
                            .location(a.location)
                            .binding(a.binding)
                            .format(a.format)
                            .offset(a.offset)
                    })
                    .collect();
                commands.set_vertex_input(&bindings, &attributes)
            }
            DynamicState::BindVertexBuffers2 { first, buffers } => {
                let handles: Vec<_> = buffers.iter().map(|b| b.buffer).collect();
                let offsets: Vec<_> = buffers.iter().map(|b| b.offset).collect();
                // Sizes and strides are all-or-nothing arrays: `WHOLE_SIZE`
                // and the buffer's own stride fill the gaps.
                let sizes: Option<Vec<_>> = buffers.iter().any(|b| b.size.is_some()).then(|| {
                    buffers
                        .iter()
                        .map(|b| b.size.unwrap_or(vk::WHOLE_SIZE))
                        .collect()
                });
                let strides: Option<Vec<_>> = match buffers.iter().all(|b| b.stride.is_some()) {
                    true => Some(buffers.iter().map(|b| b.stride.unwrap_or(0)).collect()),
                    false if buffers.iter().any(|b| b.stride.is_some()) => {
                        return Err(
                            "a vertex bind sets the stride of some of its buffers and not others"
                                .to_owned(),
                        );
                    }
                    false => None,
                };
                commands.bind_vertex_buffers2(
                    *first,
                    &handles,
                    &offsets,
                    sizes.as_deref(),
                    strides.as_deref(),
                )
            }
        }
    }
}

/// The dynamic states every graphics pipeline declares: what the recorder
/// sets before a draw (`docs/vulkan-dynamic-state.md`, step 3).
pub const PIPELINE_STATES: [vk::DynamicState; 20] = [
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::VERTEX_INPUT_EXT,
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

/// Appends optional EDS3 depth-clamp / depth-clip dynamic states that `device` supports.
pub(crate) fn push_depth_clip_states(
    device: &crate::device::Device,
    out: &mut smallvec::SmallVec<[vk::DynamicState; 24]>,
) {
    if device.extensions.eds3.depth_clamp_enable {
        out.push(vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT);
    }
    if device.extensions.eds3.depth_clip_enable {
        out.push(vk::DynamicState::DEPTH_CLIP_ENABLE_EXT);
    }
}

/// Appends optional depth-bounds dynamic states when `device` supports `depthBounds`.
pub(crate) fn push_depth_bounds_states(
    device: &crate::device::Device,
    out: &mut smallvec::SmallVec<[vk::DynamicState; 24]>,
) {
    if device.extensions.depth_bounds {
        out.push(vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE);
        out.push(vk::DynamicState::DEPTH_BOUNDS);
    }
}

/// [`PIPELINE_STATES`] plus any optional dynamic states `device` supports
/// (depth clamp / depth clip, depth bounds).
pub(crate) fn pipeline_states_for(
    device: &crate::device::Device,
) -> smallvec::SmallVec<[vk::DynamicState; 24]> {
    let mut out = smallvec::SmallVec::from_slice(&PIPELINE_STATES);
    push_depth_clip_states(device, &mut out);
    push_depth_bounds_states(device, &mut out);
    out
}

/// D3D12's `RenderTargetWriteMask` byte as Vulkan's flags: the four bits are
/// the same numbers in both (1 red, 2 green, 4 blue, 8 alpha), so a mask is
/// read rather than translated — except for the bits D3D12 leaves as zero,
/// which has three names in Vulkan and is `empty` under all of them.
pub fn color_write_mask(mask: u8) -> vk::ColorComponentFlags {
    let bit = |at: u32, flag: vk::ColorComponentFlags| match mask >> at & 1 {
        1 => flag,
        _ => vk::ColorComponentFlags::empty(),
    };
    bit(0, vk::ColorComponentFlags::R)
        | bit(1, vk::ColorComponentFlags::G)
        | bit(2, vk::ColorComponentFlags::B)
        | bit(3, vk::ColorComponentFlags::A)
}

/// What a device lacks of the state [`PIPELINE_STATES`] needs, by name.
pub fn missing(device: &crate::device::Device) -> Vec<&'static str> {
    let e = &device.extensions;
    [
        ("extendedDynamicState", e.extended_dynamic_state),
        // `DEPTH_BIAS_ENABLE`; core in Vulkan 1.3.
        ("extendedDynamicState2", e.extended_dynamic_state2),
        ("vertexInputDynamicState", e.vertex_input_dynamic_state),
        (
            "extendedDynamicState3ColorBlendEnable",
            e.eds3.color_blend_enable,
        ),
        (
            "extendedDynamicState3ColorBlendEquation",
            e.eds3.color_blend_equation,
        ),
        (
            "extendedDynamicState3ColorWriteMask",
            e.eds3.color_write_mask,
        ),
    ]
    .into_iter()
    .filter(|(_, on)| !on)
    .map(|(name, _)| name)
    .collect()
}

impl BlendEquation {
    /// Blending off: the equation a target that does not blend still carries.
    pub fn opaque() -> BlendEquation {
        BlendEquation {
            src_color: vk::BlendFactor::ONE,
            dst_color: vk::BlendFactor::ZERO,
            color_op: vk::BlendOp::ADD,
            src_alpha: vk::BlendFactor::ONE,
            dst_alpha: vk::BlendFactor::ZERO,
            alpha_op: vk::BlendOp::ADD,
        }
    }

    /// Whether any of the four factors reads the pixel shader's second output
    /// (`SRC1_*`, dual-source blending): on the console the CB takes `mrt1` as
    /// source 1 of target 0; in Vulkan it is the output at `Location 0 Index 1`.
    pub fn reads_src1(&self) -> bool {
        [self.src_color, self.dst_color, self.src_alpha, self.dst_alpha].into_iter().any(is_src1)
    }

    /// The same equation with every `SRC1_*` factor read as its `SRC_*`
    /// (source 0) twin: the fallback of a device without `dualSrcBlend`, where
    /// an `SRC1_*` factor is not allowed at all (`VUID-VkColorBlendEquationEXT-dualSrcBlend-07357`).
    pub fn without_src1(&self) -> BlendEquation {
        BlendEquation {
            src_color: src0_twin(self.src_color),
            dst_color: src0_twin(self.dst_color),
            src_alpha: src0_twin(self.src_alpha),
            dst_alpha: src0_twin(self.dst_alpha),
            ..*self
        }
    }
}

/// `SRC1_COLOR`, `ONE_MINUS_SRC1_COLOR`, `SRC1_ALPHA` or `ONE_MINUS_SRC1_ALPHA`.
pub fn is_src1(factor: vk::BlendFactor) -> bool {
    matches!(
        factor,
        vk::BlendFactor::SRC1_COLOR
            | vk::BlendFactor::ONE_MINUS_SRC1_COLOR
            | vk::BlendFactor::SRC1_ALPHA
            | vk::BlendFactor::ONE_MINUS_SRC1_ALPHA
    )
}

fn src0_twin(factor: vk::BlendFactor) -> vk::BlendFactor {
    match factor {
        vk::BlendFactor::SRC1_COLOR => vk::BlendFactor::SRC_COLOR,
        vk::BlendFactor::ONE_MINUS_SRC1_COLOR => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        vk::BlendFactor::SRC1_ALPHA => vk::BlendFactor::SRC_ALPHA,
        vk::BlendFactor::ONE_MINUS_SRC1_ALPHA => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        other => other,
    }
}

impl crate::pipeline::Blend {
    /// This blend as the dynamic equation (the factors of
    /// [`attachment`](Self::attachment)).
    pub fn equation(&self) -> BlendEquation {
        BlendEquation {
            src_color: self.src,
            dst_color: self.dst,
            color_op: self.op,
            src_alpha: self.alpha.map_or(self.src, |a| a.0),
            dst_alpha: self.alpha.map_or(self.dst, |a| a.1),
            alpha_op: self.alpha.map_or(self.op, |a| a.2),
        }
    }
}

/// The eight depth and stencil calls of one title state, in a fixed order:
/// test, write, compare, stencil test, front op, back op, compare mask, write
/// mask. A target with no depth attachment tests nothing.
pub fn depth_stencil_states(
    own: Option<crate::depth_stencil::DepthStencil>,
    has_depth: bool,
    default_op: vk::CompareOp,
) -> [DynamicState; 8] {
    let keep = |faces| DynamicState::StencilOp {
        faces,
        fail: vk::StencilOp::KEEP,
        pass: vk::StencilOp::KEEP,
        depth_fail: vk::StencilOp::KEEP,
        compare: vk::CompareOp::ALWAYS,
    };
    match (has_depth, own) {
        (true, Some(own)) => own.dynamic_states(),
        (true, None) => [
            DynamicState::DepthTest(true),
            DynamicState::DepthWrite(true),
            DynamicState::DepthCompare(default_op),
            DynamicState::StencilTest(false),
            keep(vk::StencilFaceFlags::FRONT),
            keep(vk::StencilFaceFlags::BACK),
            DynamicState::StencilCompareMask(0xff),
            DynamicState::StencilWriteMask(0xff),
        ],
        (false, _) => [
            DynamicState::DepthTest(false),
            DynamicState::DepthWrite(false),
            DynamicState::DepthCompare(default_op),
            DynamicState::StencilTest(false),
            keep(vk::StencilFaceFlags::FRONT),
            keep(vk::StencilFaceFlags::BACK),
            DynamicState::StencilCompareMask(0xff),
            DynamicState::StencilWriteMask(0xff),
        ],
    }
}

impl DynamicState {
    /// `IASetPrimitiveTopology` for a console topology number (1-5: point,
    /// line, line strip, triangle, triangle strip); anything else, rectangle
    /// lists included, is a triangle list (the rectangle stage completes the
    /// fourth corner).
    pub fn topology_of(console: u32) -> DynamicState {
        DynamicState::PrimitiveTopology(
            crate::translate::topology(console).unwrap_or(vk::PrimitiveTopology::TRIANGLE_LIST),
        )
    }
}
