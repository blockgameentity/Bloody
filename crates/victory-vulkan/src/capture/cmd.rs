//! One recorded [`Command`](crate::stream::Command) as plain data: every
//! Vulkan handle is its raw number (the number the capturing process had), every
//! enum and flag word its raw value. Handles are mapped back to the replay's
//! own objects by [`super::decode::Resolve`].

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BarrierRec {
    Image { image: u64, aspect: u32, from: i32, to: i32, src: u64, dst: u64, src_access: u64, dst_access: u64 },
    Memory { src_access: u64, dst_access: u64 },
    Scoped { src_stage: u64, dst_stage: u64, src_access: u64, dst_access: u64 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VBuf {
    pub buffer: u64,
    pub offset: u64,
    pub size: Option<u64>,
    pub stride: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DynRec {
    CullMode(u32),
    FrontFace(i32),
    Topology(i32),
    PrimitiveRestart(bool),
    DepthTest(bool),
    DepthWrite(bool),
    DepthCompare(i32),
    DepthBoundsTest(bool),
    /// Dynamic `[min, max]` depth bounds as `f32::to_bits`.
    DepthBounds([u32; 2]),
    DepthBiasEnable(bool),
    StencilTest(bool),
    StencilOp { faces: u32, fail: i32, pass: i32, depth_fail: i32, compare: i32 },
    StencilCompareMask(u32),
    StencilWriteMask(u32),
    BlendConstants(#[serde(with = "super::fbits::arr4")] [f32; 4]),
    BlendEnable { first: u32, enable: Vec<bool> },
    /// `[src_color, dst_color, color_op, src_alpha, dst_alpha, alpha_op]` each.
    BlendEquation { first: u32, equations: Vec<[i32; 6]> },
    WriteMask { first: u32, masks: Vec<u32> },
    PolygonMode(i32),
    LogicOpEnable(bool),
    /// bindings `[binding, stride, per_instance, divisor]`, attributes `[location, binding, format, offset]`.
    VertexInput { bindings: Vec<[u32; 4]>, attributes: Vec<[i32; 4]> },
    BindVertexBuffers2 { first: u32, buffers: Vec<VBuf> },
    /// `[constant, clamp, slope]` as bits: the bias on, with these.
    DepthBias([u32; 3]),
    /// D3D12 `DepthClipEnable` (`None` = old host state: clip on, clamp off).
    DepthClip(Option<bool>),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ClearRec {
    Color(#[serde(with = "super::fbits::arr4")] [f32; 4]),
    DepthStencil {
        #[serde(with = "super::fbits::opt")]
        depth: Option<f32>,
        stencil: Option<u8>,
    },
}

/// `(image, view, format)` of one attachment.
pub type Att = (u64, u64, i32);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CmdRec {
    Barrier(Vec<BarrierRec>),
    EndRendering,
    BeginTarget {
        color: Vec<Att>,
        depth: Option<Att>,
        extent: [u32; 2],
        #[serde(with = "super::fbits::arr4")]
        clear: [f32; 4],
    },
    ClearTarget { image: u64, format: i32, value: ClearRec },
    BindPipeline { compute: bool, pipeline: u64, layout: u64 },
    PushConstants { layout: u64, stages: u32, offset: u32, constants: Vec<u32> },
    SetDescriptorOffsets { compute: bool, layout: u64, first_set: u32, slots: Vec<u32>, offsets: Vec<u64> },
    BindDescriptorSets { compute: bool, layout: u64, first_set: u32, sets: Vec<u64>, dynamic_offsets: Vec<u32> },
    PushDescriptorBuffer {
        compute: bool, layout: u64, set: u32, binding: u32, buffer: u64, offset: u64, range: u64,
        sampled_set: Option<u64>, storage_set: Option<u64>,
    },
    SetViewport(#[serde(with = "super::fbits::viewports")] Vec<[f32; 6]>),
    /// `[x, y, width, height]`.
    SetScissor(Vec<[i64; 4]>),
    SetStencilReference(u32),
    Dynamic(DynRec),
    BindVertexBuffers { first: u32, buffers: Vec<(u64, u64)> },
    BindIndexBuffer { buffer: u64, offset: u64, index_type: i32, size: u64 },
    Draw { vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32 },
    DrawIndexed { index_count: u32, instance_count: u32, first_index: u32, vertex_offset: i32, first_instance: u32 },
    DrawIndirect { buffer: u64, offset: u64, count: u32, indexed: bool },
    DrawIndirectCount { buffer: u64, offset: u64, count_buffer: u64, count_offset: u64, max_count: u32, indexed: bool },
    DrawMeshTasks { x: u32, y: u32, z: u32 },
    DrawMeshTasksIndirect { buffer: u64, offset: u64, count: u32 },
    DrawMeshTasksIndirectCount { buffer: u64, offset: u64, count_buffer: u64, count_offset: u64, max_count: u32 },
    MultiDraw { draws: Vec<[u32; 2]>, instance_count: u32, first_instance: u32 },
    MultiDrawIndexed { draws: Vec<[i64; 3]>, instance_count: u32, vertex_offset: i32 },
    Dispatch { x: u32, y: u32, z: u32 },
    /// `writes` `None` = unknown; ranges are `[start, length]`. `heap`: also whatever UAV descriptors
    /// name; `args_in_uav` false only when the record lies in no UAV descriptor's memory.
    DispatchHint {
        writes: Option<Vec<[u64; 2]>>,
        args: Option<[u64; 2]>,
        #[serde(default)]
        heap: bool,
        #[serde(default = "yes")]
        args_in_uav: bool,
    },
    DispatchIndirect { buffer: u64, offset: u64 },
    CopyBuffer { src: u64, src_offset: u64, dst: u64, dst_offset: u64, size: u64 },
    CopyBufferToImage { src: u64, src_offset: u64, image: u64, extent: [u32; 2] },
    CopyImage { from: u64, to: u64, extent: [u32; 2] },
    CopyImageRegion {
        from: u64, to: u64, from_format: i32, to_format: i32, from_sub: [u32; 2], to_sub: [u32; 2],
        from_offset: [u32; 2], to_offset: [u32; 2], extent: [u32; 2],
    },
    /// `CopyTextureRegion` into title memory: a rectangle of one subresource
    /// into a buffer (`copy_memory::ImageToBuffer`).
    CopyImageToBuffer {
        image: u64, format: i32, sub: [u32; 2], offset: [u32; 2], extent: [u32; 2],
        buffer: u64, buffer_offset: u64, row_length: u32,
    },
    /// The fullscreen depth-copy pass (`depth_copy::DepthCopy`); `mode` 0 = float, 1 = 16-bit steps, 2 = stencil (by buffer copies).
    CopyDepthFromImage {
        src_image: u64, src_view: u64, src_format: i32, dst_image: u64, dst_view: u64, dst_format: i32,
        src_offset: [u32; 2], dst_offset: [u32; 2], extent: [u32; 2], mode: u32,
    },
    ClearColorImage {
        image: u64,
        layout: i32,
        #[serde(with = "super::fbits::arr4")]
        color: [f32; 4],
    },
    BeginConditional { buffer: u64, offset: u64, inverted: bool },
    EndConditional,
}

impl CmdRec {
    /// The variant's name, for counts and messages.
    pub fn name(&self) -> &'static str {
        match self {
            CmdRec::Barrier(_) => "barrier",
            CmdRec::EndRendering => "end_rendering",
            CmdRec::BeginTarget { .. } => "begin_target",
            CmdRec::ClearTarget { .. } => "clear_target",
            CmdRec::BindPipeline { .. } => "bind_pipeline",
            CmdRec::PushConstants { .. } => "push_constants",
            CmdRec::SetDescriptorOffsets { .. } => "set_descriptor_offsets",
            CmdRec::BindDescriptorSets { .. } => "bind_descriptor_sets",
            CmdRec::PushDescriptorBuffer { .. } => "push_descriptor_buffer",
            CmdRec::SetViewport(_) => "set_viewport",
            CmdRec::SetScissor(_) => "set_scissor",
            CmdRec::SetStencilReference(_) => "set_stencil_reference",
            CmdRec::DispatchHint { .. } => "dispatch_hint",
            CmdRec::Dynamic(_) => "dynamic",
            CmdRec::BindVertexBuffers { .. } => "bind_vertex_buffers",
            CmdRec::BindIndexBuffer { .. } => "bind_index_buffer",
            CmdRec::Draw { .. } => "draw",
            CmdRec::DrawIndexed { .. } => "draw_indexed",
            CmdRec::DrawIndirect { .. } => "draw_indirect",
            CmdRec::DrawIndirectCount { .. } => "draw_indirect_count",
            CmdRec::DrawMeshTasks { .. } => "draw_mesh_tasks",
            CmdRec::DrawMeshTasksIndirect { .. } => "draw_mesh_tasks_indirect",
            CmdRec::DrawMeshTasksIndirectCount { .. } => "draw_mesh_tasks_indirect_count",
            CmdRec::MultiDraw { .. } => "multi_draw",
            CmdRec::MultiDrawIndexed { .. } => "multi_draw_indexed",
            CmdRec::Dispatch { .. } => "dispatch",
            CmdRec::DispatchIndirect { .. } => "dispatch_indirect",
            CmdRec::CopyBuffer { .. } => "copy_buffer",
            CmdRec::CopyBufferToImage { .. } => "copy_buffer_to_image",
            CmdRec::CopyImage { .. } => "copy_image",
            CmdRec::CopyImageRegion { .. } => "copy_image_region",
            CmdRec::CopyImageToBuffer { .. } => "copy_image_to_buffer",
            CmdRec::CopyDepthFromImage { .. } => "copy_depth_from_image",
            CmdRec::ClearColorImage { .. } => "clear_color_image",
            CmdRec::BeginConditional { .. } => "begin_conditional",
            CmdRec::EndConditional => "end_conditional",
        }
    }
}

fn yes() -> bool {
    true
}
