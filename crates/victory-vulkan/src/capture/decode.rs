//! [`CmdRec`] -> `Command`, through a [`Resolve`] that says what each captured
//! handle number is in the replaying process. A handle the resolver does not
//! know is an error naming the command, never a null handle.

use ash::vk::{self, Handle};

use super::cmd::*;
use crate::command::{Barrier, MultiDraw, MultiDrawIndexed};
use crate::dynamic::{BlendEquation, DynamicState, VertexAttribute, VertexBinding, VertexBuffer};
use crate::stream::{ClearValue, Command};

/// Maps captured handle numbers to this process's objects.
pub trait Resolve {
    fn image(&self, raw: u64) -> Option<vk::Image>;
    fn view(&self, raw: u64) -> Option<vk::ImageView>;
    fn buffer(&self, raw: u64) -> Option<vk::Buffer>;
    fn pipeline(&self, raw: u64) -> Option<vk::Pipeline>;
    fn layout(&self, raw: u64) -> Option<vk::PipelineLayout>;
    fn set(&self, raw: u64) -> Option<vk::DescriptorSet>;
}

/// Keeps every number as it is: for tests and for a decode that only checks shape.
pub struct Identity;

impl Resolve for Identity {
    fn image(&self, raw: u64) -> Option<vk::Image> { Some(vk::Image::from_raw(raw)) }
    fn view(&self, raw: u64) -> Option<vk::ImageView> { Some(vk::ImageView::from_raw(raw)) }
    fn buffer(&self, raw: u64) -> Option<vk::Buffer> { Some(vk::Buffer::from_raw(raw)) }
    fn pipeline(&self, raw: u64) -> Option<vk::Pipeline> { Some(vk::Pipeline::from_raw(raw)) }
    fn layout(&self, raw: u64) -> Option<vk::PipelineLayout> { Some(vk::PipelineLayout::from_raw(raw)) }
    fn set(&self, raw: u64) -> Option<vk::DescriptorSet> { Some(vk::DescriptorSet::from_raw(raw)) }
}

/// Which handle kind a command named that the replay does not have.
#[derive(Debug, PartialEq, Eq)]
pub struct Unresolved {
    pub op: &'static str,
    pub kind: &'static str,
    pub raw: u64,
}

impl std::fmt::Display for Unresolved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: no {} for captured handle {:#x}", self.op, self.kind, self.raw)
    }
}

type R<T> = Result<T, Unresolved>;

struct Ctx<'a> {
    r: &'a dyn Resolve,
    op: &'static str,
}

impl Ctx<'_> {
    fn miss<T>(&self, kind: &'static str, raw: u64) -> R<T> {
        Err(Unresolved { op: self.op, kind, raw })
    }
    fn image(&self, raw: u64) -> R<vk::Image> { self.r.image(raw).map_or_else(|| self.miss("image", raw), Ok) }
    fn view(&self, raw: u64) -> R<vk::ImageView> { self.r.view(raw).map_or_else(|| self.miss("view", raw), Ok) }
    fn buffer(&self, raw: u64) -> R<vk::Buffer> { self.r.buffer(raw).map_or_else(|| self.miss("buffer", raw), Ok) }
    fn layout(&self, raw: u64) -> R<vk::PipelineLayout> { self.r.layout(raw).map_or_else(|| self.miss("layout", raw), Ok) }
    fn set(&self, raw: u64) -> R<vk::DescriptorSet> { self.r.set(raw).map_or_else(|| self.miss("descriptor set", raw), Ok) }
    /// A bind of no pipeline (raw 0) stays null: that is what the capture saw.
    fn pipeline(&self, raw: u64) -> R<vk::Pipeline> {
        if raw == 0 {
            return Ok(vk::Pipeline::null());
        }
        self.r.pipeline(raw).map_or_else(|| self.miss("pipeline", raw), Ok)
    }
    fn att(&self, a: &Att) -> R<(vk::Image, vk::ImageView, vk::Format)> {
        Ok((self.image(a.0)?, self.view(a.1)?, vk::Format::from_raw(a.2)))
    }
}

fn bind_point(compute: bool) -> vk::PipelineBindPoint {
    if compute { vk::PipelineBindPoint::COMPUTE } else { vk::PipelineBindPoint::GRAPHICS }
}

fn barrier(c: &Ctx, b: &BarrierRec) -> R<Barrier> {
    Ok(match *b {
        BarrierRec::Image { image, aspect, from, to, src, dst, src_access, dst_access } => Barrier::Image {
            image: c.image(image)?,
            aspect: vk::ImageAspectFlags::from_raw(aspect),
            from: vk::ImageLayout::from_raw(from),
            to: vk::ImageLayout::from_raw(to),
            src: vk::PipelineStageFlags2::from_raw(src),
            dst: vk::PipelineStageFlags2::from_raw(dst),
            src_access: vk::AccessFlags2::from_raw(src_access),
            dst_access: vk::AccessFlags2::from_raw(dst_access),
        },
        BarrierRec::Memory { src_access, dst_access } => Barrier::Memory {
            src_access: vk::AccessFlags2::from_raw(src_access),
            dst_access: vk::AccessFlags2::from_raw(dst_access),
        },
        BarrierRec::Scoped { src_stage, dst_stage, src_access, dst_access } => Barrier::MemoryScoped {
            src_stage: vk::PipelineStageFlags2::from_raw(src_stage),
            dst_stage: vk::PipelineStageFlags2::from_raw(dst_stage),
            src_access: vk::AccessFlags2::from_raw(src_access),
            dst_access: vk::AccessFlags2::from_raw(dst_access),
        },
    })
}

fn dynamic(c: &Ctx, d: &DynRec) -> R<DynamicState> {
    Ok(match d {
        DynRec::CullMode(v) => DynamicState::CullMode(vk::CullModeFlags::from_raw(*v)),
        DynRec::FrontFace(v) => DynamicState::FrontFace(vk::FrontFace::from_raw(*v)),
        DynRec::Topology(v) => DynamicState::PrimitiveTopology(vk::PrimitiveTopology::from_raw(*v)),
        DynRec::PrimitiveRestart(v) => DynamicState::PrimitiveRestart(*v),
        DynRec::DepthTest(v) => DynamicState::DepthTest(*v),
        DynRec::DepthWrite(v) => DynamicState::DepthWrite(*v),
        // `VICTORY_REPLAY_DEPTH_EQUAL=always`: an EQUAL depth test passes every
        // fragment (the tiled-lighting draws test a material id stored as depth).
        DynRec::DepthCompare(v) if *v == vk::CompareOp::EQUAL.as_raw() && equal_always() => DynamicState::DepthCompare(vk::CompareOp::ALWAYS),
        DynRec::DepthCompare(v) => DynamicState::DepthCompare(vk::CompareOp::from_raw(*v)),
        DynRec::DepthBoundsTest(v) => DynamicState::DepthBoundsTest(*v),
        DynRec::DepthBounds([min, max]) => DynamicState::DepthBounds {
            min: f32::from_bits(*min),
            max: f32::from_bits(*max),
        },
        DynRec::DepthBiasEnable(v) => DynamicState::DepthBiasEnable(*v),
        DynRec::DepthBias(bits) => {
            let [constant, clamp, slope] = bits.map(f32::from_bits);
            DynamicState::DepthBias { constant, clamp, slope }
        }
        DynRec::DepthClip(v) => DynamicState::DepthClip(*v),
        DynRec::StencilTest(v) => DynamicState::StencilTest(*v),
        DynRec::StencilOp { faces, fail, pass, depth_fail, compare } => DynamicState::StencilOp {
            faces: vk::StencilFaceFlags::from_raw(*faces),
            fail: vk::StencilOp::from_raw(*fail),
            pass: vk::StencilOp::from_raw(*pass),
            depth_fail: vk::StencilOp::from_raw(*depth_fail),
            compare: vk::CompareOp::from_raw(*compare),
        },
        DynRec::StencilCompareMask(v) => DynamicState::StencilCompareMask(*v),
        DynRec::StencilWriteMask(v) => DynamicState::StencilWriteMask(*v),
        DynRec::BlendConstants(v) => DynamicState::BlendConstants(*v),
        DynRec::BlendEnable { first, enable } => {
            DynamicState::ColorBlendEnable { first: *first, enable: enable.clone() }
        }
        DynRec::BlendEquation { first, equations } => DynamicState::ColorBlendEquation {
            first: *first,
            equations: equations
                .iter()
                .map(|e| BlendEquation {
                    src_color: vk::BlendFactor::from_raw(e[0]),
                    dst_color: vk::BlendFactor::from_raw(e[1]),
                    color_op: vk::BlendOp::from_raw(e[2]),
                    src_alpha: vk::BlendFactor::from_raw(e[3]),
                    dst_alpha: vk::BlendFactor::from_raw(e[4]),
                    alpha_op: vk::BlendOp::from_raw(e[5]),
                })
                .collect(),
        },
        DynRec::WriteMask { first, masks } => DynamicState::ColorWriteMask {
            first: *first,
            masks: masks.iter().map(|m| vk::ColorComponentFlags::from_raw(*m)).collect(),
        },
        DynRec::PolygonMode(v) => DynamicState::PolygonMode(vk::PolygonMode::from_raw(*v)),
        DynRec::LogicOpEnable(v) => DynamicState::LogicOpEnable(*v),
        DynRec::VertexInput { bindings, attributes } => DynamicState::VertexInput {
            bindings: bindings
                .iter()
                .map(|b| VertexBinding { binding: b[0], stride: b[1], per_instance: b[2] != 0, divisor: b[3] })
                .collect(),
            attributes: attributes
                .iter()
                .map(|a| VertexAttribute {
                    location: a[0] as u32,
                    binding: a[1] as u32,
                    format: vk::Format::from_raw(a[2]),
                    offset: a[3] as u32,
                })
                .collect(),
        },
        DynRec::BindVertexBuffers2 { first, buffers } => DynamicState::BindVertexBuffers2 {
            first: *first,
            buffers: buffers
                .iter()
                .map(|b| {
                    Ok(VertexBuffer { buffer: c.buffer(b.buffer)?, offset: b.offset, size: b.size, stride: b.stride })
                })
                .collect::<R<_>>()?,
        },
    })
}

/// The command a record stands for, with its handles resolved.
pub fn decode(rec: &CmdRec, r: &dyn Resolve) -> R<Command> {
    let c = &Ctx { r, op: rec.name() };
    let ext = |e: &[u32; 2]| vk::Extent2D { width: e[0], height: e[1] };
    Ok(match rec {
        CmdRec::Barrier(b) => Command::Barrier(b.iter().map(|b| barrier(c, b)).collect::<R<_>>()?),
        CmdRec::EndRendering => Command::EndRendering,
        CmdRec::BeginTarget { color, depth, extent, clear } => Command::BeginTarget {
            color: color.iter().map(|a| c.att(a)).collect::<R<_>>()?,
            depth: depth.as_ref().map(|a| c.att(a)).transpose()?,
            extent: ext(extent),
            clear: *clear,
        },
        CmdRec::ClearTarget { image, format, value } => Command::ClearTarget {
            image: c.image(*image)?,
            format: vk::Format::from_raw(*format),
            value: match value {
                ClearRec::Color(v) => ClearValue::Color(*v),
                ClearRec::DepthStencil { depth, stencil } => {
                    ClearValue::DepthStencil { depth: *depth, stencil: *stencil }
                }
            },
            area: None, // a capture keeps whole-image clears (rectangles and sub-views are not recorded in it)
        },
        CmdRec::BindPipeline { compute, pipeline, layout } => Command::BindPipeline {
            point: bind_point(*compute),
            pipeline: c.pipeline(*pipeline)?,
            layout: if *layout == 0 { vk::PipelineLayout::null() } else { c.layout(*layout)? },
        },
        CmdRec::PushConstants { layout, stages, offset, constants } => Command::PushConstants {
            layout: c.layout(*layout)?,
            stages: vk::ShaderStageFlags::from_raw(*stages),
            offset: *offset,
            constants: constants.clone(),
        },
        CmdRec::SetDescriptorOffsets { compute, layout, first_set, slots, offsets } => {
            Command::SetDescriptorOffsets {
                point: bind_point(*compute),
                layout: c.layout(*layout)?,
                first_set: *first_set,
                slots: slots.clone(),
                offsets: offsets.clone(),
            }
        }
        CmdRec::BindDescriptorSets { compute, layout, first_set, sets, dynamic_offsets } => {
            Command::BindDescriptorSets {
                point: bind_point(*compute),
                layout: c.layout(*layout)?,
                first_set: *first_set,
                sets: sets.iter().map(|s| c.set(*s)).collect::<R<_>>()?,
                dynamic_offsets: dynamic_offsets.clone(),
            }
        }
        CmdRec::PushDescriptorBuffer {
            compute, layout, set, binding, buffer, offset, range, sampled_set, storage_set,
        } => Command::PushDescriptorBuffer {
            point: bind_point(*compute),
            layout: c.layout(*layout)?,
            set: *set,
            binding: *binding,
            buffer: c.buffer(*buffer)?,
            offset: *offset,
            range: *range,
            sampled_set: sampled_set.map(|s| c.set(s)).transpose()?,
            storage_set: storage_set.map(|s| c.set(s)).transpose()?,
        },
        CmdRec::SetViewport(v) => Command::SetViewport(
            v.iter()
                .map(|v| vk::Viewport { x: v[0], y: v[1], width: v[2], height: v[3], min_depth: v[4], max_depth: v[5] })
                .collect(),
        ),
        CmdRec::SetScissor(v) => Command::SetScissor(
            v.iter()
                .map(|r| vk::Rect2D {
                    offset: vk::Offset2D { x: r[0] as i32, y: r[1] as i32 },
                    extent: vk::Extent2D { width: r[2] as u32, height: r[3] as u32 },
                })
                .collect(),
        ),
        CmdRec::SetStencilReference(v) => Command::SetStencilReference(*v),
        CmdRec::Dynamic(d) => Command::Dynamic(dynamic(c, d)?),
        CmdRec::BindVertexBuffers { first, buffers } => Command::BindVertexBuffers {
            first: *first,
            buffers: buffers
                .iter()
                .map(|(b, o)| Ok((c.buffer(*b)?, *o)))
                .collect::<R<Vec<_>>>()?
                .into(),
        },
        CmdRec::BindIndexBuffer { buffer, offset, index_type, size } => Command::BindIndexBuffer {
            buffer: c.buffer(*buffer)?,
            offset: *offset,
            index_type: vk::IndexType::from_raw(*index_type),
            size: *size,
        },
        CmdRec::Draw { vertex_count, instance_count, first_vertex, first_instance } => Command::Draw {
            vertex_count: *vertex_count,
            instance_count: *instance_count,
            first_vertex: *first_vertex,
            first_instance: *first_instance,
        },
        CmdRec::DrawIndexed { index_count, instance_count, first_index, vertex_offset, first_instance } => {
            Command::DrawIndexed {
                index_count: *index_count,
                instance_count: *instance_count,
                first_index: *first_index,
                vertex_offset: *vertex_offset,
                first_instance: *first_instance,
            }
        }
        CmdRec::DrawIndirect { buffer, offset, count, indexed } => {
            let (buffer, offset, count) = (c.buffer(*buffer)?, *offset, *count);
            if *indexed {
                Command::DrawIndexedIndirect { buffer, offset, count }
            } else {
                Command::DrawIndirect { buffer, offset, count }
            }
        }
        CmdRec::DrawIndirectCount { buffer, offset, count_buffer, count_offset, max_count, indexed } => {
            let (buffer, count_buffer) = (c.buffer(*buffer)?, c.buffer(*count_buffer)?);
            let (offset, count_offset, max_count) = (*offset, *count_offset, *max_count);
            if *indexed {
                Command::DrawIndexedIndirectCount { buffer, offset, count_buffer, count_offset, max_count }
            } else {
                Command::DrawIndirectCount { buffer, offset, count_buffer, count_offset, max_count }
            }
        }
        CmdRec::DrawMeshTasks { x, y, z } => Command::DrawMeshTasks { x: *x, y: *y, z: *z },
        CmdRec::DrawMeshTasksIndirect { buffer, offset, count } => {
            Command::DrawMeshTasksIndirect { buffer: c.buffer(*buffer)?, offset: *offset, count: *count }
        }
        CmdRec::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, max_count } => {
            Command::DrawMeshTasksIndirectCount {
                buffer: c.buffer(*buffer)?,
                offset: *offset,
                count_buffer: c.buffer(*count_buffer)?,
                count_offset: *count_offset,
                max_count: *max_count,
            }
        }
        CmdRec::MultiDraw { draws, instance_count, first_instance } => Command::MultiDraw {
            draws: draws.iter().map(|d| MultiDraw { first_vertex: d[0], vertex_count: d[1] }).collect(),
            instance_count: *instance_count,
            first_instance: *first_instance,
        },
        CmdRec::MultiDrawIndexed { draws, instance_count, vertex_offset } => Command::MultiDrawIndexed {
            draws: draws
                .iter()
                .map(|d| MultiDrawIndexed { first_index: d[0] as u32, index_count: d[1] as u32, vertex_offset: d[2] as i32 })
                .collect(),
            instance_count: *instance_count,
            vertex_offset: *vertex_offset,
        },
        CmdRec::Dispatch { x, y, z } => Command::Dispatch { x: *x, y: *y, z: *z },
        CmdRec::DispatchHint { writes, args, heap, args_in_uav } => Command::DispatchHint(crate::indirect_clamp::precise::DispatchHint {
            writes: match writes {
                None => crate::indirect_clamp::precise::WriteSet::Unknown,
                Some(r) if *heap => crate::indirect_clamp::precise::WriteSet::Heap(r.iter().map(|&[a, b]| (a, b)).collect()),
                Some(r) => crate::indirect_clamp::precise::WriteSet::Known(r.iter().map(|&[a, b]| (a, b)).collect()),
            },
            args: args.map(|[a, b]| (a, b)),
            access: None, args_in_uav: *args_in_uav,
        }),
        CmdRec::DispatchIndirect { buffer, offset } => {
            Command::DispatchIndirect { buffer: c.buffer(*buffer)?, offset: *offset }
        }
        CmdRec::CopyBuffer { src, src_offset, dst, dst_offset, size } => Command::CopyBuffer {
            src: c.buffer(*src)?,
            src_offset: *src_offset,
            dst: c.buffer(*dst)?,
            dst_offset: *dst_offset,
            size: *size,
        },
        CmdRec::CopyBufferToImage { src, src_offset, image, extent } => Command::CopyBufferToImage {
            src: c.buffer(*src)?,
            src_offset: *src_offset,
            image: c.image(*image)?,
            extent: ext(extent),
        },
        CmdRec::CopyImage { from, to, extent } => {
            Command::CopyImage { from: c.image(*from)?, to: c.image(*to)?, extent: ext(extent) }
        }
        CmdRec::CopyImageRegion {
            from, to, from_format, to_format, from_sub, to_sub, from_offset, to_offset, extent,
        } => Command::CopyImageRegion(crate::copy_region::ImageRegion {
            from: c.image(*from)?,
            to: c.image(*to)?,
            from_format: vk::Format::from_raw(*from_format),
            to_format: vk::Format::from_raw(*to_format),
            from_sub: (from_sub[0], from_sub[1]),
            to_sub: (to_sub[0], to_sub[1]),
            from_offset: (from_offset[0], from_offset[1]),
            to_offset: (to_offset[0], to_offset[1]),
            extent: (extent[0], extent[1]),
        }),
        CmdRec::CopyImageToBuffer { image, format, sub, offset, extent, buffer, buffer_offset, row_length } => {
            Command::CopyImageToBuffer(
                crate::copy_memory::ImageToBuffer::rect(c.image(*image)?, vk::Format::from_raw(*format), (extent[0], extent[1]), c.buffer(*buffer)?, *buffer_offset)
                    .sub(sub[0], sub[1])
                    .at(offset[0], offset[1])
                    .row_length(*row_length),
            )
        }
        CmdRec::CopyDepthFromImage {
            src_image, src_view, src_format, dst_image, dst_view, dst_format, src_offset, dst_offset, extent, mode,
        } => Command::CopyDepthFromImage(crate::depth_copy::DepthCopy {
            src_image: c.image(*src_image)?,
            src_view: c.view(*src_view)?,
            src_format: vk::Format::from_raw(*src_format),
            dst_image: c.image(*dst_image)?,
            dst_view: c.view(*dst_view)?,
            dst_format: vk::Format::from_raw(*dst_format),
            src_offset: (src_offset[0], src_offset[1]),
            dst_offset: (dst_offset[0], dst_offset[1]),
            extent: (extent[0], extent[1]),
            mode: match *mode {
                1 => crate::depth_copy::DepthCopyMode::Steps16,
                2 => crate::depth_copy::DepthCopyMode::Stencil8,
                _ => crate::depth_copy::DepthCopyMode::Float,
            },
        }),
        CmdRec::ClearColorImage { image, layout, color } => Command::ClearColorImage {
            image: c.image(*image)?,
            layout: vk::ImageLayout::from_raw(*layout),
            color: *color,
        },
        CmdRec::BeginConditional { buffer, offset, inverted } => {
            Command::BeginConditional { buffer: c.buffer(*buffer)?, offset: *offset, inverted: *inverted }
        }
        CmdRec::EndConditional => Command::EndConditional,
    })
}

/// Every handle a set of commands names, found by decoding them.
#[derive(Default)]
pub struct Refs {
    pub images: std::cell::RefCell<std::collections::BTreeSet<u64>>,
    pub views: std::cell::RefCell<std::collections::BTreeSet<u64>>,
    pub buffers: std::cell::RefCell<std::collections::BTreeSet<u64>>,
    pub pipelines: std::cell::RefCell<std::collections::BTreeSet<u64>>,
}

impl Resolve for Refs {
    fn image(&self, raw: u64) -> Option<vk::Image> { self.images.borrow_mut().insert(raw); Some(vk::Image::from_raw(raw)) }
    fn view(&self, raw: u64) -> Option<vk::ImageView> { self.views.borrow_mut().insert(raw); Some(vk::ImageView::from_raw(raw)) }
    fn buffer(&self, raw: u64) -> Option<vk::Buffer> { self.buffers.borrow_mut().insert(raw); Some(vk::Buffer::from_raw(raw)) }
    fn pipeline(&self, raw: u64) -> Option<vk::Pipeline> { self.pipelines.borrow_mut().insert(raw); Some(vk::Pipeline::from_raw(raw)) }
    fn layout(&self, raw: u64) -> Option<vk::PipelineLayout> { Some(vk::PipelineLayout::from_raw(raw)) }
    fn set(&self, raw: u64) -> Option<vk::DescriptorSet> { Some(vk::DescriptorSet::from_raw(raw)) }
}

impl Refs {
    /// Notes the handles of `recs`.
    pub fn note<'a>(&self, recs: impl IntoIterator<Item = &'a CmdRec>) {
        for rec in recs {
            // Identity-like resolution never fails, so decode only walks the handles.
            let _ = decode(rec, self);
        }
    }
}

/// A handle map in raw numbers, for a caller that has no `ash`.
pub trait RawMap {
    fn image(&self, raw: u64) -> Option<u64>;
    fn view(&self, raw: u64) -> Option<u64>;
    fn buffer(&self, raw: u64) -> Option<u64>;
    fn pipeline(&self, raw: u64) -> Option<u64>;
    fn layout(&self, raw: u64) -> Option<u64>;
    fn set(&self, raw: u64) -> Option<u64>;
}

struct Raw<'a>(&'a dyn RawMap);

impl Resolve for Raw<'_> {
    fn image(&self, raw: u64) -> Option<vk::Image> { self.0.image(raw).map(vk::Image::from_raw) }
    fn view(&self, raw: u64) -> Option<vk::ImageView> { self.0.view(raw).map(vk::ImageView::from_raw) }
    fn buffer(&self, raw: u64) -> Option<vk::Buffer> { self.0.buffer(raw).map(vk::Buffer::from_raw) }
    fn pipeline(&self, raw: u64) -> Option<vk::Pipeline> { self.0.pipeline(raw).map(vk::Pipeline::from_raw) }
    fn layout(&self, raw: u64) -> Option<vk::PipelineLayout> { self.0.layout(raw).map(vk::PipelineLayout::from_raw) }
    fn set(&self, raw: u64) -> Option<vk::DescriptorSet> { self.0.set(raw).map(vk::DescriptorSet::from_raw) }
}

/// One submission's records as a stream, through `map`.
pub fn stream_of(recs: &[CmdRec], map: &dyn RawMap) -> Result<crate::stream::Stream, Unresolved> {
    let r = Raw(map);
    let commands = recs.iter().map(|c| decode(c, &r)).collect::<Result<Vec<_>, _>>()?;
    Ok(crate::stream::Stream::from_commands(with_bias_off(recs, commands)))
}

/// A capture of before 2026-12-26/27 says nothing of the depth bias, depth clip, or depth bounds, which the pipelines
/// a replay makes leave to the stream: each of its passes starts with the bias off, clip on / clamp off, and depth
/// bounds off / `0..1`, as it ran.
fn with_bias_off(recs: &[CmdRec], commands: Vec<Command>) -> Vec<Command> {
    let need_bias = !recs.iter().any(|c| matches!(c, CmdRec::Dynamic(DynRec::DepthBiasEnable(_) | DynRec::DepthBias(_))));
    let need_clip = !recs.iter().any(|c| matches!(c, CmdRec::Dynamic(DynRec::DepthClip(_))));
    let need_bounds_test = !recs.iter().any(|c| matches!(c, CmdRec::Dynamic(DynRec::DepthBoundsTest(_))));
    let need_bounds = !recs.iter().any(|c| matches!(c, CmdRec::Dynamic(DynRec::DepthBounds(_))));
    if !need_bias && !need_clip && !need_bounds_test && !need_bounds {
        return commands;
    }
    let mut out = Vec::with_capacity(commands.len() + 32);
    for c in commands {
        let opens = matches!(c, Command::BeginTarget { .. });
        out.push(c);
        if opens {
            if need_bias {
                out.push(Command::Dynamic(DynamicState::DepthBiasEnable(false)));
            }
            if need_clip {
                out.push(Command::Dynamic(DynamicState::DepthClip(None)));
            }
            if need_bounds_test {
                out.push(Command::Dynamic(DynamicState::DepthBoundsTest(false)));
            }
            if need_bounds {
                out.push(Command::Dynamic(DynamicState::DepthBounds { min: 0.0, max: 1.0 }));
            }
        }
    }
    out
}

/// [`stream_of`], but a copy that names a handle the capture does not hold is left out
/// (returned) instead of failing the stream: what `--allow-incomplete` replays.
pub fn stream_of_lossy(recs: &[CmdRec], map: &dyn RawMap) -> Result<(crate::stream::Stream, Vec<Unresolved>), Unresolved> {
    let r = Raw(map);
    let (mut commands, mut dropped) = (Vec::with_capacity(recs.len()), Vec::new());
    for c in recs {
        match decode(c, &r) {
            Ok(cmd) => commands.push(cmd),
            Err(e) if e.op.starts_with("copy_") => dropped.push(e),
            Err(e) => return Err(e),
        }
    }
    Ok((crate::stream::Stream::from_commands(with_bias_off(recs, commands)), dropped))
}

/// `VICTORY_REPLAY_DEPTH_EQUAL=always` (replay probe).
fn equal_always() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REPLAY_DEPTH_EQUAL").is_some_and(|v| v == "always"))
}
