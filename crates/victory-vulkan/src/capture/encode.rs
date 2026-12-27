//! `Command` -> [`CmdRec`]. A command with no record form is an
//! [`Unsupported`], which the capture writer counts and marks the capture
//! incomplete for: it is never skipped quietly.

use ash::vk::{self, Handle};

use super::cmd::*;
use crate::command::Barrier;
use crate::dynamic::DynamicState;
use crate::stream::{Command, ClearValue};

/// A command the capture cannot hold, by name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unsupported(pub &'static str);

fn point(p: vk::PipelineBindPoint) -> bool {
    p == vk::PipelineBindPoint::COMPUTE
}

fn barrier(b: &Barrier) -> BarrierRec {
    match *b {
        Barrier::Image { image, aspect, from, to, src, dst, src_access, dst_access } => BarrierRec::Image {
            image: image.as_raw(),
            aspect: aspect.as_raw(),
            from: from.as_raw(),
            to: to.as_raw(),
            src: src.as_raw(),
            dst: dst.as_raw(),
            src_access: src_access.as_raw(),
            dst_access: dst_access.as_raw(),
        },
        Barrier::Memory { src_access, dst_access } => {
            BarrierRec::Memory { src_access: src_access.as_raw(), dst_access: dst_access.as_raw() }
        }
        Barrier::MemoryScoped { src_stage, dst_stage, src_access, dst_access } => BarrierRec::Scoped {
            src_stage: src_stage.as_raw(),
            dst_stage: dst_stage.as_raw(),
            src_access: src_access.as_raw(),
            dst_access: dst_access.as_raw(),
        },
    }
}

fn dynamic(d: &DynamicState) -> DynRec {
    match d {
        DynamicState::CullMode(v) => DynRec::CullMode(v.as_raw()),
        DynamicState::FrontFace(v) => DynRec::FrontFace(v.as_raw()),
        DynamicState::PrimitiveTopology(v) => DynRec::Topology(v.as_raw()),
        DynamicState::PrimitiveRestart(v) => DynRec::PrimitiveRestart(*v),
        DynamicState::DepthTest(v) => DynRec::DepthTest(*v),
        DynamicState::DepthWrite(v) => DynRec::DepthWrite(*v),
        DynamicState::DepthCompare(v) => DynRec::DepthCompare(v.as_raw()),
        DynamicState::DepthBoundsTest(v) => DynRec::DepthBoundsTest(*v),
        DynamicState::DepthBounds { min, max } => DynRec::DepthBounds([min.to_bits(), max.to_bits()]),
        DynamicState::DepthBiasEnable(v) => DynRec::DepthBiasEnable(*v),
        DynamicState::DepthBias { constant, clamp, slope } => {
            DynRec::DepthBias([*constant, *clamp, *slope].map(f32::to_bits))
        }
        DynamicState::DepthClip(v) => DynRec::DepthClip(*v),
        DynamicState::StencilTest(v) => DynRec::StencilTest(*v),
        DynamicState::StencilOp { faces, fail, pass, depth_fail, compare } => DynRec::StencilOp {
            faces: faces.as_raw(),
            fail: fail.as_raw(),
            pass: pass.as_raw(),
            depth_fail: depth_fail.as_raw(),
            compare: compare.as_raw(),
        },
        DynamicState::StencilCompareMask(v) => DynRec::StencilCompareMask(*v),
        DynamicState::StencilWriteMask(v) => DynRec::StencilWriteMask(*v),
        DynamicState::BlendConstants(v) => DynRec::BlendConstants(*v),
        DynamicState::ColorBlendEnable { first, enable } => {
            DynRec::BlendEnable { first: *first, enable: enable.clone() }
        }
        DynamicState::ColorBlendEquation { first, equations } => DynRec::BlendEquation {
            first: *first,
            equations: equations
                .iter()
                .map(|e| {
                    [
                        e.src_color.as_raw(),
                        e.dst_color.as_raw(),
                        e.color_op.as_raw(),
                        e.src_alpha.as_raw(),
                        e.dst_alpha.as_raw(),
                        e.alpha_op.as_raw(),
                    ]
                })
                .collect(),
        },
        DynamicState::ColorWriteMask { first, masks } => {
            DynRec::WriteMask { first: *first, masks: masks.iter().map(|m| m.as_raw()).collect() }
        }
        DynamicState::PolygonMode(v) => DynRec::PolygonMode(v.as_raw()),
        DynamicState::LogicOpEnable(v) => DynRec::LogicOpEnable(*v),
        DynamicState::VertexInput { bindings, attributes } => DynRec::VertexInput {
            bindings: bindings
                .iter()
                .map(|b| [b.binding, b.stride, u32::from(b.per_instance), b.divisor])
                .collect(),
            attributes: attributes
                .iter()
                .map(|a| [a.location as i32, a.binding as i32, a.format.as_raw(), a.offset as i32])
                .collect(),
        },
        DynamicState::BindVertexBuffers2 { first, buffers } => DynRec::BindVertexBuffers2 {
            first: *first,
            buffers: buffers
                .iter()
                .map(|b| VBuf { buffer: b.buffer.as_raw(), offset: b.offset, size: b.size, stride: b.stride })
                .collect(),
        },
    }
}

fn att(a: &(vk::Image, vk::ImageView, vk::Format)) -> Att {
    (a.0.as_raw(), a.1.as_raw(), a.2.as_raw())
}

/// The record form of one command.
pub fn encode(c: &Command) -> Result<CmdRec, Unsupported> {
    Ok(match c {
        Command::Barrier(b) => CmdRec::Barrier(b.iter().map(barrier).collect()),
        Command::EndRendering => CmdRec::EndRendering,
        Command::BeginTarget { color, depth, extent, clear } => CmdRec::BeginTarget {
            color: color.iter().map(att).collect(),
            depth: depth.as_ref().map(att),
            extent: [extent.width, extent.height],
            clear: *clear,
        },
        Command::ClearTarget { image, format, value, .. } => CmdRec::ClearTarget {
            image: image.as_raw(),
            format: format.as_raw(),
            value: match *value {
                ClearValue::Color(c) => ClearRec::Color(c),
                ClearValue::DepthStencil { depth, stencil } => ClearRec::DepthStencil { depth, stencil },
            },
        },
        Command::BindPipeline { point: p, pipeline, layout } => CmdRec::BindPipeline {
            compute: point(*p),
            pipeline: pipeline.as_raw(),
            layout: layout.as_raw(),
        },
        Command::PushConstants { layout, stages, offset, constants } => CmdRec::PushConstants {
            layout: layout.as_raw(),
            stages: stages.as_raw(),
            offset: *offset,
            constants: constants.clone(),
        },
        Command::SetDescriptorOffsets { point: p, layout, first_set, slots, offsets } => {
            CmdRec::SetDescriptorOffsets {
                compute: point(*p),
                layout: layout.as_raw(),
                first_set: *first_set,
                slots: slots.clone(),
                offsets: offsets.clone(),
            }
        }
        Command::BindDescriptorSets { point: p, layout, first_set, sets, dynamic_offsets } => {
            CmdRec::BindDescriptorSets {
                compute: point(*p),
                layout: layout.as_raw(),
                first_set: *first_set,
                sets: sets.iter().map(|s| s.as_raw()).collect(),
                dynamic_offsets: dynamic_offsets.clone(),
            }
        }
        Command::PushDescriptorBuffer {
            point: p, layout, set, binding, buffer, offset, range, sampled_set, storage_set,
        } => CmdRec::PushDescriptorBuffer {
            compute: point(*p),
            layout: layout.as_raw(),
            set: *set,
            binding: *binding,
            buffer: buffer.as_raw(),
            offset: *offset,
            range: *range,
            sampled_set: sampled_set.map(|s| s.as_raw()),
            storage_set: storage_set.map(|s| s.as_raw()),
        },
        Command::SetViewport(v) => CmdRec::SetViewport(
            v.iter().map(|v| [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth]).collect(),
        ),
        Command::SetScissor(v) => CmdRec::SetScissor(
            v.iter()
                .map(|r| [r.offset.x as i64, r.offset.y as i64, r.extent.width as i64, r.extent.height as i64])
                .collect(),
        ),
        Command::SetStencilReference(v) => CmdRec::SetStencilReference(*v),
        Command::Dynamic(d) => CmdRec::Dynamic(dynamic(d)),
        Command::BindVertexBuffers { first, buffers } => CmdRec::BindVertexBuffers {
            first: *first,
            buffers: buffers.iter().map(|(b, o)| (b.as_raw(), *o)).collect(),
        },
        Command::BindIndexBuffer { buffer, offset, index_type, size } => CmdRec::BindIndexBuffer {
            buffer: buffer.as_raw(),
            offset: *offset,
            index_type: index_type.as_raw(),
            size: *size,
        },
        Command::Draw { vertex_count, instance_count, first_vertex, first_instance } => CmdRec::Draw {
            vertex_count: *vertex_count,
            instance_count: *instance_count,
            first_vertex: *first_vertex,
            first_instance: *first_instance,
        },
        Command::DrawIndexed { index_count, instance_count, first_index, vertex_offset, first_instance } => {
            CmdRec::DrawIndexed {
                index_count: *index_count,
                instance_count: *instance_count,
                first_index: *first_index,
                vertex_offset: *vertex_offset,
                first_instance: *first_instance,
            }
        }
        Command::DrawIndirect { buffer, offset, count } => {
            CmdRec::DrawIndirect { buffer: buffer.as_raw(), offset: *offset, count: *count, indexed: false }
        }
        Command::DrawIndexedIndirect { buffer, offset, count } => {
            CmdRec::DrawIndirect { buffer: buffer.as_raw(), offset: *offset, count: *count, indexed: true }
        }
        Command::DrawIndirectCount { buffer, offset, count_buffer, count_offset, max_count } => {
            CmdRec::DrawIndirectCount {
                buffer: buffer.as_raw(),
                offset: *offset,
                count_buffer: count_buffer.as_raw(),
                count_offset: *count_offset,
                max_count: *max_count,
                indexed: false,
            }
        }
        Command::DrawIndexedIndirectCount { buffer, offset, count_buffer, count_offset, max_count } => {
            CmdRec::DrawIndirectCount {
                buffer: buffer.as_raw(),
                offset: *offset,
                count_buffer: count_buffer.as_raw(),
                count_offset: *count_offset,
                max_count: *max_count,
                indexed: true,
            }
        }
        Command::DrawMeshTasks { x, y, z } => CmdRec::DrawMeshTasks { x: *x, y: *y, z: *z },
        Command::DrawMeshTasksIndirect { buffer, offset, count } => {
            CmdRec::DrawMeshTasksIndirect { buffer: buffer.as_raw(), offset: *offset, count: *count }
        }
        Command::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, max_count } => {
            CmdRec::DrawMeshTasksIndirectCount {
                buffer: buffer.as_raw(),
                offset: *offset,
                count_buffer: count_buffer.as_raw(),
                count_offset: *count_offset,
                max_count: *max_count,
            }
        }
        Command::MultiDraw { draws, instance_count, first_instance } => CmdRec::MultiDraw {
            draws: draws.iter().map(|d| [d.first_vertex, d.vertex_count]).collect(),
            instance_count: *instance_count,
            first_instance: *first_instance,
        },
        Command::MultiDrawIndexed { draws, instance_count, vertex_offset } => CmdRec::MultiDrawIndexed {
            draws: draws
                .iter()
                .map(|d| [d.first_index as i64, d.index_count as i64, d.vertex_offset as i64])
                .collect(),
            instance_count: *instance_count,
            vertex_offset: *vertex_offset,
        },
        Command::Dispatch { x, y, z } => CmdRec::Dispatch { x: *x, y: *y, z: *z },
        Command::DispatchHint(h) => CmdRec::DispatchHint {
            writes: match &h.writes {
                crate::indirect_clamp::precise::WriteSet::Unknown => None,
                crate::indirect_clamp::precise::WriteSet::Known(r)
                | crate::indirect_clamp::precise::WriteSet::Deep(r)
                | crate::indirect_clamp::precise::WriteSet::Heap(r) => Some(r.iter().map(|&(a, b)| [a, b]).collect()),
            },
            args: h.args.map(|(a, b)| [a, b]),
            heap: matches!(h.writes, crate::indirect_clamp::precise::WriteSet::Heap(_)),
            args_in_uav: h.args_in_uav,
        },
        Command::DispatchIndirect { buffer, offset } => {
            CmdRec::DispatchIndirect { buffer: buffer.as_raw(), offset: *offset }
        }
        Command::CopyBuffer { src, src_offset, dst, dst_offset, size } => CmdRec::CopyBuffer {
            src: src.as_raw(),
            src_offset: *src_offset,
            dst: dst.as_raw(),
            dst_offset: *dst_offset,
            size: *size,
        },
        Command::CopyBufferToImage { src, src_offset, image, extent } => CmdRec::CopyBufferToImage {
            src: src.as_raw(),
            src_offset: *src_offset,
            image: image.as_raw(),
            extent: [extent.width, extent.height],
        },
        Command::CopyImage { from, to, extent } => CmdRec::CopyImage {
            from: from.as_raw(),
            to: to.as_raw(),
            extent: [extent.width, extent.height],
        },
        Command::CopyImageRegion(r) => CmdRec::CopyImageRegion {
            from: r.from.as_raw(),
            to: r.to.as_raw(),
            from_format: r.from_format.as_raw(),
            to_format: r.to_format.as_raw(),
            from_sub: [r.from_sub.0, r.from_sub.1],
            to_sub: [r.to_sub.0, r.to_sub.1],
            from_offset: [r.from_offset.0, r.from_offset.1],
            to_offset: [r.to_offset.0, r.to_offset.1],
            extent: [r.extent.0, r.extent.1],
        },
        Command::CopyImageToBuffer(r) => CmdRec::CopyImageToBuffer {
            image: r.image.as_raw(),
            format: r.format.as_raw(),
            sub: [r.sub.0, r.sub.1],
            offset: [r.offset.0, r.offset.1],
            extent: [r.extent.0, r.extent.1],
            buffer: r.buffer.as_raw(),
            buffer_offset: r.buffer_offset,
            row_length: r.row_length,
        },
        Command::CopyDepthFromImage(r) => CmdRec::CopyDepthFromImage {
            src_image: r.src_image.as_raw(),
            src_view: r.src_view.as_raw(),
            src_format: r.src_format.as_raw(),
            dst_image: r.dst_image.as_raw(),
            dst_view: r.dst_view.as_raw(),
            dst_format: r.dst_format.as_raw(),
            src_offset: [r.src_offset.0, r.src_offset.1],
            dst_offset: [r.dst_offset.0, r.dst_offset.1],
            extent: [r.extent.0, r.extent.1],
            mode: match r.mode {
                crate::depth_copy::DepthCopyMode::Float => 0,
                crate::depth_copy::DepthCopyMode::Steps16 => 1,
                crate::depth_copy::DepthCopyMode::Stencil8 => 2,
            },
        },
        Command::ClearColorImage { image, layout, color } => {
            CmdRec::ClearColorImage { image: image.as_raw(), layout: layout.as_raw(), color: *color }
        }
        Command::BeginConditional { buffer, offset, inverted } => {
            CmdRec::BeginConditional { buffer: buffer.as_raw(), offset: *offset, inverted: *inverted }
        }
        Command::EndConditional => CmdRec::EndConditional,
        // Not held: a non-title pass, the descriptor heap, depth copies,
        // title-memory copies and read backs, and queries.
        other => return Err(Unsupported(crate::stream::name_of(other))),
    })
}
