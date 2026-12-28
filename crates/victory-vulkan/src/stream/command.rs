//! Recording one command, and its name.

use super::*;

impl Command {
    /// A set bind of the compute point while a heap compute pipeline is bound:
    /// the block goes by push data instead (`desc_heap::pipeline`). True when
    /// this command was that bind and has been recorded.
    pub(super) fn heap_block(&self, commands: &CommandBuffer<'_>) -> bool {
        if !commands.heap_compute() {
            return false;
        }
        let offset = match self {
            Command::BindDescriptorSets { point, dynamic_offsets, .. }
                if *point == vk::PipelineBindPoint::COMPUTE =>
            {
                u64::from(dynamic_offsets.first().copied().unwrap_or(0))
            }
            Command::PushDescriptorBuffer { point, offset, .. } if *point == vk::PipelineBindPoint::COMPUTE => *offset,
            _ => return false,
        };
        commands.push_heap_block(offset)
    }

    /// Records this one command.
    pub fn record(&self, commands: &CommandBuffer<'_>) -> Result<(), String> {
        self.record_with_depth_cmp(commands, None)
    }

    /// Records this command while maintaining per-command-buffer
    /// `VK_EXT_descriptor_buffer` bindings and Set 0/1/2 offset state.
    pub(super) fn record_with_desc_state(
        &self,
        commands: &CommandBuffer<'_>,
        desc_state: &mut crate::descriptor::bound::CommandBindState,
    ) -> Result<(), String> {
        if self.heap_block(commands) {
            return Ok(());
        }
        match self {
            Command::BindDescriptorSets {
                point,
                layout,
                sets,
                dynamic_offsets,
                ..
            } if desc_state.try_record_bind_descriptor_sets(
                commands,
                *point,
                *layout,
                sets,
                dynamic_offsets,
            ) =>
            {
                Ok(())
            }
            Command::SetDescriptorOffsets { .. } => {
                desc_state.invalidate_offsets();
                self.record(commands)
            }
            _ => self.record(commands),
        }
    }

    /// Records this one command, using `depth_compare` to choose the default
    /// `UNDEFINED` depth clear value (`1.0` for forward-Z, `0.0` for reversed-Z).
    pub(super) fn record_with_depth_cmp(
        &self,
        commands: &CommandBuffer<'_>,
        depth_compare: Option<vk::CompareOp>,
    ) -> Result<(), String> {
        if self.heap_block(commands) {
            return Ok(());
        }
        match self {
            Command::Barrier(barriers) => commands.barrier(barriers),
            Command::BeginRendering {
                color,
                depth,
                extent,
                clears,
            } => commands.begin_rendering(color, *depth, *extent, clears),
            Command::EndRendering => commands.end_rendering(),
            Command::ClearTarget {
                image,
                format,
                value,
                area,
            } => crate::target_layout::record_clear_area(
                commands,
                *image,
                *format,
                *value,
                area.as_deref(),
                &crate::target_layout::OpenPass::default(),
            ),
            Command::BeginTarget { .. } => {
                let mut open = crate::target_layout::OpenPass::default();
                let mut pending = crate::stream_opt::PendingBarriers::default();
                record_begin_target(
                    self,
                    commands,
                    &[],
                    0,
                    depth_compare,
                    None,
                    false,
                    &mut open,
                    &mut pending,
                    false,
                    Vec::new(),
                );
            }
            Command::BindPipeline {
                point,
                pipeline,
                layout,
            } => commands.bind_pipeline(*point, *pipeline, *layout),
            Command::PushConstants {
                layout,
                stages,
                offset,
                constants,
            } => commands.push_constants(*layout, *stages, *offset, constants),
            Command::BindHeaps(heaps) => commands.bind_heaps(&heaps.0, &heaps.1),
            Command::SetDescriptorOffsets {
                point,
                layout,
                first_set,
                slots,
                offsets,
            } => {
                commands.set_descriptor_offsets(*point, *layout, *first_set, slots, offsets)?;
            }
            Command::BindDescriptorSets {
                point,
                layout,
                first_set,
                sets,
                dynamic_offsets,
            } => {
                let mut one_shot = crate::descriptor::bound::CommandBindState::default();
                if !one_shot.try_record_bind_descriptor_sets(
                    commands,
                    *point,
                    *layout,
                    sets,
                    dynamic_offsets,
                ) {
                    commands.bind_descriptor_sets(
                        *point,
                        *layout,
                        *first_set,
                        sets,
                        dynamic_offsets,
                    );
                }
            }
            Command::PushDescriptorBuffer {
                point,
                layout,
                set,
                binding,
                buffer,
                offset,
                range,
                sampled_set,
                storage_set,
            } => {
                if should_log_push_descriptor() && tracing::enabled!(tracing::Level::INFO) {
                    tracing::info!(
                        set,
                        binding,
                        offset = *offset,
                        range = *range,
                        buffer = format_args!("{:?}", *buffer),
                        "a parameter block is pushed"
                    );
                }
                commands.push_descriptor_buffer(
                    *point, *layout, *set, *binding, *buffer, *offset, *range,
                );
                if let (Some(sampled), Some(storage)) = (sampled_set, storage_set) {
                    commands.bind_descriptor_sets(
                        *point,
                        *layout,
                        crate::pipeline::SAMPLED_SET,
                        &[*sampled, *storage],
                        &[],
                    );
                }
            }
            Command::SetViewport(viewports) => commands.set_viewport(viewports),
            Command::SetScissor(scissors) => commands.set_scissor(scissors),
            Command::SetStencilReference(reference) => commands.set_stencil_reference(*reference),
            Command::DispatchHint(_) => {}
            Command::Dynamic(state) => state.record(commands)?,
            Command::BindVertexBuffers { first, buffers } => {
                commands.bind_vertex_buffers(*first, buffers);
            }
            Command::BindIndexBuffer {
                buffer,
                offset,
                index_type,
                size,
            } => commands.bind_index_buffer(*buffer, *offset, *index_type, *size),
            Command::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => commands.draw(
                *vertex_count,
                *instance_count,
                *first_vertex,
                *first_instance,
            ),
            Command::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => commands.draw_indexed(
                *index_count,
                *instance_count,
                *first_index,
                *vertex_offset,
                *first_instance,
            ),
            Command::DrawIndirect {
                buffer,
                offset,
                count,
            } => commands.draw_indirect(*buffer, *offset, *count),
            Command::DrawIndexedIndirect {
                buffer,
                offset,
                count,
            } => commands.draw_indexed_indirect(*buffer, *offset, *count),
            Command::DrawIndirectCount {
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_count,
            } => commands.draw_indirect_count(
                *buffer,
                *offset,
                *count_buffer,
                *count_offset,
                *max_count,
            ),
            Command::DrawIndexedIndirectCount {
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_count,
            } => commands.draw_indexed_indirect_count(
                *buffer,
                *offset,
                *count_buffer,
                *count_offset,
                *max_count,
            ),
            Command::DrawMeshTasks { x, y, z } => {
                crate::mesh_test::around(commands, || commands.draw_mesh_tasks(*x, *y, *z))
            }
            Command::DrawMeshTasksIndirect { buffer, offset, count } => {
                crate::mesh_test::around(commands, || commands.draw_mesh_tasks_indirect(*buffer, *offset, *count))
            }
            Command::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, max_count } => {
                crate::mesh_test::around(commands, || {
                    commands.draw_mesh_tasks_indirect_count(*buffer, *offset, *count_buffer, *count_offset, *max_count)
                })
            }
            Command::MultiDraw {
                draws,
                instance_count,
                first_instance,
            } => commands.draw_multi(draws, *instance_count, *first_instance)?,
            Command::MultiDrawIndexed {
                draws,
                instance_count,
                vertex_offset,
            } => commands.draw_indexed_multi(draws, *instance_count, *vertex_offset)?,
            Command::Dispatch { x, y, z } => commands.dispatch(*x, *y, *z),
            Command::DispatchIndirect { buffer, offset } => {
                commands.dispatch_indirect(*buffer, *offset);
            }
            Command::CopyBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => commands.copy_buffer(*src, *src_offset, *dst, *dst_offset, *size),
            Command::CopyBufferToImage {
                src,
                src_offset,
                image,
                extent,
            } => {
                // Vulkan requires at least one region, and the console's own
                // `CopyTextureRegion` copies the whole image from the source
                // offset: that is what `buffer_image_copy` describes, so it is
                // recorded rather than an empty slice the driver refuses.
                let region = crate::command::buffer_image_copy(vk::Extent2D {
                    width: extent.width,
                    height: extent.height,
                });
                commands.copy_buffer_to_image(*src, *src_offset, *image, *extent, &[region]);
            }
            Command::CopyImage { from, to, extent } => commands.copy_image(*from, *to, *extent),
            Command::CopyImageRegion(region) => crate::copy_region::record(commands, region),
            Command::CopyDepthFromImage(copy) => crate::depth_copy::record(commands, copy),
            // Alone, with a barrier on each side; `Stream::record` gathers runs.
            Command::CopyMemory(copy) => crate::copy_memory::record_run(commands, &[copy]),
            Command::Accel(accel) => {
                crate::accel::record(commands, accel);
            }
            Command::Ambient(op) => {
                crate::ambient::record(commands, op);
            }
            Command::CopyImageToBuffer(copy) => {
                crate::copy_memory::record_to_buffer(commands, copy)
            }
            Command::ClearColorImage {
                image,
                layout,
                color,
            } => commands.clear_color_image(*image, *layout, *color),
            Command::BeginConditional {
                buffer,
                offset,
                inverted,
            } => commands.begin_conditional(*buffer, *offset, *inverted)?,
            Command::EndConditional => commands.end_conditional()?,
            Command::ResetQueries { .. }
            | Command::BeginQuery { .. }
            | Command::EndQuery { .. }
            | Command::WriteTimestamp { .. }
            | Command::CopyQueryResults { .. } => {
                if self.record_query(commands).is_none() {
                    return Err(format!(
                        "{} is a query command with no recording call",
                        self.name()
                    ));
                }
            }
        }
        Ok(())
    }

    /// The variant's name, for a report: the same word a `vkCmd*` call has.
    pub fn name(&self) -> &'static str {
        name_of(self)
    }

    /// Whether this command does work the GPU executes, as opposed to
    /// setting state for the next one.
    pub fn is_work(&self) -> bool {
        matches!(
            self,
            Command::Draw { .. }
                | Command::DrawIndexed { .. }
                | Command::DrawIndirect { .. }
                | Command::DrawIndexedIndirect { .. }
                | Command::DrawIndirectCount { .. }
                | Command::DrawIndexedIndirectCount { .. }
                | Command::DrawMeshTasks { .. }
                | Command::DrawMeshTasksIndirect { .. }
                | Command::DrawMeshTasksIndirectCount { .. }
                | Command::MultiDraw { .. }
                | Command::MultiDrawIndexed { .. }
                | Command::Dispatch { .. }
                | Command::DispatchIndirect { .. }
                | Command::CopyBuffer { .. }
                | Command::CopyBufferToImage { .. }
                | Command::CopyImage { .. }
                | Command::CopyImageRegion(_)
                | Command::CopyDepthFromImage(_)
                | Command::CopyMemory(_)
                | Command::Accel(_)
                | Command::Ambient(_)
                | Command::CopyImageToBuffer(_)
                | Command::ClearColorImage { .. }
        )
    }
}

/// The variant name of `command`.
pub(crate) fn name_of(command: &Command) -> &'static str {
    match command {
        Command::Barrier(_) => "barrier",
        Command::BeginRendering { .. } => "begin_rendering",
        Command::BeginTarget { .. } => "begin_target",
        Command::ClearTarget { .. } => "clear_target",
        Command::EndRendering => "end_rendering",
        Command::BindPipeline { .. } => "bind_pipeline",
        Command::PushConstants { .. } => "push_constants",
        Command::BindHeaps(_) => "bind_heaps",
        Command::SetDescriptorOffsets { .. } => "set_descriptor_offsets",
        Command::BindDescriptorSets { .. } => "bind_descriptor_sets",
        Command::PushDescriptorBuffer { .. } => "push_descriptor_buffer",
        Command::SetViewport(_) => "set_viewport",
        Command::SetScissor(_) => "set_scissor",
        Command::SetStencilReference(_) => "set_stencil_reference",
        Command::DispatchHint(_) => "dispatch_hint",
        Command::Dynamic(state) => state.name(),
        Command::BindVertexBuffers { .. } => "bind_vertex_buffers",
        Command::BindIndexBuffer { .. } => "bind_index_buffer",
        Command::Draw { .. } => "draw",
        Command::DrawIndexed { .. } => "draw_indexed",
        Command::DrawIndirect { .. } => "draw_indirect",
        Command::DrawIndexedIndirect { .. } => "draw_indexed_indirect",
        Command::DrawIndirectCount { .. } => "draw_indirect_count",
        Command::DrawIndexedIndirectCount { .. } => "draw_indexed_indirect_count",
        Command::DrawMeshTasks { .. } => "draw_mesh_tasks",
        Command::DrawMeshTasksIndirect { .. } => "draw_mesh_tasks_indirect",
        Command::DrawMeshTasksIndirectCount { .. } => "draw_mesh_tasks_indirect_count",
        Command::MultiDraw { .. } => "multi_draw",
        Command::MultiDrawIndexed { .. } => "multi_draw_indexed",
        Command::Dispatch { .. } => "dispatch",
        Command::DispatchIndirect { .. } => "dispatch_indirect",
        Command::CopyBuffer { .. } => "copy_buffer",
        Command::CopyBufferToImage { .. } => "copy_buffer_to_image",
        Command::CopyImage { .. } => "copy_image",
        Command::CopyImageRegion(_) => "copy_image_region",
        Command::CopyDepthFromImage(_) => "copy_depth_from_image",
        Command::CopyMemory(_) => "copy_memory",
        Command::Accel(a) => a.name(),
        Command::Ambient(op) => op.name(),
        Command::CopyImageToBuffer(_) => "copy_image_to_buffer",
        Command::ClearColorImage { .. } => "clear_color_image",
        Command::BeginConditional { .. } => "begin_conditional",
        Command::EndConditional => "end_conditional",
        Command::ResetQueries { .. } => "reset_queries",
        Command::BeginQuery { .. } => "begin_query",
        Command::EndQuery { .. } => "end_query",
        Command::WriteTimestamp { .. } => "write_timestamp",
        Command::CopyQueryResults { .. } => "copy_query_results",
    }
}

#[inline]
pub(super) fn should_log_push_descriptor_with(
    local: &mut u64,
    first_global: &std::sync::atomic::AtomicU64,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let n = *local + 1;
    *local = n;
    if n <= 8 {
        first_global.load(Relaxed) < 8 && first_global.fetch_add(1, Relaxed) < 8
    } else {
        n.is_power_of_two()
    }
}

#[inline]
fn should_log_push_descriptor() -> bool {
    use std::cell::Cell;
    use std::sync::atomic::AtomicU64;
    static FIRST_GLOBAL: AtomicU64 = AtomicU64::new(0);
    thread_local! {
        static LOCAL: Cell<u64> = const { Cell::new(0) };
    }
    LOCAL.with(|cell| {
        let mut local = cell.get();
        let log = should_log_push_descriptor_with(&mut local, &FIRST_GLOBAL);
        cell.set(local);
        log
    })
}
