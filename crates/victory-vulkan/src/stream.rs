//! The command stream: what a console title's command list records, before
//! any of it reaches a driver.
//!
//! A console list is not a pipeline of its own — recording is immediate, as
//! the title's writes arrive as calls — but it is *something*: an ordered
//! sequence of state changes and work. This module makes that sequence a
//! value. A caller appends [`Command`]s ([`Stream`]), and [`Stream::record`]
//! later turns them into `vkCmd*` calls on a recording command buffer.
//!
//! Why the indirection, when [`crate::command`] already has the recording
//! calls: the console's `victory-gpu` layer records on the title's threads,
//! in whatever order the title happens to call, and a submission may be
//! reordered or delayed behind a wait. A stream can be built, inspected,
//! replayed and tested with no driver at all — so what a title recorded is
//! checkable without a GPU — and the same stream can be replayed into a
//! second command buffer when a queue is cut at a wait.
//!
//! Everything a console list can do is one variant, and each variant is
//! exactly the recording call of the same name: no variant carries a policy
//! decision, because the decisions (which layout, which stages) are the
//! caller's and are made when the command is appended.

use ash::vk;

use crate::command::{Barrier, CommandBuffer, MultiDraw, MultiDrawIndexed};
pub use crate::target_layout::ClearValue;

mod command;
pub(crate) use command::name_of;
#[cfg(test)]
use command::should_log_push_descriptor_with;
mod begin_target;
pub(crate) use begin_target::record_begin_target;
pub(crate) use begin_target::dispatch_reopen_enabled;
use begin_target::{default_depth_clear, pass_depth_compare, push_close, record_begin_target_prepared};
mod plan;
mod edit;
mod index;
pub use index::{Index, Moving};
pub(crate) use index::bisect_off;

/// One recorded operation, with its arguments by value.
///
/// Handles are raw `vk::*` because this layer is above the objects that own
/// them: a stream names a pipeline or a buffer the way the console's list
/// does, by handle, and the object outlives the recording (the recorder's
/// contract, as on the console).
///
/// Not `Debug` and not `PartialEq`: several of the `vk` structures inside
/// (`VkClearValue`, the raw handles) implement neither, and a stream's
/// equality is not something a caller needs — [`Stream::counts`] is the
/// comparison a run makes.
#[derive(Clone)]
pub enum Command {
    /// A memory dependency or an image transition, in the order given.
    Barrier(Vec<Barrier>),
    /// Opens a rendering pass and clears its attachments.
    BeginRendering {
        /// The colour attachments, in attachment order.
        color: Vec<vk::ImageView>,
        /// The depth attachment, when the pass has one.
        depth: Option<vk::ImageView>,
        /// The area the pass covers.
        extent: vk::Extent2D,
        /// One clear per attachment, colour first.
        clears: Vec<vk::ClearValue>,
    },
    /// Closes the rendering pass.
    EndRendering,
    /// Opens a rendering pass over a *title's* targets: the transitions those
    /// images need from an undefined layout into a colour attachment, then
    /// `vkCmdBeginRendering` over their views, cleared to `clear`.
    ///
    /// A separate variant from [`Command::BeginRendering`] because a title's
    /// list names views it made itself and the layout it left them in is the
    /// title's business: this is the whole of "start drawing into these",
    /// with the two calls a pass needs kept together where a caller that has
    /// no `ash` can reach them.
    BeginTarget {
        /// The colour images, their views and their formats, in attachment
        /// order: a barrier's aspect mask must be valid for the format the
        /// image was created with (`VUID-...-subresourceRange-09601`).
        color: Vec<(vk::Image, vk::ImageView, vk::Format)>,
        /// The depth image, its view and its format, when the pass has one.
        depth: Option<(vk::Image, vk::ImageView, vk::Format)>,
        /// The area the pass covers.
        extent: vk::Extent2D,
        /// What the colour attachments are cleared to.
        clear: [f32; 4],
    },
    /// A title's `ClearRenderTargetView` / `ClearDepthStencilView`, whole
    /// image: inside the open pass when the image is one of its attachments
    /// (`vkCmdClearAttachments`), else as a transfer clear outside a pass.
    ClearTarget {
        /// The image, its format.
        image: vk::Image,
        format: vk::Format,
        /// A colour clear, or a depth/stencil one.
        value: ClearValue,
        /// The mip/slice the title's view names and the rectangles it cleared
        /// (`clear_area`); `None` = the whole image, as it always was.
        area: Option<std::sync::Arc<crate::clear_area::ClearArea>>,
    },
    /// Binds a pipeline and the layout its later commands use.
    BindPipeline {
        /// Graphics or compute.
        point: vk::PipelineBindPoint,
        /// The pipeline.
        pipeline: vk::Pipeline,
        /// Its pipeline layout.
        layout: vk::PipelineLayout,
    },
    /// Writes push constants: the console's root constants.
    PushConstants {
        /// The layout the range belongs to.
        layout: vk::PipelineLayout,
        /// Which stages see them.
        stages: vk::ShaderStageFlags,
        /// Where in the range they start.
        offset: u32,
        /// The words.
        constants: Vec<u32>,
    },
    /// Binds the resource and sampler descriptor heaps
    /// (`VK_EXT_descriptor_heap`), boxed (O1) so the two `BindHeapInfoEXT`
    /// structs do not bloat every `Command` slot in the stream.
    BindHeaps(Box<(vk::BindHeapInfoEXT<'static>, vk::BindHeapInfoEXT<'static>)>),
    /// Points descriptor sets at offsets inside bound descriptor buffers.
    SetDescriptorOffsets {
        /// Graphics or compute.
        point: vk::PipelineBindPoint,
        /// The layout the sets belong to.
        layout: vk::PipelineLayout,
        /// The first set index.
        first_set: u32,
        /// The descriptor-buffer slot each set lives in.
        slots: Vec<u32>,
        /// Where in that buffer each set starts.
        offsets: Vec<u64>,
    },
    /// Binds descriptor sets, starting at `first_set`.
    ///
    /// The set a pipeline's shaders read, which `vkCmdBindPipeline` does not
    /// bind: a draw with a pipeline bound and no set is
    /// `VUID-vkCmdDraw-None-08600`, refused before the driver runs it.
    BindDescriptorSets {
        /// Graphics or compute.
        point: vk::PipelineBindPoint,
        /// The layout the sets belong to.
        layout: vk::PipelineLayout,
        /// The set index the first of them is.
        first_set: u32,
        /// The sets, in set order from `first_set`.
        sets: Vec<vk::DescriptorSet>,
        /// Dynamic storage-buffer offsets for the bound sets.
        dynamic_offsets: Vec<u32>,
    },
    /// Vulkan 1.4 `pushDescriptor`: pushes a storage-buffer slice directly into
    /// `set` / `binding` via `vkCmdPushDescriptorSet` and optionally binds Set 1.
    PushDescriptorBuffer {
        /// Graphics or compute.
        point: vk::PipelineBindPoint,
        /// The pipeline layout declaring `set` with `PUSH_DESCRIPTOR`.
        layout: vk::PipelineLayout,
        /// The push descriptor set index (set 0).
        set: u32,
        /// The binding within `set` (binding 0).
        binding: u32,
        /// The buffer holding the slice.
        buffer: vk::Buffer,
        /// Byte offset into `buffer`.
        offset: vk::DeviceSize,
        /// Byte range of the slice.
        range: vk::DeviceSize,
        /// Sets 1 and 2 to bind alongside the push.
        sampled_set: Option<vk::DescriptorSet>,
        storage_set: Option<vk::DescriptorSet>,
    },
    /// Sets viewports, from index 0.
    SetViewport(Vec<vk::Viewport>),
    /// Sets scissor rectangles, from index 0.
    SetScissor(Vec<vk::Rect2D>),
    /// Sets the stencil reference (`OMSetStencilRef`). Re-applied whenever a
    /// pass opens, so a pipeline that tests the stencil never meets it unset.
    SetStencilReference(u32),
    /// A dynamic-state call (`docs/vulkan-dynamic-state.md`, step 2): cull,
    /// topology, depth/stencil, blend, vertex input. Pure state.
    Dynamic(crate::dynamic::DynamicState),
    /// Binds vertex buffers, starting at binding `first`.
    BindVertexBuffers {
        /// The first binding index.
        first: u32,
        /// Each buffer with the offset its bind starts at (shared: the list's state keeps the bind too, and a clone is a reference count).
        buffers: std::sync::Arc<[(vk::Buffer, vk::DeviceSize)]>,
    },
    /// Binds the index buffer.
    BindIndexBuffer {
        /// The buffer.
        buffer: vk::Buffer,
        /// Where the indices start.
        offset: vk::DeviceSize,
        /// Sixteen or thirty-two bit indices.
        index_type: vk::IndexType,
        /// How many bytes of indices the view holds; `0` for "to the end".
        size: vk::DeviceSize,
    },
    /// Draws `vertex_count` vertices `instance_count` times.
    Draw {
        /// How many vertices.
        vertex_count: u32,
        /// How many instances.
        instance_count: u32,
        /// The first vertex.
        first_vertex: u32,
        /// The first instance.
        first_instance: u32,
    },
    /// Draws indexed geometry `instance_count` times.
    DrawIndexed {
        /// How many indices.
        index_count: u32,
        /// How many instances.
        instance_count: u32,
        /// The first index.
        first_index: u32,
        /// Added to every index read.
        vertex_offset: i32,
        /// The first instance.
        first_instance: u32,
    },
    /// One draw per argument structure in a buffer.
    DrawIndirect {
        /// The argument buffer.
        buffer: vk::Buffer,
        /// Where the arguments start.
        offset: vk::DeviceSize,
        /// How many structures to read.
        count: u32,
    },
    /// One indexed draw per argument structure in a buffer.
    DrawIndexedIndirect {
        /// The argument buffer.
        buffer: vk::Buffer,
        /// Where the arguments start.
        offset: vk::DeviceSize,
        /// How many structures to read.
        count: u32,
    },
    /// Indirect draws whose count is itself in memory.
    DrawIndirectCount {
        /// The argument buffer.
        buffer: vk::Buffer,
        /// Where the arguments start.
        offset: vk::DeviceSize,
        /// The buffer holding the count.
        count_buffer: vk::Buffer,
        /// Where in it the count is.
        count_offset: vk::DeviceSize,
        /// The most draws the driver may run.
        max_count: u32,
    },
    /// The indexed form of [`Command::DrawIndirectCount`].
    DrawIndexedIndirectCount {
        /// The argument buffer.
        buffer: vk::Buffer,
        /// Where the arguments start.
        offset: vk::DeviceSize,
        /// The buffer holding the count.
        count_buffer: vk::Buffer,
        /// Where in it the count is.
        count_offset: vk::DeviceSize,
        /// The most draws the driver may run.
        max_count: u32,
    },
    /// Dispatches `x * y * z` mesh-shader workgroups (`VK_EXT_mesh_shader`).
    DrawMeshTasks {
        x: u32,
        y: u32,
        z: u32,
    },
    /// Indirect mesh-shader tasks from a buffer (stride 12).
    DrawMeshTasksIndirect {
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        count: u32,
    },
    /// Indirect mesh-shader tasks whose count is in memory (stride 12).
    DrawMeshTasksIndirectCount {
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        count_buffer: vk::Buffer,
        count_offset: vk::DeviceSize,
        max_count: u32,
    },
    /// Several non-indexed draws behind one call.
    MultiDraw {
        /// The draws.
        draws: Vec<MultiDraw>,
        /// Instances per draw.
        instance_count: u32,
        /// The first instance.
        first_instance: u32,
    },
    /// Several indexed draws behind one call.
    MultiDrawIndexed {
        /// The draws.
        draws: Vec<MultiDrawIndexed>,
        /// Instances per draw.
        instance_count: u32,
        /// Added to every index of every draw.
        vertex_offset: i32,
    },
    /// Dispatches `x` by `y` by `z` workgroups.
    Dispatch {
        /// Workgroups in x.
        x: u32,
        /// Workgroups in y.
        y: u32,
        /// Workgroups in z.
        z: u32,
    },
    /// No GPU work: what the recorder knows about the dispatch that follows (what it may write,
    /// where an indirect one's record is). Read by the clamp planner only
    /// (`VICTORY_DISPATCH_BARRIERS=precise`).
    DispatchHint(crate::indirect_clamp::precise::DispatchHint),
    /// A dispatch whose workgroup counts are in memory.
    DispatchIndirect {
        /// The argument buffer.
        buffer: vk::Buffer,
        /// Where the arguments start.
        offset: vk::DeviceSize,
    },
    /// Copies bytes between buffers.
    CopyBuffer {
        /// The source.
        src: vk::Buffer,
        /// Where the range starts in it.
        src_offset: vk::DeviceSize,
        /// The destination.
        dst: vk::Buffer,
        /// Where the range goes in it.
        dst_offset: vk::DeviceSize,
        /// How many bytes.
        size: vk::DeviceSize,
    },
    /// Copies a buffer's bytes into an image.
    CopyBufferToImage {
        /// The source buffer.
        src: vk::Buffer,
        /// Where in it the bytes start.
        src_offset: vk::DeviceSize,
        /// The destination image, in a transfer destination layout.
        image: vk::Image,
        /// The extent a default region covers.
        extent: vk::Extent2D,
    },
    /// Copies one image's contents into another.
    CopyImage {
        /// The source, in a transfer source layout.
        from: vk::Image,
        /// The destination, in a transfer destination layout.
        to: vk::Image,
        /// The extent copied.
        extent: vk::Extent2D,
    },
    /// One rectangle of one subresource into another, in whatever layouts
    /// they are in; the replay closes an open pass around it
    /// ([`crate::copy_region`]).
    CopyImageRegion(crate::copy_region::ImageRegion),
    /// Copies a sampled float/uint image (or depth-plane view) into a depth
    /// attachment via a fullscreen dynamic-rendering pass ([`crate::depth_copy`]).
    CopyDepthFromImage(crate::depth_copy::DepthCopy),
    /// Bytes of one range of title memory into another ([`crate::copy_memory`]).
    CopyMemory(crate::copy_memory::MemoryCopy),
    /// A build, copy or compacted-size read back of acceleration structures
    /// (`accel.rs`): outside any pass, like a dispatch.
    Accel(crate::accel::AccelCommand),
    /// Indirect-light fallback compute pass (`VICTORY_AMBIENT`, `ambient.rs`):
    /// outside any pass, like a dispatch.
    Ambient(crate::ambient::AmbientOp),
    /// A rectangle of an image subresource into a title buffer: a read back.
    CopyImageToBuffer(crate::copy_memory::ImageToBuffer),
    /// Clears an image to one colour.
    ClearColorImage {
        /// The image.
        image: vk::Image,
        /// The layout it is in, which a clear may write.
        layout: vk::ImageLayout,
        /// The colour.
        color: [f32; 4],
    },
    /// Makes the following work depend on a word in memory.
    BeginConditional {
        /// The buffer holding the word.
        buffer: vk::Buffer,
        /// Where the word is.
        offset: vk::DeviceSize,
        /// Whether a zero draws instead of a nonzero.
        inverted: bool,
    },
    /// Ends the conditional block.
    EndConditional,
    /// Resets a range of a query pool, on the queue.
    ResetQueries {
        /// The pool, by the handle its owner created.
        pool: vk::QueryPool,
        /// The first query reset.
        first: u32,
        /// How many.
        count: u32,
    },
    /// Starts one query.
    BeginQuery {
        /// The pool.
        pool: vk::QueryPool,
        /// Which query.
        index: u32,
        /// Whether the count is sample-exact.
        precise: bool,
    },
    /// Ends one query.
    EndQuery {
        /// The pool.
        pool: vk::QueryPool,
        /// Which query.
        index: u32,
    },
    /// Writes a timestamp into a query.
    WriteTimestamp {
        /// The pool.
        pool: vk::QueryPool,
        /// Which query.
        index: u32,
    },
    /// Copies query results into a buffer, in the console's 64-bit layout.
    CopyQueryResults {
        /// The pool.
        pool: vk::QueryPool,
        /// The first query copied.
        first: u32,
        /// How many.
        count: u32,
        /// The destination buffer.
        buffer: vk::Buffer,
        /// Where in it.
        offset: vk::DeviceSize,
        /// The stride between results, from the pool's kind.
        stride: vk::DeviceSize,
    },
}

/// The typed handles a stream command names, for a caller that has only the
/// numbers the console's addresses are.
///
/// `victory-gpu` implements the console's API and has no `ash` dependency: a
/// console buffer is a host address, and a stream's `vk::Buffer` is the same
/// number in a thinner type. Wrapping it there rather than exposing this
/// crate's `ash` is what keeps the two crates' dependency lists honest.
pub mod handles;

impl Command {
    /// A bind of no pipeline at `point`: what a title's bind of a pipeline
    /// this target could not make becomes. The draws after it are refused
    /// (`can_draw`) instead of running with whichever pipeline came before.
    pub fn unbind(point: vk::PipelineBindPoint) -> Command {
        Command::BindPipeline {
            point,
            pipeline: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
        }
    }

    /// The query commands this module records, by their own handles.
    ///
    /// A stream names a query pool by handle rather than by
    /// [`crate::query::Pool`], because a stream outlives no driver and must
    /// stay testable without one; [`Stream::record`] is where a pool becomes
    /// a call, and it needs the same borrow the rest of the recording does.
    fn record_query(&self, commands: &CommandBuffer<'_>) -> Option<()> {
        match self {
            Command::ResetQueries { pool, first, count } => {
                commands.reset_queries_handle(*pool, *first, *count);
                Some(())
            }
            Command::BeginQuery {
                pool,
                index,
                precise,
            } => {
                commands.begin_query_handle(*pool, *index, *precise);
                Some(())
            }
            Command::EndQuery { pool, index } => {
                commands.end_query_handle(*pool, *index);
                Some(())
            }
            Command::WriteTimestamp { pool, index } => {
                commands.write_timestamp_handle(*pool, *index);
                Some(())
            }
            Command::CopyQueryResults {
                pool,
                first,
                count,
                buffer,
                offset,
                stride,
            } => {
                commands
                    .copy_query_results_handle(*pool, *first, *count, *buffer, *offset, *stride);
                Some(())
            }
            _ => None,
        }
    }
}

/// Whether O11 adjacent-barrier coalescing is on (default on;
/// `VICTORY_BARRIER_COALESCE=0` opts out).
#[inline]
fn barrier_coalesce_enabled() -> bool {
    static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match ON.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_barrier_coalesce(&ON),
    }
}

#[cold]
fn init_barrier_coalesce(slot: &std::sync::atomic::AtomicU8) -> bool {
    let on = !std::env::var_os("VICTORY_BARRIER_COALESCE").is_some_and(|v| v == "0");
    slot.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    on
}

#[cold]
fn init_draw_limit(slot: &std::sync::atomic::AtomicUsize) -> usize {
    let lim = std::env::var("VICTORY_DRAW_LIMIT")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v < usize::MAX - 1)
        .unwrap_or(usize::MAX);
    slot.store(lim, std::sync::atomic::Ordering::Relaxed);
    lim
}

/// Returns `true` when `next` can be merged into a preceding `Command::Barrier`
/// without reordering two layout transitions on the same `vk::Image`.
fn can_coalesce_barriers(prev: &[Barrier], next: &[Barrier]) -> bool {
    for b in next {
        if let Barrier::Image { image, .. } = b {
            let collides = prev
                .iter()
                .any(|p| matches!(p, Barrier::Image { image: pi, .. } if pi == image));
            if collides {
                return false;
            }
        }
    }
    true
}

/// A recorded sequence of [`Command`]s: what a console command list holds.
///
/// Appending is a `Vec` push; a stream can be built with no device, no pool
/// and no driver, which is what makes a title's recording inspectable and
/// this layer testable.
#[derive(Clone, Default)]
pub struct Stream {
    commands: Vec<Command>,
    /// What the lists before this one of a planned submission left ordered.
    entry: crate::title_barrier::entry::Slot,
    /// Number of `Command::Barrier` entries currently in `commands` (kept for the marks below; a stream
    /// made by [`Stream::from_commands`] counts them only under `VICTORY_INDIRECT_READ_EXACT=census`).
    barrier_count: usize,
    /// Sorted 0-based `Command::Barrier` ordinals widened without title `0x200`.
    widened_indirect: Vec<usize>,
    /// Per-resource enhanced barrier VA ranges (`VICTORY_BARRIER_ENHANCED_RANGES=1`),
    /// sorted by 0-based `Command::Barrier` ordinal. Empty when the switch is off.
    enhanced_ranges: Vec<(usize, crate::barrier_ranges::enhanced::EnhancedMeta)>,
    /// Where the commands of note lie, unless `unindexed` (`index.rs`).
    index: Index,
    unindexed: bool,
    /// Compact 1-byte command tags kept in lockstep for AVX2 `u8x32.movemask` scans.
    tags: Vec<u8>,
    /// True once any `BeginConditional` is pushed (when `tags.len() == commands.len()`).
    has_cond: bool,
}

impl Stream {
    /// [`record`](Self::record), with GPU time marks in `timing` (see
    /// [`crate::timestamps`]): one at the start, one before each pipeline
    /// bind, one at the end.
    pub fn record_with(
        &self,
        commands: &CommandBuffer<'_>,
        mut timing: Option<&mut crate::timestamps::TimestampPool>,
    ) -> Result<(), String> {
        if let Some(t) = timing.as_deref_mut() {
            t.reset(commands.raw());
        }
        // `VICTORY_DRAW_STATS`: statistics queries around the draws of this buffer.
        let draw_stats = timing.as_deref_mut().is_some_and(|t| t.draws_start(commands.raw(), &self.commands));
        // `VICTORY_BREADCRUMBS`: started/finished markers per tracked command (`breadcrumbs`).
        let crumbs = crate::breadcrumbs::current();
        let mut crumb_open: Option<usize> = None;
        if let Some(w) = crumbs {
            w.entered(commands.raw());
        }
        // A graphics bind is issued *after* the pass opens, not before it.
        //
        // The console records `SetPipelineState` and `OMSetRenderTargets` in
        // the order the title calls them, which is the bind first, so the
        // stream reads `bind_pipeline, begin_target, draw`. Replayed verbatim
        // that binds outside the pass -- and `vkCmdBindPipeline(GRAPHICS)`
        // outside a dynamic rendering pass does not take, so the draw that
        // follows has no pipeline (`vkCmdDraw-None-08600`).
        //
        // So a graphics bind is held and issued again the moment the pass it
        // belongs to opens. The recorded stream is untouched: `commands()`
        // still says what the title did, and this is only how it is replayed.
        let mut held: Option<&Command> = None;
        let mut held_sets: Option<&Command> = None;
        let mut open = crate::target_layout::OpenPass::default();
        let mut last_begin: Option<&Command> = None;
        let mut reopen_pending: Option<&Command> = None;
        let mut last_bind: Option<&Command> = None;
        let mut last_sets: Option<&Command> = None;
        let mut last_viewport: Option<&Command> = None;
        let mut last_scissor: Option<&Command> = None;
        let mut trail = crate::viewport_trail::Trail::new(crate::viewport_trail::Policy::from_env());
        let (entry_steps, planned_clamp) = self.entry.take_with_clamp();
        let owned_clamp_plan;
        let clamp_plan: &crate::indirect_clamp::Plan = match planned_clamp.as_deref() {
            Some(p) => p,
            None => {
                owned_clamp_plan = crate::indirect_clamp::plan(&self.commands);
                &owned_clamp_plan
            }
        };
        let mut clamp = crate::indirect_clamp::gpu::Replay::new(clamp_plan);
        let mut last_cbind: Option<&Command> = None;
        let mut last_cpush: Vec<&Command> = Vec::new();
        let draw_limit: Option<usize> = {
            static LIMIT: std::sync::atomic::AtomicUsize =
                std::sync::atomic::AtomicUsize::new(usize::MAX - 1);
            let raw = match LIMIT.load(std::sync::atomic::Ordering::Relaxed) {
                v if v == usize::MAX - 1 => init_draw_limit(&LIMIT),
                v => v,
            };
            (raw != usize::MAX).then_some(raw)
        };
        let mut draws_in_pass: usize = 0;
        let mut has_draw_in_pass = false;
        let mut stencil_reference = 0u32;
        let mut run: smallvec::SmallVec<[&crate::copy_memory::MemoryCopy; 4]> = smallvec::SmallVec::new();
        let mut pending = crate::stream_opt::PendingBarriers::default();
        let mut deferred_pass_barriers: Vec<Barrier> = Vec::new();
        let mut dirty = crate::stream_opt::WorkStages::ALL;
        let mut domains = crate::title_barrier::narrow::DomainState::default();
        let mut skipped_clears: Vec<usize> = Vec::new();
        let mut early_clamps: smallvec::SmallVec<[usize; 4]> = smallvec::SmallVec::new();
        let mut skip_cursor: usize = 0;
        let mut last_cond: Option<Option<usize>> = None;
        let stream_tags = self.tags();
        let stream_has_cond = self.has_cond();
        let no_bisect = bisect_off();
        let tags_fast = stream_tags.filter(|_| no_bisect);
        let coalesce = barrier_coalesce_enabled();
        let reopen_dispatch = dispatch_reopen_enabled();
        let skip_noop_close = crate::title_barrier::skip_noop_close_enabled();
        let merge_same_target = draw_limit.is_none()
            && crate::stream_opt::pass_merge::merge_same_target_enabled();
        let skip_empty = crate::stream_opt::pass_lean::enabled();
        let merge_held = crate::stream_opt::pass_merge::merge_held_enabled();
        let mut merge_skip_begin: Option<usize> = None;
        // What is ordered already (`VICTORY_BARRIER_LEDGER`). Told of every barrier and every piece of
        // work below; the pending set must fold barriers for it to know what the driver gets.
        let mut ledger = crate::title_barrier::ledger::Ledger::new(
            coalesce && crate::bisect::barriers_enabled() && crate::title_barrier::ledger::enabled(),
        );
        if crate::title_barrier::entry::enabled()
            && let Some(steps) = entry_steps
        {
            ledger.enter(&steps);
            clamp.enter(&steps);
        }
        let mut null_binds = crate::indirect_clamp::Null::default();
        let through_null = crate::indirect_clamp::through_null_enabled();
        let mut desc_state = crate::descriptor::bound::CommandBindState::default();
        let mut nulls = crate::null_census::Census::new();
        // `VICTORY_REPEAT_PROBE`: what this dispatch costs again, and twice at once.
        let probing = crate::repeat_probe::enabled() && timing.is_some();
        let kinds = crate::mark_kinds::enabled() && timing.is_some();
        // `VICTORY_GPU_MARKS=copies`; the probe marks its own dispatches.
        let mut copy_marks =
            (crate::mark_kinds::copies_enabled() && timing.is_some() && !probing).then(crate::mark_kinds::Copies::default);
        let mut probe_pipeline = vk::Pipeline::null();
        let mut draw_probe = crate::repeat_probe::draws::Probe::new(timing.is_some());
        let mut bound_buffers = crate::stream_opt::binds::BoundBuffers::new(crate::stream_opt::binds::enabled());
        // `VICTORY_BARRIER_RANGES`: title barriers between dispatches whose buffer ranges do not conflict.
        // Planned first: the elision below then sees the stream without them.
        let ranged = crate::barrier_ranges::plan_for(&self.commands, crate::bisect::enabled);
        // `VICTORY_BARRIER_ENHANCED_RANGES=1`: per-resource enhanced barrier dedup / disjoint elision.
        let enhanced_ranged = crate::barrier_ranges::enhanced::plan_for(
            &self.commands,
            &self.enhanced_ranges,
            |c, i| crate::bisect::enabled(c, i) && !ranged.as_ref().is_some_and(|r| r.drops(i)),
        );
        let dropped_by_ranges = |i: usize| {
            ranged.as_ref().is_some_and(|r| r.drops(i))
                || enhanced_ranged.as_ref().is_some_and(|e| e.drops(i))
        };
        // `VICTORY_BARRIER_LATER`: which consumers of each title barrier a later one orders.
        let later = (ledger.is_on() && crate::title_barrier::later::enabled())
            .then(|| {
                crate::title_barrier::later::Later::plan(
                    &self.commands,
                    &mut ledger.lowering,
                    |c, i| crate::bisect::enabled(c, i) && !dropped_by_ranges(i),
                    |i| clamp.starts_batch(i),
                )
            })
            .flatten();
        // `VICTORY_BARRIER_DISJOINT_ELIDE=1`: post-ledger disjoint compute-to-compute elision.
        let disjoint = crate::barrier_ranges::disjoint::plan_for(
            &self.commands,
            |c, i| crate::bisect::enabled(c, i) && !dropped_by_ranges(i),
            |i| clamp.starts_batch(i),
            later.as_ref(),
            ledger.is_on(),
        );
        // `VICTORY_BARRIER_ELIDE`: title barriers an earlier or later one already provides (what the
        // ledger and the plan above find themselves).
        let elide = (later.is_none() && crate::frame_graph::elide::enabled()).then(|| {
            crate::frame_graph::elide::plan_with_clamp(
                &self.commands,
                |c, i| crate::bisect::enabled(c, i) && !dropped_by_ranges(i),
                |i| clamp_plan.batch_at(i).is_some(),
            )
        });
        let mut open_tracker = crate::command::same_layout_v2::OpenTracker::new(
            crate::command::same_layout_v2::enabled()
                && crate::command::attach_general::enabled()
                && elide.is_none(),
        );
        pending.set_track_flushed(open_tracker.is_active());
        let mut indirect_exact =
            crate::command::IndirectExactTracker::new(crate::command::omissions_possible());
        if !self.widened_indirect.is_empty() {
            let fu = crate::command::count_widened_followups(
                &self.commands,
                &self.widened_indirect,
                |i| clamp.starts_batch(i),
            );
            crate::barrier_ask::note_indirect_widened_followups(fu.indirect, fu.clamp, fu.either);
        }

        let flush_copies = |commands: &CommandBuffer<'_>,
                            run: &mut smallvec::SmallVec<[&crate::copy_memory::MemoryCopy; 4]>,
                            pending: &mut crate::stream_opt::PendingBarriers,
                            dirty: &mut crate::stream_opt::WorkStages,
                            domains: &mut crate::title_barrier::narrow::DomainState,
                            ledger: &mut crate::title_barrier::ledger::Ledger,
                            clamp: &mut crate::indirect_clamp::gpu::Replay<'_>,
                            open_tracker: &mut crate::command::same_layout_v2::OpenTracker| {
            if !run.is_empty() {
                let emitted = !commands.pass_is_open() && run.iter().any(|c| c.size != 0);
                ledger.flush();
                if emitted {
                    ledger.copies();
                }
                crate::copy_memory::record_run_into(commands, run, pending, coalesce);
                if emitted {
                    clamp.note_copy_post();
                    open_tracker.sync_from(pending);
                    open_tracker.note_stages(vk::PipelineStageFlags2::ALL_TRANSFER);
                }
                run.clear();
                *dirty = dirty.union(crate::stream_opt::WorkStages::TRANSFER);
                domains.note_stages(crate::stream_opt::WorkStages::TRANSFER);
            }
        };

        for (command_index, command) in self.commands.iter().enumerate() {
            // Work recorded before this command (the scoped clamp drain, `indirect_clamp::scope`).
            clamp.note_work_upto(&self.commands, command_index);
            if skipped_clears.get(skip_cursor) == Some(&command_index) {
                skip_cursor += 1;
                continue;
            }
            if !crate::bisect::enabled(command, command_index) {
                continue;
            }
            if let Some(w) = crumbs {
                w.step(commands.raw(), &mut crumb_open, command_index, command);
            }
            // Ends an open query while the pass it began in is still open.
            if draw_stats && let Some(t) = timing.as_deref_mut() {
                t.draws_before(commands.raw(), command, clamp.starts_batch(command_index));
            }
            if let (Some(t), Command::BindPipeline { pipeline, .. }) =
                (timing.as_deref_mut(), command)
            {
                t.mark(commands.raw(), vk::Handle::as_raw(*pipeline));
            }
            if kinds && let (Some(t), Some(kind)) = (timing.as_deref_mut(), crate::mark_kinds::of(command)) {
                t.mark(commands.raw(), kind);
            }
            if let (Some(t), Some(label)) = (timing.as_deref_mut(), copy_marks.as_mut().and_then(|m| m.step(command))) {
                t.mark(commands.raw(), label);
            }
            if probing && let Command::BindPipeline { pipeline, .. } = command {
                probe_pipeline = *pipeline;
            }
            draw_probe.note(command);
            nulls.step(command, clamp.starts_batch(command_index));
            if let Command::ClearTarget {
                image,
                format,
                value,
                area,
            } = command
            {
                let area = area.as_deref();
                // A clear of rectangles is never a load op: it is recorded as
                // clear rectangles inside a pass over its view.
                let rect = area.is_some_and(|a| !a.is_full());
                if commands.pass_is_open() {
                    if open.holds_clear(*image, area, *value) {
                        crate::target_layout::record_clear_area(commands, *image, *format, *value, area, &open);
                        open_tracker.sync_from(&mut pending);
                        open_tracker.note_command(command);
                        ledger.graphics();
                        dirty = dirty.union(crate::stream_opt::WorkStages::GRAPHICS);
                        domains.note_stages(crate::stream_opt::WorkStages::GRAPHICS);
                    } else {
                        // Close pass lazily for the outside-of-pass clear; do
                        // not reopen until a subsequent draw/clear needs it.
                        commands.end_rendering();
                        has_draw_in_pass = false;
                        crate::barrier_census::pass_closed(crate::barrier_census::Close::Clear);
                        push_close(commands, &mut open, &mut pending, &mut ledger, coalesce);
                        if !deferred_pass_barriers.is_empty() {
                            pending.push(commands, std::mem::take(&mut deferred_pass_barriers), coalesce);
                        }
                        reopen_pending = last_begin;
                        flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger, &mut clamp, &mut open_tracker);
                        crate::stream_clear::clear_outside_pass(
                            commands, *image, *format, *value, area, &mut open, &mut pending, coalesce,
                        );
                        open_tracker.sync_from(&mut pending);
                        open_tracker.note_command(command);
                        ledger.outside_clear();
                        dirty = dirty.union(crate::stream_opt::WorkStages::TRANSFER);
                        domains.note_stages(crate::stream_opt::WorkStages::TRANSFER);
                    }
                } else if let Some(begin) = reopen_pending
                    && crate::stream_clear::begin_holds(begin, *image, area, *value)
                {
                    reopen_pending = None;
                    flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger, &mut clamp, &mut open_tracker);
                    if let Some(b) =
                        indirect_exact.before_pass(&self.commands, command_index, &[], false, &mut ledger)
                    {
                        pending.push_slice(commands, &[b], coalesce);
                    }
                    ledger.opens(begin);
                    ledger.graphics();
                    let extra_skips = record_begin_target(
                        begin,
                        commands,
                        &self.commands,
                        command_index,
                        None,
                        (!rect).then_some((*image, *format, *value, area)),
                        !rect,
                        &mut open,
                        &mut pending,
                        coalesce,
                        Vec::new(),
                    );
                    open_tracker.sync_from(&mut pending);
                    open_tracker.note_command(command);
                    if rect {
                        crate::target_layout::record_clear_area(commands, *image, *format, *value, area, &open);
                    }
                    if !extra_skips.is_empty() {
                        skipped_clears = extra_skips;
                        skip_cursor = 0;
                    }
                    commands.set_stencil_reference(stencil_reference);
                    for again in [last_viewport, last_scissor, last_bind, last_sets]
                        .into_iter()
                        .flatten()
                    {
                        again.record_with_desc_state(commands, &mut desc_state)?;
                    }
                    if last_bind.is_none() {
                        commands.bind_graphics(false);
                    }
                    held = None;
                    held_sets = None;
                    has_draw_in_pass = false;
                    dirty = dirty.union(crate::stream_opt::WorkStages::GRAPHICS);
                    domains.note_stages(crate::stream_opt::WorkStages::GRAPHICS);
                } else {
                    flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger, &mut clamp, &mut open_tracker);
                    crate::stream_clear::clear_outside_pass(
                        commands, *image, *format, *value, area, &mut open, &mut pending, coalesce,
                    );
                    open_tracker.sync_from(&mut pending);
                    open_tracker.note_command(command);
                    ledger.outside_clear();
                    dirty = dirty.union(crate::stream_opt::WorkStages::TRANSFER);
                    domains.note_stages(crate::stream_opt::WorkStages::TRANSFER);
                }
                continue;
            }
            // Gather `CopyMemory` runs between draws and record them once no
            // pass is open.
            if let Command::CopyMemory(copy) = command {
                run.push(copy);
                continue;
            }
            if !run.is_empty() && !commands.pass_is_open() {
                if kinds && let Some(t) = timing.as_deref_mut() {
                    t.mark(commands.raw(), crate::mark_kinds::COPY_RUN);
                }
                flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger, &mut clamp, &mut open_tracker);
            }
            if let Command::Barrier(barriers) = command {
                if enhanced_ranged.as_ref().is_some_and(|e| e.drops(command_index)) {
                    crate::barrier_census::title(crate::barrier_census::Fate::Ranges);
                    continue;
                }
                use crate::title_barrier::{NarrowCtx, has_draw_after_in_pass, is_noop_barrier, is_trailing_in_pass, kept, narrowed_full_cow};
                let in_title_pass = commands.pass_is_open() && last_begin.is_some();
                let titled = indirect_exact.title(&self.commands, command_index, barriers, in_title_pass);
                // The elision plan did not see a widening that came back (`IndirectExactTracker::title`).
                let elided = if matches!(titled, std::borrow::Cow::Owned(_)) { None } else { elide.as_ref() };
                let Some(barriers) = kept(command_index, &titled, ranged.as_ref(), elided) else {
                    continue;
                };
                clamp.note_barriers(&barriers);
                if commands.pass_is_open() && !in_title_pass {
                    // `BeginRendering` pass (non-title): keep legacy guard.
                    domains.mark_all();
                    ledger.disable();
                    command.record_with_desc_state(commands, &mut desc_state)?;
                    continue;
                }
                let starts_batch = |i: usize| clamp_plan.batch_at(i).is_some();
                let can_defer_or_skip = in_title_pass && skip_noop_close && run.is_empty();
                let allow_drop = if in_title_pass {
                    later.is_some() && ledger.is_on() && crate::title_barrier::later::in_pass_enabled()
                        || !(has_draw_in_pass && has_draw_after_in_pass(&self.commands, command_index, crate::bisect::enabled, starts_batch))
                } else {
                    true
                };
                if in_title_pass && !can_defer_or_skip {
                    crate::title_barrier::note_pass_end(&barriers);
                    commands.end_rendering();
                    has_draw_in_pass = false;
                    crate::barrier_census::pass_closed(crate::barrier_census::Close::Barrier);
                    push_close(commands, &mut open, &mut pending, &mut ledger, coalesce);
                    if !deferred_pass_barriers.is_empty() {
                        pending.push(commands, std::mem::take(&mut deferred_pass_barriers), coalesce);
                    }
                    reopen_pending = last_begin;
                    flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger, &mut clamp, &mut open_tracker);
                }
                let narrowed = narrowed_full_cow(
                    &barriers,
                    &mut dirty,
                    || {
                        last_cond
                            .get_or_insert_with(|| {
                                crate::stream_opt::last_conditional_index_with_tags(
                                    &self.commands,
                                    tags_fast,
                                    stream_has_cond,
                                )
                            })
                            .is_some_and(|last| last > command_index)
                    },
                    &mut clamp,
                    NarrowCtx {
                        commands: &self.commands,
                        index: command_index,
                        domains: &mut domains,
                        allow_drop,
                        allow_dst: allow_drop,
                        elide: elide.as_ref(),
                        starts_batch: &starts_batch,
                        ledger: &mut ledger,
                        later: later.as_ref(),
                        disjoint: if !in_title_pass { disjoint.as_ref() } else { None },
                    },
                );
                indirect_exact.note_emitted_barriers(&narrowed);
                if can_defer_or_skip {
                    if narrowed.is_empty() || narrowed.iter().all(is_noop_barrier) {
                        if has_draw_in_pass && narrowed.is_empty() {
                            crate::title_barrier::later::note_in_pass();
                        }
                        crate::title_barrier::note_noop_close_skipped();
                        continue;
                    }
                    if is_trailing_in_pass(&self.commands, command_index, crate::bisect::enabled, starts_batch) {
                        crate::title_barrier::note_deferred_close();
                        for &b in narrowed.iter() {
                            crate::stream_opt::coalesce_one(&mut deferred_pass_barriers, b);
                        }
                        continue;
                    }
                    crate::title_barrier::note_pass_end(&narrowed);
                    commands.end_rendering();
                    has_draw_in_pass = false;
                    crate::barrier_census::pass_closed(crate::barrier_census::Close::Barrier);
                    push_close(commands, &mut open, &mut pending, &mut ledger, coalesce);
                    if !deferred_pass_barriers.is_empty() {
                        pending.push(commands, std::mem::take(&mut deferred_pass_barriers), coalesce);
                    }
                    reopen_pending = last_begin;
                }
                clamp.note_post_satisfied(&narrowed);
                pending.push_slice(commands, &narrowed, coalesce);
                continue;
            }
            // GPU-side clamp of indirect group counts (`indirect_clamp`): the
            // batch runs outside a pass, so one that is open is closed first
            // (the layout trace closes it at the same command).
            if clamp.starts_batch(command_index)
                && (early_clamps.is_empty() || !early_clamps.contains(&command_index))
            {
                if commands.pass_is_open() && last_begin.is_some() {
                    commands.end_rendering();
                    has_draw_in_pass = false;
                    // In front of a `BeginTarget` (`indirect_clamp::hoist`) that pass ends anyway.
                    if !matches!(command, Command::BeginTarget { .. }) {
                        crate::barrier_census::pass_closed(crate::barrier_census::Close::Clamp);
                    }
                    push_close(commands, &mut open, &mut pending, &mut ledger, coalesce);
                    if !deferred_pass_barriers.is_empty() {
                        pending.push(commands, std::mem::take(&mut deferred_pass_barriers), coalesce);
                    }
                    reopen_pending = last_begin;
                }
                flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger, &mut clamp, &mut open_tracker);
                if !clamp.shares() {
                    pending.flush(commands);
                }
                if kinds && let Some(t) = timing.as_deref_mut() {
                    t.mark(commands.raw(), crate::mark_kinds::CLAMP);
                }
                let ran = clamp.run(commands, command_index, dirty, Some((&mut pending, coalesce)));
                ledger.clamp_with_post(clamp.drains(), clamp.shares(), !clamp.lazy_post_enabled());
                if ran {
                    open_tracker.sync_from(&mut pending);
                    open_tracker.note_stages(vk::PipelineStageFlags2::COMPUTE_SHADER);
                    // The batch bound its own compute pipeline and push
                    // constants: put the title's back.
                    for again in last_cbind.into_iter().chain(last_cpush.iter().copied()) {
                        again.record_with_desc_state(commands, &mut desc_state)?;
                    }
                    dirty = dirty.union(crate::stream_opt::WorkStages::COMPUTE);
                    domains.note_stages(crate::stream_opt::WorkStages::COMPUTE);
                }
            }
            // `VICTORY_BARRIER_NULL_WORK`: a dispatch the device never sees (its pipeline is null)
            // neither ends the pass nor parts the barriers on its two sides.
            if through_null
                && matches!(command, Command::Dispatch { .. } | Command::DispatchIndirect { .. })
                && null_binds.drops(command)
            {
                crate::command::issued::note(false, true);
                crate::barrier_census::null_work(commands.pass_is_open(), !pending.is_empty());
                continue;
            }
            let redirected = clamp.rewrite(command_index, command);
            let is_outside_work = matches!(
                command,
                Command::Dispatch { .. }
                    | Command::DispatchIndirect { .. }
                    | Command::Accel(_)
                    | Command::Ambient(_)
                    | Command::CopyImageRegion(_)
                    | Command::CopyDepthFromImage(_)
                    | Command::CopyImageToBuffer(_)
            );
            if is_outside_work && reopen_dispatch {
                if commands.pass_is_open() && last_begin.is_some() {
                    commands.end_rendering();
                    has_draw_in_pass = false;
                    crate::barrier_census::pass_closed(crate::barrier_census::Close::Dispatch);
                    push_close(commands, &mut open, &mut pending, &mut ledger, coalesce);
                    if !deferred_pass_barriers.is_empty() {
                        pending.push(commands, std::mem::take(&mut deferred_pass_barriers), coalesce);
                    }
                    reopen_pending = last_begin;
                    flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger, &mut clamp, &mut open_tracker);
                }
                if kinds && !pending.is_empty() && let Some(t) = timing.as_deref_mut() {
                    t.mark(commands.raw(), crate::mark_kinds::BARRIER);
                }
                if redirected.is_some()
                    && clamp.take_lazy_post(!pending.is_empty())
                {
                    pending.push_slice(commands, &[crate::indirect_clamp::POST], coalesce);
                    crate::barrier_census::clamp_post();
                    ledger.issued(&crate::indirect_clamp::POST);
                }
                if let Command::CopyImageToBuffer(copy) = command
                    && crate::command::barrier_tight_v2::enabled()
                {
                    if redirected.is_some()
                        && clamp.take_lazy_post(!pending.is_empty())
                    {
                        pending.push_slice(commands, &[crate::indirect_clamp::POST], coalesce);
                        crate::barrier_census::clamp_post();
                        ledger.issued(&crate::indirect_clamp::POST);
                    }
                    crate::copy_memory::record_to_buffer_into(commands, copy, &mut pending, coalesce);
                    open_tracker.sync_from(&mut pending);
                    open_tracker.note_command(command);
                    dirty = dirty.union(crate::stream_opt::command_work_stages(command));
                    domains.note_command(command);
                    ledger.command(command, null_binds.drops(command));
                    continue;
                }
                if !commands.pass_is_open()
                    && let Some(b) = indirect_exact.before_work(command, redirected.is_some(), &mut ledger)
                {
                    pending.push_slice(commands, &[b], coalesce);
                }
                pending.flush(commands);
                open_tracker.sync_from(&mut pending);
                open_tracker.note_command(command);
                if kinds && let Some(t) = timing.as_deref_mut() {
                    t.mark(commands.raw(), crate::mark_kinds::WORK);
                }
                let work = redirected.as_ref().unwrap_or(command);
                if probing
                    && matches!(work, Command::Dispatch { .. } | Command::DispatchIndirect { .. })
                    && let Some(t) = timing.as_deref_mut()
                    && crate::repeat_probe::wants(probe_pipeline)
                {
                    let between = [Barrier::Memory {
                        src_access: vk::AccessFlags2::MEMORY_WRITE,
                        dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                    }];
                    for (part, times) in crate::repeat_probe::STEPS {
                        commands.barrier(&between);
                        t.mark(commands.raw(), vk::Handle::as_raw(probe_pipeline) | part);
                        for _ in 0..times {
                            work.record_with_desc_state(commands, &mut desc_state)?;
                        }
                    }
                } else {
                    work.record_with_desc_state(commands, &mut desc_state)?;
                }
                if matches!(command, Command::CopyDepthFromImage(_) | Command::Ambient(_)) {
                    desc_state.invalidate_all();
                }
                if matches!(
                    command,
                    Command::Dispatch { .. } | Command::DispatchIndirect { .. }
                ) {
                    crate::target_layout::note_compute_dispatch();
                }
                dirty = dirty.union(crate::stream_opt::command_work_stages(command));
                domains.note_command(command);
                ledger.command(command, null_binds.drops(command));
                continue;
            }
            if matches!(command, Command::EndRendering) {
                if merge_same_target
                    && !indirect_exact.is_pending()
                    && commands.pass_is_open()
                    && crate::stream_opt::pass_merge::may_wait(&deferred_pass_barriers, merge_held)
                    && run.is_empty()
                    && let Some(prev) = last_begin
                    && let Some(next_idx) = crate::stream_opt::pass_merge::mergeable_same_target_with_tags(
                        &self.commands,
                        tags_fast,
                        command_index,
                        prev,
                        crate::bisect::enabled,
                        |i| clamp.starts_batch(i),
                    )
                {
                    merge_skip_begin = Some(next_idx);
                    skipped_clears.clear();
                    skip_cursor = 0;
                    crate::barrier_census::note_same_target_merged(!deferred_pass_barriers.is_empty());
                    continue;
                }
                reopen_pending = None;
                last_begin = None;
                has_draw_in_pass = false;
                skipped_clears.clear();
                skip_cursor = 0;
                if commands.pass_is_open() {
                    commands.end_rendering();
                    push_close(commands, &mut open, &mut pending, &mut ledger, coalesce);
                }
                if !deferred_pass_barriers.is_empty() {
                    pending.push(commands, std::mem::take(&mut deferred_pass_barriers), coalesce);
                }
                continue;
            }
            if matches!(command, Command::BeginTarget { .. }) {
                if merge_skip_begin == Some(command_index) {
                    merge_skip_begin = None;
                    continue;
                }
                reopen_pending = None;
                draws_in_pass = 0;
                has_draw_in_pass = false;
                if commands.pass_is_open() {
                    commands.end_rendering();
                    push_close(commands, &mut open, &mut pending, &mut ledger, coalesce);
                }
                if !deferred_pass_barriers.is_empty() {
                    pending.push(commands, std::mem::take(&mut deferred_pass_barriers), coalesce);
                }
                // `VICTORY_PASS_SKIP_EMPTY`: a pass nothing is recorded in is not opened.
                if crate::stream_opt::pass_lean::empty_with_tags(
                    &self.commands,
                    tags_fast,
                    command_index,
                    crate::bisect::enabled,
                )
                    && crate::stream_opt::pass_lean::filled(command, crate::target_layout::get)
                {
                    crate::barrier_census::note_empty_pass(skip_empty);
                    if skip_empty && let Command::BeginTarget { extent, .. } = command {
                        last_begin = None;
                        skipped_clears.clear();
                        skip_cursor = 0;
                        let verdict = trail.begin((extent.width, extent.height));
                        last_viewport = last_viewport.filter(|_| verdict.viewport);
                        last_scissor = last_scissor.filter(|_| verdict.scissor);
                        // As the pass would: a later bind of no pipeline does not undo this one.
                        for again in [held.take(), held_sets.take()].into_iter().flatten() {
                            again.record_with_desc_state(commands, &mut desc_state)?;
                        }
                        continue;
                    }
                }
                flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger, &mut clamp, &mut open_tracker);
                // Only an `UNDEFINED` depth clear reads it: a pass with no depth is not scanned.
                let pass_cmp = matches!(command, Command::BeginTarget { depth: Some(_), .. })
                    .then(|| pass_depth_compare(&self.commands, command_index))
                    .flatten();
                let mut prepared = if let Command::BeginTarget {
                    color,
                    depth,
                    clear,
                    ..
                } = command
                {
                    let (barriers, color_from, depth_from) =
                        crate::stream_opt::begin_target_barriers(color, *depth);
                    let fused = crate::stream_opt::plan_fused_clears_with_tags(
                        &self.commands,
                        tags_fast,
                        command_index,
                        color,
                        *depth,
                        &color_from,
                        depth_from,
                        *clear,
                        default_depth_clear(pass_cmp),
                        true,
                    );
                    Some((barriers, color_from, depth_from, fused))
                } else {
                    None
                };
                if open_tracker.is_active()
                    && let Some((opens, ..)) = &mut prepared
                {
                    open_tracker.sync_from(&mut pending);
                    open_tracker.filter_open(opens);
                }
                let pre_skipped: &[usize] = prepared
                    .as_ref()
                    .map_or(&[], |(_, _, _, f)| f.skipped_indices.as_slice());
                // Title barriers (and a following graphics indirect clamp batch) in front of the
                // first draw go before the pass (`title_barrier`).
                let (early, early_clamp) = crate::title_barrier::before_draws_with_fused(
                    &self.commands,
                    command_index,
                    pre_skipped,
                    |i| clamp.starts_batch(i),
                );
                let mut front = Vec::new();
                // The attachments' transitions go to the driver before what is in `front`, or with
                // it when none of them waits for anything (`record_begin_target_prepared`).
                if let Some((opens, ..)) = &prepared {
                    ledger.images(opens);
                    if !opens.iter().all(|b| matches!(b, Barrier::Image { src, .. } if src.is_empty())) {
                        ledger.flush();
                    }
                }
                let starts_batch = |i: usize| clamp_plan.batch_at(i).is_some();
                for &index in &early {
                    use crate::title_barrier::{NarrowCtx, kept, narrowed_full_cow};
                    let Command::Barrier(barriers) = &self.commands[index] else { continue };
                    if enhanced_ranged.as_ref().is_some_and(|e| e.drops(index)) {
                        crate::barrier_census::title(crate::barrier_census::Fate::Ranges);
                        continue;
                    }
                    let titled = indirect_exact.title(&self.commands, index, barriers, false);
                    if let Some(barriers) = kept(index, &titled, ranged.as_ref(), elide.as_ref()) {
                        clamp.note_barriers(&barriers);
                        let narrowed = narrowed_full_cow(
                            &barriers,
                            &mut dirty,
                            || {
                                last_cond
                                    .get_or_insert_with(|| {
                                        crate::stream_opt::last_conditional_index_with_tags(
                                            &self.commands,
                                            tags_fast,
                                            stream_has_cond,
                                        )
                                    })
                                    .is_some_and(|last| last > index)
                            },
                            &mut clamp,
                            NarrowCtx {
                                commands: &self.commands,
                                index,
                                domains: &mut domains,
                                allow_drop: true,
                                allow_dst: true,
                                elide: elide.as_ref(),
                                starts_batch: &starts_batch,
                                ledger: &mut ledger,
                                later: later.as_ref(),
                                disjoint: None,
                            },
                        );
                        indirect_exact.note_emitted_barriers(&narrowed);
                        clamp.note_post_satisfied(&narrowed);
                        if !narrowed.is_empty() {
                            if front.is_empty() {
                                let close = crate::title_barrier::empty_close_order(command);
                                ledger.issued(&close);
                                front.push(close);
                            }
                            for &b in narrowed.iter() {
                                crate::stream_opt::coalesce_one(&mut front, b);
                            }
                        } else {
                            crate::title_barrier::note_empty_close_skipped();
                        }
                    }
                }
                if let Some(b) =
                    indirect_exact.before_pass(&self.commands, command_index, &early, false, &mut ledger)
                {
                    crate::stream_opt::coalesce_one(&mut front, b);
                }
                let post_already_merged = !front.is_empty() || !pending.is_empty();
                let took_lazy_post = clamp.take_lazy_post(post_already_merged);
                if took_lazy_post {
                    crate::stream_opt::coalesce_one(&mut front, crate::indirect_clamp::POST);
                    crate::barrier_census::clamp_post();
                    ledger.issued(&crate::indirect_clamp::POST);
                }
                if let Some(batch_idx) = early_clamp {
                    early_clamps.push(batch_idx);
                    crate::title_barrier::note_before_pass_clamp();
                }
                let (skips, front_merged) = record_begin_target_prepared(
                    command,
                    commands,
                    &self.commands,
                    command_index,
                    pass_cmp,
                    None,
                    true,
                    prepared,
                    &mut open,
                    &mut pending,
                    coalesce,
                    front,
                    |commands| {
                        if let Some(batch_idx) = early_clamp
                            && clamp.run(commands, batch_idx, dirty, None)
                        {
                            ledger.clamp_with_post(clamp.drains(), false, !clamp.lazy_post_enabled());
                            if clamp.take_lazy_post(false) {
                                commands.barrier(&[crate::indirect_clamp::POST]);
                                crate::barrier_census::clamp_post();
                                ledger.issued(&crate::indirect_clamp::POST);
                                ledger.flush();
                            }
                            for again in last_cbind.into_iter().chain(last_cpush.iter().copied()) {
                                again.record_with_desc_state(commands, &mut desc_state)?;
                            }
                            dirty = dirty.union(crate::stream_opt::WorkStages::COMPUTE);
                            domains.note_stages(crate::stream_opt::WorkStages::COMPUTE);
                        }
                        Ok(())
                    },
                )?;
                skipped_clears = skips;
                open_tracker.sync_from(&mut pending);
                if let Command::BeginTarget { color, depth, .. } = command {
                    open_tracker.note_begin_target(color, *depth);
                }
                if took_lazy_post && !post_already_merged && front_merged {
                    clamp.note_post_merged();
                }
                ledger.graphics();
                crate::title_barrier::merge_skips(&mut skipped_clears, &early);
                skip_cursor = 0;
                last_begin = Some(command);
                // The title's viewport and scissor outlive a change of target
                // (D3D12 state), and the pass just set its whole area over
                // them: what the title set last is put back (a viewport set
                // before `OMSetRenderTargets` was lost here) -- unless a draw
                // already used it for a target of another size and the title
                // stated nothing since (`viewport_trail`).
                if let Command::BeginTarget { extent, .. } = command {
                    let verdict = trail.begin((extent.width, extent.height));
                    if !verdict.viewport {
                        last_viewport = None;
                    }
                    if !verdict.scissor {
                        last_scissor = None;
                    }
                    crate::viewport_trail::warn_if_small(&trail, (extent.width, extent.height), verdict.other_extent);
                }
                for again in [last_viewport, last_scissor].into_iter().flatten() {
                    again.record_with_desc_state(commands, &mut desc_state)?;
                }
                commands.set_stencil_reference(stencil_reference);
                if let Some(bind) = held.take() {
                    bind.record(commands)?;
                }
                if let Some(sets) = held_sets.take() {
                    sets.record_with_desc_state(commands, &mut desc_state)?;
                }
                dirty = dirty.union(crate::stream_opt::WorkStages::GRAPHICS);
                domains.note_stages(crate::stream_opt::WorkStages::GRAPHICS);
                continue;
            }
            if matches!(command, Command::BeginRendering { .. }) {
                reopen_pending = None;
                last_begin = None;
                draws_in_pass = 0;
                has_draw_in_pass = false;
                skipped_clears.clear();
                skip_cursor = 0;
                if clamp.take_lazy_post(!pending.is_empty()) {
                    pending.push_slice(commands, &[crate::indirect_clamp::POST], coalesce);
                    crate::barrier_census::clamp_post();
                    ledger.issued(&crate::indirect_clamp::POST);
                }
                if let Some(b) =
                    indirect_exact.before_pass(&self.commands, command_index, &[], false, &mut ledger)
                {
                    pending.push_slice(commands, &[b], coalesce);
                }
                pending.flush(commands);
                open_tracker.sync_from(&mut pending);
                open_tracker.note_command(command);
                ledger.disable();
                command.record_with_desc_state(commands, &mut desc_state)?;
                commands.set_stencil_reference(stencil_reference);
                if let Some(bind) = held.take() {
                    bind.record(commands)?;
                }
                if let Some(sets) = held_sets.take() {
                    sets.record_with_desc_state(commands, &mut desc_state)?;
                }
                dirty = dirty.union(crate::stream_opt::WorkStages::GRAPHICS);
                domains.note_stages(crate::stream_opt::WorkStages::GRAPHICS);
                continue;
            }
            let is_draw_cmd = crate::stream_opt::is_draw(command);
            let needs_pass = is_draw_cmd
                || matches!(
                    command,
                    Command::BeginQuery { .. } | Command::BeginConditional { .. }
                );
            if needs_pass
                && !commands.pass_is_open()
                && let Some(begin) = reopen_pending.take()
            {
                flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger, &mut clamp, &mut open_tracker);
                if clamp.take_lazy_post(!pending.is_empty()) {
                    pending.push_slice(commands, &[crate::indirect_clamp::POST], coalesce);
                    crate::barrier_census::clamp_post();
                    ledger.issued(&crate::indirect_clamp::POST);
                }
                if let Some(b) = indirect_exact.before_pass(
                    &self.commands,
                    command_index,
                    &[],
                    redirected.is_some(),
                    &mut ledger,
                ) {
                    pending.push_slice(commands, &[b], coalesce);
                }
                ledger.opens(begin);
                ledger.graphics();
                record_begin_target(
                    begin,
                    commands,
                    &self.commands,
                    command_index,
                    None,
                    None,
                    false,
                    &mut open,
                    &mut pending,
                    coalesce,
                    Vec::new(),
                );
                if let Command::BeginTarget { color, depth, .. } = begin {
                    open_tracker.sync_from(&mut pending);
                    open_tracker.note_begin_target(color, *depth);
                }
                commands.set_stencil_reference(stencil_reference);
                for again in [last_viewport, last_scissor, last_bind, last_sets]
                    .into_iter()
                    .flatten()
                {
                    again.record_with_desc_state(commands, &mut desc_state)?;
                }
                if last_bind.is_none() {
                    commands.bind_graphics(false);
                }
                held = None;
                held_sets = None;
                has_draw_in_pass = false;
            }
            if is_draw_cmd {
                trail.draw();
                if draw_limit.is_some_and(|lim| draws_in_pass >= lim) {
                    continue;
                }
                draws_in_pass += 1;
            }
            if needs_pass {
                has_draw_in_pass = true;
            }
            let tight_v2 = crate::command::barrier_tight_v2::enabled();
            let non_flushing = if tight_v2 {
                crate::command::barrier_tight_v2::is_non_flushing_state(command)
            } else {
                crate::stream_opt::is_pure_state(command)
            };
            if !non_flushing && !commands.pass_is_open() {
                if let Some(b) = indirect_exact.before_work(command, redirected.is_some(), &mut ledger) {
                    pending.push_slice(commands, &[b], coalesce);
                }
                pending.flush(commands);
            } else if tight_v2
                && matches!(command, Command::WriteTimestamp { .. })
                && !pending.is_empty()
                && !commands.pass_is_open()
            {
                crate::command::barrier_tight_v2::note_timestamp_kept_pending();
            }
            match command {
                Command::BindPipeline {
                    point: vk::PipelineBindPoint::GRAPHICS,
                    pipeline,
                    ..
                } => {
                    last_bind = (*pipeline != vk::Pipeline::null()).then_some(command);
                }
                Command::BindDescriptorSets {
                    point: vk::PipelineBindPoint::GRAPHICS,
                    ..
                }
                | Command::PushDescriptorBuffer {
                    point: vk::PipelineBindPoint::GRAPHICS,
                    ..
                } => last_sets = Some(command),
                Command::SetViewport(v) => {
                    last_viewport = Some(command);
                    trail.set_viewport(v);
                }
                Command::SetScissor(r) => {
                    last_scissor = Some(command);
                    trail.set_scissor(r);
                }
                Command::SetStencilReference(reference) => stencil_reference = *reference,
                Command::BindPipeline {
                    point: vk::PipelineBindPoint::COMPUTE,
                    pipeline,
                    ..
                } => {
                    last_cbind = (*pipeline != vk::Pipeline::null()).then_some(command);
                    clamp.note_compute_bind(*pipeline);
                }
                Command::PushConstants { stages, .. } if stages.contains(vk::ShaderStageFlags::COMPUTE) => {
                    crate::indirect_clamp::keep_push(&mut last_cpush, command);
                }
                _ => {}
            }
            let emitted = redirected.as_ref().unwrap_or(command);
            if draw_stats
                && is_draw_cmd
                && (commands.can_draw() || commands.can_draw_mesh())
                && let Some(t) = timing.as_deref_mut()
            {
                t.draws_draw(commands.raw(), emitted, commands.can_draw_mesh(), &open);
            }
            // A pass `BeginTarget` opened with a mesh pipeline bound: what `repeat_probe::draws` can open again.
            if is_draw_cmd
                && last_begin.is_some()
                && commands.can_draw_mesh()
                && let Some(label) = draw_probe.wants(emitted, &open)
                && let Some(t) = timing.as_deref_mut()
            {
                use crate::repeat_probe::draws::{Put, record};
                let scissors = if let Some(Command::SetScissor(r)) = last_scissor { r.len() } else { 1 };
                record(commands, t, label, &open, scissors, |put| {
                    if put == Put::Draw {
                        return emitted.record_with_desc_state(commands, &mut desc_state);
                    }
                    commands.set_stencil_reference(stencil_reference);
                    for again in [last_viewport, last_scissor, last_bind, last_sets].into_iter().flatten() {
                        again.record_with_desc_state(commands, &mut desc_state)?;
                    }
                    Ok(())
                })?;
            } else if !bound_buffers.redundant(emitted) {
                emitted.record_with_desc_state(commands, &mut desc_state)?;
            }
            if is_draw_cmd {
                crate::target_layout::note_graphics_draw();
            } else if matches!(
                command,
                Command::Dispatch { .. } | Command::DispatchIndirect { .. }
            ) {
                crate::target_layout::note_compute_dispatch();
            }
            if !(tight_v2 && matches!(command, Command::WriteTimestamp { .. })) {
                open_tracker.sync_from(&mut pending);
                open_tracker.note_command(command);
                dirty = dirty.union(crate::stream_opt::command_work_stages(command));
                domains.note_command(command);
                null_binds.note(command);
                ledger.command(command, null_binds.drops(command));
            }
            match command {
                Command::BindPipeline {
                    point: vk::PipelineBindPoint::GRAPHICS,
                    pipeline,
                    ..
                } => {
                    if commands.pass_is_open() {
                        commands.bind_graphics(*pipeline != vk::Pipeline::null());
                    } else if *pipeline == vk::Pipeline::null() {
                        held = None;
                    } else {
                        held = Some(command);
                    }
                }
                Command::BindDescriptorSets {
                    point: vk::PipelineBindPoint::GRAPHICS,
                    ..
                }
                | Command::PushDescriptorBuffer {
                    point: vk::PipelineBindPoint::GRAPHICS,
                    ..
                } if held.is_some() && !commands.pass_is_open() => {
                    held_sets = Some(command);
                }
                _ => {}
            }
        }
        if draw_stats && let Some(t) = timing.as_deref_mut() {
            t.draws_finish(commands.raw());
        }
        if commands.pass_is_open() {
            commands.end_rendering();
        }
        if open.has_attachments() {
            push_close(commands, &mut open, &mut pending, &mut ledger, coalesce);
        }
        if !deferred_pass_barriers.is_empty() {
            pending.push(commands, std::mem::take(&mut deferred_pass_barriers), coalesce);
        }
        if !run.is_empty() {
            flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger, &mut clamp, &mut open_tracker);
        }
        clamp.finish_lazy_post();
        if let Some(b) = indirect_exact.at_end() {
            pending.push_slice(commands, &[b], coalesce);
        }
        pending.flush(commands);
        if let Some(w) = crumbs {
            w.close(commands.raw(), crumb_open);
        }
        if let Some(t) = timing {
            t.finish(commands.raw());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
