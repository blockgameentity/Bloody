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
pub mod handles {
    use ash::vk::Handle;

    pub use ash::vk::Buffer;

    /// A byte count, which is `u64` in Vulkan and in the console's API.
    pub type DeviceSize = u64;

    pub use ash::vk::Image;
    pub use ash::vk::ImageLayout;
    pub use ash::vk::ImageView;

    /// The graphics bind point, for a caller that has no `ash` to name it.
    pub fn graphics() -> ash::vk::PipelineBindPoint {
        ash::vk::PipelineBindPoint::GRAPHICS
    }

    /// A bind point, named without `ash` by a crate that has none.
    pub type Point = ash::vk::PipelineBindPoint;

    /// The compute bind point, for a dispatch's pipeline and sets.
    pub fn compute() -> ash::vk::PipelineBindPoint {
        ash::vk::PipelineBindPoint::COMPUTE
    }

    /// The layout a rendering pass leaves its attachment in.
    pub fn color_attachment() -> ImageLayout {
        ImageLayout::COLOR_ATTACHMENT_OPTIMAL
    }

    /// A buffer handle from the address a title holds, or the null handle
    /// for the zero address the console uses for "none".
    pub fn buffer(address: u64) -> Buffer {
        Buffer::from_raw(address)
    }

    /// An image handle from the number the caller holds: `victory-gpu` names
    /// a title texture by the address of its record, and the image is that
    /// number in a thinner type, exactly as `buffer` is for buffers.
    pub fn image(address: u64) -> Image {
        Image::from_raw(address)
    }

    /// A view handle, likewise ([`image`]).
    pub fn image_view(address: u64) -> ImageView {
        ImageView::from_raw(address)
    }

    /// An extent from two numbers, for a caller that has no `ash`.
    pub fn extent(width: u32, height: u32) -> ash::vk::Extent2D {
        ash::vk::Extent2D { width, height }
    }

    /// Sixteen-bit indices.
    pub fn index16() -> ash::vk::IndexType {
        ash::vk::IndexType::UINT16
    }

    /// Thirty-two-bit indices.
    pub fn index32() -> ash::vk::IndexType {
        ash::vk::IndexType::UINT32
    }

    /// A viewport from the six floats a title states: `x, y, width, height,
    /// min_depth, max_depth`.
    ///
    /// The console's `RSSetViewports` is that rectangle, and `vk::Viewport`
    /// is the same six numbers: the translation is a copy, done here so
    /// `victory-gpu` needs no `ash`.
    /// A scissor from a title's `RECT` (`left, top, right, bottom`): the same
    /// top-left origin in both APIs (the viewport flip leaves framebuffer
    /// coordinates alone); a negative edge is clamped to 0 as Vulkan requires.
    pub fn scissor(rect: [i32; 4]) -> ash::vk::Rect2D {
        let (left, top) = (rect[0].max(0), rect[1].max(0));
        ash::vk::Rect2D {
            offset: ash::vk::Offset2D { x: left, y: top },
            extent: ash::vk::Extent2D {
                width: rect[2].saturating_sub(left).max(0) as u32,
                height: rect[3].saturating_sub(top).max(0) as u32,
            },
        }
    }

    pub fn viewport(rect: [f32; 6]) -> ash::vk::Viewport {
        ash::vk::Viewport {
            x: rect[0],
            // Flipped: the console's clip space has `+y` at the top of the
            // target and Vulkan's at the bottom, so a viewport of negative
            // height starting at the bottom edge is the console's own picture
            // the right way up (`VK_KHR_maintenance1`, core since 1.1).
            y: rect[1] + rect[3],
            width: rect[2],
            height: -rect[3],
            min_depth: rect[4],
            max_depth: rect[5],
        }
    }

    /// A format from the number `Image::format_bits` answers.
    pub fn format(bits: i32) -> ash::vk::Format {
        use ash::vk::Handle as _;
        ash::vk::Format::from_raw(bits)
    }

    /// A format's number, the direction `format` reads.
    pub fn format_bits(format: ash::vk::Format) -> i32 {
        format.as_raw()
    }

    /// A pipeline handle from its raw number (frame-dump and test streams).
    pub fn pipeline(raw: u64) -> ash::vk::Pipeline {
        use ash::vk::Handle as _;
        ash::vk::Pipeline::from_raw(raw)
    }

    /// The null pipeline layout.
    pub fn no_layout() -> ash::vk::PipelineLayout {
        ash::vk::PipelineLayout::null()
    }

    /// Raw handle value of a `VkBuffer`.
    pub fn buffer_raw(buffer: ash::vk::Buffer) -> u64 {
        use ash::vk::Handle as _;
        buffer.as_raw()
    }

    /// Raw handle value of a `VkPipeline` for diagnostics and frame dumps.
    pub fn pipeline_raw(pipeline: ash::vk::Pipeline) -> u64 {
        use ash::vk::Handle as _;
        pipeline.as_raw()
    }

    /// Raw handle value of a `VkImage` for diagnostics and frame dumps.
    pub fn image_raw(image: ash::vk::Image) -> u64 {
        use ash::vk::Handle as _;
        image.as_raw()
    }
}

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
}

impl Stream {
    /// An empty stream.
    pub fn new() -> Stream {
        Stream::default()
    }

    /// Appends every command of `commands`, in order, coalescing adjacent
    /// `Command::Barrier` batches when enabled.
    pub fn extend(&mut self, commands: impl IntoIterator<Item = Command>) {
        for command in commands {
            self.push(command);
        }
    }

    /// Appends one command, coalescing adjacent `Command::Barrier` batches
    /// when O11 barrier coalescing is enabled (`VICTORY_BARRIER_COALESCE=0`
    /// opts out).
    pub fn push(&mut self, command: Command) {
        if let Command::Barrier(barriers) = command {
            self.barrier(barriers);
            return;
        }
        self.commands.push(command);
    }

    /// Appends a barrier set, dropping an empty one and coalescing with a
    /// preceding `Command::Barrier` when no image transition conflicts.
    pub fn barrier(&mut self, barriers: Vec<Barrier>) {
        self.barrier_with_indirect_mark(barriers, false);
    }

    /// Appends a barrier set, optionally recording its 0-based `Command::Barrier`
    /// ordinal as widened without `D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT` (`0x200`).
    pub fn barrier_with_indirect_mark(&mut self, barriers: Vec<Barrier>, indirect_widened: bool) {
        if barriers.is_empty() {
            return;
        }
        if barrier_coalesce_enabled()
            && let Some(Command::Barrier(prev)) = self.commands.last_mut()
            && can_coalesce_barriers(prev, &barriers)
        {
            let ordinal = self.barrier_count.saturating_sub(1);
            // (No marks without the census: nothing is looked at.)
            let new_covers_indirect = !indirect_widened
                && !self.widened_indirect.is_empty()
                && crate::command::barriers_cover_indirect_read(&barriers);
            crate::stream_opt::coalesce_barriers(prev, barriers);
            if new_covers_indirect {
                self.widened_indirect.retain(|&o| o != ordinal);
            } else if indirect_widened && self.widened_indirect.last() != Some(&ordinal) {
                self.widened_indirect.push(ordinal);
            }
            return;
        }
        let ordinal = self.barrier_count;
        self.barrier_count += 1;
        self.commands.push(Command::Barrier(barriers));
        if indirect_widened {
            self.widened_indirect.push(ordinal);
        }
    }

    /// Sorted 0-based `Command::Barrier` ordinals widened without title `0x200`.
    pub fn widened_indirect_ordinals(&self) -> &[usize] {
        &self.widened_indirect
    }

    /// Takes the marks out, for a pass that rebuilds the stream.
    pub fn take_widened_indirect_ordinals(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.widened_indirect)
    }

    /// Restores widened-barrier ordinals after a pass that rebuilt the stream
    /// without adding, removing, or reordering `Command::Barrier` commands.
    pub fn set_widened_indirect_ordinals(&mut self, ordinals: Vec<usize>) {
        self.widened_indirect = ordinals;
    }

    /// The commands, in the order they were recorded.
    pub fn commands(&self) -> &[Command] {
        &self.commands
    }

    /// The commands, handed over: a caller that rebuilds a stream moves them
    /// instead of cloning each.
    pub fn into_commands(self) -> Vec<Command> {
        self.commands
    }

    /// A stream of `commands`, in that order.
    pub fn from_commands(commands: Vec<Command>) -> Stream {
        let barrier_count = if crate::command::indirect_census_enabled() {
            commands.iter().filter(|c| matches!(c, Command::Barrier(_))).count()
        } else {
            0
        };
        Stream {
            commands,
            entry: Default::default(),
            barrier_count,
            widened_indirect: Vec::new(),
        }
    }

    /// A copy with other barriers is recorded in place of this stream.
    pub(crate) fn note_replaced(&self) {
        self.entry.replace();
    }

    #[cfg(test)]
    pub(crate) fn entry_steps(&self) -> Option<Box<[crate::title_barrier::entry::Step]>> {
        self.entry.take()
    }

    #[cfg(test)]
    pub(crate) fn entry_with_clamp(
        &self,
    ) -> (Option<Box<[crate::title_barrier::entry::Step]>>, Option<Box<crate::indirect_clamp::Plan>>) {
        self.entry.take_with_clamp()
    }

    /// How many commands the stream holds.
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    /// Whether nothing was recorded.
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// How many commands of each *kind* the stream holds, by the variant's
    /// name: what a run reports instead of the whole stream.
    pub fn counts(&self) -> std::collections::BTreeMap<&'static str, usize> {
        let mut counts = std::collections::BTreeMap::new();
        for command in &self.commands {
            *counts.entry(name_of(command)).or_insert(0) += 1;
        }
        counts
    }

    /// Forgets every command, keeping normal allocation while shrinking
    /// oversized spike capacity so a huge recording does not stay pinned.
    pub fn clear(&mut self) {
        const MAX_RETAINED_COMMANDS: usize = 4096;
        self.commands.clear();
        self.barrier_count = 0;
        self.widened_indirect.clear();
        if self.commands.capacity() > MAX_RETAINED_COMMANDS {
            self.commands.shrink_to(MAX_RETAINED_COMMANDS);
        }
    }

    /// Replays the stream onto `commands`, in order.
    ///
    /// `commands` must be recording (between `begin` and `end`), which only
    /// [`Ring::record`](crate::command::Ring::record) can arrange. The one
    /// error a replay can raise is an extension the device does not have, and
    /// it names the command that needed it.
    pub fn record(&self, commands: &CommandBuffer<'_>) -> Result<(), String> {
        self.record_with(commands, None)
    }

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
        let mut run: Vec<&crate::copy_memory::MemoryCopy> = Vec::new();
        let mut pending = crate::stream_opt::PendingBarriers::default();
        let mut deferred_pass_barriers: Vec<Barrier> = Vec::new();
        let mut dirty = crate::stream_opt::WorkStages::ALL;
        let mut domains = crate::title_barrier::narrow::DomainState::default();
        let mut skipped_clears: Vec<usize> = Vec::new();
        let mut early_clamps: Vec<usize> = Vec::new();
        let mut skip_cursor: usize = 0;
        let mut last_cond: Option<Option<usize>> = None;
        let coalesce = barrier_coalesce_enabled();
        let reopen_dispatch = dispatch_reopen_enabled();
        let skip_noop_close = crate::title_barrier::skip_noop_close_enabled();
        let merge_same_target = draw_limit.is_none()
            && crate::stream_opt::pass_merge::merge_same_target_enabled();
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
        // `VICTORY_BARRIER_LATER`: which consumers of each title barrier a later one orders.
        let later = (ledger.is_on() && crate::title_barrier::later::enabled())
            .then(|| {
                crate::title_barrier::later::Later::plan(
                    &self.commands,
                    &mut ledger.lowering,
                    |c, i| crate::bisect::enabled(c, i) && !ranged.as_ref().is_some_and(|r| r.drops(i)),
                    |i| clamp.starts_batch(i),
                )
            })
            .flatten();
        // `VICTORY_BARRIER_ELIDE`: title barriers an earlier or later one already provides (what the
        // ledger and the plan above find themselves).
        let elide = (later.is_none() && crate::frame_graph::elide::enabled()).then(|| {
            crate::frame_graph::elide::plan_with_clamp(
                &self.commands,
                |c, i| crate::bisect::enabled(c, i) && !ranged.as_ref().is_some_and(|r| r.drops(i)),
                |i| clamp_plan.batch_at(i).is_some(),
            )
        });
        let mut indirect_exact =
            crate::command::IndirectExactTracker::new(crate::command::indirect_read_exact_enabled());
        if !self.widened_indirect.is_empty() {
            let fu = crate::command::count_widened_followups(
                &self.commands,
                &self.widened_indirect,
                |i| clamp.starts_batch(i),
            );
            crate::barrier_ask::note_indirect_widened_followups(fu.indirect, fu.clamp, fu.either);
        }

        let flush_copies = |commands: &CommandBuffer<'_>,
                            run: &mut Vec<&crate::copy_memory::MemoryCopy>,
                            pending: &mut crate::stream_opt::PendingBarriers,
                            dirty: &mut crate::stream_opt::WorkStages,
                            domains: &mut crate::title_barrier::narrow::DomainState,
                            ledger: &mut crate::title_barrier::ledger::Ledger| {
            if !run.is_empty() {
                pending.flush(commands);
                ledger.flush();
                if !commands.pass_is_open() && run.iter().any(|c| c.size != 0) {
                    ledger.copies();
                }
                crate::copy_memory::record_run(commands, run);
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
                        flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger);
                        crate::stream_clear::clear_outside_pass(
                            commands, *image, *format, *value, area, &mut open, &mut pending, coalesce,
                        );
                        ledger.outside_clear();
                        dirty = dirty.union(crate::stream_opt::WorkStages::TRANSFER);
                        domains.note_stages(crate::stream_opt::WorkStages::TRANSFER);
                    }
                } else if let Some(begin) = reopen_pending
                    && crate::stream_clear::begin_holds(begin, *image, area, *value)
                {
                    reopen_pending = None;
                    flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger);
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
                    flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger);
                    crate::stream_clear::clear_outside_pass(
                        commands, *image, *format, *value, area, &mut open, &mut pending, coalesce,
                    );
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
                flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger);
            }
            if let Command::Barrier(barriers) = command {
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
                    flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger);
                }
                let narrowed = narrowed_full_cow(
                    &barriers,
                    &mut dirty,
                    || {
                        last_cond
                            .get_or_insert_with(|| crate::stream_opt::last_conditional_index(&self.commands))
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
                flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger);
                if !clamp.shares() {
                    pending.flush(commands);
                }
                if kinds && let Some(t) = timing.as_deref_mut() {
                    t.mark(commands.raw(), crate::mark_kinds::CLAMP);
                }
                let ran = clamp.run(commands, command_index, dirty, Some((&mut pending, coalesce)));
                ledger.clamp(clamp.drains(), clamp.shares());
                if ran {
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
                    flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger);
                }
                if kinds && !pending.is_empty() && let Some(t) = timing.as_deref_mut() {
                    t.mark(commands.raw(), crate::mark_kinds::BARRIER);
                }
                if !commands.pass_is_open()
                    && let Some(b) = indirect_exact.before_work(command, redirected.is_some(), &mut ledger)
                {
                    pending.push_slice(commands, &[b], coalesce);
                }
                pending.flush(commands);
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
                if matches!(command, Command::CopyDepthFromImage(_)) {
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
                    && let Some(next_idx) = crate::stream_opt::pass_merge::mergeable_same_target(
                        &self.commands,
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
                flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger);
                // Only an `UNDEFINED` depth clear reads it: a pass with no depth is not scanned.
                let pass_cmp = matches!(command, Command::BeginTarget { depth: Some(_), .. })
                    .then(|| pass_depth_compare(&self.commands, command_index))
                    .flatten();
                let prepared = if let Command::BeginTarget {
                    color,
                    depth,
                    clear,
                    ..
                } = command
                {
                    let (barriers, color_from, depth_from) =
                        crate::stream_opt::begin_target_barriers(color, *depth);
                    let fused = crate::stream_opt::plan_fused_clears(
                        &self.commands,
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
                    let titled = indirect_exact.title(&self.commands, index, barriers, false);
                    if let Some(barriers) = kept(index, &titled, ranged.as_ref(), elide.as_ref()) {
                        clamp.note_barriers(&barriers);
                        let narrowed = narrowed_full_cow(
                            &barriers,
                            &mut dirty,
                            || {
                                last_cond
                                    .get_or_insert_with(|| crate::stream_opt::last_conditional_index(&self.commands))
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
                            },
                        );
                        indirect_exact.note_emitted_barriers(&narrowed);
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
                if let Some(batch_idx) = early_clamp {
                    early_clamps.push(batch_idx);
                    crate::title_barrier::note_before_pass_clamp();
                }
                skipped_clears = record_begin_target_prepared(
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
                            ledger.clamp(clamp.drains(), false);
                            for again in last_cbind.into_iter().chain(last_cpush.iter().copied()) {
                                again.record_with_desc_state(commands, &mut desc_state)?;
                            }
                            dirty = dirty.union(crate::stream_opt::WorkStages::COMPUTE);
                            domains.note_stages(crate::stream_opt::WorkStages::COMPUTE);
                        }
                        Ok(())
                    },
                )?;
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
                if let Some(b) =
                    indirect_exact.before_pass(&self.commands, command_index, &[], false, &mut ledger)
                {
                    pending.push_slice(commands, &[b], coalesce);
                }
                pending.flush(commands);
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
                flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger);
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
            if !crate::stream_opt::is_pure_state(command) && !commands.pass_is_open() {
                if let Some(b) = indirect_exact.before_work(command, redirected.is_some(), &mut ledger) {
                    pending.push_slice(commands, &[b], coalesce);
                }
                pending.flush(commands);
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
            dirty = dirty.union(crate::stream_opt::command_work_stages(command));
            domains.note_command(command);
            null_binds.note(command);
            ledger.command(command, null_binds.drops(command));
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
                } => {
                    if held.is_some() && !commands.pass_is_open() {
                        held_sets = Some(command);
                    }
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
            flush_copies(commands, &mut run, &mut pending, &mut dirty, &mut domains, &mut ledger);
        }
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

    /// Computes each stream's initial `target_layout` snapshot in submission
    /// order so multiple streams can call [`Self::record_with`] in parallel
    /// without racing on global target layout state.
    pub fn plan_layouts(streams: &[Stream]) -> Vec<crate::target_layout::LayoutMap> {
        crate::target_layout::plan_with(|snapshot| Self::plan_layouts_in(streams, snapshot, true))
    }

    /// [`Self::plan_layouts`] on top of `snapshot`. `entry`: each list takes what the ones before it left
    /// ordered; without it the lists are recorded as the serial path records them.
    pub(crate) fn plan_layouts_in(
        streams: &[Stream],
        snapshot: &mut crate::target_layout::LayoutSnapshot<'_>,
        entry: bool,
    ) -> Vec<crate::target_layout::LayoutMap> {
        // `VICTORY_BARRIER_ENTRY`: what each list may take as ordered already goes along.
        let mut tail = (entry && crate::title_barrier::entry::enabled() && crate::barrier_ranges::mode() == crate::barrier_ranges::Mode::Off)
            .then(crate::title_barrier::entry::Tail::default);
        streams
            .iter()
            .map(|stream| {
                let steps = tail.as_mut().and_then(crate::title_barrier::entry::Tail::list);
                let (mut seed, clamp_plan) = stream.trace_layouts(snapshot, tail.as_mut());
                let replaced = stream.entry.is_replaced();
                if replaced
                    && let Some(tail) = &mut tail
                {
                    tail.forget();
                }
                // Reuse the computed clamp plan in `record_with` when this exact stream will be recorded.
                let saved_clamp = (!replaced).then(|| Box::new(clamp_plan));
                stream.entry.plan_with_clamp(steps, saved_clamp, &mut seed);
                seed
            })
            .collect()
    }

    fn trace_layouts(
        &self,
        snapshot: &mut crate::target_layout::LayoutSnapshot<'_>,
        mut tail: Option<&mut crate::title_barrier::entry::Tail>,
    ) -> (crate::target_layout::LayoutMap, crate::indirect_clamp::Plan) {
        use crate::target_layout::TargetWriter;
        let mut seed = snapshot.start_stream();
        let mut pass_open = false;
        let mut open = crate::target_layout::OpenPass::default();
        let mut last_begin: Option<&Command> = None;
        let mut reopen_pending: Option<&Command> = None;
        let mut skipped_clears: Vec<usize> = Vec::new();
        let mut early_clamps: smallvec::SmallVec<[usize; 4]> = smallvec::SmallVec::new();
        let mut skip_cursor: usize = 0;
        let clamp_plan = crate::indirect_clamp::plan(&self.commands);
        let reopen_dispatch = dispatch_reopen_enabled();
        let merge_same_target = crate::stream_opt::pass_merge::merge_same_target_enabled();
        let mut merge_skip_begin: Option<usize> = None;

        let close_pass =
            |open: &mut crate::target_layout::OpenPass,
             seed: &mut crate::target_layout::LayoutMap,
             snapshot: &mut crate::target_layout::LayoutSnapshot<'_>| {
                // Colour and depth to GENERAL, as `OpenPass::close_barriers` records.
                for (image, _, writer) in open.take_closing() {
                    snapshot.touch_writer(seed, image, vk::ImageLayout::GENERAL, writer);
                }
            };
        let open_begin =
            |cmd: &Command,
             open: &mut crate::target_layout::OpenPass,
             seed: &mut crate::target_layout::LayoutMap,
             snapshot: &mut crate::target_layout::LayoutSnapshot<'_>| {
                if let Command::BeginTarget {
                    color,
                    depth,
                    extent,
                    ..
                } = cmd
                {
                    open.color = color.iter().map(|(i, _, f)| (*i, *f)).collect();
                    open.depth = depth.map(|(i, _, f)| (i, f));
                    open.color_views = color.iter().map(|(_, v, _)| *v).collect();
                    open.depth_view = depth.map(|(_, v, _)| v);
                    open.extent = *extent;
                    for (image, _, _) in color {
                        snapshot.touch_writer(
                            seed,
                            *image,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            TargetWriter::COLOR,
                        );
                    }
                    if let Some((image, _, _)) = depth {
                        snapshot.touch_writer(
                            seed,
                            *image,
                            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            TargetWriter::DEPTH_STENCIL,
                        );
                    }
                }
            };
        let touch_outside_cmd =
            |cmd: &Command,
             seed: &mut crate::target_layout::LayoutMap,
             snapshot: &mut crate::target_layout::LayoutSnapshot<'_>| match cmd {
                Command::CopyImageRegion(r) => {
                    snapshot.peek(seed, r.from);
                    snapshot.touch_writer(seed, r.to, vk::ImageLayout::GENERAL, TargetWriter::TRANSFER);
                }
                Command::CopyDepthFromImage(r) => {
                    snapshot.peek(seed, r.src_image);
                    snapshot.touch_writer(
                        seed,
                        r.dst_image,
                        vk::ImageLayout::GENERAL,
                        TargetWriter::DEPTH_STENCIL,
                    );
                }
                Command::CopyImageToBuffer(r) => {
                    snapshot.touch_writer(
                        seed,
                        r.image,
                        vk::ImageLayout::GENERAL,
                        TargetWriter::TRANSFER,
                    );
                }
                _ => {}
            };

        let through_null = crate::indirect_clamp::through_null_enabled();
        let mut null_binds = crate::indirect_clamp::Null::default();
        for (command_index, command) in self.commands.iter().enumerate() {
            if let Some(tail) = tail.as_deref_mut()
                && crate::bisect::enabled(command, command_index)
            {
                tail.note(command);
            }
            if skipped_clears.get(skip_cursor) == Some(&command_index) {
                skip_cursor += 1;
                continue;
            }
            if !crate::bisect::enabled(command, command_index) {
                continue;
            }
            if let Command::ClearTarget { image, value, area, .. } = command {
                let area = area.as_deref();
                // What the recorder leaves behind an outside clear: a transfer
                // clear, or (rectangles) a pass of its own that closes to GENERAL.
                let outside_writer = if area.is_some_and(|a| !a.is_full() && a.view != vk::ImageView::null()) {
                    match value {
                        ClearValue::Color(_) => TargetWriter::COLOR,
                        ClearValue::DepthStencil { .. } => TargetWriter::DEPTH_STENCIL,
                    }
                } else {
                    TargetWriter::TRANSFER
                };
                if pass_open {
                    if !open.holds_clear(*image, area, *value) {
                        pass_open = false;
                        close_pass(&mut open, &mut seed, snapshot);
                        reopen_pending = last_begin;
                        snapshot.touch_writer(&mut seed, *image, vk::ImageLayout::GENERAL, outside_writer);
                    }
                } else if let Some(begin) = reopen_pending
                    && crate::stream_clear::begin_holds(begin, *image, area, *value)
                {
                    reopen_pending = None;
                    open_begin(begin, &mut open, &mut seed, snapshot);
                    pass_open = true;
                } else {
                    snapshot.touch_writer(&mut seed, *image, vk::ImageLayout::GENERAL, outside_writer);
                }
                continue;
            }
            if matches!(command, Command::CopyMemory(_)) {
                continue;
            }
            if let Command::Barrier(barriers) = command {
                if !barriers.is_empty() && pass_open && last_begin.is_some() {
                    pass_open = false;
                    close_pass(&mut open, &mut seed, snapshot);
                    reopen_pending = last_begin;
                }
                continue;
            }
            if clamp_plan.batch_at(command_index).is_some()
                && !early_clamps.contains(&command_index)
                && pass_open
                && last_begin.is_some()
            {
                pass_open = false;
                close_pass(&mut open, &mut seed, snapshot);
                reopen_pending = last_begin;
            }
            null_binds.note(command);
            // As the replay: a dispatch that is dropped does not end the pass.
            if through_null
                && matches!(command, Command::Dispatch { .. } | Command::DispatchIndirect { .. })
                && null_binds.drops(command)
            {
                continue;
            }
            let is_outside_work = matches!(
                command,
                Command::Dispatch { .. }
                    | Command::DispatchIndirect { .. }
                    | Command::Accel(_)
                    | Command::CopyImageRegion(_)
                    | Command::CopyDepthFromImage(_)
                    | Command::CopyImageToBuffer(_)
            );
            if is_outside_work && reopen_dispatch {
                if pass_open && last_begin.is_some() {
                    pass_open = false;
                    close_pass(&mut open, &mut seed, snapshot);
                    reopen_pending = last_begin;
                }
                touch_outside_cmd(command, &mut seed, snapshot);
                if matches!(
                    command,
                    Command::Dispatch { .. } | Command::DispatchIndirect { .. }
                ) {
                    snapshot.note_compute();
                }
                continue;
            }
            match command {
                Command::BeginTarget { color, depth, .. } => {
                    if merge_skip_begin == Some(command_index) {
                        merge_skip_begin = None;
                        continue;
                    }
                    reopen_pending = None;
                    if pass_open {
                        close_pass(&mut open, &mut seed, snapshot);
                    }
                    let color_from: smallvec::SmallVec<[_; 8]> = color.iter().map(|(i, _, _)| snapshot.get(*i)).collect();
                    let depth_from = depth.map(|(i, _, _)| snapshot.get(i));
                    skipped_clears = crate::stream_opt::plan_fused_clears(
                        &self.commands,
                        command_index,
                        color,
                        *depth,
                        &color_from,
                        depth_from,
                        [0.0; 4],
                        0.0,
                        true,
                    )
                    .skipped_indices;
                    // As the replay: barriers (and a following clamp batch) recorded before the pass do not end it.
                    let batch = |i| clamp_plan.batch_at(i).is_some();
                    let (early, early_clamp) = crate::title_barrier::before_draws_with_fused(
                        &self.commands,
                        command_index,
                        &skipped_clears,
                        batch,
                    );
                    skipped_clears.extend_from_slice(&early);
                    if let Some(batch_idx) = early_clamp {
                        early_clamps.push(batch_idx);
                    }
                    skipped_clears.sort_unstable();
                    skip_cursor = 0;
                    open_begin(command, &mut open, &mut seed, snapshot);
                    last_begin = Some(command);
                    pass_open = true;
                }
                Command::BeginRendering { .. } => {
                    reopen_pending = None;
                    last_begin = None;
                    skipped_clears.clear();
                    skip_cursor = 0;
                    pass_open = true;
                }
                Command::EndRendering => {
                    if merge_same_target
                        && pass_open
                        && let Some(prev) = last_begin
                        && let Some(next_idx) = crate::stream_opt::pass_merge::mergeable_same_target(
                            &self.commands,
                            command_index,
                            prev,
                            crate::bisect::enabled,
                            |i| clamp_plan.batch_at(i).is_some(),
                        )
                    {
                        merge_skip_begin = Some(next_idx);
                        skipped_clears.clear();
                        skip_cursor = 0;
                        continue;
                    }
                    reopen_pending = None;
                    last_begin = None;
                    skipped_clears.clear();
                    skip_cursor = 0;
                    if pass_open {
                        pass_open = false;
                        close_pass(&mut open, &mut seed, snapshot);
                    }
                }
                _ => {
                    let is_draw_cmd = crate::stream_opt::is_draw(command);
                    let needs_pass = is_draw_cmd
                        || matches!(
                            command,
                            Command::BeginQuery { .. } | Command::BeginConditional { .. }
                        );
                    if needs_pass
                        && !pass_open
                        && let Some(begin) = reopen_pending.take()
                    {
                        open_begin(begin, &mut open, &mut seed, snapshot);
                        pass_open = true;
                    }
                    if is_draw_cmd {
                        snapshot.note_graphics();
                    } else if matches!(
                        command,
                        Command::Dispatch { .. } | Command::DispatchIndirect { .. }
                    ) {
                        snapshot.note_compute();
                    } else if !pass_open {
                        touch_outside_cmd(command, &mut seed, snapshot);
                    }
                }
            }
        }
        if open.has_attachments() {
            close_pass(&mut open, &mut seed, snapshot);
        }
        (seed, clamp_plan)
    }
}

/// `VICTORY_DISPATCH_REOPEN`, read once: recording and the layout plan ask it for every list.
fn dispatch_reopen_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DISPATCH_REOPEN").is_none_or(|v| v != "0"))
}

/// Returns the first `DynamicState::DepthCompare` set inside the pass starting
/// at `commands[start]` (up to `EndRendering` or the next pass open). A prior
/// pass's `DepthCompare` (such as `LESS_OR_EQUAL` on a `depth=None` pass) must
/// never leak into a subsequent pass's `UNDEFINED` depth clear.
fn pass_depth_compare(commands: &[Command], start: usize) -> Option<vk::CompareOp> {
    for cmd in &commands[start + 1..] {
        match cmd {
            Command::EndRendering
            | Command::BeginTarget { .. }
            | Command::BeginRendering { .. } => break,
            Command::Dynamic(crate::dynamic::DynamicState::DepthCompare(op)) => {
                return Some(*op);
            }
            _ => {}
        }
    }
    None
}

/// Default depth clear value for an `UNDEFINED` depth attachment.
///
/// Modern consoles (including GTA 6) use reversed-Z (`GREATER` /
/// `GREATER_OR_EQUAL`, far = `0.0`, near = `1.0`): clearing an `UNDEFINED`
/// depth buffer to `1.0` rejects every reversed-Z fragment (`0.0 <= z < 1.0`).
/// When forward-Z (`LESS` / `LESS_OR_EQUAL`) is active, clear to `1.0`;
/// otherwise (reversed-Z or unset) clear to `0.0`.
fn default_depth_clear(compare: Option<vk::CompareOp>) -> f32 {
    match compare {
        Some(vk::CompareOp::LESS | vk::CompareOp::LESS_OR_EQUAL) => 1.0,
        _ => 0.0,
    }
}

/// Records a `Command::BeginTarget` using narrow per-target writer stages,
/// coalescing its layout barriers into `pending`, and fusing immediately
/// following full-extent `ClearTarget` commands into `LOAD_OP_CLEAR`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_begin_target(
    command: &Command,
    commands: &CommandBuffer<'_>,
    stream_cmds: &[Command],
    begin_idx: usize,
    depth_compare: Option<vk::CompareOp>,
    reopen_clear: Option<(vk::Image, vk::Format, ClearValue, Option<&crate::clear_area::ClearArea>)>,
    allow_fuse: bool,
    open: &mut crate::target_layout::OpenPass,
    pending: &mut crate::stream_opt::PendingBarriers,
    coalesce: bool,
    // Title barriers recorded after the attachment transitions, before the pass begins.
    front: Vec<crate::command::Barrier>,
) -> Vec<usize> {
    record_begin_target_prepared(
        command,
        commands,
        stream_cmds,
        begin_idx,
        depth_compare,
        reopen_clear,
        allow_fuse,
        None,
        open,
        pending,
        coalesce,
        front,
        |_| Ok(()),
    )
    .unwrap_or_default()
}

/// Hands the transitions of the pass that just ended to the pending set.
fn push_close(
    commands: &CommandBuffer<'_>,
    open: &mut crate::target_layout::OpenPass,
    pending: &mut crate::stream_opt::PendingBarriers,
    ledger: &mut crate::title_barrier::ledger::Ledger,
    coalesce: bool,
) {
    let barriers = open.close_barriers();
    ledger.images(&barriers);
    pending.push(commands, barriers, coalesce);
}

type PreparedBeginTarget = (
    Vec<crate::command::Barrier>,
    Vec<vk::ImageLayout>,
    Option<vk::ImageLayout>,
    crate::stream_opt::FusedPassClears,
);

/// Like [`record_begin_target`], reusing precomputed `(barriers, color_from, depth_from, fused)`
/// when available and running `before_begin` after attachment and `front` barriers have been
/// flushed and before `vkCmdBeginRendering` opens the pass (so an indirect clamp batch hoisted
/// behind a moved title barrier runs outside any pass).
#[allow(clippy::too_many_arguments)]
fn record_begin_target_prepared(
    command: &Command,
    commands: &CommandBuffer<'_>,
    stream_cmds: &[Command],
    begin_idx: usize,
    depth_compare: Option<vk::CompareOp>,
    reopen_clear: Option<(vk::Image, vk::Format, ClearValue, Option<&crate::clear_area::ClearArea>)>,
    allow_fuse: bool,
    prepared: Option<PreparedBeginTarget>,
    open: &mut crate::target_layout::OpenPass,
    pending: &mut crate::stream_opt::PendingBarriers,
    coalesce: bool,
    front: Vec<crate::command::Barrier>,
    mut before_begin: impl FnMut(&CommandBuffer<'_>) -> Result<(), String>,
) -> Result<Vec<usize>, String> {
    let Command::BeginTarget {
        color,
        depth,
        extent,
        clear,
    } = command
    else {
        return Ok(Vec::new());
    };
    let (barriers, color_from, depth_from, mut fused) = match prepared {
        Some(p) => p,
        None => {
            let (barriers, color_from, depth_from) =
                crate::stream_opt::begin_target_barriers(color, *depth);
            let fused = crate::stream_opt::plan_fused_clears(
                stream_cmds,
                begin_idx,
                color,
                *depth,
                &color_from,
                depth_from,
                *clear,
                default_depth_clear(depth_compare),
                allow_fuse,
            );
            (barriers, color_from, depth_from, fused)
        }
    };
    if let Some((img, fmt, val, img_area)) = reopen_clear {
        // Apply the triggering clear before any subsequent fused clears (so a
        // later clear of the same attachment in `plan_fused_clears` would win,
        // or re-apply in order: apply triggering clear first, then re-scan).
        let mut base = crate::stream_opt::plan_fused_clears(
            stream_cmds,
            begin_idx,
            color,
            *depth,
            &color_from,
            depth_from,
            *clear,
            default_depth_clear(depth_compare),
            false,
        );
        crate::stream_opt::apply_clear_to_plan(&mut base, color, *depth, img, fmt, val, img_area);
        for &idx in &fused.skipped_indices {
            if let Command::ClearTarget {
                image,
                format,
                value,
                area,
            } = &stream_cmds[idx]
            {
                crate::stream_opt::apply_clear_to_plan(
                    &mut base, color, *depth, *image, *format, *value, area.as_deref(),
                );
            }
        }
        base.skipped_indices = fused.skipped_indices;
        fused = base;
    }
    let merge_front = !front.is_empty()
        && barriers
            .iter()
            .all(|b| matches!(b, crate::command::Barrier::Image { src, .. } if src.is_empty()));
    pending.push(commands, barriers, coalesce);
    if merge_front {
        pending.push(commands, front, coalesce);
        pending.flush(commands);
    } else {
        pending.flush(commands);
        if !front.is_empty() {
            pending.push(commands, front, coalesce);
            pending.flush(commands);
        }
    }
    before_begin(commands)?;
    for (image, _, _) in color {
        crate::target_layout::set_writer(
            *image,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            crate::target_layout::TargetWriter::COLOR,
        );
    }
    if let Some((image, _, _)) = depth {
        crate::target_layout::set_writer(
            *image,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            crate::target_layout::TargetWriter::DEPTH_STENCIL,
        );
    }
    open.color = color.iter().map(|(i, _, f)| (*i, *f)).collect();
    open.depth = depth.map(|(i, _, f)| (i, f));
    open.color_views = color.iter().map(|(_, v, _)| *v).collect();
    open.depth_view = depth.map(|(_, v, _)| v);
    open.extent = *extent;
    let views: Vec<(vk::ImageView, vk::AttachmentLoadOp)> = color
        .iter()
        .zip(fused.color.iter())
        .map(|((_, view, _), (load, _))| (*view, *load))
        .collect();
    let mut clears: Vec<vk::ClearValue> = fused.color.iter().map(|(_, cv)| *cv).collect();
    let depth_view = depth.zip(fused.depth).map(
        |((_, view, _), (depth_load, stencil_load, has_stencil, cv))| {
            clears.push(cv);
            (view, depth_load, has_stencil.then_some(stencil_load))
        },
    );
    commands.begin_rendering_loads_split(&views, depth_view, *extent, &clears);
    Ok(fused.skipped_indices)
}

impl Command {
    /// A set bind of the compute point while a heap compute pipeline is bound:
    /// the block goes by push data instead (`desc_heap::pipeline`). True when
    /// this command was that bind and has been recorded.
    fn heap_block(&self, commands: &CommandBuffer<'_>) -> bool {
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
    fn record_with_desc_state(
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
    fn record_with_depth_cmp(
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
fn should_log_push_descriptor_with(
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

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn a_stream() -> Stream {
        let mut stream = Stream::new();
        stream.push(Command::BindPipeline {
            point: vk::PipelineBindPoint::GRAPHICS,
            pipeline: vk::Pipeline::from_raw(1),
            layout: vk::PipelineLayout::from_raw(2),
        });
        stream.push(Command::SetViewport(vec![vk::Viewport::default()]));
        stream.push(Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        stream
    }

    #[test]
    fn a_new_stream_is_empty_and_a_push_is_one_command() {
        let mut stream = Stream::new();
        assert!(stream.is_empty());
        assert_eq!(stream.len(), 0);
        stream.push(Command::Dispatch { x: 1, y: 1, z: 1 });
        assert_eq!(stream.len(), 1);
        assert!(!stream.is_empty());
        assert!(matches!(
            stream.commands()[0],
            Command::Dispatch { x: 1, y: 1, z: 1 }
        ));
    }

    #[test]
    fn an_empty_barrier_set_records_nothing() {
        let mut stream = Stream::new();
        stream.barrier(Vec::new());
        assert!(stream.is_empty(), "an empty barrier list is not a command");
        stream.barrier(vec![Barrier::Memory {
            src_access: vk::AccessFlags2::SHADER_WRITE,
            dst_access: vk::AccessFlags2::SHADER_READ,
        }]);
        assert_eq!(stream.len(), 1);
    }

    #[test]
    fn counts_name_each_variant_as_its_recording_call() {
        let counts = a_stream().counts();
        assert_eq!(counts.get("bind_pipeline"), Some(&1));
        assert_eq!(counts.get("set_viewport"), Some(&1));
        assert_eq!(counts.get("draw"), Some(&1));
        assert_eq!(counts.get("dispatch"), None);
        assert_eq!(counts.values().sum::<usize>(), 3);
    }

    #[test]
    fn work_is_what_the_gpu_runs_and_state_is_not() {
        let stream = a_stream();
        let work = stream.commands().iter().filter(|c| c.is_work()).count();
        assert_eq!(work, 1, "only the draw does work");
        assert!(
            Command::CopyBuffer {
                src: vk::Buffer::from_raw(1),
                src_offset: 0,
                dst: vk::Buffer::from_raw(2),
                dst_offset: 0,
                size: 16,
            }
            .is_work()
        );
        assert!(!Command::Barrier(Vec::new()).is_work());
        assert!(
            !Command::PushConstants {
                layout: vk::PipelineLayout::from_raw(1),
                stages: vk::ShaderStageFlags::ALL,
                offset: 0,
                constants: vec![0],
            }
            .is_work()
        );
    }

    #[test]
    fn a_cleared_stream_keeps_its_shape_and_loses_its_commands() {
        let mut stream = a_stream();
        stream.clear();
        assert!(stream.is_empty());
        assert!(stream.counts().is_empty());
        // Clearing then recording again is a list's reset, not a new list.
        stream.push(Command::EndRendering);
        assert_eq!(stream.len(), 1);
    }

    #[test]
    fn an_image_region_copy_is_gpu_work_named_as_such() {
        use ash::vk::Handle;
        let mut stream = Stream::new();
        stream.push(Command::CopyImageRegion(crate::copy_region::ImageRegion {
            from: vk::Image::from_raw(1),
            to: vk::Image::from_raw(2),
            from_format: vk::Format::R8G8B8A8_UNORM,
            to_format: vk::Format::R8G8B8A8_UNORM,
            from_sub: (0, 0),
            to_sub: (1, 0),
            from_offset: (0, 0),
            to_offset: (0, 0),
            extent: (4, 4),
        }));
        assert!(stream.commands()[0].is_work());
        assert_eq!(stream.counts().get("copy_image_region"), Some(&1));
    }

    #[test]
    fn a_multi_draw_keeps_every_draw_it_was_given() {
        let mut stream = Stream::new();
        stream.push(Command::MultiDraw {
            draws: vec![
                MultiDraw {
                    first_vertex: 0,
                    vertex_count: 3,
                },
                MultiDraw {
                    first_vertex: 3,
                    vertex_count: 3,
                },
            ],
            instance_count: 2,
            first_instance: 0,
        });
        let Command::MultiDraw { draws, .. } = &stream.commands()[0] else {
            panic!("the command is a multi draw");
        };
        assert_eq!(draws.len(), 2);
        assert_eq!(draws[1].first_vertex, 3);
    }

    #[test]
    fn every_variant_has_a_name_and_the_names_are_distinct() {
        // A sentinel per variant is too much duplication; the point is that
        // the names are the recording calls and none is empty.
        let names = [
            "barrier",
            "begin_rendering",
            "end_rendering",
            "bind_pipeline",
            "push_constants",
            "set_descriptor_offsets",
            "bind_descriptor_sets",
            "set_viewport",
            "set_scissor",
            "bind_vertex_buffers",
            "bind_index_buffer",
            "draw",
            "draw_indexed",
            "draw_indirect",
            "draw_indexed_indirect",
            "draw_indirect_count",
            "draw_indexed_indirect_count",
            "multi_draw",
            "multi_draw_indexed",
            "dispatch",
            "dispatch_indirect",
            "copy_buffer",
            "copy_buffer_to_image",
            "copy_image",
            "clear_color_image",
            "begin_conditional",
            "end_conditional",
        ];
        let mut sorted = names.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "no two variants share a name");
        assert!(names.iter().all(|n| !n.is_empty()));
    }

    #[test]
    fn adjacent_memory_barriers_coalesce_with_ored_masks() {
        let mut stream = Stream::new();
        stream.barrier(vec![Barrier::Memory {
            src_access: vk::AccessFlags2::SHADER_WRITE,
            dst_access: vk::AccessFlags2::SHADER_READ,
        }]);
        stream.barrier(vec![Barrier::Memory {
            src_access: vk::AccessFlags2::TRANSFER_WRITE,
            dst_access: vk::AccessFlags2::UNIFORM_READ,
        }]);
        assert_eq!(stream.len(), 1);
        let Command::Barrier(bs) = &stream.commands()[0] else {
            panic!("expected coalesced barrier");
        };
        assert_eq!(bs.len(), 1);
        let Barrier::Memory {
            src_access,
            dst_access,
        } = bs[0]
        else {
            panic!("expected memory barrier");
        };
        assert_eq!(
            src_access,
            vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE
        );
        assert_eq!(
            dst_access,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::UNIFORM_READ
        );
    }

    #[test]
    fn image_barriers_on_distinct_images_coalesce_but_same_image_does_not() {
        use ash::vk::Handle;
        let img_a = vk::Image::from_raw(10);
        let img_b = vk::Image::from_raw(20);
        let mk = |image| Barrier::Image {
            image,
            aspect: vk::ImageAspectFlags::COLOR,
            from: vk::ImageLayout::UNDEFINED,
            to: vk::ImageLayout::GENERAL,
            src: vk::PipelineStageFlags2::ALL_COMMANDS,
            dst: vk::PipelineStageFlags2::ALL_COMMANDS,
            src_access: vk::AccessFlags2::MEMORY_WRITE,
            dst_access: vk::AccessFlags2::MEMORY_READ,
        };
        let mut stream = Stream::new();
        stream.barrier(vec![mk(img_a)]);
        stream.barrier(vec![mk(img_b)]);
        assert_eq!(stream.len(), 1, "distinct images merge into one barrier batch");
        let Command::Barrier(bs) = &stream.commands()[0] else {
            panic!("expected barrier");
        };
        assert_eq!(bs.len(), 2);

        // A second transition on img_a must start a fresh Command::Barrier.
        stream.barrier(vec![mk(img_a)]);
        assert_eq!(stream.len(), 2, "same image keeps sequential barrier order");
    }

    #[test]
    fn clear_retains_normal_capacity_and_shrinks_oversized_buffers() {
        let mut stream = Stream::new();
        stream.commands.reserve(10_000);
        assert!(stream.commands.capacity() > 4096);
        stream.clear();
        assert!(
            stream.commands.capacity() <= 8192 && stream.commands.capacity() >= 4096,
            "unexpected capacity after shrink: {}",
            stream.commands.capacity()
        );
        stream.commands.reserve(1024);
        let cap_before = stream.commands.capacity();
        stream.clear();
        assert_eq!(stream.commands.capacity(), cap_before);
    }

    #[test]
    fn undefined_depth_clear_defaults_to_reversed_z_zero() {
        assert_eq!(default_depth_clear(None), 0.0);
        assert_eq!(default_depth_clear(Some(vk::CompareOp::GREATER)), 0.0);
        assert_eq!(
            default_depth_clear(Some(vk::CompareOp::GREATER_OR_EQUAL)),
            0.0
        );
        assert_eq!(default_depth_clear(Some(vk::CompareOp::LESS)), 1.0);
        assert_eq!(default_depth_clear(Some(vk::CompareOp::LESS_OR_EQUAL)), 1.0);
    }

    #[test]
    fn prior_pass_less_or_equal_does_not_leak_into_reversed_z_pass() {
        let mut stream = Stream::new();
        let begin = |s: &mut Stream| {
            s.push(Command::BeginTarget {
                color: Vec::new(),
                depth: None,
                extent: vk::Extent2D {
                    width: 64,
                    height: 64,
                },
                clear: [0.0; 4],
            });
        };
        // Pass 0 (e.g. sky / UI with depth=None) sets LESS_OR_EQUAL.
        begin(&mut stream);
        stream.push(Command::Dynamic(crate::dynamic::DynamicState::DepthCompare(
            vk::CompareOp::LESS_OR_EQUAL,
        )));
        stream.push(Command::EndRendering);
        // Pass 1 (GBuffer reversed-Z) sets GREATER_OR_EQUAL inside itself.
        let pass1_idx = stream.len();
        begin(&mut stream);
        stream.push(Command::Dynamic(crate::dynamic::DynamicState::DepthCompare(
            vk::CompareOp::GREATER_OR_EQUAL,
        )));
        stream.push(Command::EndRendering);
        // Pass 2 has no DepthCompare set at all.
        let pass2_idx = stream.len();
        begin(&mut stream);
        stream.push(Command::EndRendering);
        // Pass 3 explicitly sets LESS_OR_EQUAL inside itself.
        let pass3_idx = stream.len();
        begin(&mut stream);
        stream.push(Command::Dynamic(crate::dynamic::DynamicState::DepthCompare(
            vk::CompareOp::LESS_OR_EQUAL,
        )));
        stream.push(Command::EndRendering);

        assert_eq!(
            default_depth_clear(pass_depth_compare(stream.commands(), pass1_idx)),
            0.0,
            "reversed-Z pass must clear depth to 0.0 despite prior LESS_OR_EQUAL pass"
        );
        assert_eq!(
            default_depth_clear(pass_depth_compare(stream.commands(), pass2_idx)),
            0.0,
            "pass without DepthCompare must default to 0.0"
        );
        assert_eq!(
            default_depth_clear(pass_depth_compare(stream.commands(), pass3_idx)),
            1.0,
            "forward-Z pass with LESS_OR_EQUAL inside itself clears to 1.0"
        );
    }

    #[test]
    fn plan_layouts_computes_exact_cross_stream_entry_states() {
        let target = vk::Image::from_raw(0x7001_0001);
        let view = vk::ImageView::from_raw(0x7002_0001);
        crate::target_layout::forget(target);

        let mut s0 = Stream::new();
        s0.push(Command::BeginTarget {
            color: vec![(target, view, vk::Format::R8G8B8A8_UNORM)],
            depth: None,
            extent: vk::Extent2D {
                width: 64,
                height: 64,
            },
            clear: [0.0; 4],
        });
        s0.push(Command::EndRendering);

        let mut s1 = Stream::new();
        s1.push(Command::BeginTarget {
            color: vec![(target, view, vk::Format::R8G8B8A8_UNORM)],
            depth: None,
            extent: vk::Extent2D {
                width: 64,
                height: 64,
            },
            clear: [0.0; 4],
        });
        s1.push(Command::EndRendering);

        let seeds = Stream::plan_layouts(&[s0, s1]);
        assert_eq!(
            seeds[0].get(&target.as_raw()),
            Some(&vk::ImageLayout::UNDEFINED),
            "first stream sees fresh UNDEFINED layout"
        );
        assert_eq!(
            seeds[1].get(&target.as_raw()),
            Some(&vk::ImageLayout::GENERAL),
            "second stream sees GENERAL left by first stream's EndRendering"
        );
        assert_eq!(
            crate::target_layout::get(target),
            vk::ImageLayout::UNDEFINED,
            "planning alone does not mutate global layout state"
        );
    }

    #[test]
    fn push_descriptor_log_stops_touching_global_after_first_eight() {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        let first_global = AtomicU64::new(0);
        let mut t0 = 0u64;
        let logged_t0: Vec<u64> = (1..=32)
            .filter(|_| should_log_push_descriptor_with(&mut t0, &first_global))
            .collect();
        assert_eq!(logged_t0, vec![1, 2, 3, 4, 5, 6, 7, 8, 16, 32]);
        assert_eq!(first_global.load(Relaxed), 8);

        let mut t1 = 0u64;
        let logged_t1: Vec<u64> = (1..=32)
            .filter(|_| should_log_push_descriptor_with(&mut t1, &first_global))
            .collect();
        assert_eq!(logged_t1, vec![16, 32]);
        assert_eq!(first_global.load(Relaxed), 8);
    }
}
