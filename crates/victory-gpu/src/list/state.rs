//! Without a host GPU every draw state call is ignored.
use super::{This, count_dispatch, count_draw, record_call};

/// `(rendering passes opened, graphics pipelines bound)` ever.
///
/// These are the two gates `CommandBuffer::can_draw` closes, and the two
/// commands that would open them (`BeginRendering`, `BindPipeline`) are
/// exactly what this module never pushes. Kept as counters rather than a
/// comment beside `drawn=0`, because a comment cannot fail when it stops
/// being true and a counter that rises is a frame that started drawing.
static PASSES: crate::sharded::Sharded = crate::sharded::Sharded::new();
static PIPELINES: crate::sharded::Sharded = crate::sharded::Sharded::new();

/// How many times the title *asked* to bind a pipeline, and with how
/// many render targets. Not what was pushed: with no host GPU nothing is.
/// The pair is what separates "the title never asked" from "it asked and
/// the request was dropped", which `pushed()` alone cannot say.
static ASKED_PIPELINES: crate::sharded::Sharded = crate::sharded::Sharded::new();
static ASKED_TARGETS: crate::sharded::Sharded = crate::sharded::Sharded::new();
static TARGET_CALLS: crate::sharded::Sharded = crate::sharded::Sharded::new();

/// `SetPipelineState` arrived.
pub(super) fn saw_pipeline() {
    ASKED_PIPELINES.add(1);
}

/// `OMSetRenderTargets` arrived with `count` targets.
pub(super) fn saw_targets(count: u32) {
    TARGET_CALLS.add(1);
    ASKED_TARGETS.add(u64::from(count));
}

/// `(calls to OMSetRenderTargets, targets those calls named, calls to
/// SetPipelineState)` ever.
pub(crate) fn asked() -> (u64, u64, u64) {
    (
        TARGET_CALLS.get(),
        ASKED_TARGETS.get(),
        ASKED_PIPELINES.get(),
    )
}

/// A `BindPipeline` was pushed into the list's Vulkan recording: the title
/// pipeline became a Vulkan one on its first bind
/// ([`crate::pipeline::vulkan`]), and a draw inside a rendering pass now has
/// the half of `can_draw` a bind can supply.
///
/// The passes stay at zero because nothing opens one yet; [`asked`] says
/// whether the title asked for a target set at all.
pub(super) fn pushed_pipeline() {
    PIPELINES.add(1);
}

/// A rendering pass opened on a title's targets ([`targets`]): the other half
/// of `CommandBuffer::can_draw`.
pub(super) fn pushed_pass() {
    PASSES.add(1);
}

/// The two counts. `PASSES` rises when a rendering pass is opened -- which
/// nothing does yet -- and `PIPELINES` when a title pipeline is bound as a
/// Vulkan one. [`asked`] says whether the title asked at all.
pub(crate) fn pushed() -> (u64, u64) {
    (PASSES.get(), PIPELINES.get())
}

// `draw`, `draw_indexed` and `dispatch` are recorded with their own
// arguments rather than mapped onto one stub: the Vulkan stream
// ([`crate::record`]) is what a run on this target *has*, so the
// commands the console sends are the one thing that must not be lost.
pub(super) extern "win64" fn draw(
    this: This,
    vertices: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) {
    if super::defer::take(this, || super::defer::Op::Draw { vertices, instances, first, first_instance }) {
        return;
    }
    // Counted here as the host path counts it: this is the draw the
    // console sent, and it is in the stream. Counting it only where a
    // host draws it made `draws=0` on this target read as "the title
    // draws nothing", when every frame had been recording its draws.
    crate::probe!("draw");
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_RECORD_DRAW);
    count_draw();
    // `VICTORY_SKIP_DRAW=d3` drops non-indexed draws of 3 vertices.
    static HAS_SKIP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    static SKIP: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    #[cold]
    fn init_skip() -> bool {
        let list = SKIP.get_or_init(|| {
            std::env::var("VICTORY_SKIP_DRAW")
                .map(|v| {
                    v.split(',')
                        .filter_map(|n| n.trim().strip_prefix('d')?.parse().ok())
                        .collect()
                })
                .unwrap_or_default()
        });
        let non_empty = !list.is_empty();
        HAS_SKIP.store(if non_empty { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        non_empty
    }
    let has_skip = match HAS_SKIP.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_skip(),
    };
    if has_skip && SKIP.get().is_some_and(|s| s.contains(&vertices)) {
        return;
    }
    record_call::draw(this, vertices, instances, first, first_instance);
}
pub(super) extern "win64" fn draw_indexed(
    this: This,
    indices: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) {
    if super::defer::take(this, || super::defer::Op::DrawIndexed { indices, instances, first, base, first_instance }) {
        return;
    }
    crate::probe!("draw_indexed");
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_RECORD_DRAW);
    count_draw();
    if crate::frame_dump::active() {
        crate::frame_dump::record_draw_inputs(
            this,
            indices,
            first,
            base,
            crate::pipeline::draw_state::stride(this),
        );
    }
    // Bisect probe: `VICTORY_SKIP_DRAW=774,870` drops indexed draws of those
    // index counts, to learn which draw paints which part of a picture.
    static HAS_SKIP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    static SKIP: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    #[cold]
    fn init_skip() -> bool {
        let list = SKIP.get_or_init(|| {
            std::env::var("VICTORY_SKIP_DRAW")
                .map(|v| v.split(',').filter_map(|n| n.trim().parse().ok()).collect())
                .unwrap_or_default()
        });
        let non_empty = !list.is_empty();
        HAS_SKIP.store(if non_empty { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        non_empty
    }
    let has_skip = match HAS_SKIP.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_skip(),
    };
    if has_skip && SKIP.get().is_some_and(|s| s.contains(&indices)) {
        return;
    }
    record_call::draw_indexed(this, indices, instances, first, base, first_instance);
}
pub(super) extern "win64" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    if super::defer::take(this, || super::defer::Op::Dispatch(x, y, z)) {
        return;
    }
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_RECORD_DISPATCH);
    count_dispatch();
    record_call::dispatch(this, x, y, z);
}
pub(super) extern "win64" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    if super::defer::take(this, || super::defer::Op::DispatchMesh(x, y, z)) {
        return;
    }
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_RECORD_DRAW);
    count_draw();
    record_call::draw_mesh_tasks(this, x, y, z);
}
pub(super) extern "win64" fn dispatch_mesh_x(
    this: This,
    x: u32,
    _flags: u64,
    indirect: u64,
    _payload: u64,
) {
    if super::defer::take(this, || super::defer::Op::DispatchMeshX { x, flags: _flags, indirect, payload: _payload }) {
        return;
    }
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_RECORD_DRAW);
    count_draw();
    if indirect != 0 {
        if !record_call::execute_indirect(this, 10, 12, 1, indirect, None) {
            crate::work_books::indirect_refused();
        }
    } else {
        record_call::draw_mesh_tasks(this, x, 1, 1);
    }
}
/// `OMSetBlendFactor`: the constants a blend that names a constant colour
/// reads. Dynamic state (`crate::pipeline::dynamic`); null is D3D12's default,
/// all ones.
pub(super) extern "win64" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_OTHER_STATE);
    // SAFETY: the title passes four floats or null.
    if super::defer::take(this, || super::defer::Op::BlendFactor(unsafe { factor.as_ref() }.copied())) {
        return;
    }
    // SAFETY: the title passes four floats or null.
    let factor = unsafe { factor.as_ref() }.copied();
    let changed = crate::pipeline::draw_state::edit(this, |d| {
        let changed = d.blend_factor != factor;
        d.blend_factor = factor;
        changed
    });
    if !changed {
        return;
    }
    if let Some(mut list) = super::vulkan(this) {
        crate::pipeline::dynamic::delta_into(this, list.stream_mut());
    }
}
/// Flushes dirty root arguments for `this` (`compute` or graphics) once before
/// a draw, dispatch, or indirect execution, returning the descriptor-set bind
/// command (if any) so callers can emit it under the same stream lock.
pub(super) fn flush_roots_cmd(this: This, compute: bool) -> Option<victory_vulkan::stream::Command> {
    crate::gpu_writes::uses::work(this as usize, compute);
    super::bake::work(this, compute);
    let offset = super::roots::flush_if_dirty(this, compute)?;
    let bind = if compute {
        crate::pipeline::compute::sets_command(offset)
    } else {
        crate::pipeline::vulkan::sets_command_at(offset)
    };
    super::ei_phase::mark(super::ei_phase::Phase::FlushBind);
    bind
}
/// Flushes dirty root arguments for `this` (`compute` or graphics) once before
/// a draw, dispatch, or indirect execution, avoiding per-slot publishes.
pub(super) fn flush_roots(this: This, compute: bool) {
    if let Some(bind) = flush_roots_cmd(this, compute) {
        super::record(this, bind);
    }
}

/// Inline 32-bit root constants (`Set*Root32BitConstant(s)`), recorded and
/// published lazily before the next draw/dispatch into slots `64..128`.
pub(super) fn root_constants(this: This, compute: bool, slot: u32, offset: u32, values: &[u32]) {
    if super::defer::take(this, || super::defer::Op::Constants { compute, slot, offset, values: values.into() }) {
        return;
    }
    if values.is_empty() {
        return;
    }
    crate::probe!("root_constants");
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_OTHER_ROOT_CONSTANTS);
    super::roots::set_constants_for(this, compute, slot, offset, values);
}

pub(super) extern "win64" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    root_constants(this, true, slot, offset, &[value]);
}

pub(super) extern "win64" fn compute_constants(
    this: This,
    slot: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    if values.is_null() || count == 0 {
        return;
    }
    // SAFETY: the title passes `count` 32-bit words.
    let slice = unsafe { std::slice::from_raw_parts(values, count as usize) };
    root_constants(this, true, slot, offset, slice);
}

pub(super) extern "win64" fn graphics_constant(this: This, slot: u32, value: u32, offset: u32) {
    root_constants(this, false, slot, offset, &[value]);
}

pub(super) extern "win64" fn graphics_constants(
    this: This,
    slot: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    if values.is_null() || count == 0 {
        return;
    }
    // SAFETY: the title passes `count` 32-bit words.
    let slice = unsafe { std::slice::from_raw_parts(values, count as usize) };
    root_constants(this, false, slot, offset, slice);
}

pub(super) use super::ignored_state as compute_table;
pub(super) use super::ignored_state as compute_view;
pub(super) use super::ignored_state as graphics_table;
pub(super) use super::ignored_state as graphics_view;
/// `SetDescriptorHeaps`: the view heap is the base of what a bindless shader
/// indexes ([`super::heap_roots`]).
pub(super) extern "win64" fn heaps(this: This, count: u32, heaps: *const This) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_OTHER_HEAPS);
    if heaps.is_null() || count == 0 || count > 2 {
        return;
    }
    // SAFETY: the title passes `count` heap pointers.
    let slice = unsafe { std::slice::from_raw_parts(heaps, count as usize) };
    if super::roots::sampler_heap::enabled() {
        // The call replaces the whole set: without a sampler heap in it, none is bound.
        let heap = super::roots::sampler_heap::named(slice);
        if !super::defer::take(this, || super::defer::Op::SamplerHeap(heap)) {
            super::roots::sampler_heap::set(this, heap);
        }
    }
    let Some((start, heap_count, step)) = slice.iter().find_map(|h| crate::descriptor::view_heap_of(*h)) else {
        return;
    };
    if !super::defer::is_busy(this) && super::heap_roots::is_current(start, heap_count, step) {
        return;
    }
    if super::defer::take(this, || super::defer::Op::Heap { start, count: heap_count, step }) {
        return;
    }
    super::heap_roots::set_geometry(start, heap_count, step);
}

/// `SetComputeRootSignature` / `SetGraphicsRootSignature`: only clear that
/// bind point's root arguments when the signature handle actually changes
/// (per D3D12/D3D12X, re-binding the same signature preserves inline constants).
pub(super) extern "win64" fn compute_root_signature(this: This, sig: This) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_OTHER_SIGNATURE);
    if super::defer::take(this, || super::defer::Op::RootSignature { compute: true, signature: sig }) {
        return;
    }
    super::roots::set_root_signature(this, true, sig);
}

pub(super) extern "win64" fn graphics_root_signature(this: This, sig: This) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_OTHER_SIGNATURE);
    if super::defer::take(this, || super::defer::Op::RootSignature { compute: false, signature: sig }) {
        return;
    }
    super::roots::set_root_signature(this, false, sig);
}

/// One root argument, recorded and published: `(slot, address)` becomes part
/// of the block a translated shader reads its addresses from.
///
/// A console `SetGraphicsRoot*` states a *GPU address*, and the emitted module
/// converts each one out of a runtime array of `u64`s in descriptor set 0. That
/// block is code's to write, and this title needs it written: its vertex
/// pipeline declares no vertex attributes at all (measured, `attributes=[]`),
/// so its positions come out of the root arguments rather than a vertex buffer.
pub(super) fn root(this: This, compute: bool, slot: u32, address: u64, is_table: bool, uav: bool) {
    if super::defer::take(this, || super::defer::Op::Root { compute, slot, address, is_table, uav }) {
        return;
    }
    crate::probe!("root");
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_OTHER_ROOT_ARGUMENT);
    if uav
        && address >= 0x10000
        && (crate::phys::vram_tiles::written::tracking() || crate::phys::vram_tiles_wait::ledger_on())
    {
        let len = if victory_vulkan::pipeline::root_dispatch_fast() {
            crate::readable_memo::end(address)
        } else {
            // (`maps` directly: the `readable` stage timer costs more than the answer.)
            crate::maps::readable_end(address)
        }
        .map_or(4096, |e| e.saturating_sub(address).min(16 << 20).max(1));
        crate::phys::vram_tiles_wait::record_list(this as usize, &[(address, len)]);
        crate::phys::vram_tiles::written::note_range(address, len);
    }
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_ROOT_UAV);
    super::root_kinds::note(compute, slot, uav);
    super::roots::set_for(this, compute, slot, address, is_table);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_ROOT_STAMP);
}

/// `SetGraphicsRootDescriptorTable`.
pub(super) extern "win64" fn root_table(this: This, slot: u32, handle: u64) {
    root(this, false, slot, handle, true, false);
}

/// `SetGraphicsRootShaderResourceView`.
pub(super) extern "win64" fn root_srv(this: This, slot: u32, address: u64) {
    root(this, false, slot, address, false, false);
}

/// `SetGraphicsRootConstantBufferView`.
pub(super) extern "win64" fn root_cbv(this: This, slot: u32, address: u64) {
    root(this, false, slot, address, false, false);
}

/// `SetGraphicsRootUnorderedAccessView`.
pub(super) extern "win64" fn root_uav(this: This, slot: u32, address: u64) {
    root(this, false, slot, address, false, true);
}

/// The same four for a compute list: one block, and a dispatch reads the same
/// slots.
pub(super) extern "win64" fn root_table_c(this: This, slot: u32, handle: u64) {
    root(this, true, slot, handle, true, false);
}

pub(super) extern "win64" fn root_srv_c(this: This, slot: u32, address: u64) {
    root(this, true, slot, address, false, false);
}

pub(super) extern "win64" fn root_cbv_c(this: This, slot: u32, address: u64) {
    root(this, true, slot, address, false, false);
}

pub(super) extern "win64" fn root_uav_c(this: This, slot: u32, address: u64) {
    root(this, true, slot, address, false, true);
}

/// Captured arguments for `ClearRenderTargetView` / `ClearDepthStencilView`.
pub(super) struct ClearOp {
    pub(super) record: crate::descriptor::RtvRecord,
    pub(super) value: victory_vulkan::stream::ClearValue,
    pub(super) rects: smallvec::SmallVec<[[i32; 4]; 4]>,
}

// SAFETY: a queued call pins `record.resource` (`defer::Held`).
unsafe impl Send for ClearOp {}

/// Captured arguments for `OMSetRenderTargets`.
pub(super) struct TargetsOp {
    pub(super) color: smallvec::SmallVec<[crate::descriptor::RtvRecord; 8]>,
    pub(super) depth: Option<crate::descriptor::RtvRecord>,
}

// SAFETY: a queued call pins every `RtvRecord.resource` (`defer::Held`).
unsafe impl Send for TargetsOp {}

/// `ClearRenderTargetView` / `ClearDepthStencilView` on the Vulkan path:
/// the title's clear of the image behind `view`, recorded in its place in
/// the list (`victory_vulkan::stream::Command::ClearTarget`). Passes load
/// what a target holds (`victory_vulkan::target_layout`), so these clears
/// are what clears it, as on the console.
pub(super) fn clear_target(
    this: This,
    view: u64,
    value: victory_vulkan::stream::ClearValue,
    rects: smallvec::SmallVec<[[i32; 4]; 4]>,
) {
    let Some(record) = crate::descriptor::rtv_record(view).or_else(|| crate::descriptor::dsv_record(view)) else {
        crate::target::missed(view);
        return;
    };
    let op = ClearOp { record, value, rects };
    if super::defer::enabled() && !super::defer::replaying() && !this.is_null() {
        super::defer::take(this, || super::defer::Op::Clear(Box::new(super::defer::Held::clear(op))));
        return;
    }
    clear_target_captured(this, op);
}

/// Replays a captured clear op using the `RtvRecord` snapshotted at the call.
pub(super) fn clear_target_captured(this: This, op: ClearOp) {
    // A table set earlier may be about to make the image; one that is there stays (as for `OMSetRenderTargets`).
    if super::stamp_late::waiting() && !crate::target::attach::has_image(op.record.resource) {
        super::stamp_late::settle(super::stamp_late::Why::Clear);
    }
    let Some(queue) = crate::record::shared() else {
        return;
    };
    let ClearOp { record, value, rects } = op;
    let depth = matches!(value, victory_vulkan::stream::ClearValue::DepthStencil { .. });
    let sub = record
        .desc_words()
        .map_or(crate::target::attach::ViewSub { mip: 0, first: 0, size: 1 }, |w| {
            crate::target::attach::view_sub(w, depth)
        });
    let Some(at) = crate::target::attach::attachment(queue.device(), record.resource, sub) else {
        return;
    };
    // The mip and slice the view names, its size, and the rectangles clipped to it.
    let Some(area) = super::rect_clear::area_for(at.view, (at.width, at.height), (at.mip, at.layer), &rects, depth)
    else {
        return;
    };
    super::rect_clear::say(this, depth, &rects, (at.mip, at.layer));
    let Some(mut list) = super::vulkan(this) else {
        return;
    };
    use victory_vulkan::stream::{Command, handles};
    list.stream_mut().push(Command::ClearTarget {
        image: handles::image(at.image),
        format: handles::format(at.format),
        value,
        area: area.map(std::sync::Arc::new),
    });
}
/// `OMSetRenderTargets`: counted, and each target names a title resource
/// whose Vulkan image is made here if it is not there yet.
///
/// Captures the CPU `RtvRecord`s at the call so the title may overwrite its
/// descriptor heap slots immediately after returning, even when deferred.
pub(super) extern "win64" fn targets(
    this: This,
    count: u32,
    handles: *const u64,
    one_range: i32,
    depth: *const u64,
) {
    saw_targets(count);
    // The handles a call names: with one range, the rest follow the first
    // at the render target view size (128 bytes), as on the host path.
    let views: smallvec::SmallVec<[u64; 8]> = if handles.is_null() {
        smallvec::SmallVec::new()
    } else if one_range != 0 {
        // SAFETY: the title passes the first handle.
        let first = unsafe { *handles };
        (0..u64::from(count)).map(|i| first + 128 * i).collect()
    } else {
        // SAFETY: the title passes `count` handles.
        smallvec::SmallVec::from_slice(unsafe {
            std::slice::from_raw_parts(handles, count as usize)
        })
    };
    // SAFETY: the title passes a depth handle or null.
    let depth_handle = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut color: smallvec::SmallVec<[crate::descriptor::RtvRecord; 8]> = smallvec::SmallVec::new();
    for view in views {
        if view == 0 {
            continue;
        }
        // Check the matching tag first to avoid missing RTV on depth slots.
        if let Some(record) = crate::descriptor::rtv_record(view).or_else(|| crate::descriptor::dsv_record(view)) {
            color.push(record);
        } else {
            crate::target::missed(view);
        }
    }
    let depth_rec = if depth_handle == 0 {
        None
    } else {
        let rec = crate::descriptor::dsv_record(depth_handle).or_else(|| crate::descriptor::rtv_record(depth_handle));
        if rec.is_none() {
            crate::target::missed(depth_handle);
        }
        rec
    };
    if color.is_empty() && depth_rec.is_none() {
        return;
    }
    let op = TargetsOp { color, depth: depth_rec };
    if super::defer::enabled() && !super::defer::replaying() && !this.is_null() {
        super::defer::take(this, || super::defer::Op::Targets(Box::new(super::defer::Held::targets(op))));
        return;
    }
    targets_captured(this, op);
}

/// Replays `OMSetRenderTargets` from `RtvRecord`s captured at the call.
pub(super) fn targets_captured(this: This, op: TargetsOp) {
    crate::probe!("targets");
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_OTHER_RENDER_TARGETS);
    let Some(queue) = crate::record::shared() else {
        return;
    };
    // What the pass names: the images and views just made, in attachment
    // order, and which of them is the depth one.
    let mut color: smallvec::SmallVec<[(u64, u64, i32); 8]> = smallvec::SmallVec::new();
    let mut depth_pair: Option<(u64, u64, i32)> = None;
    let mut first_color: Option<crate::object::This> = None;
    let mut first_color_sub = (0u32, 0u32);
    let mut color_formats: smallvec::SmallVec<[i32; 8]> = smallvec::SmallVec::new();
    let mut depth_format: Option<i32> = None;
    let mut extent = (0u32, 0u32);
    let items = op.color.into_iter().map(|r| (false, r)).chain(op.depth.into_iter().map(|r| (true, r)));
    for (is_depth, record) in items {
        let Some(desc) = crate::resource::description_of(record.resource) else {
            continue;
        };
        // The view the title's RTV/DSV description names: one mip and slice of
        // the resource gets an attachment view of its own, sized as the mip
        // (`target::attach`; `VICTORY_TARGET_SUBVIEWS=0` = the whole-resource view).
        let sub = record
            .desc_words()
            .map_or(crate::target::attach::ViewSub { mip: 0, first: 0, size: 1 }, |w| {
                crate::target::attach::view_sub(w, is_depth)
            });
        let Some(attached) =
            crate::target::attach::ensure_and_attach(queue.device(), record.resource, &desc, sub)
        else {
            continue;
        };
        if attached.mip != 0 || attached.layer != 0 {
            super::rect_clear::note_named_sub_view();
            note_slice_view(&attached, is_depth);
        }
        let (image, handle, format, width, height) =
            (attached.image, attached.view, attached.format, attached.width, attached.height);
        if extent.0 == 0 {
            extent = (width, height);
        }
        if is_depth {
            depth_pair = Some((image, handle, format));
            depth_format = Some(format);
        } else {
            if first_color.is_none() {
                first_color = Some(record.resource);
                first_color_sub = (attached.mip, attached.layer);
            }
            color.push((image, handle, format));
            color_formats.push(format);
        }
    }
    if color.is_empty() && depth_pair.is_none() {
        return;
    }
    // The frame's colour target, which is what a `Present` shows: the first of
    // the pass's colour attachments is the one a screenshot reads back.
    if let Some(resource) = first_color {
        crate::target::set_last_color_sub(resource, first_color_sub);
    }
    // Flush any pending graphics root arguments before opening the pass so
    // `pipeline::inject::passes` captures the up-to-date descriptor sets.
    let pending_sets = super::roots::flush_if_dirty(this, false)
        .and_then(crate::pipeline::vulkan::sets_command_at);
    // Update pass formats (reusing the existing Arc when unchanged) and record
    // pass-open state under one shard lock before locking the list stream.
    crate::pipeline::draw_state::set_formats_and_open_pass(this, &color_formats, depth_format);
    let Some(mut list) = super::vulkan(this) else {
        return;
    };
    use victory_vulkan::stream::{Command, handles};
    let stream = list.stream_mut();
    if let Some(sets) = pending_sets {
        stream.push(sets);
    }
    // One pass at a time: a title that sets its targets again closes the one
    // it had, and `end_rendering` refuses a second close.
    stream.push(Command::EndRendering);
    stream.push(Command::BeginTarget {
        color: color
            .into_iter()
            .map(|(image, view, format)| {
                (
                    handles::image(image),
                    handles::image_view(view),
                    handles::format(format),
                )
            })
            .collect(),
        depth: depth_pair.map(|(image, view, format)| {
            (
                handles::image(image),
                handles::image_view(view),
                handles::format(format),
            )
        }),
        extent: handles::extent(extent.0.max(1), extent.1.max(1)),
        clear: [0.0, 0.0, 0.0, 1.0],
    });
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.load(Ordering::Relaxed) < 3 && SAID.fetch_add(1, Ordering::Relaxed) < 3 {
            tracing::info!(
                width = extent.0,
                height = extent.1,
                color = first_color.is_some() as u8,
                depth = depth_pair.is_some(),
                "a title pass opened"
            );
        }
    }
    pushed_pass();
}
/// `OMSetStencilRef`: the reference the pipelines that test the stencil
/// compare with (Scaleform's mask level), recorded where the title set it.
pub(super) extern "win64" fn stencil_ref(this: This, reference: u32) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_OTHER_STATE);
    if super::defer::take(this, || super::defer::Op::StencilRef(reference)) {
        return;
    }
    if let Some(mut list) = super::vulkan(this) {
        list.stream_mut().push(victory_vulkan::stream::Command::SetStencilReference(reference));
    }
}
/// `OMSetDepthBounds`: counted (`pipeline::depth_census`) and applied as dynamic state
/// (`pipeline::depth_bounds`, `VICTORY_DEPTH_BOUNDS`).
pub(super) extern "win64" fn depth_bounds(this: This, min: f32, max: f32) {
    if this.is_null() {
        crate::pipeline::depth_census::bounds(min, max);
        return;
    }
    if super::defer::take(this, || super::defer::Op::DepthBounds(min, max)) {
        return;
    }
    crate::pipeline::depth_census::bounds(min, max);
    crate::pipeline::depth_bounds::set(this, min, max);
    if let Some(mut list) = super::vulkan(this) {
        crate::pipeline::dynamic::delta_into(this, list.stream_mut());
    }
}
/// `IASetPrimitiveTopology`: the console's topology.
///
/// Title-wide state, kept in `crate::pipeline::topology`; a pipeline is built
/// for the topology in force when it is bound. A title states it on either
/// side of its `SetPipelineState`, so a change of class re-binds the pipeline
/// in force here -- the one made for the new primitive (a rectangle list gets
/// its completing geometry stage, a strip its strip).
pub(super) extern "win64" fn topology(this: This, topology: u32) {
    if super::defer::take(this, || super::defer::Op::Topology(topology)) {
        return;
    }
    crate::probe!("topology");
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_OTHER_TOPOLOGY);
    use std::sync::atomic::{AtomicU64, Ordering};
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.load(Ordering::Relaxed) < 8 && SAID.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::info!(topology, "the title states a primitive topology");
    }
    // The pipeline is re-bound only when what the pipeline itself is made of
    // changed (a rectangle list has its own stage); the primitive is dynamic
    // state, told to the stream below either way.
    let (rebind, changed) = crate::pipeline::topology::set(this, topology);
    if !changed {
        return;
    }
    if rebind {
        let _ab = crate::ab::list_scope(this as usize);
        let draw = crate::pipeline::draw_state::snapshot(this);
        // Made before the list is locked, as `set_pipeline` does: making one
        // takes the queue's lock.
        if let Some((_, shaders)) = &draw.bind
            && let Some(command) = crate::pipeline::vulkan::bind_command(&draw, shaders)
        {
            // The snapshot is let go first: a state still shared is copied
            // whole by the change.
            let shaders = shaders.clone();
            let quad = crate::pipeline::quad_mask::push_command(draw.quad_bits);
            drop(draw);
            crate::pipeline::vulkan::remember_bind(this, &shaders, command.clone());
            let offset = super::roots::ensure_published(this, false);
            let sets = crate::pipeline::vulkan::sets_command_at(offset);
            if let Some(mut list) = super::vulkan(this) {
                let stream = list.stream_mut();
                stream.push(command);
                if let Some(sets) = sets {
                    stream.push(sets);
                }
                if let Some(quad) = quad {
                    stream.push(quad);
                }
                crate::pipeline::dynamic::delta_into(this, stream);
            }
            return;
        }
    }
    if let Some(mut list) = super::vulkan(this) {
        crate::pipeline::dynamic::delta_into(this, list.stream_mut());
    }
}
pub(super) use super::views::{index_buffer, vertex_buffers};
/// `RSSetViewports`: the title's first viewport as the dynamic viewport (it
/// was applied for only the first four calls of a run: world-rel-167-ts).
pub(super) extern "win64" fn viewports(this: This, count: u32, views: *const [f32; 6]) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_OTHER_STATE);
    if views.is_null() || count == 0 {
        return;
    }
    // SAFETY: the title passes `count` viewports.
    let all = unsafe { std::slice::from_raw_parts(views, count as usize) };
    if super::defer::take(this, || super::defer::Op::Viewports(all.into())) {
        return;
    }
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.load(Ordering::Relaxed) < 4 && SAID.fetch_add(1, Ordering::Relaxed) < 4 {
            tracing::info!(count, views = ?all, "the title states a viewport");
        }
    }
    if let Some(mut list) = super::vulkan(this) {
        list.stream_mut().push(victory_vulkan::stream::Command::SetViewport(vec![
            victory_vulkan::stream::handles::viewport(all[0]),
        ]));
    }
}

/// `VICTORY_SCISSOR_TEST=full`: the title's scissors are not applied.
#[inline]
fn scissor_test_full() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// `RSSetScissorRects`: the title's first scissor (it was ignored here).
pub(super) extern "win64" fn scissors(this: This, count: u32, rects: *const [i32; 4]) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_OTHER_STATE);
    if rects.is_null() || count == 0 || scissor_test_full() {
        return;
    }
    // SAFETY: the title passes `count` rectangles.
    let first = unsafe { *rects };
    if super::defer::take(this, || super::defer::Op::Scissor(first)) {
        return;
    }
    if let Some(mut list) = super::vulkan(this) {
        list.stream_mut().push(victory_vulkan::stream::Command::SetScissor(vec![
            victory_vulkan::stream::handles::scissor(first),
        ]));
    }
}

/// A pass target that names one mip or array slice of its resource is drawn into that mip/slice's own
/// attachment view (`target::attach`): said (bounded) with where it lands.
fn note_slice_view(attached: &crate::target::attach::Attach, depth: bool) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SAID: AtomicU64 = AtomicU64::new(0);
    let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        tracing::info!(depth, mip = attached.mip, slice = attached.layer, width = attached.width, height = attached.height, n,
            "a pass target names a mip or array slice of its resource: it is drawn into that subresource's own view");
    }
}

/// Binds the pipeline in force again under the list's current draw state: the
/// state it was made for changed after `SetPipelineState` (the quad sample mask,
/// `pipeline::quad_mask`). When the new variant is not made yet no bind is
/// pushed, so the list keeps drawing with the pipeline it has; a twin that
/// reads its mask gets the new one either way.
pub(super) fn rebind_in_force(this: This) {
    let _ab = crate::ab::list_scope(this as usize);
    let draw = crate::pipeline::draw_state::snapshot(this);
    let Some((_, shaders)) = &draw.bind else { return };
    // Made before the list is locked, as `set_pipeline` does: making one takes the queue's lock.
    let command = crate::pipeline::vulkan::bind_command(&draw, shaders);
    let quad = crate::pipeline::quad_mask::push_command(draw.quad_bits);
    let Some(command) = command else {
        if let Some(quad) = quad
            && let Some(mut list) = super::vulkan(this)
        {
            list.stream_mut().push(quad);
        }
        return;
    };
    let shaders = shaders.clone();
    drop(draw);
    crate::pipeline::vulkan::remember_bind(this, &shaders, command.clone());
    let offset = super::roots::ensure_published(this, false);
    let sets = crate::pipeline::vulkan::sets_command_at(offset);
    if let Some(mut list) = super::vulkan(this) {
        list.stream_mut().push(command);
        if let Some(sets) = sets {
            list.stream_mut().push(sets);
        }
        if let Some(quad) = quad {
            list.stream_mut().push(quad);
        }
    }
}
