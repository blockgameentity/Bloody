//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

pub(crate) mod heap_owners;
pub(crate) mod heap_index;
pub(crate) mod heap_roots;
pub(crate) mod ei_notes;
pub(crate) mod ei_phase;
pub(crate) mod indirect_stats;
pub(crate) mod roots;
pub(crate) mod value_wait_diag;
pub(crate) mod root_kinds;
pub(crate) mod defer;
mod rect_clear;
mod stamp;
mod stamp_cas;
mod stamp_cbv;
mod stamp_cbv_placed;
pub(crate) mod stamp_memo;
pub(crate) use stamp_memo::prefetch::line as prefetch_line;
pub(crate) mod stamp_room;
mod table_fill;
/// The host side of `victory_loader::table_fill` (`VICTORY_TABLE_FILL_HOOK=1`).
pub use table_fill::note as table_fill_note;
pub(crate) use table_fill::count_at;
pub(crate) mod stamp_view;
mod typed_format;
pub(crate) mod stamp_census;
pub(crate) mod stamp_index;
mod stamp_recent;
mod texbuf;
pub(crate) use stamp::{seal_of, SLOT_MARK};
#[cfg(target_arch = "x86_64")]
pub(crate) use stamp::stamp_slot_with as restamp_slot;
pub(crate) mod table_cache;
pub(crate) mod table_mirror;
pub(crate) mod table_shared;
mod table_shared_blood;
pub(crate) mod stamp_defer;
mod table_slots;
mod stamp_witness;
pub(crate) mod stamp_stall;
mod heap_transient;
mod table_census;
mod table_store;
pub(crate) mod tex_lazy;
pub(crate) mod views;
mod write_gen;

#[cfg(test)]
#[path = "list/table_stamp_rand_tests.rs"]
mod table_stamp_rand_tests;

#[cfg(test)]
#[path = "list/title_addr_fast_tests.rs"]
mod title_addr_fast_tests;


const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: parking_lot::Mutex<Vec<Upload>>,
    /// The Vulkan recording of the same calls ([`crate::record`]).
    ///
    /// Not gated, and not a fallback: a `/` list records its draw and
    /// dispatch calls here on every target, so the console's command stream
    /// exists as a value whether or not the host D3D12 path is compiled in.
    /// That is the port's direction of travel — the host half is what is
    /// being deleted — and it is what makes the recording testable and
    /// countable with no GPU at all.
    vulkan: parking_lot::Mutex<crate::record::List>,
    /// Newest deferred root-table stamp ticket when the title closed the list ([`crate::list::stamp_defer`]).
    stamp_ticket: std::sync::atomic::AtomicU64,
    /// Calls not run yet (`VICTORY_DEFER_RECORD`, [`defer`]); made by the first deferred call.
    defer: std::sync::OnceLock<std::sync::Arc<defer::Queue>>,
    /// True once `allocate_upload` pushed into `uploads` since the last reset.
    has_uploads: std::sync::atomic::AtomicBool,
    /// True once `wait_for` pushed into `VALUE_WAITS` since the last reset.
    has_value_wait: std::sync::atomic::AtomicBool,
    /// True once `value_wait_diag::event` recorded an event for this list since the last reset.
    has_diag_event: std::sync::atomic::AtomicBool,
}

impl Drop for List {
    fn drop(&mut self) {
        if let Some(queue) = self.defer.get() {
            queue.close_for_good();
        }
        roots::drop_list(std::ptr::from_ref::<List>(self) as This);
    }
}

const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);
















// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.



// Idle-list trim: memory stack by skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0),
// patch 13 (and the idle trim of its base).












pub(crate) extern "win64" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "win64" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "win64" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    let list = boxed(kind, pipeline, false);
    crate::ab::list_reset(std::ptr::from_ref(&*list) as usize);
    object::hand_out(LIST, list, iid, &LIST_IIDS, out)
}

/// A list; with `thin` one whose calls are written down (it has no host list).
pub(crate) fn boxed(kind: u32, pipeline: This, thin: bool) -> Box<List> {
    let _ = thin;
    let mut list = Box::new(List {
        object: match (crate::device::newer(), thin) {
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, false) => Object::new(&LIST_FUNCTIONS),
            _ => Object::new(&LIST_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        vulkan: parking_lot::Mutex::new(crate::record::List::new()),
        stamp_ticket: std::sync::atomic::AtomicU64::new(stamp_defer::UNCLOSED),
        defer: std::sync::OnceLock::new(),
        has_uploads: std::sync::atomic::AtomicBool::new(false),
        has_value_wait: std::sync::atomic::AtomicBool::new(false),
        has_diag_event: std::sync::atomic::AtomicBool::new(false),
    });
    let _ = pipeline;
    // `VICTORY_FREE_HOOKS`: the counted or free method table instead.
    if let Some(table) = free_hooks::table_for(crate::device::newer()) {
        list.object.set_table(table);
    }
    list
}

extern "win64" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "win64" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "win64" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "win64" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "win64" fn list_release(this: This) -> u32 {
    defer::drain(this, defer::DrainReason::Release);
    object::release_boxed::<List>(this)
}
extern "win64" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
/// The stamp-pool ticket a closed list stands for ([`stamp_defer::list_closed`]; unclosed: [`stamp_defer::UNCLOSED`]).
pub(crate) fn stamp_ticket_of(list: This) -> u64 {
    if list.is_null() {
        return stamp_defer::UNCLOSED;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*list.cast::<List>()).stamp_ticket.load(std::sync::atomic::Ordering::SeqCst) }
}
/// Marks `this` unclosed until its deferred `Op::Close` has executed.
pub(super) fn mark_unclosed(this: This) {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).stamp_ticket.store(stamp_defer::UNCLOSED, std::sync::atomic::Ordering::SeqCst) };
}
/// Stores the list's close-time stamp ticket after all prior ops have run.
pub(super) fn mark_closed(this: This) {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).stamp_ticket.store(stamp_defer::list_closed(), std::sync::atomic::Ordering::SeqCst) };
}
extern "win64" fn close(this: This) -> HRESULT {
    victory_core::critpath::list_closed();
    let _called = crate::timeline::span("the title's Close");
    if defer::close(this) {
        return S_OK;
    }
    // Everything the recording noted for the stamp pool has a ticket at or below this one.
    mark_closed(this);
    S_OK
}
extern "win64" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    defer::drain(this, defer::DrainReason::Reset);
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's list Reset");
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_OTHER_RESET);
    // SAFETY: `this` is one of our lists.
    let list_ref = unsafe { &*this.cast::<List>() };
    list_ref.stamp_ticket.store(stamp_defer::UNCLOSED, std::sync::atomic::Ordering::SeqCst);
    if let Some(table) = free_hooks::table_for(crate::device::newer()) {
        // SAFETY: the title does not call into a list while it resets it.
        unsafe { (*this.cast::<List>().cast_mut()).object.set_table(table) };
    }
    crate::fence_serial::forget(this);
    crate::skin_order::forget(this);
    crate::ab::list_reset(this as usize);
    crate::reuse_census::reset(this as usize);
    crate::phys::vram_tiles_wait::forget_list(this as usize);
    if list_ref.has_diag_event.swap(false, std::sync::atomic::Ordering::AcqRel) {
        value_wait_diag::forget(this);
    }
    // A wait recorded and never submitted goes with the recording.
    if list_ref.has_value_wait.swap(false, std::sync::atomic::Ordering::AcqRel)
        && VALUE_WAITS_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0
    {
        let mut waits = VALUE_WAITS.lock();
        waits.retain(|&(list, _)| list != this as usize);
        VALUE_WAITS_COUNT.store(waits.len(), std::sync::atomic::Ordering::Release);
    }
    // Every submission of the list has run (submissions are waited for).
    if list_ref.has_uploads.swap(false, std::sync::atomic::Ordering::AcqRel) {
        let mut guard = list_ref.uploads.lock();
        guard.clear();
        if guard.capacity() > 64 {
            guard.shrink_to(64);
        }
    }
    // The Vulkan recording of the calls so far goes with the reset, which is
    // what a console allocator's reuse means: the same list, a fresh
    // recording.
    // SAFETY: as above; the title neither records into the list nor submits
    // it during its reset.
    list_ref.vulkan.lock().reset();
    // And with it what the list had set: D3D12 state does not outlive a reset.
    roots::reset_list(this);
    crate::pipeline::draw_state::reset(this);
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    crate::pipeline::bound(pipeline);
    let _ = this;
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}


/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Whether `VICTORY_BARRIER_TEST=skip` disabled title barriers.
#[inline]
fn skip_barriers() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static SKIP: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = std::env::var_os("VICTORY_BARRIER_TEST").is_some_and(|v| v == "skip");
        SKIP.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match SKIP.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// Records a full memory barrier into the list's Vulkan stream.
///
/// Covers read-after-write (including `INDIRECT_COMMAND_READ` and shader reads)
/// and write-after-write (e.g. clear -> atomic add -> overwrite) across all
/// commands, matching the host `UAV_BARRIER`.
fn record_memory_barrier(this: This) {
    roots::invalidate_tables_for(this);
    if skip_barriers() {
        return;
    }
    record(
        this,
        victory_vulkan::stream::Command::Barrier(vec![
            victory_vulkan::command::Barrier::Memory {
                src_access: victory_vulkan::command::ALL_WRITES,
                dst_access: victory_vulkan::command::ALL_READS
                    | victory_vulkan::command::ALL_WRITES,
            },
        ]),
    );
}

/// Returns the console's barrier "actions" (none).
extern "win64" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    // `VICTORY_BARRIER_TEST=skip` records the dependency without recording
    // the barrier: the experiment that says whether a submission's barriers are
    // what the GPU faults on, when nothing in the validation layers names the
    // command.
    if count > 0 && !barriers.is_null() && !skip_barriers() {
        // SAFETY: the title passes `count` barriers.
        let title = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        if defer::take(this, || defer::Op::Barriers(title.into())) {
            return 0;
        }
        record_barriers(this, title);
    }
    0
}





/// Buffer to buffer: both are host memory, copied at submission.
extern "win64" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    if defer::take(this, || defer::Op::CopyBuffer { dst, dst_offset, src, src_offset, len }) {
        return;
    }
    copy_buffer_region_now(this, dst, dst_offset, src, src_offset, len);
}

pub(super) fn copy_buffer_region_now(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    roots::invalidate_tables_for(this);
    // Recorded on every target: the two host addresses are the buffers the
    // stream names, which is the console's own model.
    if let (Some(to), Some(from)) = (
        crate::resource::buffer_address(dst),
        crate::resource::buffer_address(src),
    ) {
        record_call::copy_buffer(this, to, dst_offset, from, src_offset, len);
    }
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

/// Records a title's resource barriers into the list's Vulkan stream.
///
/// The console's barrier is a pair of states on a resource; the stream wants
/// a stage and an access mask on each side. Every state a title names is
/// mapped to the conservative pair `ALL_COMMANDS` — what the host's own
/// fallback records as `UAV_BARRIER` — because the states are per-resource
/// and the stream's are per-memory-dependency: a barrier here means "these
/// writes are visible to those reads", which is exactly a full memory
/// barrier and never less than the title asked for.
///
/// A barrier on a *buffer* keeps the console's stronger reading: buffers have
/// no host resource to name, so a barrier on one waits for every shader write
/// before it, and the recorded access masks say so.
fn record_barriers(this: This, barriers: &[Barrier]) {
    if barriers.is_empty() {
        return;
    }
    for b in barriers {
        victory_vulkan::barrier_ask::legacy(b.flags);
    }
    // `VICTORY_SPLIT_BEGIN_DROP=1`: the end half records a full barrier of its own.
    if victory_vulkan::title_barrier::split_begin_drop()
        && victory_vulkan::title_barrier::legacy_begin_only(barriers.iter().map(|b| b.flags))
    {
        roots::invalidate_tables_for(this);
        return;
    }
    record_memory_barrier(this);
    if !crate::target::has_any_depth_uav_twin() {
        return;
    }
    const BEGIN_ONLY: u32 = 1;
    const UNORDERED_ACCESS: u32 = 0x8;
    let mut syncs: smallvec::SmallVec<[(This, u8); 4]> = smallvec::SmallVec::new();
    let mut begun: smallvec::SmallVec<[(This, bool); 4]> = smallvec::SmallVec::new();
    for b in barriers {
        if b.kind != 0 || b.first.is_null() || (b.flags & BEGIN_ONLY) != 0 {
            continue;
        }
        let before = (b.second >> 32) as u32;
        let after = b.last as u32;
        if crate::target::has_depth_uav_twin(b.first) {
            let ended = (before & UNORDERED_ACCESS) != 0 && (after & UNORDERED_ACCESS) == 0;
            let words = [b.kind, b.flags, before, after, 0, 0];
            crate::target::note_twin_barrier(b.first, "legacy", words, [0; 6], ended);
        }
        if (after & UNORDERED_ACCESS) != 0 && crate::target::twin_window::on() {
            begun.push((b.first, (before & UNORDERED_ACCESS) != 0));
        }
        if (before & UNORDERED_ACCESS) != 0
            && (after & UNORDERED_ACCESS) == 0
            && crate::target::has_depth_uav_twin(b.first)
            && !syncs.iter().any(|s| s.0 == b.first)
        {
            syncs.push((b.first, crate::target::BOTH_PLANES));
        }
    }
    if !syncs.is_empty() {
        sync_depth_uav_twins(this, &syncs, "barrier");
    }
    begin_twin_windows(this, &begun);
}



extern "win64" fn copy_resource(this: This, dst: This, src: This) {
    if defer::take(this, || defer::Op::CopyResource { dst, src }) {
        return;
    }
    copy_resource_now(this, dst, src);
}

pub(super) fn copy_resource_now(this: This, dst: This, src: This) {
    roots::invalidate_tables_for(this);
    copy_images::copy_resource(this, dst, src);
}

extern "win64" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

mod copies;
mod copy_images;
mod copy_layout;
mod copy_memory;
mod copy_placed;
pub(crate) mod copy_plan;
mod copy_readback;
pub(crate) mod map_readback;
mod copy_vulkan;
pub(crate) use copies::{CopyLocation, copy_texture_region, copy_texture_region_x, resolve};
pub(crate) use views::{IndexView, VertexView, index_buffer, vertex_buffers};

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "win64" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    // Recorded where the title asked for it: passes load their targets,
    // so this is what clears one. Rectangles and CPU descriptor are kept (`rect_clear`, `state::clear_target`).
    // SAFETY: the title passes four floats (null is tolerated).
    let Some(colour) = (unsafe { color.as_ref() }).copied() else {
        return;
    };
    // SAFETY: the title passes `count` rectangles.
    let rects = unsafe { rect_clear::read_rects(count, rects) };
    state::clear_target(this, handle, victory_vulkan::stream::ClearValue::Color(colour), rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "win64" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    // Flags: 1 depth, 2 stencil. Recorded as the colour clear is.
    // SAFETY: the title passes `count` rectangles.
    let rects = unsafe { rect_clear::read_rects(count, rects) };
    state::clear_target(
        this,
        handle,
        victory_vulkan::stream::ClearValue::DepthStencil {
            depth: (flags & 1 != 0).then_some(depth),
            stencil: (flags & 2 != 0).then_some(stencil),
        },
        rects,
    );
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "win64" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    if dst == 0 || src == 0 || len == 0 || dst == src {
        return;
    }
    if defer::take(this, || defer::Op::CopyMemory { dst, src, len }) {
        return;
    }
    copy_memory_now(this, dst, src, len);
}

pub(super) fn copy_memory_now(this: This, dst: u64, src: u64, len: u64) {
    roots::invalidate_tables_for(this);
    record_call::copy_buffer(this, dst, 0, src, 0, len);
    use std::sync::atomic::{AtomicU64, Ordering};
    static MEM_COPY_N: AtomicU64 = AtomicU64::new(0);
    let n = MEM_COPY_N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::info!(n, dst = format_args!("{dst:#x}"), src = format_args!("{src:#x}"), len, "CopyMemoryToMemoryX recorded");
    }
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "win64" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "win64" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    if defer::take(this, || defer::Op::DispatchX(x, y, z, flags)) {
        return;
    }
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_RECORD_DISPATCH);
    count_dispatch();
    {
        const THREAD_DIMENSIONS: u32 = 0x20;
        use std::sync::atomic::{AtomicU64, Ordering};
        static DX_N: AtomicU64 = AtomicU64::new(0);
        let n = DX_N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::info!(n, x, y, z, flags = format_args!("{flags:#x}"), "DispatchX called on Vulkan");
        }
        if flags & THREAD_DIMENSIONS == 0 {
            record_call::dispatch(this, x, y, z);
        } else {
            static TD_N: AtomicU64 = AtomicU64::new(0);
            let td = TD_N.fetch_add(1, Ordering::Relaxed) + 1;
            let cs = crate::indirect_audit::current_compute_shader(this as usize);
            let hash = cs.as_ref().map(|(h, _, _)| h.as_str()).unwrap_or("none");
            let first_for_hash = {
                static SEEN: std::sync::OnceLock<parking_lot::Mutex<rustc_hash::FxHashSet<String>>> =
                    std::sync::OnceLock::new();
                let mut g = SEEN.get_or_init(Default::default).lock();
                g.len() < 32 && g.insert(hash.to_owned())
            };
            if td <= 4 || first_for_hash || td.is_power_of_two() {
                let label = cs.as_ref().map(|(_, l, _)| l.as_str()).unwrap_or("none");
                let compiled = cs.as_ref().map(|(_, _, c)| *c).unwrap_or(false);
                tracing::warn!(td, x, y, z, flags = format_args!("{flags:#x}"), shader = %label, compiled, "DispatchX with THREAD_DIMENSIONS skipped on Vulkan");
            }
        }
    }
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "win64" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

fn query_shape(kind: u32) -> (Written, u64) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    }
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
extern "win64" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    if count == 0 {
        return;
    }
    let Some((_, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (_, bytes) = query_shape(kind);
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    let pieces = bytes / 8;
    let seq_base = crate::fence_serial::next_seq_range(u64::from(count) * pieces);
    if defer::take(this, || defer::Op::ResolveQueries { buffer, offset, seq_base, kind, count }) {
        return;
    }
    resolve_queries_at(this, kind, count, buffer, offset, seq_base);
}

pub(super) fn resolve_queries_at(this: This, kind: u32, count: u32, buffer: This, offset: u64, seq_base: u64) {
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = query_shape(kind);
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    let pieces = bytes / 8;
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..pieces {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write_with_seq(this, at as u64, what, 8, seq_base + i * pieces + piece);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "win64" fn set_pipeline(this: This, pipeline: This) {
    if defer::take(this, || defer::Op::Pipeline(pipeline)) {
        return;
    }
    crate::probe!("set_pipeline");
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_RECORD_PIPELINE);
    crate::pipeline::bound(pipeline);
    // A compute or graphics pipeline's facts (`pipeline::bind_facts`): the same bind without what its container fixed.
    if !victory_vulkan::mesh_probe::loop_limit_count()
        && let Some(facts) = crate::pipeline::bind_facts::get(pipeline)
    {
        match facts {
            crate::pipeline::bind_facts::Facts::Compute(c) => compute_bind::bind(this, pipeline, c),
            crate::pipeline::bind_facts::Facts::Graphics(g) => {
                crate::reuse_census::other_bind(this as usize);
                graphics_bind(this, pipeline, g);
            }
        }
        return;
    }
    crate::reuse_census::other_bind(this as usize);
    // Counted before it is dropped: with no host there is no `vk::Pipeline`
    // to bind, but whether the *title* asked is what a report has to be able
    // to tell apart from a title that never binds anything.
    {
        // The bind the counter only counted. A title pipeline becomes a
        // Vulkan pipeline on its first use, and the list records the bind --
        // so a draw that reaches `can_draw` has one, and the frame line's
        // "pipelines bound" is a number that moves. The pipeline is made
        // before the list is locked: making one takes the queue's lock.
        let shaders = crate::pipeline::shaders_of(pipeline);
        let shaders = crate::pipeline::pc_graphics::effective_shaders(&shaders);
        // A compute pipeline binds at the compute point, with its own root
        // arguments' sets, and leaves the graphics bind in force alone.
        // `VICTORY_SKIP_PIPELINES`: a skipped pipeline binds as one that could
        // not be made, so its draws and dispatches are dropped. The host
        // path checks it in `draw.rs`; without this the switch did nothing
        // on a Vulkan target, and a bisect with it measured nothing.
        let skipped = crate::pipeline::is_skipped(pipeline);
        crate::screen::note_bind(shaders.iter().map(|s| (s.stage, s.hash())));
        crate::settled_movie::note_bind_for_movie(shaders.iter().map(|s| (s.stage, s.hash())));
        // `VICTORY_LOOP_LIMIT_COUNT=1`: name every bound program's bucket for `loop limit hit: <hash> <name> N`.
        if victory_vulkan::mesh_probe::loop_limit_count() {
            for s in shaders.iter() {
                let hash = s.hash().to_string();
                victory_vulkan::mesh_probe::note(&hash, &format!("{} {}", &hash[..hash.len().min(16)], victory_shaders::names::label(&hash)));
            }
        }
        if !crate::pipeline::compute::is_compute(&shaders) {
            crate::taint::set_graphics(this as usize, shaders.iter().map(|s| (s.stage, s.hash().to_string())));
            crate::bvh_audit::note_graphics_bind(this as usize, shaders.iter().map(|s| (s.stage, s.hash())));
            if crate::phys::vram_shadow::audit::all_enabled() {
                crate::phys::vram_shadow::audit::note_graphics_bind(this as usize, shaders.iter().map(|s| (s.stage, s.hash())));
            }
            if victory_vulkan::mesh_probe::enabled()
                && let Some(ms) = shaders.iter().find(|s| s.stage == "mesh")
            {
                let hash = ms.hash().to_string();
                victory_vulkan::mesh_probe::note(&hash, &victory_shaders::names::label(&hash));
            }
        }
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_BOOKS);
        if crate::pipeline::compute::is_compute(&shaders) {
            let _ab = crate::ab::list_scope(this as usize);
            let command = crate::pipeline::compute::bind_command(&shaders).filter(|_| !skipped);
            victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_KEY);
            // A bind that binds nothing leaves the tables set under it unstamped; a live one pays them (`roots::owed`).
            roots::owed::set_compute_state(this, command.is_none());
            if let Some(cs) = shaders.iter().find(|s| s.stage == "compute") {
                let bound = if command.is_some() {
                    crate::taint::Bound::Ready
                } else if let Some(why) = skipped.then(|| crate::pipeline::skip_reason(pipeline)).flatten() {
                    crate::taint::Bound::Policy(why)
                } else {
                    crate::taint::Bound::Pending
                };
                crate::target::note_compute_bound(&cs.hash().to_string());
                crate::taint::set_pipeline(this as usize, &cs.hash().to_string(), cs.container(), bound);
                crate::bvh_audit::note_compute_bind(this as usize, cs.hash());
                crate::dispatch_hint::set_pipeline(this as usize, &cs.hash().to_string(), cs.container());
                crate::skin_alloc::set_pipeline(this as usize, &cs.hash().to_string(), command.is_some());
                crate::indirect_audit::note_compute_pipeline(
                    this as usize,
                    cs.hash(),
                    command.is_some(),
                );
                if crate::phys::vram_shadow::audit::all_enabled() {
                    crate::phys::vram_shadow::audit::note_compute_shader(cs.hash(), cs.container());
                }
            }
            victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_BOOKS);
            let sets = command
                .as_ref()
                .and_then(|_| crate::pipeline::compute::sets_command(roots::ensure_published(this, true)));
            victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_ROOTS);
            if let Some(mut list) = vulkan(this) {
                match command {
                    Some(command) => {
                        crate::mesh_fallback::note_compute_bind(this, Some(command.clone()));
                        list.stream_mut().push(command);
                        if let Some(sets) = sets {
                            list.stream_mut().push(sets);
                        }
                    }
                    // As for graphics: no dispatch through the one before.
                    None => {
                        crate::mesh_fallback::note_compute_bind(this, None);
                        list.stream_mut().push(victory_vulkan::stream::Command::unbind(
                            victory_vulkan::stream::handles::compute(),
                        ));
                    }
                }
            }
            state::saw_pipeline();
            return;
        }
        let writes: std::sync::Arc<[u8]> = crate::pipeline::writes_of(pipeline).into();
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_ALLOC);
        let draw = crate::pipeline::draw_state::edit_and_snapshot(this, |d| {
            d.elements = crate::pipeline::input_elements_of(pipeline);
            d.blend = crate::pipeline::blend_of(pipeline);
            d.blend_rest = crate::pipeline::blend_rest_of(pipeline);
            d.writes = writes;
            d.depth_stencil = crate::pipeline::depth_of(pipeline);
            d.raster = crate::pipeline::raster_of(pipeline);
            d.depth_bias = crate::pipeline::depth_bias_of(pipeline);
            // The console resets the quad sample mask at every SetPipelineState.
            d.quad_bits = None;
            d.int_inputs = crate::pipeline::vertex_layout::integer_inputs(&d.elements);
        });
        finish_graphics_bind(this, &shaders, skipped, draw, None);
    }
}

fn graphics_bind(this: This, pipeline: This, gfx: &crate::pipeline::bind_facts::Graphics) {
    let (shaders, screen_bits) = gfx.shaders_and_screen_bits();
    let (skipped, _) = gfx.skipped(pipeline);
    if crate::screen::log_enabled() {
        crate::screen::note_bind(shaders.iter().map(|s| (s.stage, s.hash())));
    } else {
        crate::screen::note_bind_bits(screen_bits);
    }
    crate::settled_movie::note_bind_for_movie(shaders.iter().map(|s| (s.stage, s.hash())));
    crate::taint::set_graphics(this as usize, shaders.iter().map(|s| (s.stage, s.hash().to_string())));
    crate::bvh_audit::note_graphics_bind(this as usize, shaders.iter().map(|s| (s.stage, s.hash())));
    if crate::phys::vram_shadow::audit::all_enabled() {
        crate::phys::vram_shadow::audit::note_graphics_bind(this as usize, shaders.iter().map(|s| (s.stage, s.hash())));
    }
    if victory_vulkan::mesh_probe::enabled()
        && let Some(hash) = gfx.mesh_hash.as_deref()
    {
        victory_vulkan::mesh_probe::note(hash, &victory_shaders::names::label(hash));
    }
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_BOOKS);
    let writes = gfx.writes(pipeline);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_ALLOC);
    let draw = crate::pipeline::draw_state::edit_and_snapshot(this, |d| {
        d.elements = std::sync::Arc::clone(&gfx.elements);
        d.blend = gfx.blend;
        d.blend_rest = std::sync::Arc::clone(&gfx.blend_rest);
        d.writes = writes;
        d.depth_stencil = gfx.depth_stencil;
        d.raster = gfx.raster;
        d.depth_bias = gfx.depth_bias;
        // The console resets the quad sample mask at every SetPipelineState.
        d.quad_bits = None;
        d.int_inputs = gfx.int_inputs;
    });
    finish_graphics_bind(this, shaders, skipped, draw, Some(&gfx.keys));
}

fn finish_graphics_bind(
    this: This,
    shaders: &crate::pipeline::draw_state::Shaders,
    skipped: bool,
    draw: crate::pipeline::draw_state::Draw,
    keys: Option<&crate::pipeline::vulkan::kept::Keys>,
) {
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_STATE);
    if draw.depth_bias.is_some() && !skipped {
        crate::pipeline::depth_bias::note_bind(&draw);
    }
    let command = crate::pipeline::vulkan::kept::bind(&draw, shaders, keys).filter(|_| !skipped);
    victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_KEY);
    if let Some(command) = command {
        // Our snapshot is let go before the list's state changes: a state
        // still shared is copied whole by the change.
        drop(draw);
        // Kept as the list's state as well: its submission re-emits it
        // into each pass. With `VICTORY_BIND_ONE_LOCK` it is filed below, with the delta: nothing in between reads it.
        let one_lock = crate::pipeline::draw_state::BIND_ONE_LOCK.on();
        if !one_lock {
            crate::pipeline::vulkan::remember_bind(this, shaders, command.clone());
        }
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_STATE);
        // What the pipeline no longer bakes, for this list's stream.
        let offset = roots::ensure_published(this, false);
        let sets = crate::pipeline::vulkan::sets_command_at(offset);
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_ROOTS);
        if let Some(mut list) = vulkan(this) {
            let stream = list.stream_mut();
            let filed = one_lock.then(|| command.clone());
            stream.push(command);
            // The sets its shaders read, right after the bind: a draw with
            // a pipeline and no descriptor set is `-08600`.
            if let Some(sets) = sets {
                stream.push(sets);
            }
            match filed {
                Some(command) => crate::pipeline::draw_state::set_bind_and_delta(this, command, shaders, |c| stream.push(c)),
                None => crate::pipeline::dynamic::delta_into(this, stream),
            }
        } else if one_lock {
            crate::pipeline::vulkan::remember_bind(this, shaders, command);
        }
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_PIPELINE_DELTA);
        state::pushed_pipeline();
    } else {
        // A pipeline this target could not make: none is bound from here,
        // so the draws after it are refused rather than run through the
        // pipeline before it. Measured: with the previous pipeline left
        // bound, every draw of a refused pipeline (the title binds
        // thousands it describes without a container) painted the target
        // with the last blit's shaders.
        let none = victory_vulkan::stream::Command::unbind(
            victory_vulkan::stream::handles::graphics(),
        );
        // A pipeline bound before this list's first `OMSetRenderTargets`
        // is not refused, it is waiting for a pass to be built for
        // (`vulkan::bind_command`): the list has no pass open, so no draw
        // can run through an earlier pipeline, and submission puts the
        // real bind in at the top of each pass (`inject::passes`). A null
        // bind pushed here only made the recorder warn on every bind
        // (thousands a run, one pipeline). A pipeline that is refused
        // for another reason still unbinds, and is named.
        let waiting = !skipped && !shaders.is_empty() && draw.formats.is_none();
        if !waiting {
            crate::pipeline::unbound::note("set_pipeline", &draw, shaders, skipped);
        }
        drop(draw);
        crate::pipeline::vulkan::remember_bind(this, shaders, none.clone());
        if !waiting && let Some(mut list) = vulkan(this) {
            list.stream_mut().push(none);
            crate::pipeline::dynamic::bias_into(this, list.stream_mut());
            crate::pipeline::draw_state::note_null_bind(this);
        }
    }
    state::saw_pipeline();
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. The host orders
/// nothing between dispatches by itself: what shaders wrote is waited for
/// here as at the title's barriers (the ray-tracing structure builder has
/// no other wait between its stages).
/// (Arguments may be what earlier shaders wrote from here on:
/// `State::synced`.)
extern "win64" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    // Counted at the title's call, not again when a queued barrier runs.
    if !defer::replaying() {
        victory_vulkan::barrier_ask::sync(flags, control);
    }
    if defer::take(this, || defer::Op::MemoryBarrier) {
        return;
    }
    record_memory_barrier(this);
    let _ = (this, flags, control, address, size);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "win64" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}


/// The memory of [`allocate_upload`] where no host GPU reads it by address.
struct Upload(Vec<u8>);

impl Upload {
    fn new(len: usize) -> Option<Upload> {
        Some(Upload(vec![0; len]))
    }
    fn start(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "win64" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let list_ref = unsafe { &*this.cast::<List>() };
    list_ref.uploads.lock().push(block);
    list_ref.has_uploads.store(true, std::sync::atomic::Ordering::Release);
    at
}

/// `OMSetSampleMaskX(mask)`: which samples of a 2x2 quad's pixels draws
/// may write, 16 bits per pixel.
/// Draws with a pixel shader under a mask that leaves pixels out take a
/// pipeline whose pixel shader discards them (`pipeline::quad_mask`, behind
/// `VICTORY_QUAD_MASK=1`), by each pixel's sample 0 bit: host targets have one
/// sample. The first mask that leaves samples out is logged.
extern "win64" fn sample_mask_x(this: This, mask: u64) {
    if defer::take(this, || defer::Op::SampleMask(mask)) {
        return;
    }
    if crate::pipeline::quad_mask::set(this, mask) {
        state::rebind_in_force(this);
    }
    use std::sync::atomic::{AtomicBool, Ordering};
    static SEEN: AtomicBool = AtomicBool::new(false);
    if mask != u64::MAX && !SEEN.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            mask = format_args!("{mask:#018x}"),
            "a sample mask that leaves samples out (VICTORY_QUAD_MASK=1 makes masked draws discard those pixels)"
        );
    }
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order): any arguments,
/// nothing returned.
extern "win64" fn ignored_state(_: This) {}


/// Without a host GPU every draw state call is ignored.
/// Without a host GPU every draw state call is ignored.
mod compute_bind;
#[cfg(test)]
#[path = "list/compute_bind_bench.rs"]
mod compute_bind_bench;
mod state;
mod free_hooks;

fn count_draw() {
    let at = crate::sharded::Sharded::shard_index();
    DRAWS.add_at(at, 1);
    DRAWS_EVER.add_at(at, 1);
}

/// `(rendering passes opened, pipelines bound)` since the previous call.
///
/// Both counts exist because a frame can be refused a draw by either gate --
/// `CommandBuffer::can_draw` wants a pass open *and* a pipeline bound -- and a
/// report that named only one would send the next reader after the wrong half.
/// Nothing on this target pushes either command yet, so both read zero; the
/// pair is what turns `drawn=0` into a named cause.
pub(crate) fn asked() -> (u64, u64, u64) {
    state::asked()
}

pub(crate) fn take_state_counts() -> (u64, u64) {
    use std::sync::atomic::AtomicU64;
    static PASSES: AtomicU64 = AtomicU64::new(0);
    static PIPELINES: AtomicU64 = AtomicU64::new(0);
    let since = |last: &AtomicU64, now: u64| now - last.swap(now, std::sync::atomic::Ordering::Relaxed);
    let (passes, pipelines) = state::pushed();
    (since(&PASSES, passes), since(&PIPELINES, pipelines))
}

/// Every draw recorded since the start (the warm-up start watches it).
static DRAWS_EVER: crate::sharded::Sharded = crate::sharded::Sharded::new();

/// Draws recorded since the start, any kind ([`take_counts`] empties its own count).
pub(crate) fn draws_ever() -> u64 {
    DRAWS_EVER.get()
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: their *host* execution is dropped until their shaders
/// translate (decision 0007). What the console asked for is still recorded
/// into the Vulkan stream ([`record_call`]), which is what a run on this
/// target reads.
extern "win64" fn draw_ignored(_: This) {
    count_draw();
}

/// Records `command` into a title list's Vulkan recording, on every target.
///
/// This is where a console call becomes part of the command stream
/// ([`crate::record`]) rather than a host call: what is recorded here is what
/// the title asked for, argument for argument, so the stream says what the
/// frame *is* even while the translation of resources, root signatures and
/// pipelines is still landing. Called from both the host path and the
/// no-host stubs, so a Windows run and a Linux run produce the same stream.
fn record(this: This, command: victory_vulkan::stream::Command) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists, and it does not reset the
    // list while recording into it.
    unsafe { (*this.cast::<List>()).vulkan.lock().push(command) };
}

/// The draw state a submission needs, as the stream records it: the calls
/// that are complete at the console's level and belong to the stream rather
/// than to the host.
mod record_call {
    use super::{This, record};
    use victory_vulkan::stream::Command;

    /// `Draw(vertices, instances, first, first_instance)`.
    pub(super) fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
        crate::screen::note_draw();
        // A zero-area pass looks like a draw whose shader writes nothing.
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(
                    vertices,
                    instances,
                    first,
                    area = ?crate::target::last_pass_area(),
                    "a draw is recorded"
                );
            }
        }
        if crate::taint::skip_draw(this as usize) {
            return;
        }
        super::state::flush_roots(this, false);
        crate::devmem::on_draw(this as usize);
        crate::placement::on_draw(this as usize);
        if crate::phys::vram_shadow::audit::consumers_active() {
            crate::phys::vram_shadow::audit::on_draw(this as usize, "draw");
        }
        record(
            this,
            Command::Draw {
                vertex_count: vertices,
                instance_count: instances,
                first_vertex: first,
                first_instance,
            },
        );
        crate::settled_movie::after_quad(this, vertices, instances);
        crate::skin_alloc::on_draw(this);
        crate::img_dump::after_work(this, false, record);
    }

    /// `DrawIndexed(indices, instances, first, base, first_instance)`.
    pub(super) fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        crate::screen::note_draw();
        if crate::taint::skip_draw(this as usize) {
            return;
        }
        super::state::flush_roots(this, false);
        crate::devmem::on_draw(this as usize);
        crate::placement::on_draw(this as usize);
        if crate::phys::vram_shadow::audit::consumers_active() {
            crate::phys::vram_shadow::audit::on_draw(this as usize, "draw_indexed");
        }
        record(
            this,
            Command::DrawIndexed {
                index_count: indices,
                instance_count: instances,
                first_index: first,
                vertex_offset: base,
                first_instance,
            },
        );
        crate::settled_movie::after_quad(this, indices, instances);
        crate::skin_alloc::on_draw(this);
        crate::img_dump::after_work(this, false, record);
    }

    /// `Dispatch(x, y, z)`.
    pub(super) fn dispatch(this: This, x: u32, y: u32, z: u32) {
        if crate::compute_hooks::dead(this as usize) {
            return;
        }
        // audit, devmem, taint, then the census (it reuses the taint walk, `VICTORY_CENSUS_HANDOFF`), skin alloc: `compute_hooks`.
        crate::compute_hooks::run(this as usize, true);
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_DISPATCH_HOOKS);
        let sets = super::state::flush_roots_cmd(this, true);
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_DISPATCH_ROOTS);
        let hint = crate::dispatch_hint::hint(this as usize, None);
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_DISPATCH_HINT);
        if let Some(mut list) = super::vulkan(this) {
            let stream = list.stream_mut();
            if let Some(sets) = sets {
                stream.push(sets);
            }
            if let Some(hint) = hint {
                stream.push(hint);
            }
            stream.push(Command::Dispatch { x, y, z });
        }
        crate::img_dump::after_work(this, true, record);
    }

    /// `DispatchMesh(x, y, z)` / `DispatchMeshX(x, 1, 1)`.
    pub(super) fn draw_mesh_tasks(this: This, x: u32, y: u32, z: u32) {
        if crate::taint::skip_draw(this as usize) {
            return;
        }
        super::state::flush_roots(this, false);
        if crate::phys::vram_shadow::audit::consumers_active() {
            crate::phys::vram_shadow::audit::on_draw(this as usize, "draw_mesh");
        }
        if crate::mesh_fallback::enabled() && crate::mesh_fallback::record(this, crate::mesh_fallback::Work::Direct { x, y, z }) {
            return;
        }
        record(this, Command::DrawMeshTasks { x, y, z });
        crate::skin_alloc::on_draw(this);
        crate::img_dump::after_work(this, false, record);
    }

    /// Pushes a multi-dispatch indirect run under a single `list.vulkan` lock acquisition.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_dispatch_indirect_run(
        this: This,
        sets: Option<Command>,
        buf: u64,
        base_offset: u64,
        address: u64,
        stride: u32,
        max: u32,
    ) {
        use victory_vulkan::stream::handles::buffer;
        let off_of = |i: u32| u64::from(i) * u64::from(stride);
        // Before the lock: a hint walks the root tables, under locks of its own.
        let hints: smallvec::SmallVec<[Option<Command>; 4]> =
            (0..max).map(|i| crate::dispatch_hint::hint(this as usize, Some(address + off_of(i)))).collect();
        if let Some(mut list) = super::vulkan(this) {
            let stream = list.stream_mut();
            if let Some(sets) = sets {
                stream.push(sets);
            }
            for (i, hint) in (0..max).zip(hints) {
                let off = off_of(i);
                if let Some(hint) = hint {
                    stream.push(hint);
                }
                stream.push(Command::DispatchIndirect {
                    buffer: buffer(buf),
                    offset: base_offset + off,
                });
            }
        }
    }

    /// `ExecuteIndirect` on Vulkan for single-argument `Draw` (0), `DrawIndexed`
    /// (1), `Dispatch` (2 / 105), and `DispatchMesh` (10) signatures.
    pub(super) fn execute_indirect(
        this: This,
        kind: u32,
        stride: u32,
        max: u32,
        address: u64,
        counter: Option<u64>,
    ) -> bool {
        use victory_vulkan::stream::handles::buffer;
        let counted = counter.is_some();
        let (min_bytes, ok) = match kind {
            0 => (16u64, max == 1 || stride == 16),
            1 => (20u64, max == 1 || stride == 20),
            2 | 105 => (12u64, !counted && (max == 1 || (stride >= 12 && stride % 4 == 0))),
            10 => (12u64, max == 1 || stride == 12),
            _ => return false,
        };
        if !ok {
            return false;
        }
        if max == 0 {
            return true;
        }
        let needed = if max == 1 {
            min_bytes
        } else {
            u64::from(max - 1)
                .saturating_mul(u64::from(stride))
                .saturating_add(min_bytes)
        };
        // Must run even when `!vram_tiles::owns`: `keep_whole` calls `vram_shadow::check_view` first.
        crate::phys::vram_tiles::keep_whole(address, needed);
        if crate::phys::vram_shadow::audit::consumers_active() {
            crate::phys::vram_shadow::audit::on_indirect(this as usize, kind, address, needed, counter);
        }
        super::ei_phase::mark(super::ei_phase::Phase::KeepWhole);
        let Some(args) = crate::resource::device_span_for(address, needed) else {
            return false;
        };
        if args.1 % 4 != 0 || args.2 < needed {
            return false;
        }
        let count_span = match counter {
            Some(addr) => {
                let Some(span) = crate::resource::device_span_for(addr, 4) else {
                    return false;
                };
                if span.1 % 4 != 0 || span.2 < 4 {
                    return false;
                }
                Some(span)
            }
            None => None,
        };
        super::ei_phase::mark(super::ei_phase::Phase::Spans);
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_SPANS);
        match kind {
            0 => {
                let sets = super::state::flush_roots_cmd(this, false);
                super::ei_phase::mark(super::ei_phase::Phase::Flush);
                victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_FLUSH);
                let cmd = match count_span {
                    Some(c) => Command::DrawIndirectCount {
                        buffer: buffer(args.0),
                        offset: args.1,
                        count_buffer: buffer(c.0),
                        count_offset: c.1,
                        max_count: max,
                    },
                    None => Command::DrawIndirect {
                        buffer: buffer(args.0),
                        offset: args.1,
                        count: max,
                    },
                };
                if let Some(mut list) = super::vulkan(this) {
                    let stream = list.stream_mut();
                    if let Some(sets) = sets {
                        stream.push(sets);
                    }
                    stream.push(cmd);
                }
                true
            }
            1 => {
                let sets = super::state::flush_roots_cmd(this, false);
                super::ei_phase::mark(super::ei_phase::Phase::Flush);
                victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_FLUSH);
                let cmd = match count_span {
                    Some(c) => Command::DrawIndexedIndirectCount {
                        buffer: buffer(args.0),
                        offset: args.1,
                        count_buffer: buffer(c.0),
                        count_offset: c.1,
                        max_count: max,
                    },
                    None => Command::DrawIndexedIndirect {
                        buffer: buffer(args.0),
                        offset: args.1,
                        count: max,
                    },
                };
                if let Some(mut list) = super::vulkan(this) {
                    let stream = list.stream_mut();
                    if let Some(sets) = sets {
                        stream.push(sets);
                    }
                    stream.push(cmd);
                }
                true
            }
            2 | 105 => {
                let sets = super::state::flush_roots_cmd(this, true);
                super::ei_phase::mark(super::ei_phase::Phase::Flush);
                victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_FLUSH);
                if max == 1 {
                    let hint = crate::dispatch_hint::hint(this as usize, Some(address));
                    if let Some(mut list) = super::vulkan(this) {
                        let stream = list.stream_mut();
                        if let Some(sets) = sets {
                            stream.push(sets);
                        }
                        if let Some(hint) = hint {
                            stream.push(hint);
                        }
                        stream.push(Command::DispatchIndirect {
                            buffer: buffer(args.0),
                            offset: args.1,
                        });
                    }
                } else {
                    push_dispatch_indirect_run(this, sets, args.0, args.1, address, stride, max);
                }
                true
            }
            10 => {
                let sets = super::state::flush_roots_cmd(this, false);
                super::ei_phase::mark(super::ei_phase::Phase::Flush);
                victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_FLUSH);
                if crate::mesh_fallback::enabled() {
                    if let Some(sets) = sets {
                        record(this, sets);
                    }
                    // One scratch region per draw: each command of the run is its own dispatch and draw.
                    // A GPU-side count is only taken for one command: past the count the arguments are
                    // whatever the producer left.
                    if (count_span.is_some() && max > 1) || max > 64 {
                        tracing::warn!(max, counted = count_span.is_some(), "an indirect mesh draw run is too long for the compute fallback: dropped");
                        return true;
                    }
                    for i in 0..max {
                        let offset = args.1 + u64::from(i) * u64::from(stride);
                        crate::mesh_fallback::record(this, crate::mesh_fallback::Work::Indirect { buffer: args.0, offset });
                    }
                    return true;
                }
                let cmd = match count_span {
                    Some(c) => Command::DrawMeshTasksIndirectCount {
                        buffer: buffer(args.0),
                        offset: args.1,
                        count_buffer: buffer(c.0),
                        count_offset: c.1,
                        max_count: max,
                    },
                    None => Command::DrawMeshTasksIndirect {
                        buffer: buffer(args.0),
                        offset: args.1,
                        count: max,
                    },
                };
                if let Some(mut list) = super::vulkan(this) {
                    let stream = list.stream_mut();
                    if let Some(sets) = sets {
                        stream.push(sets);
                    }
                    stream.push(cmd);
                }
                true
            }
            _ => unreachable!(),
        }
    }

    /// `CopyBufferRegion`: complete at the console's level once both sides
    /// are host memory, which is exactly what the console's unified memory
    /// makes them — so the stream names the two host addresses as the
    /// buffers they are.
    pub(super) fn copy_buffer(
        this: This,
        dst: u64,
        dst_offset: u64,
        src: u64,
        src_offset: u64,
        size: u64,
    ) {
        use victory_vulkan::stream::handles::buffer;
        // The stream names Vulkan buffers, and `src`/`dst` are the title's
        // host addresses: handed over as handles, the driver read them as
        // buffer objects and the copy engine faulted on a made-up device
        // address (Xid 31, CE0, FAULT_PDE) with no device loss reported, so
        // the queue's timeline never moved again. Each side is resolved to the
        // buffer it lies in, the way a vertex bind is, and a copy that one
        // side cannot hold is left out rather than sent.
        if size == 0 {
            return;
        }
        if let Some(at) = src.checked_add(src_offset) {
            crate::phys::vram_tiles::keep_whole(at, size);
        }
        if let Some(at) = dst.checked_add(dst_offset) {
            crate::phys::vram_tiles_wait::record_list(this as usize, &[(at, size)]);
            crate::phys::vram_tiles::written::note_range(at, size);
            crate::phys::vram_tiles::rare::note(&[(at, size)]);
        }
        let (Some(from), Some(to)) = (
            src.checked_add(src_offset).and_then(|at| crate::resource::device_span_for(at, size)),
            dst.checked_add(dst_offset).and_then(|at| crate::resource::device_span_for(at, size)),
        ) else {
            refused_copy("a side is in no mirrored heap or importable range", src, dst, size);
            return;
        };
        if from.2 < size || to.2 < size {
            refused_copy("a side's buffer ends before the copy does", src, dst, size);
            return;
        }
        if from.0 == to.0
            && from.1 < to.1.saturating_add(size)
            && to.1 < from.1.saturating_add(size)
        {
            refused_copy("overlapping copy within one buffer", src, dst, size);
            return;
        }
        record(
            this,
            Command::CopyBuffer {
                src: buffer(from.0),
                src_offset: from.1,
                dst: buffer(to.0),
                dst_offset: to.1,
                size,
            },
        );
    }

    /// Says (the first 8, then at powers of two) that a `CopyBufferRegion`
    /// was not sent to the GPU, and why.
    fn refused_copy(why: &'static str, src: u64, dst: u64, size: u64) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static REFUSED: AtomicU64 = AtomicU64::new(0);
        let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(
                refused = n,
                src = format_args!("{src:#x}"),
                dst = format_args!("{dst:#x}"),
                size,
                why,
                "a buffer copy left out of the stream"
            );
        }
    }
}

/// The Vulkan recording of a title list, for a queue that is about to run it
/// ([`crate::record::Recorder`]) and for a diagnostics run that counts what a
/// frame recorded.
/// The queue of `list`'s deferred calls, made on first use.
fn queue_of(this: This) -> &'static std::sync::Arc<defer::Queue> {
    // SAFETY: the title passes one of our lists, which outlives its use (as [`vulkan`]).
    let list = unsafe { &*this.cast::<List>() };
    list.defer.get_or_init(|| defer::Queue::new(this))
}

fn queue_if_any(this: This) -> Option<&'static std::sync::Arc<defer::Queue>> {
    if this.is_null() {
        return None;
    }
    // SAFETY: as [`queue_of`].
    unsafe { &*this.cast::<List>() }.defer.get()
}

/// Finishes every list of a submission in parallel before reading their tickets, waits, or streams.
pub(crate) fn finish_deferred(lists: &[This]) {
    defer::finish_lists(lists);
}

pub(crate) fn vulkan(this: This) -> Option<parking_lot::MutexGuard<'static, crate::record::List>> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists, which outlives the guard's
    // use of it (the caller holds the list while the queue runs it).
    let list = unsafe { &*this.cast::<List>() };
    // A reader of the recording never sees it with calls still queued.
    if let Some(queue) = list.defer.get() {
        queue.drain(defer::DrainReason::VulkanRead);
    }
    Some(list.vulkan.lock())
}

/// A copy of a title list's recorded stream.
///
/// Copied rather than borrowed because `ExecuteCommandLists` does not consume
/// a list: the title keeps recording into it, and a submission that took the
/// recording away would leave the title's next frame with an empty list it
/// never emptied. A stream is a `Vec` of small commands, so the copy is one
/// allocation per list per frame.
pub(crate) fn vulkan_stream(this: This) -> Option<victory_vulkan::stream::Stream> {
    vulkan(this).map(|list| {
        let src = list.stream();
        if src.is_empty() {
            victory_vulkan::stream::Stream::new()
        } else {
            src.clone()
        }
    })
}

/// The streams of `lists`, in the order the queue must run them, which is
/// what [`crate::record::Recorder::execute_streams`] submits.
pub(crate) fn vulkan_streams(lists: &[This]) -> Option<Vec<victory_vulkan::stream::Stream>> {
    if lists.iter().any(|l| l.is_null()) {
        return None;
    }
    defer::finish_lists(lists);
    let mut streams = Vec::with_capacity(lists.len());
    for &this in lists {
        // SAFETY: verified non-null above; caller holds the lists for this submission.
        let list = unsafe { &*this.cast::<List>() };
        if let Some(queue) = list.defer.get()
            && queue.is_busy()
        {
            queue.drain(defer::DrainReason::Submit);
        }
        let guard = list.vulkan.lock();
        let src = guard.stream();
        streams.push(if src.is_empty() {
            victory_vulkan::stream::Stream::new()
        } else {
            src.clone()
        });
    }
    Some(streams)
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "win64" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    if defer::take(this, || defer::Op::Indirect { signature, max, arguments, offset, count, count_offset }) {
        return;
    }
    let _crit = victory_core::critpath::record_hook(victory_core::critpath::event::FAM_RECORD_INDIRECT);
    let _ei = ei_phase::begin();
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = if count.is_null() {
        None
    } else {
        crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset)
    };
    ei_phase::mark(ei_phase::Phase::Sig);
    let mut ran = false;
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        if crate::frame_dump::active() && crate::frame::current() >= 6_000 {
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOGGED.load(std::sync::atomic::Ordering::Relaxed) < 24
                && (*kind == 10 || *kind == 1 || *kind == 0)
            {
                let n = LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 24 {
                    let mut w = [0u32; 5];
                    if crate::devmem::host_may_read(address, 20) && crate::resource::readable_end(address).is_some_and(|e| address + 20 <= e) {
                        // SAFETY: verified readable for 20 bytes.
                        w = unsafe { (address as *const [u32; 5]).read_unaligned() };
                    }
                    let cw = counter.and_then(|c| {
                        crate::resource::readable_end(c)
                            .filter(|&e| c + 4 <= e)
                            .map(|_| unsafe { (c as *const u32).read_unaligned() })
                    });
                    tracing::info!(
                        frame = crate::frame::current(),
                        kind = *kind,
                        stride,
                        max,
                        addr = format_args!("{address:#x}"),
                        words = ?w,
                        count_word = ?cw,
                        "execute_indirect args sample"
                    );
                }
            }
        }
        // Indirect arguments and counts are GPU-produced (culling): never tiles under GPU_WRITTEN=0.
        // RW tiles: the page a GPU-sized dispatch reads its grid from has one copy (`vram_tiles_args.rs`).
        // Both notes of the argument range and of the count word, once per range per thread (`ei_notes`, `VICTORY_EI_NOTES=0` = every call).
        ei_notes::note(address, u64::from(stride.max(4)) * u64::from(max.max(1)), counter);
        ei_phase::mark(ei_phase::Phase::Notes);
        indirect_stats::note(*kind, address, counter);
        ei_phase::mark(ei_phase::Phase::Stats);
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_NOTES);
        let is_compute = *kind == 2 || *kind == 105;
        if is_compute && crate::compute_hooks::dead(this as usize) {
            return;
        }
        if is_compute {
            crate::compute_hooks::run(this as usize, false);
        } else if crate::compute_hooks::tex_trace_active() {
            crate::args_snap::tex_trace::draw(this);
        }
        ei_phase::mark(ei_phase::Phase::ComputeHooks);
        if crate::taint::skip_indirect(this as usize, *kind, address, stride, max, counter) {
            return;
        }
        if matches!(*kind, 0 | 1 | 10) && crate::taint::skip_draw(this as usize) {
            return;
        }
        ei_phase::mark(ei_phase::Phase::Skip);
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_HOOKS);
        ran = record_call::execute_indirect(this, *kind, stride, max, address, counter);
        ei_phase::mark(ei_phase::Phase::Record);
        victory_core::critpath::record_part(victory_core::critpath::event::FAM_INDIRECT_RECORD);
        if crate::args_log::enabled() {
            crate::args_log::note(this as usize, *kind, address, max, ran);
        }
        if ran {
            if !is_compute {
                crate::skin_alloc::on_draw(this);
            }
            crate::img_dump::after_work(this, is_compute, record);
        }
    }
    if ran {
        return;
    }
    INDIRECT.add(1);
    static SEEN: parking_lot::Mutex<Vec<usize>> = parking_lot::Mutex::new(Vec::new());
    let mut seen = SEEN.lock();
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.take()
}
static INDIRECT: crate::sharded::Sharded = crate::sharded::Sharded::new();
fn count_dispatch() {
    DISPATCHES.add(1);
}
extern "win64" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: crate::sharded::Sharded = crate::sharded::Sharded::new();
static DISPATCHES: crate::sharded::Sharded = crate::sharded::Sharded::new();

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    (DRAWS.take(), DISPATCHES.take())
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    /// Recording order among the waits and held writes of all lists (`crate::value_hold`).
    pub(crate) seq: u64,
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `VICTORY_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        let met = self.holds();
        met
    }

    /// The value at the address now (its low half for a 32-bit wait), if mapped: what the lane has
    /// issued a write of, though the title is not told it yet (`crate::fence_async::in_flight`),
    /// else what the memory holds.
    pub(crate) fn current(&self) -> Option<u64> {
        if let Some(v) = crate::fence_async::in_flight_for(self.address, self.wide) {
            return Some(v);
        }
        let bytes = if self.wide { 8 } else { 4 };
        let mut raw = [0u8; 8];
        (self.address != 0 && crate::host_read::read_value(self.address, &mut raw[..bytes]))
            .then(|| u64::from_le_bytes(raw))
    }

    fn holds(&self) -> bool {
        self.address == 0 || self.current().is_none_or(|v| self.holds_for(v))
    }


    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & 0xFFFF_FFFF, self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// The waits lists recorded since their last reset, by list.
static VALUE_WAITS: parking_lot::Mutex<Vec<(usize, ValueWait)>> = parking_lot::Mutex::new(Vec::new());
static VALUE_WAITS_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let (_, taken) = take_waits_of(lists);
    taken.into_iter().filter(|t| !t.met_now()).map(|t| t.wait).collect()
}

/// A wait taken from [`VALUE_WAITS`], with the list's index and, when the lock scope is the old one
/// (`VICTORY_VALUE_WAIT_READ_UNLOCKED=0`), the answer read while the lock was held.
struct Taken {
    index: usize,
    wait: ValueWait,
    read_locked: Option<bool>,
}

impl Taken {
    fn met_now(&self) -> bool {
        self.read_locked.unwrap_or_else(|| self.wait.met())
    }
}

/// `VICTORY_VALUE_WAIT_READ_UNLOCKED` (on; `=0` = read the labels while `VALUE_WAITS` is held): the
/// waits of the lists are taken under the lock and read after it is released. The read can sleep in
/// the kernel on the address-space lock (w212: `submit.value_hold` / `submit.plan` asleep in
/// `process_vm_rw` up to 3.2 s), and every job thread's `wait_for` takes this lock to record a wait.
#[inline]
fn read_unlocked() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = !std::env::var("VICTORY_VALUE_WAIT_READ_UNLOCKED").is_ok_and(|v| v.trim() == "0");
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// Takes the waits of `lists` out of [`VALUE_WAITS`] (whether there were any, then them in recorded
/// order), reading their labels only after the lock is released unless [`read_unlocked`] is off.
fn take_waits_of(lists: &[This]) -> (bool, Vec<Taken>) {
    let unlocked = read_unlocked();
    let mut taken = Vec::new();
    let mut waits = VALUE_WAITS.lock();
    waits.retain(|&(list, wait)| match lists.iter().position(|&l| l as usize == list) {
        Some(index) => {
            taken.push(Taken { index, wait, read_locked: (!unlocked).then(|| wait.met()) });
            false
        }
        None => true,
    });
    VALUE_WAITS_COUNT.store(waits.len(), std::sync::atomic::Ordering::Release);
    drop(waits);
    (!taken.is_empty(), taken)
}

/// `VICTORY_VALUE_WAIT_HOLD` (on; `=0` runs everything in call order): a submission whose lists wait for a value (`>=`) that no
/// submitted work has written yet is held behind it (`crate::record::xqueue`, as a queue `Wait`),
/// and every list's bottom-of-pipe writes are done when the list is issued, so the lane runs the
/// waiting work after the work that writes its value, as the console's GPU does. Not with
/// `VICTORY_FENCE_SERIALIZE` (which does the writes at completion and never holds).
#[inline]
pub(crate) fn value_wait_hold() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = !std::env::var("VICTORY_VALUE_WAIT_HOLD").is_ok_and(|v| v.trim() == "0") && !crate::fence_serial::on();
        if !on {
            tracing::warn!("VICTORY_VALUE_WAIT_HOLD=0: in-list value waits order nothing; queues run in call order");
        }
        ON.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => init(),
    }
}

/// The xqueue fence that stands for the label at `address` (bit 63 set; bit 62 for a 32-bit one).
pub(crate) fn label_fence(address: u64, wide: bool) -> usize {
    (address | 1 << 63 | if wide { 0 } else { 1 << 62 }) as usize
}

/// The value of a label fence ([`label_fence`]) now; `None` for any other fence.
pub(crate) fn label_value(fence: usize) -> Option<u64> {
    let f = fence as u64;
    if f >> 63 == 0 {
        return None;
    }
    let wide = f >> 62 & 1 == 0;
    if let Some(v) = crate::fence_async::in_flight_for(f & !(3 << 62), wide) {
        return Some(v);
    }
    let mut raw = [0u8; 8];
    let bytes = if wide { 8 } else { 4 };
    crate::host_read::read_value(f & !(3 << 62), &mut raw[..bytes]).then(|| u64::from_le_bytes(raw))
}

impl ValueWait {
    /// The xqueue fence and value a hold for this wait names (`>=` only).
    pub(crate) fn hold(&self) -> (usize, u64, u64) {
        let mask = if self.wide { u64::MAX } else { 0xFFFF_FFFF };
        (label_fence(self.address, self.wide), self.reference & mask, self.current().unwrap_or(0) & mask)
    }
}

/// Drains any console `WaitOnValue` records attached to `lists` and returns
/// `true` if at least one wait was recorded (used on Linux to insert a GPU
/// cross-queue timeline wait between graphics and async compute).
pub(crate) fn take_value_waits_any(queue: usize, lists: &[This]) -> bool {
    take_value_waits(queue, lists).0
}

/// As [`take_value_waits_any`], with, per list, the waits a hold needs (`crate::value_hold`):
/// `>=` waits not met now and not met by a write the same list holds.
pub(crate) fn take_value_waits(queue: usize, lists: &[This]) -> (bool, Vec<Vec<ValueWait>>) {
    value_wait_diag::submission();
    let mut per = vec![Vec::new(); lists.len()];
    if VALUE_WAITS_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return (false, per);
    }
    let (found, taken) = take_waits_of(lists);
    let unmet: Vec<(usize, ValueWait)> = taken.into_iter().filter(|t| !t.met_now()).map(|t| (t.index, t.wait)).collect();
    if !unmet.is_empty() {
        let all: Vec<ValueWait> = unmet.iter().map(|u| u.1).collect();
        value_wait_diag::unmet_at_submit(queue, lists, &all);
        for (i, wait) in unmet {
            let own = crate::fence_serial::held_values_at(wait.address)
                .iter()
                .any(|&(l, v)| l == lists[i] as usize && wait.holds_for(v));
            if wait.comparison == 7 && !own {
                per[i].push(wait);
            }
        }
    }
    (found, per)
}


fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    let seq = crate::fence_serial::next_seq();
    if defer::take(this, || defer::Op::Wait { address, reference, seq, comparison, wide }) {
        return;
    }
    wait_for_op(this, address, comparison, reference, wide, seq);
}

pub(super) fn wait_for_op(this: This, address: u64, comparison: u32, reference: u64, wide: bool, seq: u64) {
    let wait = ValueWait {
        seq,
        address,
        comparison,
        reference,
        wide,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    // The list is cut here, and the wait stands before what follows.
    if !this.is_null() {
        // SAFETY: `this` is one of our lists.
        unsafe { (*this.cast::<List>()).has_value_wait.store(true, std::sync::atomic::Ordering::Release) };
    }
    if value_wait_diag::logging_events() {
        let at = vulkan(this).map_or(0, |l| l.stream().len());
        value_wait_diag::event(this, at, 'W', address, reference);
        if !this.is_null() {
            // SAFETY: as above.
            unsafe { (*this.cast::<List>()).has_diag_event.store(true, std::sync::atomic::Ordering::Release) };
        }
    }
    let mut waits = VALUE_WAITS.lock();
    waits.push((this as usize, wait));
    VALUE_WAITS_COUNT.store(waits.len(), std::sync::atomic::Ordering::Release);
}
extern "win64" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, false);
}
extern "win64" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, true);
}

/// One of the title's barrier groups, laid out as the PC's
/// `D3D12_BARRIER_GROUP`: the kind of its barriers (0 global, 1 texture,
/// 2 buffer), how many, and where they are.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    barriers: *const u8,
}

/// What the barriers of a call say of unordered access (what shaders write).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GroupWrites {
    /// A barrier ends an unordered access: what shaders wrote is used next.
    /// Also what is not understood (a kind unknown, no groups given).
    Ended,
    /// Unordered access only begins.
    Begun,
    /// Other accesses and layouts alone.
    Other,
}

/// Each barrier of the groups as `(kind, [sync before, sync after, access
/// before, access after])`: barriers of all kinds begin with those four
/// (16, 64 and 40 bytes a global, texture and buffer barrier). `false` if
/// a group is not one of those kinds, and nothing more is read.
///
/// # Safety
/// `groups` holds `count` groups of the title, live for the call.
unsafe fn group_barriers(
    groups: *const u8,
    count: u32,
    mut each: impl FnMut(u32, [u32; 4]),
) -> Result<(), victory_vulkan::barrier_ask::GroupFail> {
    use victory_vulkan::barrier_ask::GroupFail;
    const SIZES: [usize; 3] = [16, 64, 40];
    if groups.is_null() {
        return Err(GroupFail::NullGroups);
    }
    // SAFETY: the caller's.
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    for g in groups {
        let Some(&size) = SIZES.get(g.kind as usize) else {
            return Err(GroupFail::UnknownKind);
        };
        if g.count > 0 && g.barriers.is_null() {
            return Err(GroupFail::NullBarriers);
        }
        for i in 0..g.count as usize {
            // SAFETY: `count` barriers of that size, each beginning with four 32-bit values.
            each(g.kind, unsafe { g.barriers.add(i * size).cast::<[u32; 4]>().read_unaligned() });
        }
    }
    Ok(())
}

/// What the groups say of unordered access ([`GroupWrites`]).
///
/// # Safety
/// As [`group_barriers`].
unsafe fn group_writes(groups: *const u8, count: u32) -> GroupWrites {
    const UNORDERED: u32 = 0x10;
    let mut found = GroupWrites::Other;
    // SAFETY: the caller's.
    let known = unsafe {
        group_barriers(groups, count, |_, [_, _, before, after]| {
            if before & UNORDERED != 0 {
                found = GroupWrites::Ended;
            } else if after & UNORDERED != 0 && found == GroupWrites::Other {
                found = GroupWrites::Begun;
            }
        })
        .is_ok()
    };
    if known { found } else { GroupWrites::Ended }
}



/// Records scoped Vulkan memory barriers from D3D12 Enhanced Barrier groups,
/// falling back safely to `ALL_COMMANDS` when `groups` is null or unknown.
/// What `Barrier(groups)` records, read from the title's arrays at the call: the memory barrier, then the
/// depth-twin copies of the resources whose UAV writes ended.
#[derive(Default)]
pub(crate) struct Enhanced {
    memory: EnhancedMemory,
    /// Depth resources whose UAV writes end here, with the planes the barrier names.
    syncs: Vec<(This, u8)>,
    /// Those whose UAV writes begin here, and whether they already could be written (`twin_window.rs`; empty when it is off).
    begun: Vec<(This, bool)>,
}

#[derive(Default)]
enum EnhancedMemory {
    #[default]
    None,
    Full,
    One {
        barrier: victory_vulkan::command::Barrier,
        indirect_widened: bool,
    },
}

fn enhanced_read(count: u32, groups: *const u8) -> Enhanced {
    let mut read = Enhanced::default();
    if count == 0 {
        return read;
    }
    if !skip_barriers() {
        let drop_split = victory_vulkan::title_barrier::split_begin_drop();
        let mut dropped = 0u64;
        let mut raw: smallvec::SmallVec<[[u32; 4]; 8]> = smallvec::SmallVec::new();
        // SAFETY: `groups` points to `count` title barrier groups (or null).
        let parsed = unsafe {
            group_barriers(groups, count, |kind, words| {
                victory_vulkan::barrier_ask::enhanced(kind, words);
                if drop_split && victory_vulkan::title_barrier::is_droppable_begin(words) {
                    dropped += 1;
                } else {
                    raw.push(words);
                }
            })
        };
        if let Err(reason) = parsed {
            victory_vulkan::barrier_ask::note_group_fail(reason);
            crate::target::twin_window::barrier_unread();
            read.memory = EnhancedMemory::Full;
            return read;
        }
        victory_vulkan::title_barrier::note_split_dropped(dropped);
        if let (Some(barrier), indirect_widened) = victory_vulkan::command::enhanced_memory_barrier_info(&raw) {
            read.memory = EnhancedMemory::One { barrier, indirect_widened };
        }
    }
    if !groups.is_null() && crate::target::has_any_depth_uav_twin() {
        // SAFETY: title passed `count` barrier groups for this call.
        unsafe { collect_depth_twin_uav_ends(groups, count, &mut read.syncs, &mut read.begun) };
    }
    read
}

fn enhanced_apply(this: This, read: Enhanced) {
    match read.memory {
        EnhancedMemory::None => {}
        EnhancedMemory::Full => record_memory_barrier(this),
        EnhancedMemory::One { barrier, indirect_widened } => {
            if !this.is_null() {
                // SAFETY: same as `record`: the title passes one of our lists,
                // and it does not reset the list while recording into it.
                unsafe {
                    (*this.cast::<List>())
                        .vulkan
                        .lock()
                        .stream_mut()
                        .barrier_with_indirect_mark(vec![barrier], indirect_widened);
                }
            }
        }
    }
    if !read.syncs.is_empty() {
        sync_depth_uav_twins(this, &read.syncs, "barrier_groups");
    }
    begin_twin_windows(this, &read.begun);
}

/// Marks where shaders may write the stencil twins of `begun` (`twin_window.rs`).
fn begin_twin_windows(this: This, begun: &[(This, bool)]) {
    for &(resource, from_uav) in begun {
        if let Some(mark) = crate::target::twin_window::begin(resource, from_uav) {
            record(this, mark);
        }
    }
}

/// Scans enhanced `D3D12_BARRIER_GROUP` texture barriers (`kind == 1`, 64 B)
/// for depth resources with a Vulkan UAV twin transitioning out of
/// `UNORDERED_ACCESS`, appending their `This` handles to `out`, and those going into it to `begun`.
///
/// # Safety
/// `groups` must point to `count` valid title `Group` headers whose texture
/// barrier arrays are readable for this call.
pub(super) unsafe fn collect_depth_twin_uav_ends(
    groups: *const u8,
    count: u32,
    out: &mut Vec<(This, u8)>,
    begun: &mut Vec<(This, bool)>,
) {
    const TEXTURE_KIND: u32 = 1;
    const TEXTURE_SIZE: usize = 64;
    const ACC_UAV: u32 = 0x10;
    // D3D12_BARRIER_LAYOUT: UNORDERED_ACCESS = 3,
    // DIRECT_QUEUE_UNORDERED_ACCESS = 20, COMPUTE_QUEUE_UNORDERED_ACCESS = 26 (22 and 23
    // are DIRECT_QUEUE_COPY_SOURCE/COPY_DEST; the title logs 19 = DIRECT_QUEUE_GENERIC_READ
    // with access DEPTH_STENCIL_READ|SHADER_RESOURCE, which fits this numbering).
    let is_uav_layout = |layout: u32| matches!(layout, 3 | 20 | 26);
    if groups.is_null() || count == 0 {
        return;
    }
    // SAFETY: caller guarantees `groups` holds `count` `Group` entries.
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    for g in groups {
        if g.kind != TEXTURE_KIND || g.count == 0 || g.barriers.is_null() {
            continue;
        }
        for i in 0..g.count as usize {
            // SAFETY: each `D3D12_TEXTURE_BARRIER` is 64 bytes:
            // [SyncBefore, SyncAfter, AccessBefore, AccessAfter, LayoutBefore, LayoutAfter, pResource(u64), ...]
            let base = unsafe { g.barriers.add(i * TEXTURE_SIZE) };
            let header = unsafe { base.cast::<[u32; 6]>().read_unaligned() };
            // A begin half left out has no barrier for the copy to stand behind: the end half syncs.
            if victory_vulkan::title_barrier::split_begin_drop()
                && victory_vulkan::title_barrier::is_droppable_begin([header[0], header[1], header[2], header[3]])
            {
                continue;
            }
            let access_before = header[2];
            let access_after = header[3];
            let layout_before = header[4];
            let layout_after = header[5];
            let from_uav = (access_before & ACC_UAV) != 0 || is_uav_layout(layout_before);
            let to_uav = (access_after & ACC_UAV) != 0 || is_uav_layout(layout_after);
            let ended_uav = from_uav && !to_uav;
            let resource = unsafe { base.add(24).cast::<This>().read_unaligned() };
            if !crate::target::has_depth_uav_twin(resource) {
                continue;
            }
            // SAFETY: as above; `D3D12_BARRIER_SUBRESOURCE_RANGE` follows the resource.
            let range = unsafe { base.add(32).cast::<[u32; 6]>().read_unaligned() };
            crate::target::note_twin_barrier(resource, "enhanced", header, range, ended_uav);
            if !ended_uav {
                if to_uav && crate::target::twin_window::on() {
                    begun.push((resource, from_uav));
                }
                continue;
            }
            let planes = crate::target::barrier_planes(range);
            match out.iter_mut().find(|s| s.0 == resource) {
                Some(s) => s.1 |= planes,
                None => out.push((resource, planes)),
            }
        }
    }
}

/// Emits `Command::CopyDepthFromImage` for each depth-UAV-twin resource whose
/// UAV writes just ended at a barrier.
pub(super) fn sync_depth_uav_twins(this: This, resources: &[(This, u8)], via: &'static str) {
    for &(resource, planes) in resources {
        for copy in crate::target::depth_uav_twin_copy(resource, planes) {
        {
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                tracing::info!(
                    n,
                    via,
                    resource = format_args!("{:#x}", resource as usize),
                    mode = ?copy.mode,
                    dst_format = ?copy.dst_format,
                    extent = ?copy.extent,
                    "syncing depth-plane UAV twin into depth plane on UAV barrier exit"
                );
            }
        }
        record(this, victory_vulkan::stream::Command::CopyDepthFromImage(copy));
        }
    }
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: scoped stage/access barriers from
/// the title's `SyncBefore`/`SyncAfter`/`AccessBefore`/`AccessAfter`.
extern "win64" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    if count == 0 {
        return;
    }
    let read = enhanced_read(count, groups);
    if matches!(read.memory, EnhancedMemory::None) && read.syncs.is_empty() && read.begun.is_empty() {
        return;
    }
    if defer::enabled() && !defer::replaying() {
        defer::take(this, || defer::Op::Enhanced(Box::new(read)));
        return;
    }
    enhanced_apply(this, read);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "win64" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    if address == 0 {
        return;
    }
    let seq = crate::fence_serial::next_seq();
    let v = u64::from(value);
    if defer::take(this, || defer::Op::Write { address, value: v, seq, kind: 0, bytes: 4 }) {
        return;
    }
    defer_write_with_seq(this, address, Written::Value(v), 4, seq);
    value_written(this, address, v);
}
extern "win64" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    if address == 0 {
        return;
    }
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let seq = crate::fence_serial::next_seq();
    let kind = match flags {
        GPU_TIMESTAMP => 1,
        SYSTEM_TIMESTAMP => 2,
        _ => 0,
    };
    if defer::take(this, || defer::Op::Write { address, value, seq, kind, bytes: 8 }) {
        return;
    }
    let what = match kind {
        1 => Written::GpuTimestamp,
        2 => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write_with_seq(this, address, what, 8, seq);
    if let Written::Value(value) = what {
        value_written(this, address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `VICTORY_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    let _ = (this, address, value);
}

pub(super) fn defer_write_with_seq(this: This, address: u64, what: Written, bytes: usize, seq: u64) {
    if address == 0 {
        return;
    }
    crate::phys::vram_tiles_wait::record_list(this as usize, &[(address, bytes as u64)]);
    crate::phys::vram_tiles::written::note_range(address, bytes as u64);
    if let Written::Value(v) = what
        && value_wait_diag::logging_events()
    {
        let at = vulkan(this).map_or(0, |l| l.stream().len());
        value_wait_diag::event(this, at, 'S', address, v);
        if !this.is_null() {
            // SAFETY: `this` is one of our lists.
            unsafe { (*this.cast::<List>()).has_diag_event.store(true, std::sync::atomic::Ordering::Release) };
        }
    }
    if crate::fence_serial::on() || crate::overlap::policy().hold_writes || value_wait_hold() {
        crate::fence_serial::hold_with_seq(this, address, what, bytes, seq);
        return;
    }
    if let Written::Value(v) = what {
        value_wait_diag::wrote(address, v);
    }
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, state::compute_root_signature as *const ()),  // 0x108 compute root signature
    (34, state::graphics_root_signature as *const ()), // 0x110 graphics root signature
    (35, state::root_table_c as *const ()),       // 0x118 compute table
    (36, state::root_table as *const ()),         // 0x120 graphics table
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::root_cbv_c as *const ()),         // 0x148 CBV (compute)
    (42, state::root_cbv as *const ()),           // 0x150 CBV
    (43, state::root_srv_c as *const ()),         // 0x158 SRV (compute)
    (44, state::root_srv as *const ()),           // 0x160 SRV
    (45, state::root_uav_c as *const ()),         // 0x168 UAV (compute)
    (46, state::root_uav as *const ()),           // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, crate::pipeline::ignored_census::shading_rate as *const ()), // 0x3e0, counted only
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_mark as *const ()),             // 0xe0 BeginQuery
    (29, query_mark as *const ()),             // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `Barrier(group count, groups)`, with 16-byte groups `(type, count,
/// barriers)` and 40-byte buffer barriers (title+0x95e0 builds them).
/// 0x470: `OMSetSampleMaskX(quad sample mask)`, from the title's state
/// flush. 0x4a0: `AllocateFromCommandAllocatorX`.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, sample_mask_x as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));

#[cfg(test)]
mod tests;
#[cfg(test)]
mod dead_dispatch_tests;
#[cfg(test)]
mod hook_benches;
#[cfg(test)]
mod hook_opt_tests;
