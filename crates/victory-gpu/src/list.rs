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
pub(crate) mod dispatch_lean;
pub(crate) mod hooks_memo_v3;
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
mod stamp_frame_keep;
mod texbuf;
pub(crate) use stamp::{seal_of, SLOT_MARK};
#[cfg(target_arch = "x86_64")]
pub(crate) use stamp::stamp_slot_with as restamp_slot;
pub(crate) mod table_cache;
pub(crate) mod table_stamp_v2;
pub(crate) mod table_mirror;
pub(crate) mod table_shared;
mod table_shared_blood;
mod table_shared_ops;
pub(crate) mod stamp_defer;
pub(crate) mod stamp_late;
mod table_slots;
mod stamp_witness;
pub(crate) mod stamp_stall;
mod heap_transient;
mod table_census;
mod table_store;
pub(crate) mod bake;
pub(crate) mod bake_witness;
pub(crate) mod tex_lazy;
pub(crate) mod views;
mod write_gen;

#[cfg(all(test, target_os = "linux"))]
#[path = "list/table_stamp_rand_tests.rs"]
mod table_stamp_rand_tests;

#[cfg(test)]
#[path = "list/title_addr_fast_tests.rs"]
mod title_addr_fast_tests;

mod value_waits;
pub(crate) use value_waits::{ValueWait, label_fence, label_value, take_value_waits, value_wait_hold};
pub(super) use value_waits::wait_for_op;
use value_waits::{VALUE_WAITS, VALUE_WAITS_COUNT, wait_value, wait_value64};
#[cfg(test)]
use value_waits::wait_for;
mod barrier_groups;
pub(crate) use barrier_groups::Enhanced;
#[cfg(test)]
pub(crate) use barrier_groups::GroupWrites;
pub(super) use barrier_groups::sync_depth_uav_twins;
use barrier_groups::{barrier_groups, begin_twin_windows, enhanced_apply};
#[cfg(test)]
use barrier_groups::{EnhancedMemory, Group, enhanced_read, group_writes};
mod set_pipeline;
use set_pipeline::set_pipeline;
mod barriers;
pub(crate) use barriers::{Barrier, Rect};
pub(super) use barriers::{copy_buffer_region_now, copy_memory_now, copy_resource_now};
use barriers::{barrier, clear_dsv, clear_rtv, copy_buffer_region, copy_memory, copy_resource, copy_resource_x, dispatch_x, driver_hint, record_memory_barrier, skip_barriers};
#[cfg(test)]
use barriers::UAV_BARRIER;
mod queries;
pub(super) use queries::{defer_write_with_seq, resolve_queries_at};
use queries::{resolve_queries, write32, write64};
mod execute;
pub(crate) use execute::{asked_ever, finish_deferred, take_counts, vulkan, vulkan_streams};
#[cfg(test)]
pub(crate) use execute::vulkan_stream;
use execute::{DRAWS, count_dispatch, execute_indirect, queue_if_any, queue_of};
mod create;
pub(crate) use create::{create_allocator, create_list, create_list_x, stamp_ticket_of};
#[cfg(test)]
pub(crate) use create::boxed;
pub(super) use create::{mark_closed, mark_unclosed};
use create::{allocator_query, allocator_release, allocator_reset, close, list_query, list_release, list_type, reset};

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
    /// Submitted since the last reset ([`stamp_late`]).
    submitted: std::sync::atomic::AtomicBool,
    /// True once `wait_for` pushed into `VALUE_WAITS` since the last reset.
    has_value_wait: std::sync::atomic::AtomicBool,
    /// True once `value_wait_diag::event` recorded an event for this list since the last reset.
    has_diag_event: std::sync::atomic::AtomicBool,
    /// Graphics policy skip currently bound on this list (`work_books::DRAW_*`).
    policy_draw: std::sync::atomic::AtomicU8,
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

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "win64" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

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
/// pipeline whose pixel shader discards them (`pipeline::quad_mask`, on by
/// default; `VICTORY_QUAD_MASK=0` disables), by each pixel's sample 0 bit: host targets have one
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
            "a sample mask that leaves samples out (quad mask is on by default; VICTORY_QUAD_MASK=0 disables, VICTORY_QUAD_MASK_MAX_TWINS caps twins)"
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

#[inline]
pub(super) fn set_policy_draw(this: This, policy: u8) {
    if !this.is_null() {
        // SAFETY: the title passes one of our lists.
        unsafe { (*this.cast::<List>()).policy_draw.store(policy, std::sync::atomic::Ordering::Relaxed) };
    }
}

#[inline]
pub(super) fn note_policy_draw(this: This) {
    if !this.is_null() {
        // SAFETY: the title passes one of our lists.
        let policy = unsafe { (*this.cast::<List>()).policy_draw.load(std::sync::atomic::Ordering::Relaxed) };
        if policy != crate::work_books::DRAW_NONE {
            crate::work_books::policy_draw(policy);
        }
    }
}

/// One `ExecuteIndirect`: a dispatch when its signature says so. `draws_ever` counts it either way, as `free_hooks` asks for "draws and
/// indirect calls".
fn count_indirect(compute: bool) {
    if compute {
        count_dispatch();
        DRAWS_EVER.add(1);
    } else {
        count_draw();
    }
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

/// Draws and indirect calls recorded since the start ([`take_counts`] empties its own count).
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
mod record_call;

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
mod ei_early_dead_tests;
#[cfg(all(test, target_os = "linux"))]
mod hook_benches;
#[cfg(test)]
mod hook_opt_tests;
