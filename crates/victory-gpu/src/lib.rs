//! The console's D3D12.X command streams and GPU memory, recorded onto Vulkan.
//!
//! There is one host graphics target — Vulkan, with SPIR-V shaders — on every
//! host (decision 0004). This crate is the half that faces the *title*: it
//! implements the D3D12.X objects and methods a console title calls, and what
//! it does with them is record Vulkan. The D3D12 names here are the title's
//! API, not a host backend, which is why most of this crate is portable and
//! why none of it calls into host D3D12.
//
//! There is no host D3D12 anywhere in this crate: the old Windows backend (the
//! `#[cfg(windows)]` modules that called `ID3D12*`) is gone, and Windows runs the
//! same Vulkan path as Linux. What differs per host is small and lives in
//! `host_os` (thread priority, own-memory reads), `maps` (readable ranges),
//! `file_at` (positioned file I/O) and `phys` (chunked physical imports, Linux
//! only; Windows takes the per-mapping import).
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be recorded onto Vulkan. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! [`present`] (swap chain).

#![allow(
    dead_code,
    unused_imports,
    unused_variables,
    unused_mut,
    unused_assignments,
    private_interfaces,
    dropping_copy_types,
    clippy::type_complexity,
    clippy::too_many_arguments,
    clippy::chunks_exact_to_as_chunks,
    clippy::collapsible_if,
    clippy::collapsible_else_if,
    clippy::collapsible_match,
    clippy::unusual_byte_groupings,
    clippy::manual_is_multiple_of,
    clippy::needless_range_loop,
    clippy::useless_vec,
    clippy::unnecessary_to_owned,
    clippy::doc_lazy_continuation,
    clippy::items_after_test_module,
    clippy::precedence,
    clippy::redundant_closure,
    clippy::unnecessary_cast,
    clippy::cloned_ref_to_slice_refs,
    clippy::identity_op,
    clippy::assertions_on_constants,
    clippy::manual_range_contains,
    clippy::large_enum_variant,
    clippy::let_and_return,
    clippy::field_reassign_with_default,
    clippy::unnecessary_sort_by,
    clippy::needless_borrow,
    clippy::manual_clamp,
    clippy::question_mark,
    clippy::needless_lifetimes,
    clippy::if_same_then_else,
    clippy::len_zero,
    clippy::bool_assert_comparison,
    clippy::single_range_in_vec_init,
    clippy::ok_expect,
    clippy::empty_line_after_doc_comments,
    clippy::needless_return,
    clippy::manual_checked_ops,
    clippy::derivable_impls,
    clippy::manual_div_ceil,
    clippy::redundant_pattern_matching,
    clippy::ptr_arg,
    clippy::manual_map,
    clippy::needless_option_as_deref,
    clippy::option_as_ref_deref,
    clippy::unnecessary_map_or,
    clippy::unnecessary_lazy_evaluations,
    clippy::extra_unused_type_parameters,
    clippy::unnecessary_unwrap,
    clippy::manual_find,
    clippy::manual_retain,
    clippy::manual_slice_fill,
    clippy::manual_swap,
    clippy::map_clone,
    clippy::match_like_matches_macro,
    clippy::needless_bool,
    clippy::needless_continue,
    clippy::needless_late_init,
    clippy::new_without_default,
    clippy::nonminimal_bool,
    clippy::or_fun_call,
    clippy::redundant_field_names,
    clippy::redundant_guards,
    clippy::search_is_some,
    clippy::single_match,
    clippy::too_long_first_doc_paragraph,
    clippy::unnecessary_filter_map,
    clippy::vec_init_then_push,
    clippy::while_let_on_iterator,
    clippy::zero_prefixed_literal,
    clippy::int_plus_one,
    clippy::cmp_owned,
    clippy::expect_fun_call,
    clippy::for_kv_map,
    clippy::implicit_saturating_sub,
    clippy::iter_kv_map,
    clippy::manual_flatten,
    clippy::manual_memcpy,
    clippy::manual_pattern_char_comparison,
    clippy::manual_saturating_arithmetic,
    clippy::manual_strip,
    clippy::map_entry,
    clippy::needless_borrows_for_generic_args,
    clippy::needless_collect,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_question_mark,
    clippy::needless_splitn,
    clippy::op_ref,
    clippy::partialeq_to_none,
    clippy::redundant_at_rest_pattern,
    clippy::redundant_locals,
    clippy::redundant_slicing,
    clippy::repeat_once,
    unused_doc_comments,
    improper_ctypes_definitions,
    clippy::blocks_in_conditions,
    clippy::box_collection,
    clippy::clone_on_copy,
    clippy::declare_interior_mutable_const,
    clippy::explicit_counter_loop,
    clippy::large_unopt_stack_frames,
    clippy::let_unit_value,
    clippy::manual_contains,
    clippy::manual_inspect,
    clippy::manual_range_patterns,
    clippy::map_identity,
    clippy::match_ref_pats,
    clippy::needless_borrowed_reference,
    clippy::result_large_err,
    clippy::some_filter,
    clippy::unit_arg,
    clippy::while_let_loop,
    clippy::same_item_push,
    clippy::should_implement_trait,
    clippy::single_char_pattern,
    clippy::sliced_string_as_bytes,
    clippy::slow_vector_initialization,
    clippy::string_extend_chars,
    clippy::trim_split_whitespace,
    clippy::unnecessary_fold,
    clippy::unnecessary_mut_passed,
    clippy::unnecessary_operation,
    clippy::useless_conversion,
    clippy::useless_format,
    clippy::wrong_self_convention
)]

mod dump_mem;
mod sharded;
mod padded;
mod spv_intern;
mod held;
mod fence_serial;
mod fence_async;
mod mono;
mod overlap;
mod buffer_dump;
mod gpu_time;
mod gpu_time_all;
mod gpu_marks;
mod draw_stats;
mod import_dedup;
mod prefault;
/// Told after physical pages are shown to the title (`VICTORY_IMPORT_SMOOTH`).
pub use prefault::shown as physical_pages_shown;
mod isolator;
mod file_at;
mod host_os;
mod host_read;
#[cfg(test)]
mod submit_walk_cost;
#[cfg(test)]
mod host_read_bench;
pub use host_read::set_fault_safe_read64;
mod host_write;
mod import_phases;
pub use host_write::set_fault_safe_write64;
mod maps;
mod procmap;
pub use maps::{Probe as ReadableProbe, set_title_memory_readable, set_title_memory_readable_snapshots};
mod phys_run;
mod phys;
pub use phys::{
    PhysRun, prewarm_physical_backing, set_title_memory_next_run, set_title_memory_range_alone,
    set_title_memory_runs,
};
pub mod alloc_probe;
pub mod counters;
pub mod critspan;
mod interlock_counters;
pub mod console;
pub mod descriptor;
pub mod device;
#[cfg(target_arch = "x86_64")]
pub mod dxr;
#[cfg(target_arch = "x86_64")]
mod dxr_bounds;
#[cfg(target_arch = "x86_64")]
pub mod dxr_vk;
#[cfg(target_arch = "x86_64")]
pub mod dxr_host;
#[cfg(target_arch = "x86_64")]
pub mod dxr_record;
#[cfg(target_arch = "x86_64")]
pub(crate) mod dxr_view;
#[cfg(target_arch = "x86_64")]
pub(crate) mod dxr_zero;
pub mod dxgi;
pub mod fence;
pub mod frame;
mod gpu_writes;
mod huge_tables;
mod hazard;
mod hazard_scan;
pub(crate) mod frame_dump;
pub(crate) mod shader_traits;
pub(crate) mod indirect_audit;
mod args_log;
mod taint;
mod work_books;
mod compute_phase;
mod compute_hooks;
mod ambient_gi;
mod reuse_census;
mod readable_memo;
/// In-run paired A/B (`victory-soak --ab-variants` / `--ab-switches`).
mod ab;
mod placement;
mod placement_np;
mod placement_pool;
mod placement_defer;
mod out_witness;
mod bvh_audit;
mod bvh_audit_table;
mod placement_kernels;
mod rtv_ranges;
mod dispatch_access;
mod dispatch_hint;
mod uav_memory;
mod devmem;
// There is no host D3D12 layer on any host (decision 0004): this is the stub
// that reports "no host device" to the few callers that still ask.
#[path = "host/absent.rs"]
mod host;
/// Whether the portable overlay settings menu is open: the title gets no
/// keyboard or gamepad input while shown (read by `victory-hle`).
pub static SETTINGS_MENU_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Counts the times F1's KEY BINDINGS wrote the mouse and keyboard bindings file: the input
/// module reads the file again when it changes.
pub static MNK_BINDINGS_CHANGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
mod mesh_fallback;
pub mod list;
pub mod object;
pub mod pipeline;
// The console's command stream recorded onto Vulkan: a list is a stream of
// commands, and a queue replays it into a `victory_vulkan` command buffer.
// Not gated: nothing in it calls host D3D12, which is the point of it.
pub mod record;
mod framecap;
mod free_hooks;
mod table_watch;
pub(crate) mod desc_trace;
pub mod framereplay;
pub mod query;
pub mod queue;
mod ahead;
mod queue_issue;
mod queue_present;
// The switch and the device seam of a NaN/Inf range probe
// (`VICTORY_RANGE_PROBE`); the classification and the report it feeds are
// portable and live in `victory_formats::range_probe`. Nothing calls it.
pub mod range_probe;
pub mod resource;
pub mod root;
// A title texture on this target's Vulkan device: the image a native
// rendering pass will name. Not gated: it is `victory_vulkan`'s device and
// `victory_shader`'s translation, neither of which is host D3D12.
pub mod screenshot;
mod settled;
/// `VICTORY_SHOTS`: the shown picture at steps of the scene's time.
mod shots;
mod settled_movie;
mod skin_alloc;
mod skin_order;
mod value_hold;
pub use settled_movie::{set_skip_all_movies, skip_all_movies};
pub mod target;
pub mod window;
mod root_portable;
#[cfg(test)]
mod mesh_probe_tests;
pub mod signature;

/// The portable half of [`streamline`]: which DLSS mode a render and output
/// size call for, and the FidelityFX mode of the same ratio. Nothing here
/// calls NVIDIA's library, so it is what a host that will never load it can
/// still name — the app's 1440p patch writes a title's renderer from it.
#[path = "streamline/mod_portable.rs"]
pub mod streamline;
pub mod ngx;
mod switch;
// The D3D12 state translation checked against the console's own tables: tests
// only, no code.
#[cfg(test)]
mod state_conformance;
pub mod remap;
mod args_snap;
mod img_dump;
mod texcopy;
pub mod present_timeline;
pub mod queue_timeline;
pub mod screen;
pub mod timeline;

pub use host::{log_defrag_counters, on_failure};





/// The logical processors [`keep_off_the_frames_cores`] leaves a thread on.
pub fn off_the_frames_cores() -> usize {
    {
        std::thread::available_parallelism().map_or(4, |n| n.get())
    }
}

/// Returns `true` once 3D world rendering pipelines have started compiling
/// (distinguishing front-end / title screens from live 3D gameplay with zero overhead).
pub fn world_frames_active() -> bool {
    pipeline::vulkan::made_count() >= 64
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}

/// Which screen the title's last presented frames showed (start screen, escape
/// menu, or neither): see [`screen`].
pub fn current_screen() -> screen::Screen {
    screen::current()
}

static WORLD_DRAWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A mesh-shader pipeline (the world's indirect draws) has been bound: the
/// first 3D-world frame is being recorded. Front-end screens never bind one.
pub fn world_drawn() -> bool {
    WORLD_DRAWN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Registers the title memory manager's answer to "every address that shows the
/// pages of `va..va+len`" (`VICTORY_DEVMEM`, which must protect every view).
pub fn set_title_memory_views(f: fn(u64, u64) -> Vec<(u64, u64)>) {
    devmem::set_views(f);
}

/// Registers the title memory manager's answer to "every address that shows bytes
/// `offset..offset+len` of backing `backing`" (`PhysRun::backing`; `VICTORY_VRAM_POOL` protects
/// every view of a chunk it serves from VRAM).
pub fn set_title_memory_backing_views(f: fn(u64, u64, u64) -> Vec<(u64, u64, u64)>) {
    phys::vram::set_backing_views(f);
}

/// Registers "which title image holds this instruction" (`(image base, name)`): a fault on pool
/// memory is logged as `name+0xRVA` and counted as the title's, not ours.
pub fn set_title_image_lookup(f: fn(u64) -> Option<(u64, String)>) {
    phys::vram::set_title_image_lookup(f);
}

/// The SIGSEGV hook for `VICTORY_DEVMEM` (register with
/// `victory_loader::linux::devtrap::set`): `true` = the page is accessible again.
pub fn devmem_fault(address: u64) -> bool {
    devmem::fault(address)
}

/// [`devmem_fault`] with the faulting instruction, stack pointer and access kind (register with
/// `victory_loader::linux::devtrap::set_ctx`): the service names who touched the memory and serves
/// a read by our own code without sending the memory home.
pub fn devmem_fault_ctx(address: u64, rip: u64, rsp: u64, write: bool) -> bool {
    devmem::fault_ctx(address, rip, rsp, write)
}

/// Records an `anon_memfd`-backed `XMemVirtualAlloc` arena as GPU-writable for `vram_tiles`.
pub fn note_anon_memfd(at: u64, size: u64) {
    devmem::pool::note_anon_memfd(at, size);
}

/// The title is about to take memory away or its write permission: root tables still queued for a stamp
/// (`VICTORY_STAMP_LATE`) are stamped first. Call it with no lock held.
#[inline]
pub fn before_unmap() {
    UNMAPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    list::stamp_late::settle(list::stamp_late::Why::Unmap);
}

static UNMAPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Calls of [`before_unmap`] (`stamp_late.unmaps`).
pub fn unmaps_told() -> u64 {
    UNMAPS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Forgets an `anon_memfd`-backed `XMemVirtualAlloc` arena on release.
pub fn forget_anon_memfd(at: u64) {
    devmem::pool::forget_anon_memfd(at);
}

/// Every unit test takes this lock: the crate has process-wide state (import table, retire queue, heap scan counters,
/// root caches) take this lock: nextest gives each test its own process, but a single-process run
/// (`scripts/wintest`, `cargo test`) runs them on threads of one.
#[cfg(test)]
pub(crate) mod test_serial {
    static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

    pub(crate) fn lock() -> parking_lot::MutexGuard<'static, ()> {
        LOCK.lock()
    }
}
