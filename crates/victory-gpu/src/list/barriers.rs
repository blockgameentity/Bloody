//! Barriers, copies, clears and dispatches of the list table.

use super::*;

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    pub(super) kind: u32,
    pub(super) flags: u32,
    pub(super) first: This,
    pub(super) second: u64,
    pub(super) last: u64,
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
pub(super) const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Whether `VICTORY_BARRIER_TEST=skip` disabled title barriers.
#[inline]
pub(super) fn skip_barriers() -> bool {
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
pub(super) fn record_memory_barrier(this: This) {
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
pub(super) extern "win64" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_RECORD_BARRIER);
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
pub(super) extern "win64" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_RECORD_COPY);
    if defer::take(this, || defer::Op::CopyBuffer { dst, dst_offset, src, src_offset, len }) {
        return;
    }
    copy_buffer_region_now(this, dst, dst_offset, src, src_offset, len);
}

pub(crate) fn copy_buffer_region_now(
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

pub(super) extern "win64" fn copy_resource(this: This, dst: This, src: This) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_RECORD_COPY);
    if defer::take(this, || defer::Op::CopyResource { dst, src }) {
        return;
    }
    copy_resource_now(this, dst, src);
}

pub(crate) fn copy_resource_now(this: This, dst: This, src: This) {
    roots::invalidate_tables_for(this);
    copy_images::copy_resource(this, dst, src);
}

pub(super) extern "win64" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

#[repr(C)]
pub(crate) struct Rect {
    pub(super) left: i32,
    pub(super) top: i32,
    pub(super) right: i32,
    pub(super) bottom: i32,
}

pub(super) extern "win64" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_RECORD_COPY);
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
pub(super) extern "win64" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_RECORD_COPY);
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
pub(super) extern "win64" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    let _crit = victory_core::critpath::record_small(victory_core::critpath::event::FAM_RECORD_COPY);
    if dst == 0 || src == 0 || len == 0 || dst == src {
        return;
    }
    if defer::take(this, || defer::Op::CopyMemory { dst, src, len }) {
        return;
    }
    copy_memory_now(this, dst, src, len);
}

pub(crate) fn copy_memory_now(this: This, dst: u64, src: u64, len: u64) {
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
pub(super) extern "win64" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
pub(super) extern "win64" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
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
            crate::work_books::thread_dimensions(crate::taint::dead::policy_bound(this as usize));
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
