//! Thin command-list recording (`VICTORY_DEFER_RECORD=1`, off by default).
//!
//! w232: the title's list calls on its job threads are on the critical path (`execute_indirect` 8.4,
//! `other` 4.2, `dispatch` 3.9, `set_pipeline` 3.6 ms/frame). With the switch on a call appends an
//! [`Op`] (handles, numbers and a copy of every pointer/descriptor argument) to the list's
//! lock-free SPSC queue ([`queue`]) and returns; a `rec-defer-N` worker runs the *same function*
//! later, in order.
//!
//! w258 follow-up: `Close` no longer drains. It queues [`Op::Close`] and wakes a worker at once;
//! `ExecuteCommandLists` calls [`finish_lists`] to finish all lists of a submission in parallel
//! before reading `stamp_ticket`, `VALUE_WAITS`, or streams. Render targets, clears, copies,
//! descriptor heap switches, value writes/waits, and query resolves are deferred by capturing their
//! CPU inputs and ordering sequence numbers at call time.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering::*};

use super::{Barrier, This, copy_vulkan, state, views};

#[path = "defer_held.rs"]
mod held;
#[path = "defer_pool.rs"]
mod pool;
#[path = "defer_queue.rs"]
mod queue;

pub(super) use held::Held;
pub(super) use queue::{DrainReason, Queue, finish_lists};

/// One deferred call: its arguments by value (kept `<= 64` bytes).
pub(super) enum Op {
    Pipeline(This),
    Draw { vertices: u32, instances: u32, first: u32, first_instance: u32 },
    DrawIndexed { indices: u32, instances: u32, first: u32, base: i32, first_instance: u32 },
    Dispatch(u32, u32, u32),
    DispatchX(u32, u32, u32, u32),
    DispatchMesh(u32, u32, u32),
    DispatchMeshX { x: u32, flags: u64, indirect: u64, payload: u64 },
    Indirect { signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64 },
    Root { compute: bool, slot: u32, address: u64, is_table: bool, uav: bool },
    RootSignature { compute: bool, signature: This },
    Constants { compute: bool, slot: u32, offset: u32, values: smallvec::SmallVec<[u32; 8]> },
    VertexBuffers { start: u32, views: smallvec::SmallVec<[views::VertexView; 3]> },
    IndexBuffer(Option<views::IndexView>),
    Topology(u32),
    BlendFactor(Option<[f32; 4]>),
    StencilRef(u32),
    DepthBounds(f32, f32),
    Viewports(smallvec::SmallVec<[[f32; 6]; 1]>),
    Scissor([i32; 4]),
    SampleMask(u64),
    /// Legacy `ResourceBarrier`: a copy of the title's array (1 inline keeps `Op` within 64 bytes).
    Barriers(smallvec::SmallVec<[Barrier; 1]>),
    /// Enhanced `Barrier`, already read (`super::enhanced_read`).
    Enhanced(Box<super::Enhanced>),
    /// `super::record_memory_barrier` (`SyncX`).
    MemoryBarrier,
    /// `OMSetRenderTargets` with `RtvRecord`s captured at the call, their resources pinned.
    Targets(Box<Held<state::TargetsOp>>),
    /// `ClearRenderTargetView` / `ClearDepthStencilView` with `RtvRecord`, value, and rects captured, its resource pinned.
    Clear(Box<Held<state::ClearOp>>),
    /// `CopyBufferRegion`.
    CopyBuffer { dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64 },
    /// `CopyMemoryToMemoryX`.
    CopyMemory { dst: u64, src: u64, len: u64 },
    /// `CopyResource`.
    CopyResource { dst: This, src: This },
    /// `CopyTextureRegion` (texture-to-texture or readback).
    CopyTextureRegion(Box<copy_vulkan::CopyTexOp>),
    /// `CopyTextureRegion` buffer-to-texture with packed source rows snapshotted at the call.
    CopyBufToTex(Box<copy_vulkan::BufToTexCopy>),
    /// `SetDescriptorHeaps` with heap geometry extracted at the call.
    Heap { start: u64, step: u64, count: u32 },
    /// `SetDescriptorHeaps`: the sampler heap's word (`roots::sampler_heap::named`), 0 for none (`VICTORY_SAMPLER_HEAP=1`).
    SamplerHeap(u64),
    /// `WriteBufferImmediate` (`write32`/`write64`) with call-time `seq`.
    Write { address: u64, value: u64, seq: u64, kind: u8, bytes: u8 },
    /// `WaitOnValue` (`wait_value`/`wait_value64`) with call-time `seq`.
    Wait { address: u64, reference: u64, seq: u64, comparison: u32, wide: bool },
    /// `ResolveQueryData` with call-time `seq_base`.
    ResolveQueries { buffer: This, offset: u64, seq_base: u64, kind: u32, count: u32 },
    /// Deferred `Close`: stores the list's `stamp_ticket` after all prior ops have run.
    Close,
}

const _: () = assert!(std::mem::size_of::<Op>() <= 64);

// SAFETY: every pointer in an `Op` is a title object (list, pipeline, resource, signature) that the
// D3D12 rules keep alive until the GPU is done with the list; the list is drained before that.
unsafe impl Send for Op {}

impl Op {
    fn run(self, this: This) {
        match self {
            Op::Pipeline(p) => super::set_pipeline(this, p),
            Op::Draw { vertices, instances, first, first_instance } => state::draw(this, vertices, instances, first, first_instance),
            Op::DrawIndexed { indices, instances, first, base, first_instance } => {
                state::draw_indexed(this, indices, instances, first, base, first_instance)
            }
            Op::Dispatch(x, y, z) => state::dispatch(this, x, y, z),
            Op::DispatchX(x, y, z, flags) => super::dispatch_x(this, x, y, z, flags),
            Op::DispatchMesh(x, y, z) => state::dispatch_mesh(this, x, y, z),
            Op::DispatchMeshX { x, flags, indirect, payload } => state::dispatch_mesh_x(this, x, flags, indirect, payload),
            Op::Indirect { signature, max, arguments, offset, count, count_offset } => {
                super::execute_indirect(this, signature, max, arguments, offset, count, count_offset)
            }
            Op::Root { compute, slot, address, is_table, uav } => state::root(this, compute, slot, address, is_table, uav),
            Op::RootSignature { compute, signature } => super::roots::set_root_signature(this, compute, signature),
            Op::Constants { compute, slot, offset, values } => state::root_constants(this, compute, slot, offset, &values),
            Op::VertexBuffers { start, views } => views::vertex_buffers(this, start, views.len() as u32, views.as_ptr()),
            Op::IndexBuffer(view) => views::index_buffer(this, view.as_ref().map_or(std::ptr::null(), std::ptr::from_ref)),
            Op::Topology(t) => state::topology(this, t),
            Op::BlendFactor(f) => state::blend_factor(this, f.as_ref().map_or(std::ptr::null(), std::ptr::from_ref)),
            Op::StencilRef(r) => state::stencil_ref(this, r),
            Op::DepthBounds(min, max) => state::depth_bounds(this, min, max),
            Op::Viewports(v) => state::viewports(this, v.len() as u32, v.as_ptr()),
            Op::Scissor(r) => state::scissors(this, 1, &r),
            Op::SampleMask(m) => super::sample_mask_x(this, m),
            Op::Barriers(b) => {
                super::barrier(this, b.len() as u32, b.as_ptr());
            }
            Op::Enhanced(e) => super::enhanced_apply(this, *e),
            Op::MemoryBarrier => super::record_memory_barrier(this),
            Op::Targets(op) => (*op).run(this, state::targets_captured),
            Op::Clear(op) => (*op).run(this, state::clear_target_captured),
            Op::CopyBuffer { dst, dst_offset, src, src_offset, len } => {
                super::copy_buffer_region_now(this, dst, dst_offset, src, src_offset, len)
            }
            Op::CopyMemory { dst, src, len } => super::copy_memory_now(this, dst, src, len),
            Op::CopyResource { dst, src } => super::copy_resource_now(this, dst, src),
            Op::CopyTextureRegion(op) => {
                copy_vulkan::copy_texture_region_val(this, &op.dst, op.at, &op.src, op.source_box.as_ref())
            }
            Op::CopyBufToTex(copy) => copy_vulkan::apply_buf_to_tex(*copy),
            Op::Heap { start, step, count } => super::heap_roots::set_geometry(start, count, step),
            Op::SamplerHeap(heap) => super::roots::sampler_heap::set(this, heap),
            Op::Write { address, value, seq, kind, bytes } => {
                let what = match kind {
                    1 => crate::queue::Written::GpuTimestamp,
                    2 => crate::queue::Written::SystemTimestamp,
                    _ => crate::queue::Written::Value(value),
                };
                super::defer_write_with_seq(this, address, what, usize::from(bytes), seq);
            }
            Op::Wait { address, reference, seq, comparison, wide } => {
                super::wait_for_op(this, address, comparison, reference, wide, seq);
            }
            Op::ResolveQueries { buffer, offset, seq_base, kind, count } => {
                super::resolve_queries_at(this, kind, count, buffer, offset, seq_base);
            }
            Op::Close => super::mark_closed(this),
        }
    }
}

thread_local! {
    /// The thread is running ops: the calls it makes are the real ones.
    pub(super) static REPLAYING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Diagnostics that read title memory or the list at the call, as the title left it then.
fn reads_at_call() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::frame_dump::active()
            || crate::img_dump::enabled()
            || crate::framecap::armed()
            || crate::args_log::enabled()
            || crate::args_snap::tex_trace::active()
            || crate::desc_trace::enabled()
            || std::env::var_os("VICTORY_STAMP_VERIFY").is_some()
    })
}

/// 0 = uninitialized, 1 = disabled, 2 = enabled.
static ENABLED_STATE: AtomicU8 = AtomicU8::new(0);

#[inline(always)]
fn decode_enabled_state(state: u8) -> Option<bool> {
    match state {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

#[cold]
#[inline(never)]
fn init_enabled() -> bool {
    let on = std::env::var("VICTORY_DEFER_RECORD").is_ok_and(|v| v.trim() == "1")
        && pool::workers() > 0
        && !reads_at_call();
    ENABLED_STATE.store(if on { 2 } else { 1 }, Release);
    on
}

#[inline(always)]
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    match decode_enabled_state(ENABLED_STATE.load(Relaxed)) {
        Some(on) => on,
        None => init_enabled(),
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: `Some(on)` overrides [`enabled`] on this thread.
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Tests: no worker is woken, so the calling thread runs the queue (deterministic).
    pub(super) static NO_WAKE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The calling thread is running queued ops.
pub(super) fn replaying() -> bool {
    REPLAYING.get()
}

/// Whether `this` currently has queued or running deferred ops.
#[inline]
pub(super) fn is_busy(this: This) -> bool {
    enabled() && super::queue_if_any(this).is_some_and(|q| q.is_busy())
}

/// Appends the call `make` describes to `this`'s queue. `false`: run it here (the switch is off, or
/// this is the queue running it).
#[inline]
pub(super) fn take(this: This, make: impl FnOnce() -> Op) -> bool {
    if !enabled() || REPLAYING.get() || this.is_null() {
        return false;
    }
    super::queue_of(this).push(make(), false);
    pool::DEFERRED.add(1);
    true
}

/// Defers `Close` when `this` has pending or running work: wakes a worker immediately and returns
/// `true` so `Close` returns without draining. Returns `false` when the list is already idle.
#[inline]
pub(super) fn close(this: This) -> bool {
    if !enabled() || REPLAYING.get() || this.is_null() {
        return false;
    }
    let Some(q) = super::queue_if_any(this) else {
        return false;
    };
    if !q.is_busy() {
        return false;
    }
    super::mark_unclosed(this);
    q.push(Op::Close, true);
    pool::DEFERRED.add(1);
    pool::CLOSE_DEFERRED.fetch_add(1, Relaxed);
    true
}

/// Runs what `this` has queued on the calling thread (helps with `this` only).
#[inline]
pub(super) fn drain(this: This, reason: DrainReason) {
    if !enabled() {
        return;
    }
    if let Some(q) = super::queue_if_any(this) {
        q.drain(reason);
    }
}

#[cfg(test)]
#[path = "defer_tests.rs"]
pub(super) mod tests;

#[cfg(test)]
mod fast_path_tests {
    use super::*;

    #[test]
    fn enabled_state_decodes_zero_one_and_two() {
        assert_eq!(decode_enabled_state(0), None);
        assert_eq!(decode_enabled_state(1), Some(false));
        assert_eq!(decode_enabled_state(2), Some(true));
        assert_eq!(decode_enabled_state(3), None);
    }

    #[test]
    fn disabled_take_skips_closure_and_drain_skips_null_list() {
        let _serial = crate::test_serial::lock();
        let prev = TEST_ON.replace(Some(false));
        let mut called = false;
        let queued = take(std::ptr::null(), || {
            called = true;
            Op::MemoryBarrier
        });
        assert!(!queued);
        assert!(!called);
        drain(std::ptr::null(), DrainReason::Test);
        TEST_ON.set(prev);
    }
}
