//! Non-blocking binding & deferred unbinding into the sparse window.
//!
//! Producers only lock `Window::inner` briefly to enqueue binds or deferred unbinds.
//! Consumers (`flush_for_submit`, `drain`, `flush_sync`, `release*`) acquire `queue_lock`,
//! snapshot a [`FlushPlan`] under `inner`, drop `inner`, and submit `vkQueueBindSparse` with
//! `VkFence::null()` signaling `Window::timeline`. Any synchronous wait happens on `timeline`
//! after both `inner` and `queue_lock` are released.

use std::cell::RefCell;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::time::Instant;

use ash::vk;
use ash::vk::Handle;

use super::ahead::{self, Gate, Take};
use super::order::{self, Mark};
use super::pending::{self, FlushPlan, PendingBind};
use super::{
    BATCHED, BIND_US, BOUND, CALLS, COUNT, DEFERRED, DEFERRED_APPLIED, FAILED, Geometry, ORDERED,
    ORDERED_US, OUTSIDE, REPEAT, TYPE_REFUSED, UNALIGNED, UNBOUND, Window, direct_requested, plan,
    requested, window,
};
use crate::device::Device;

/// Binds per `vkQueueBindSparse` call (a very long list is split).
const PER_CALL: usize = 1024;

// Some(true) is the aligned host core, Some(false) is an edge copy.
type BatchReq = (PendingBind, Option<bool>);

thread_local! {
    /// Requests collected by [`batch_begin`] on this thread, flushed by [`batch_end`].
    static BATCH: RefCell<Option<Vec<BatchReq>>> = const { RefCell::new(None) };
}

struct BindStep {
    binds: Vec<vk::SparseMemoryBind>,
    mark: Option<Mark>,
}

impl Window {
    fn submit_steps(&self, steps: &[BindStep]) -> Result<Option<(vk::Semaphore, u64)>, vk::Result> {
        let total_chunks: usize = steps
            .iter()
            .filter(|s| !s.binds.is_empty())
            .map(|s| s.binds.len().div_ceil(PER_CALL))
            .sum();
        if total_chunks == 0 {
            return Ok(None);
        }
        let Some(queue) = super::QUEUE.get() else {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        };
        let raw = &self.raw;
        let signal_val = self.next_signal.fetch_add(1, Relaxed) + 1;
        let timeline_sem = self.timeline.handle();
        let started = Instant::now();
        let (mut any_ordered, mut chunk_global) = (false, 0usize);
        for step in steps {
            if step.binds.is_empty() { continue; }
            let (mut wait_sems, mut wait_vals) = (smallvec::SmallVec::<[vk::Semaphore; 2]>::new(), smallvec::SmallVec::<[u64; 2]>::new());
            if let (Some(mark), Some(o)) = (step.mark, super::ORDER.get()) {
                for (lane, value) in order::waits(mark, (o.completed)(), (o.semaphores)()) {
                    wait_sems.push(vk::Semaphore::from_raw((o.semaphores)()[lane]));
                    wait_vals.push(value);
                }
            }
            let step_ordered = !wait_sems.is_empty();
            any_ordered |= step_ordered;
            for part in step.binds.chunks(PER_CALL) {
                chunk_global += 1;
                let is_last = chunk_global == total_chunks;
                let sig_sems = if is_last { [timeline_sem] } else { [vk::Semaphore::null()] };
                let sig_vals = [signal_val];
                let shifted: Vec<_>;
                let binds = if self.lead == 0 {
                    part
                } else {
                    shifted = part.iter().map(|b| b.resource_offset(b.resource_offset + self.lead)).collect();
                    &shifted
                };
                let buffer_binds = [vk::SparseBufferMemoryBindInfo::default().buffer(self.buffer).binds(binds)];
                let mut tl = vk::TimelineSemaphoreSubmitInfo::default();
                let mut one = vk::BindSparseInfo::default().buffer_binds(&buffer_binds);
                if step_ordered {
                    one = one.wait_semaphores(&wait_sems);
                    tl = tl.wait_semaphore_values(&wait_vals);
                }
                if is_last {
                    one = one.signal_semaphores(&sig_sems[..1]);
                    tl = tl.signal_semaphore_values(&sig_vals);
                }
                if step_ordered || is_last {
                    one.p_next = std::ptr::from_ref(&tl).cast();
                }
                // SAFETY: `queue` is protected by `self.queue_lock`; all arrays outlive the call;
                // no fence is waited here (timeline semaphore orders GPU execution cleanly).
                let res = unsafe { raw.queue_bind_sparse(*queue, &[one], vk::Fence::null()) };
                COUNT[CALLS].fetch_add(1, Relaxed);
                res?;
            }
        }
        let us = started.elapsed().as_micros() as u64;
        COUNT[BIND_US].fetch_add(us, Relaxed);
        if any_ordered {
            COUNT[ORDERED].fetch_add(1, Relaxed);
            COUNT[ORDERED_US].fetch_add(us, Relaxed);
        }
        self.last_signal.fetch_max(signal_val, Release);
        Ok(Some((timeline_sem, signal_val)))
    }

    fn in_flight_signal(&self) -> Option<(vk::Semaphore, u64)> {
        let last = self.last_signal.load(Acquire);
        if last == 0 || self.completed_signal.load(Acquire) >= last {
            return None;
        }
        if let Ok(done) = self.timeline.value() {
            self.completed_signal.fetch_max(done, Release);
            if done >= last {
                return None;
            }
        }
        Some((self.timeline.handle(), last))
    }

    pub(super) fn gate(&self) -> Gate<'_> {
        Gate { queue: &self.queue_lock, inner: &self.inner, hint: &self.pending_hint, since: &self.since_pass }
    }

    /// `queue_lock` is held by the caller.
    pub(super) fn flush_nonblocking(&self, take: Take) -> Result<Option<(vk::Semaphore, u64)>, vk::Result> {
        let (completed, issued) = super::ORDER.get().map(|o| ((o.completed)(), (o.mark)())).unzip();
        self.gate().flush(take, completed, issued, |plan| self.send(plan), |n| {
            COUNT[REPEAT].fetch_add(n, Relaxed);
        })
    }

    /// Hands `plan` to the driver.
    fn send(&self, plan: &FlushPlan) -> Result<Option<(vk::Semaphore, u64)>, vk::Result> {
        let mut steps = Vec::with_capacity(plan.ordered_unbinds.len() + 1);
        for o in &plan.ordered_unbinds {
            let binds = o
                .ranges
                .iter()
                .map(|r| {
                    vk::SparseMemoryBind::default()
                        .resource_offset(r.start)
                        .size(r.end - r.start)
                        .memory(vk::DeviceMemory::null())
                })
                .collect();
            steps.push(BindStep { binds, mark: Some(o.mark) });
        }
        let merged = pending::merged_binds(&plan.binds);
        let mut main_binds = Vec::with_capacity(plan.unbind_ranges.len() + merged.len());
        for r in &plan.unbind_ranges {
            main_binds.push(
                vk::SparseMemoryBind::default()
                    .resource_offset(r.start)
                    .size(r.end - r.start)
                    .memory(vk::DeviceMemory::null()),
            );
        }
        for b in &merged {
            main_binds.push(
                vk::SparseMemoryBind::default()
                    .resource_offset(b.off)
                    .size(b.len)
                    .memory(vk::DeviceMemory::from_raw(b.memory))
                    .memory_offset(b.memory_offset),
            );
        }
        if !main_binds.is_empty() {
            steps.push(BindStep { binds: main_binds, mark: plan.mark });
        }

        match self.submit_steps(&steps) {
            Ok(sig) => {
                COUNT[BOUND].fetch_add(merged.len() as u64, Relaxed);
                COUNT[UNBOUND].fetch_add(plan.unbind_ranges.len() as u64, Relaxed);
                if !plan.unbind_ranges.is_empty() {
                    COUNT[DEFERRED_APPLIED].fetch_add(1, Relaxed);
                }
                Ok(sig)
            }
            Err(e) => {
                COUNT[FAILED].fetch_add(1, Relaxed);
                tracing::warn!(%e, "sparse_window: vkQueueBindSparse failed");
                Err(e)
            }
        }
    }

    fn flush_sync(&self) -> Result<(), vk::Result> {
        let sig = {
            let _q = self.queue_lock.lock();
            self.flush_nonblocking(Take::All)?
        };
        if let Some((_, val)) = sig {
            if let Err(why) = self.timeline.wait(val) {
                tracing::warn!(why, "sparse_window: timeline wait failed");
                return Err(vk::Result::ERROR_DEVICE_LOST);
            }
            self.completed_signal.fetch_max(val, Release);
        }
        Ok(())
    }

    fn validate_req(
        &self,
        va: u64,
        len: u64,
        memory: vk::DeviceMemory,
        memory_type: Option<u32>,
        memory_offset: u64,
    ) -> Option<PendingBind> {
        let Some(off) = self.geometry.offset(va, len) else {
            let n = COUNT[OUTSIDE].fetch_add(1, Relaxed);
            if direct_requested() && n < 64 {
                tracing::warn!(
                    va = format_args!("{va:#x}"),
                    len,
                    "VICTORY_SPARSE_DIRECT: range outside sparse window is unreachable"
                );
            } else if n < 8 {
                tracing::info!(
                    va = format_args!("{va:#x}"),
                    len,
                    "range outside sparse window keeps its own import"
                );
            }
            return None;
        };
        if !memory_offset.is_multiple_of(self.geometry.page) {
            if direct_requested() {
                tracing::warn!(
                    va = format_args!("{va:#x}"),
                    "VICTORY_SPARSE_DIRECT: unaligned import is unreachable"
                );
            }
            COUNT[UNALIGNED].fetch_add(1, Relaxed);
            return None;
        }
        if !plan::type_ok(self.type_bits, memory_type) {
            COUNT[TYPE_REFUSED].fetch_add(1, Relaxed);
            return None;
        }
        Some(PendingBind {
            off,
            len,
            owner: memory.as_raw(),
            memory_offset,
            typed: memory_type.is_some(),
        })
    }
}

/// Returns `(sparse_buffer_raw, geometry, lead)` if the window exists: window offset `o` is byte `lead + o` of the buffer.
pub fn buffer_info(device: &Device) -> Option<(u64, Geometry, u64)> {
    requested().then(|| window(device)).flatten().map(|w| (w.buffer.as_raw(), w.geometry, w.lead))
}

/// Whether `[va, va + len)` lies completely inside the sparse window geometry.
pub fn covers_va(device: &Device, va: u64, len: u64) -> bool {
    requested() && window(device).is_some_and(|w| w.geometry.contains_range(va, len))
}

/// Returns `(window_base_bda, geometry, memory_type_bits)` if the window exists.
pub fn window_info(device: &Device) -> Option<(u64, Geometry, u32)> {
    requested().then(|| window(device)).flatten().map(|w| (w.base, w.geometry, w.type_bits))
}

/// Returns the sparse buffer's `memoryTypeBits`, initializing the window if needed.
pub fn type_bits(device: &Device) -> Option<u32> {
    window_info(device).map(|x| x.2)
}

/// Queues a bind asynchronously (never blocks on Vulkan) and returns the window's BDA.
/// [`flush_for_submit`] must be called before any consumer GPU submission reads the address.
pub fn enqueue_bind(
    device: &Device,
    va: u64,
    len: u64,
    memory: vk::DeviceMemory,
    memory_type: Option<u32>,
    memory_offset: u64,
) -> Option<u64> {
    if !requested() {
        return None;
    }
    let w = window(device)?;
    let req = w.validate_req(va, len, memory, memory_type, memory_offset)?;
    {
        let mut st = w.inner.lock();
        if super::tiles_requested() { st.push_tile(req); } else { st.push_bind(req); }
        w.pending_hint.store(true, Release);
    }
    ahead::queued(true);
    Some(w.geometry.address(w.base, va))
}

/// Queues a batch of asynchronous binds under a single `Window::inner` lock, returning the
/// count accepted.
pub fn enqueue_binds(
    device: &Device,
    reqs: &[(u64, u64, vk::DeviceMemory, Option<u32>, u64)],
) -> usize {
    if !requested() || reqs.is_empty() {
        return 0;
    }
    let Some(w) = window(device) else { return 0 };
    let mut valid = Vec::with_capacity(reqs.len());
    for &(va, len, memory, memory_type, memory_offset) in reqs {
        if let Some(req) = w.validate_req(va, len, memory, memory_type, memory_offset) {
            valid.push(req);
        }
    }
    let count = valid.len();
    if count > 0 {
        let mut st = w.inner.lock();
        for req in valid {
            if super::tiles_requested() { st.push_tile(req); } else { st.push_bind(req); }
        }
        w.pending_hint.store(true, Release);
        drop(st);
        ahead::queued(true);
    }
    count
}

/// Submits all pending sparse binds and ready unbinds in one batch without stalling the CPU.
/// Returns `Some((timeline_semaphore, value))` that the upcoming `vkQueueSubmit` must wait on.
pub fn flush_for_submit(_device: &Device) -> Option<(vk::Semaphore, u64)> {
    let Some(Some(w)) = super::WINDOW.get() else { return None };
    if ahead::on() {
        let sig = if crate::xqueue_fast::enabled() {
            w.gate().before_submit_fast(|t| w.flush_nonblocking(t).ok().flatten(), || ahead::queued(true))
        } else {
            w.gate().before_submit(|t| w.flush_nonblocking(t).ok().flatten())
        };
        return sig.or_else(|| w.in_flight_signal());
    }
    let completed = super::ORDER.get().map(|o| (o.completed)());
    let sig = if w.pending_hint.load(Acquire) {
        let _q = w.queue_lock.lock();
        w.flush_nonblocking(Take::All).ok().flatten()
    } else {
        None
    };
    w.edge.drain_deferred(completed);
    sig.or_else(|| w.in_flight_signal())
}

/// Binds `len` bytes of `memory` (host-untyped calls are unconditionally refused by `plan::type_ok`).
pub fn bind(
    device: &Device,
    va: u64,
    len: u64,
    memory: vk::DeviceMemory,
    memory_offset: u64,
) -> Option<u64> {
    bind_typed(device, va, len, memory, None, memory_offset)
}

pub(super) fn push_reqs_sync(w: &Window, reqs: Vec<PendingBind>, host_core: Option<bool>) -> bool {
    if reqs.is_empty() {
        return true;
    }
    let mut batch = reqs.into_iter().enumerate().map(|(idx, req)| {
        (req, host_core.map(|has_core| has_core && idx == 0))
    });
    let batched = BATCH.with(|b| match b.borrow_mut().as_mut() {
        Some(v) => { v.extend(&mut batch); true }
        None => false,
    });
    if batched {
        return true;
    }
    queue_batch(w, batch);
    match w.flush_sync() {
        Ok(()) => true,
        Err(e) => {
            tracing::warn!(%e, "a sparse bind failed");
            false
        }
    }
}

/// Synchronously (outside locks) binds typed device memory into the sparse window, or collects
/// into the active [`batch_begin`] scope.
pub fn bind_typed(
    device: &Device,
    va: u64,
    len: u64,
    memory: vk::DeviceMemory,
    memory_type: Option<u32>,
    memory_offset: u64,
) -> Option<u64> {
    if !requested() {
        return None;
    }
    let w = window(device)?;
    let req = w.validate_req(va, len, memory, memory_type, memory_offset)?;
    let address = w.geometry.address(w.base, va);
    push_reqs_sync(w, vec![req], None).then_some(address)
}

/// Starts collecting this thread's binds for [`batch_end`].
pub fn batch_begin() {
    BATCH.with(|b| {
        let mut b = b.borrow_mut();
        if b.is_none() {
            *b = Some(Vec::new());
        }
    });
}

fn queue_batch(w: &Window, reqs: impl IntoIterator<Item = BatchReq>) {
    let mut st = w.inner.lock();
    for (req, host) in reqs {
        if let Some(core) = host.filter(|_| super::tiles_requested()) {
            st.push_import(req, core);
        } else {
            st.push_bind(req);
        }
    }
    w.pending_hint.store(true, Release);
}

/// Flushes every bind collected since [`batch_begin`].
pub fn batch_end(device: &Device) -> bool {
    let Some(reqs) = BATCH.with(|b| b.borrow_mut().take()) else { return true };
    if reqs.is_empty() {
        return true;
    }
    let Some(w) = window(device) else { return false };
    COUNT[BATCHED].fetch_add(reqs.len() as u64, Relaxed);
    queue_batch(w, reqs);
    match w.flush_sync() {
        Ok(()) => true,
        Err(e) => {
            tracing::warn!(%e, "a batched sparse bind failed");
            false
        }
    }
}

/// Unbinds whatever of `va..va + len` is still `memory`'s. Call before the memory is freed.
pub fn release(va: u64, len: u64, memory: vk::DeviceMemory) {
    let Some(Some(w)) = super::WINDOW.get() else { return };
    let Some((off, cover_len)) = w.geometry.page_covering(va, len) else { return };
    let owner = memory.as_raw();
    let edge_slots = w.edge.take_in_range(owner, off, off + cover_len);
    let mark = super::ORDER.get().map(|o| (o.mark)());
    let sig = {
        let _q = w.queue_lock.lock();
        let ranges = {
            let mut st = w.inner.lock();
            st.overlay.hosts.release(off, cover_len, owner);
            st.cancel_bind_range(off, cover_len, owner);
            let mut ranges = st.books.release(off, cover_len, owner);
            for e in &edge_slots {
                let eo = e.slot.memory.as_raw();
                let ts = super::slabs::TILE_SIZE;
                st.queued_binds.retain(|b| b.owner != eo || b.off + b.len <= e.off || b.off >= e.off + ts);
                ranges.extend(st.books.release(e.off, ts, eo));
            }
            ranges
        };
        submit_unbinds(w, ranges, mark, "a sparse release unbind failed")
    };
    if let Some((_, val)) = sig
        && w.timeline.wait(val).is_ok()
    {
        w.completed_signal.fetch_max(val, Release);
    }
    w.edge.free_slots(&edge_slots);
}

/// Unbinds every range `memory` holds before freeing `memory`.
pub fn release_memory(memory: vk::DeviceMemory) {
    let Some(Some(w)) = super::WINDOW.get() else { return };
    let owner = memory.as_raw();
    let edge_slots = w.edge.take_all(owner);
    let mark = super::ORDER.get().map(|o| (o.mark)());
    let sig = {
        let _q = w.queue_lock.lock();
        let ranges = {
            let mut st = w.inner.lock();
            st.overlay.hosts.release_all(owner);
            st.deferred_mem.forget(owner);
            st.deferred_ranges.retain(|d| d.owner != owner);
            st.drop_binds_of(owner, mark);
            st.queued_unbinds.retain(|u| u.2 != owner);
            let mut ranges = st.books.release_all(owner);
            for e in &edge_slots {
                let eo = e.slot.memory.as_raw();
                let ts = super::slabs::TILE_SIZE;
                st.queued_binds.retain(|b| b.owner != eo || b.off + b.len <= e.off || b.off >= e.off + ts);
                ranges.extend(st.books.release(e.off, ts, eo));
            }
            ranges
        };
        submit_unbinds(w, ranges, mark, "a sparse release_memory unbind failed")
    };
    if let Some((_, val)) = sig
        && w.timeline.wait(val).is_ok()
    {
        w.completed_signal.fetch_max(val, Release);
    }
    w.edge.free_slots(&edge_slots);
}

fn submit_unbinds(
    w: &Window,
    ranges: Vec<std::ops::Range<u64>>,
    mark: Option<Mark>,
    err_msg: &str,
) -> Option<(vk::Semaphore, u64)> {
    if ranges.is_empty() {
        return None;
    }
    let binds = ranges
        .iter()
        .map(|r| {
            vk::SparseMemoryBind::default()
                .resource_offset(r.start)
                .size(r.end - r.start)
                .memory(vk::DeviceMemory::null())
        })
        .collect();
    match w.submit_steps(&[BindStep { binds, mark }]) {
        Ok(s) => {
            COUNT[UNBOUND].fetch_add(ranges.len() as u64, Relaxed);
            s
        }
        Err(e) => {
            COUNT[FAILED].fetch_add(1, Relaxed);
            tracing::warn!(%e, "{err_msg}");
            None
        }
    }
}

/// Retracted chunk: unbind once GPU lanes pass the current mark, without blocking.
pub fn release_memory_after_gpu(memory: vk::DeviceMemory) {
    let Some(Some(w)) = super::WINDOW.get() else { return };
    let Some(o) = super::ORDER.get() else {
        return release_memory(memory);
    };
    let owner = memory.as_raw();
    let edge_slots = w.edge.take_all(owner);
    let mark = (o.mark)();
    {
        let mut st = w.inner.lock();
        st.overlay.hosts.release_all(owner);
        st.drop_binds_of(owner, Some(mark));
        st.deferred_mem.push(owner, mark);
        for e in &edge_slots {
            st.push_unbind_after(e.off, super::slabs::TILE_SIZE, e.slot.memory.as_raw(), mark);
        }
        w.pending_hint.store(true, Release);
    }
    w.edge.defer_free(mark, edge_slots);
    ahead::queued(false);
    COUNT[DEFERRED].fetch_add(1, Relaxed);
}

/// Applies ready deferred unbinds without stalling the caller.
pub fn drain() {
    let Some(Some(w)) = super::WINDOW.get() else { return };
    if ahead::on() {
        ahead::pass(w);
        return;
    }
    let completed = super::ORDER.get().map(|o| (o.completed)());
    if w.pending_hint.load(Acquire) {
        let _q = w.queue_lock.lock();
        let _ = w.flush_nonblocking(Take::All);
    }
    w.edge.drain_deferred(completed);
}
