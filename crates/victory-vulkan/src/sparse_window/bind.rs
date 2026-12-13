//! Binding into the window: batching, ordering against the title queue, deferred unbinds.
//! See [`super::order`] for the ordering rules; the device-free parts are tested there.

use std::cell::RefCell;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use ash::vk;
use ash::vk::Handle;

use super::order::{self, Mark};
use super::{BATCHED, BIND_US, BOUND, CALLS, COUNT, DEFERRED, DEFERRED_APPLIED, FAILED, ORDERED, ORDERED_US, OUTSIDE, UNBOUND};
use super::{REPEAT, TYPE_REFUSED, UNALIGNED, Window, direct_requested, plan, requested, window};
use crate::device::Device;

/// Binds per `vkQueueBindSparse` call (a very long list is split).
const PER_CALL: usize = 1024;

/// One wanted binding, as the books know it.
#[derive(Clone, Copy)]
struct Req {
    off: u64,
    len: u64,
    owner: u64,
    memory: vk::DeviceMemory,
    memory_offset: u64,
    /// A typed (VRAM) request: a repeat of a bound page costs nothing.
    typed: bool,
}

thread_local! {
    /// Requests collected by [`batch_begin`] on this thread, flushed by [`batch_end`].
    static BATCH: RefCell<Option<Vec<Req>>> = const { RefCell::new(None) };
}

impl Window {
    /// One `vkQueueBindSparse` of `binds`, waited on, after the lanes' submissions named by `mark`
    /// (`None`: no ordering). Caller holds `inner`.
    pub(super) fn submit(&self, binds: &[vk::SparseMemoryBind], mark: Option<Mark>) -> Result<(), vk::Result> {
        let Some(queue) = super::QUEUE.get() else {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        };
        let raw = &self.raw;
        let (mut sems, mut values) = (Vec::new(), Vec::new());
        if let (Some(mark), Some(o)) = (mark, super::ORDER.get()) {
            for (lane, value) in order::waits(mark, (o.completed)(), (o.semaphores)()) {
                sems.push(vk::Semaphore::from_raw((o.semaphores)()[lane]));
                values.push(value);
            }
        }
        let ordered = !sems.is_empty();
        let started = Instant::now();
        let mut result = Ok(());
        for (i, part) in binds.chunks(PER_CALL).enumerate() {
            let buffer_binds = [vk::SparseBufferMemoryBindInfo::default().buffer(self.buffer).binds(part)];
            let timeline = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
            let mut one = vk::BindSparseInfo::default().buffer_binds(&buffer_binds);
            if i == 0 && ordered {
                one = one.wait_semaphores(&sems);
                one.p_next = std::ptr::from_ref(&timeline).cast();
            }
            let info = [one];
            // SAFETY: the queue is this module's own and `inner` is held; the fence is reset before
            // use and waited before the lock goes; the semaphore arrays outlive the call.
            result = unsafe {
                raw.reset_fences(&[self.fence])
                    .and_then(|()| raw.queue_bind_sparse(*queue, &info, self.fence))
                    .and_then(|()| raw.wait_for_fences(&[self.fence], true, 20_000_000_000))
            };
            COUNT[CALLS].fetch_add(1, Relaxed);
            if result.is_err() {
                break;
            }
        }
        let us = started.elapsed().as_micros() as u64;
        COUNT[BIND_US].fetch_add(us, Relaxed);
        if ordered {
            COUNT[ORDERED].fetch_add(1, Relaxed);
            COUNT[ORDERED_US].fetch_add(us, Relaxed);
        }
        result
    }

    /// Applies the unbinds whose GPU mark has passed (no wait: the GPU is already past). Caller
    /// holds `inner`.
    fn drain_locked(&self, st: &mut super::State) {
        if st.unbinds.is_empty() {
            return;
        }
        let Some(o) = super::ORDER.get() else { return };
        let owners = st.unbinds.take_ready((o.completed)());
        let ranges: Vec<_> = owners.iter().flat_map(|&m| st.books.release_all(m)).collect();
        COUNT[DEFERRED_APPLIED].fetch_add(owners.len() as u64, Relaxed);
        self.unbind(&ranges, None);
    }

    /// Unbinds `ranges` (the books have forgotten them), after `mark` when given.
    fn unbind(&self, ranges: &[std::ops::Range<u64>], mark: Option<Mark>) {
        if ranges.is_empty() {
            return;
        }
        let binds: Vec<_> = ranges
            .iter()
            .map(|r| vk::SparseMemoryBind::default().resource_offset(r.start).size(r.end - r.start).memory(vk::DeviceMemory::null()))
            .collect();
        match self.submit(&binds, mark) {
            Ok(()) => {
                COUNT[UNBOUND].fetch_add(ranges.len() as u64, Relaxed);
            }
            Err(e) => {
                COUNT[FAILED].fetch_add(1, Relaxed);
                tracing::warn!(%e, "a sparse unbind failed");
            }
        }
    }

    /// Binds `reqs` in as few queue calls as possible. A request that replaces a live, different
    /// binding makes the whole call wait for the title lanes' issued submissions. On success the
    /// books follow; on failure none of `reqs` is recorded.
    fn flush(&self, reqs: &[Req]) -> Result<(), vk::Result> {
        let mut st = self.inner.lock();
        self.drain_locked(&mut st);
        // A memory with a deferred release that is bound again: its old pages go now (after the mark the
        // retract took), or the deferred release would later unbind the new pages.
        for owner in reqs.iter().map(|r| r.owner).collect::<std::collections::BTreeSet<_>>() {
            if let Some(mark) = st.unbinds.take(owner) {
                let ranges = st.books.release_all(owner);
                self.unbind(&ranges, Some(mark));
            }
        }
        let todo: Vec<&Req> = reqs.iter().filter(|r| !(r.typed && st.books.is_bound(r.off, r.len, r.owner, r.memory_offset))).collect();
        COUNT[REPEAT].fetch_add((reqs.len() - todo.len()) as u64, Relaxed);
        if todo.is_empty() {
            return Ok(());
        }
        let hazard = todo.iter().any(|r| st.books.would_replace(r.off, r.len, r.owner, r.memory_offset));
        let mark = hazard.then(|| super::ORDER.get().map(|o| (o.mark)())).flatten();
        let plain: Vec<plan::Bind> = todo
            .iter()
            .map(|r| plan::Bind { off: r.off, len: r.len, memory: r.memory.as_raw(), memory_offset: r.memory_offset })
            .collect();
        // Overlapping requests (the same page twice in one batch) keep their order: one call each.
        if !plan::disjoint(&plain) {
            for r in &todo {
                let one = [vk::SparseMemoryBind::default().resource_offset(r.off).size(r.len).memory(r.memory).memory_offset(r.memory_offset)];
                self.submit(&one, mark)?;
                st.books.bind(r.off, r.len, r.owner, r.memory_offset);
                COUNT[BOUND].fetch_add(1, Relaxed);
            }
            return Ok(());
        }
        let merged = plan::merge_in_order(&plain);
        let handle = |raw: u64| todo.iter().find(|r| r.memory.as_raw() == raw).map(|r| r.memory).unwrap_or_default();
        let binds: Vec<_> = merged
            .iter()
            .map(|b| {
                vk::SparseMemoryBind::default()
                    .resource_offset(b.off)
                    .size(b.len)
                    .memory(handle(b.memory))
                    .memory_offset(b.memory_offset)
            })
            .collect();
        self.submit(&binds, mark)?;
        for r in todo {
            st.books.bind(r.off, r.len, r.owner, r.memory_offset);
        }
        COUNT[BOUND].fetch_add(merged.len() as u64, Relaxed);
        Ok(())
    }
}

/// Binds `len` bytes of `memory` from `memory_offset` at title address `va`
/// into the window and answers the window's device address of `va`, or `None`
/// when the range is outside the window, not page aligned, or the bind failed
/// (the caller keeps the plain import). Waits for the bind: when this returns
/// `Some`, the GPU sees the memory there.
pub fn bind(device: &Device, va: u64, len: u64, memory: vk::DeviceMemory, memory_offset: u64) -> Option<u64> {
    bind_typed(device, va, len, memory, None, memory_offset)
}

/// [`bind`] of device memory of known type `memory_type` (a VRAM chunk, `VICTORY_VRAM_SPARSE`): a type
/// outside the sparse buffer's `memoryTypeBits` is refused (the caller keeps the chunk's own
/// address), and a placement already bound at that memory offset costs no queue work. Inside a
/// [`batch_begin`] scope the bind is collected and the address answered at once (see [`batch_end`]).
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
    let Some(off) = w.geometry.offset(va, len) else {
        let n = COUNT[OUTSIDE].fetch_add(1, Relaxed);
        if direct_requested() && n < 64 {
            // A direct-mode shader folds every address into the window: this range
            // reads 0 (the console would read the title's bytes). Not a valid run.
            tracing::warn!(
                va = format_args!("{va:#x}"),
                len,
                "VICTORY_SPARSE_DIRECT: a range outside the sparse window is unreachable for shaders"
            );
        } else if n < 8 {
            tracing::info!(va = format_args!("{va:#x}"), len, "a range outside the sparse window keeps its own import");
        }
        return None;
    };
    if memory_offset % w.geometry.page != 0 {
        if direct_requested() {
            tracing::warn!(va = format_args!("{va:#x}"), "VICTORY_SPARSE_DIRECT: an unaligned import is unreachable for shaders");
        }
        COUNT[UNALIGNED].fetch_add(1, Relaxed);
        return None;
    }
    if !plan::type_ok(w.type_bits, memory_type) {
        COUNT[TYPE_REFUSED].fetch_add(1, Relaxed);
        return None;
    }
    let req = Req { off, len, owner: memory.as_raw(), memory, memory_offset, typed: memory_type.is_some() };
    let address = w.geometry.address(w.base, va);
    let batched = BATCH.with(|b| match b.borrow_mut().as_mut() {
        Some(v) => {
            v.push(req);
            true
        }
        None => false,
    });
    if batched {
        return Some(address);
    }
    match w.flush(&[req]) {
        Ok(()) => Some(address),
        Err(e) => {
            COUNT[FAILED].fetch_add(1, Relaxed);
            tracing::warn!(%e, va = format_args!("{va:#x}"), len, "a sparse bind failed; the range keeps its own import");
            None
        }
    }
}

/// Starts collecting this thread's binds: [`bind_typed`] answers the window address at once and
/// queues the bind. The caller must not publish the addresses before [`batch_end`].
pub fn batch_begin() {
    BATCH.with(|b| {
        let mut b = b.borrow_mut();
        if b.is_none() {
            *b = Some(Vec::new());
        }
    });
}

/// Ends the scope: every collected bind in one queue call (one wait). `false` = the call failed,
/// none of them is bound (their addresses read zero): the caller should not publish them.
pub fn batch_end(device: &Device) -> bool {
    let Some(reqs) = BATCH.with(|b| b.borrow_mut().take()) else { return true };
    if reqs.is_empty() {
        return true;
    }
    let Some(w) = window(device) else { return false };
    COUNT[BATCHED].fetch_add(reqs.len() as u64, Relaxed);
    match w.flush(&reqs) {
        Ok(()) => true,
        Err(e) => {
            COUNT[FAILED].fetch_add(1, Relaxed);
            tracing::warn!(%e, binds = reqs.len(), "a batched sparse bind failed; its ranges read zero");
            false
        }
    }
}

/// Unbinds whatever of `va..va + len` is still `memory`'s. Call before the memory is freed.
pub fn release(va: u64, len: u64, memory: vk::DeviceMemory) {
    let Some(Some(w)) = super::WINDOW.get() else { return };
    let Some(off) = w.geometry.offset(va, len) else { return };
    let mut st = w.inner.lock();
    let ranges = st.books.release(off, len, memory.as_raw());
    w.unbind(&ranges, super::ORDER.get().map(|o| (o.mark)()));
}

/// Unbinds every range `memory` holds (a chunk about to be freed), after the submissions issued so
/// far; forgets a deferred release of it (the handle may be reused).
pub fn release_memory(memory: vk::DeviceMemory) {
    let Some(Some(w)) = super::WINDOW.get() else { return };
    let mut st = w.inner.lock();
    st.unbinds.forget(memory.as_raw());
    let ranges = st.books.release_all(memory.as_raw());
    w.unbind(&ranges, super::ORDER.get().map(|o| (o.mark)()));
}

/// A chunk was retracted (demoted: its title views are host memory again) but its memory lives on
/// until the GPU is past it: its pages are unbound once the lanes pass the submissions issued so
/// far, without waiting here. Without an order source this is [`release_memory`].
pub fn release_memory_after_gpu(memory: vk::DeviceMemory) {
    let Some(Some(w)) = super::WINDOW.get() else { return };
    let Some(o) = super::ORDER.get() else { return release_memory(memory) };
    let mut st = w.inner.lock();
    st.unbinds.push(memory.as_raw(), (o.mark)());
    COUNT[DEFERRED].fetch_add(1, Relaxed);
    w.drain_locked(&mut st);
}

/// Applies the deferred unbinds the GPU has passed (called once a second by the VRAM pool's tick).
pub fn drain() {
    let Some(Some(w)) = super::WINDOW.get() else { return };
    let mut st = w.inner.lock();
    w.drain_locked(&mut st);
}
