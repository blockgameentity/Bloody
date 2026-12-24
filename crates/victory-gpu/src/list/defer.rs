//! Thin command-list recording (`VICTORY_DEFER_RECORD=1`, off by default).
//!
//! w232: the title's list calls on its job threads are on the critical path (`execute_indirect` 8.4,
//! `other` 4.2, `dispatch` 3.9, `set_pipeline` 3.6 ms/frame). The console writes each as a few
//! packets; we run taint, placement, hazard, pipeline lookup and the root-slice publish inside the
//! call. With the switch on a call appends an [`Op`] (handles, numbers and a copy of every pointer
//! argument) to the list's queue and returns; a `rec-defer-N` worker runs the *same function* later,
//! in order, so the recording is what the old path makes. `Close` (and every call not deferred, and
//! any reader of the list's recording) runs what is left on the calling thread first: a list is
//! never observed unfinished, and the submit thread has nothing to do for it.
//!
//! **What may wait.** Read at execution time, as by the console's GPU: root tables and the
//! descriptors they name, buffers, indirect arguments (they are GPU data: the title may not rewrite
//! them until its fence). Copied at the call: root constants, vertex/index views, viewports,
//! scissors, blend factor, barrier arrays. Not deferred (they read CPU descriptors the title may
//! overwrite right after the call, or write title memory): render targets, clears, copies, queries,
//! value writes and waits, `Reset`, `SetDescriptorHeaps`.
//!
//! **Ordering.** One list: the order of the calls (one consumer at a time, `Queue::run`). Lists of one
//! thread: `Close` finishes list A before the thread starts list B. Lists of different threads had no
//! order before. The book's global state (taint, tile demotion notes) is written as late as the
//! worker runs, which is before `Close` returns.

use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::{Barrier, This, state, views};

/// One deferred call: its arguments by value.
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
    Viewports(smallvec::SmallVec<[[f32; 6]; 1]>),
    Scissor([i32; 4]),
    SampleMask(u64),
    /// Legacy `ResourceBarrier`: a copy of the title's array (1 inline keeps `Op` within 64 bytes).
    Barriers(smallvec::SmallVec<[Barrier; 1]>),
    /// Enhanced `Barrier`, already read (`super::enhanced_read`).
    Enhanced(Box<super::Enhanced>),
    /// `super::record_memory_barrier` (`SyncX`).
    MemoryBarrier,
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
            Op::Viewports(v) => state::viewports(this, v.len() as u32, v.as_ptr()),
            Op::Scissor(r) => state::scissors(this, 1, &r),
            Op::SampleMask(m) => super::sample_mask_x(this, m),
            Op::Barriers(b) => {
                super::barrier(this, b.len() as u32, b.as_ptr());
            }
            Op::Enhanced(e) => super::enhanced_apply(this, *e),
            Op::MemoryBarrier => super::record_memory_barrier(this),
        }
    }
}

/// The calls of one list that have not run. One producer (D3D12: a list is recorded by one thread
/// at a time), one consumer at a time (whoever holds `run`).
pub(super) struct Queue {
    list: This,
    ops: Mutex<Vec<Op>>,
    /// Held while ops run; holds the batch buffer.
    run: Mutex<Vec<Op>>,
    /// Ops pushed and not yet run.
    pending: AtomicUsize,
    /// A worker has this queue in its channel or is on it.
    scheduled: AtomicBool,
}

// SAFETY: `list` is only dereferenced by ops while the list is alive (`Queue::close_for_good`).
unsafe impl Send for Queue {}
// SAFETY: as above; every field is a lock or an atomic.
unsafe impl Sync for Queue {}

/// Ops queued before a sleeping worker is woken: waking costs microseconds, and a short tail is
/// cheaper to run on the closing thread.
const WAKE_AT: usize = 4;
/// How long a worker waits for the next call of the list it is on before it lets go.
const SPIN: Duration = Duration::from_micros(30);

static DEFERRED: crate::sharded::Sharded = crate::sharded::Sharded::new();
static WORKER_RUN: AtomicU64 = AtomicU64::new(0);
static CALLER_RUN: AtomicU64 = AtomicU64::new(0);
static DRAINS_WAITED: AtomicU64 = AtomicU64::new(0);
static DRAIN_US: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The thread is running ops: the calls it makes are the real ones.
    static REPLAYING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Queue {
    pub(super) fn new(list: This) -> Arc<Queue> {
        Arc::new(Queue {
            list,
            ops: Mutex::new(Vec::new()),
            run: Mutex::new(Vec::new()),
            pending: AtomicUsize::new(0),
            scheduled: AtomicBool::new(false),
        })
    }

    fn push(self: &Arc<Self>, op: Op) {
        let n = {
            let mut ops = self.ops.lock();
            ops.push(op);
            self.pending.fetch_add(1, SeqCst) + 1
        };
        #[cfg(test)]
        if NO_WAKE.get() {
            return;
        }
        if n >= WAKE_AT && !self.scheduled.load(SeqCst) && !self.scheduled.swap(true, SeqCst) {
            pool().send(Arc::clone(self));
        }
    }

    /// Runs everything queued. Returns how many ran.
    fn run_pending(&self) -> usize {
        let mut batch = self.run.lock();
        let mut ran = 0;
        loop {
            std::mem::swap(&mut *self.ops.lock(), &mut *batch);
            let n = batch.len();
            if n == 0 {
                return ran;
            }
            let was = REPLAYING.replace(true);
            for op in batch.drain(..) {
                op.run(self.list);
            }
            REPLAYING.set(was);
            self.pending.fetch_sub(n, SeqCst);
            ran += n;
        }
    }

    /// Every call made so far has run when this returns.
    pub(super) fn drain(&self) {
        if self.pending.load(SeqCst) == 0 || REPLAYING.get() {
            return;
        }
        let _span = crate::critspan::WAIT_DEFER.span();
        let started = Instant::now();
        let ran = self.run_pending();
        CALLER_RUN.fetch_add(ran as u64, Relaxed);
        DRAINS_WAITED.fetch_add(1, Relaxed);
        DRAIN_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    }

    /// The list is going away: what is queued is dropped, and no op touches it after this.
    pub(super) fn close_for_good(&self) {
        let _run = self.run.lock();
        self.ops.lock().clear();
        self.pending.store(0, SeqCst);
    }
}

struct Pool {
    workers: Vec<crossbeam_channel::Sender<Arc<Queue>>>,
}

impl Pool {
    /// A list stays on one worker, whose thread-local memos then stay warm for it.
    fn send(&self, q: Arc<Queue>) {
        let at = ((q.list as usize).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) % self.workers.len();
        // A worker never drops its receiver.
        let _ = self.workers[at].send(q);
    }
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        crate::counters::register_provider(fields);
        let workers = (0..workers().max(1))
            .map(|n| {
                let (tx, rx) = crossbeam_channel::unbounded::<Arc<Queue>>();
                std::thread::Builder::new()
                    .name(format!("rec-defer-{n}"))
                    .spawn(move || work(&rx))
                    .expect("spawn rec-defer");
                tx
            })
            .collect();
        Pool { workers }
    })
}

fn work(rx: &crossbeam_channel::Receiver<Arc<Queue>>) {
    unpin();
    while let Ok(q) = rx.recv() {
        loop {
            WORKER_RUN.fetch_add(q.run_pending() as u64, Relaxed);
            let waiting = Instant::now();
            while q.pending.load(SeqCst) == 0 && rx.is_empty() && waiting.elapsed() < SPIN {
                std::hint::spin_loop();
            }
            if q.pending.load(SeqCst) != 0 {
                continue;
            }
            q.scheduled.store(false, SeqCst);
            // A push between the check and the store found `scheduled` set and sent nothing.
            if q.pending.load(SeqCst) == 0 || q.scheduled.swap(true, SeqCst) {
                break;
            }
        }
    }
}

/// The pool is made on a title job thread and would inherit its pin (the P cores, where the title's
/// own threads run): a worker takes every CPU.
fn unpin() {
    #[cfg(target_os = "linux")]
    {
        let topo = victory_core::topology::host();
        // SAFETY: a zeroed `cpu_set_t` is empty.
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        for &cpu in topo.p_cores.iter().chain(&topo.e_cores) {
            if (cpu as usize) < libc::CPU_SETSIZE as usize {
                // SAFETY: the index is inside the set.
                unsafe { libc::CPU_SET(cpu as usize, &mut set) };
            }
        }
        if !topo.p_cores.is_empty() {
            // SAFETY: `pid = 0` is the calling thread.
            unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set) };
        }
    }
}

/// Workers: `VICTORY_DEFER_WORKERS`, else 4 on a host of 16 CPUs or more, 2 on 8 or more, none below
/// (a fifth busy thread on a 4-core part takes its time from the title's own).
fn workers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Some(n) = std::env::var("VICTORY_DEFER_WORKERS").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
            return n.min(16);
        }
        let topo = victory_core::topology::host();
        let mut cpus = topo.p_cores.len() + topo.e_cores.len();
        if cpus == 0 {
            cpus = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        }
        match cpus {
            16.. => 4,
            8.. => 2,
            _ => 0,
        }
    })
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
    let on = std::env::var("VICTORY_DEFER_RECORD").is_ok_and(|v| v.trim() == "1") && workers() > 0 && !reads_at_call();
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

/// Appends the call `make` describes to `this`'s queue. `false`: run it here (the switch is off, or
/// this is the queue running it).
#[inline]
pub(super) fn take(this: This, make: impl FnOnce() -> Op) -> bool {
    if !enabled() || REPLAYING.get() || this.is_null() {
        return false;
    }
    super::queue_of(this).push(make());
    DEFERRED.add(1);
    true
}

/// Runs what `this` has queued on the calling thread: before a call that is not deferred, and before
/// anything reads the list's recording.
#[inline]
pub(super) fn drain(this: This) {
    if !enabled() {
        return;
    }
    if let Some(q) = super::queue_if_any(this) {
        q.drain();
    }
}

fn fields(out: &mut Vec<(String, u64)>) {
    out.push(("defer.deferred".into(), DEFERRED.get()));
    for (name, v) in [
        ("worker_run", &WORKER_RUN),
        ("caller_run", &CALLER_RUN),
        ("drains", &DRAINS_WAITED),
        ("drain_us", &DRAIN_US),
    ] {
        out.push((format!("defer.{name}"), v.load(Relaxed)));
    }
}

#[cfg(test)]
#[path = "defer_tests.rs"]
mod tests;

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
        drain(std::ptr::null());
        TEST_ON.set(prev);
    }
}
