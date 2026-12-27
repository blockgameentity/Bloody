//! `VICTORY_DEVMEM` glue (design: `docs/design/devmem.md`). Off by default.
//!
//! `census`: each compute dispatch's UAV and input ranges (the same resolution
//! the taint book uses: table UAVs exact, root UAVs capped) go into a ledger of
//! 64 KiB granules; every 10 s the bytes per kind (gpu_only / cpu_written /
//! shared / read_mostly / cold), per cache class, and the planned VRAM move are
//! in `counters-*.json` (`devmem.*`). Nothing is moved, protected or imported:
//! behaviour neutral apart from the CPU cost of resolving roots (~one `taint`
//! resolve per dispatch).
//!
//! `1`: the same, plus the plan is logged. The executor (staged upload, view
//! protection, import-table rebinding; see the design's "Executor") is NOT
//! wired: moving title memory needs a live A/B on the GPU first, and the CPU
//! trap needs the XMem books' alias list.
//!
//! Not seen by the census: UAVs reached through the bindless resource heap
//! (the culling kernels); those need the guard-side write bitmap (design 3.1).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Once, OnceLock};

mod exec;
mod settle;
pub(crate) mod backlog;
pub(crate) mod backing;
pub(crate) mod trap;
pub(crate) mod svc;
pub(crate) mod critfault;
pub(crate) mod host;
pub(crate) mod orphan;
pub(crate) mod hot;
pub(crate) mod pool;
mod watch;
mod retile;
pub(crate) mod texrel;

pub(crate) fn set_views(f: fn(u64, u64) -> Vec<(u64, u64)>) {
    host::set_views(f);
}

/// See `exec::released_overlaps`: false off Linux and unless `VICTORY_DEVMEM_RELEASE=1` is active.
pub(crate) fn released_overlaps(start: u64, end: u64) -> bool {
    exec::released_overlaps(start, end)
}

use parking_lot::Mutex;
use victory_devmem::ledger::{Class, Ledger};
use victory_devmem::{GRANULE, Mode, policy};

pub(crate) fn mode() -> Mode {
    static M: OnceLock<Mode> = OnceLock::new();
    *M.get_or_init(|| {
        let m = Mode::parse(std::env::var("VICTORY_DEVMEM").ok().as_deref());
        if m != Mode::Off && unified_memory() {
            tracing::info!("VICTORY_DEVMEM: unified-memory GPU (APU): title buffers stay zero-copy, devmem is off");
            return Mode::Off;
        }
        m
    })
}

/// The adapter shares memory with the CPU (no PCIe, no VRAM to place into). No device: not UMA.
pub(crate) fn unified_memory() -> bool {
    use victory_devmem::uma::{MemHeap, is_uma};
    // Decided once a device exists: `vram_tiles::enabled()` asks on every stamp, and the answer
    // reads /proc/meminfo (w38-tiles5: 17.5 % of a heap-scan thread's samples).
    static UMA: OnceLock<bool> = OnceLock::new();
    if let Some(&uma) = UMA.get() {
        return uma;
    }
    let Some(q) = crate::record::shared() else { return false };
    let (integrated, raw) = q.device().memory_summary();
    let heaps: Vec<MemHeap> = raw.into_iter().map(|(size, device_local, host_visible)| MemHeap { size, device_local, host_visible }).collect();
    let ram = crate::host_os::memory_mib().map_or(u64::MAX, |(_, total)| total << 20);
    *UMA.get_or_init(|| is_uma(integrated, &heaps, ram))
}


pub(crate) struct State {
    pub(crate) ledger: Ledger,
    pub(crate) policy: policy::Policy,
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();
static DISPATCHES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn state() -> &'static Mutex<State> {
    STATE.get_or_init(|| {
        let mut policy = policy::Policy::default();
        if let Some(mib) = std::env::var("VICTORY_DEVMEM_MAX_MIB").ok().and_then(|v| v.parse::<u64>().ok()) {
            policy.budget = mib << 20;
        }
        {
            policy.hot_heat16 = hot::heat_from_env();
        }
        Mutex::new(State { ledger: Ledger::default(), policy })
    })
}

fn class(address: u64) -> Class {
    use crate::counters::memory::Class as C;
    if pool::enabled() && pool::contains(address) {
        return Class::GpuPool;
    }
    match crate::counters::memory::classify(address) {
        C::WriteCombined => Class::WriteCombined,
        C::Cached => Class::Cached,
        C::Uncached | C::Other => Class::Other,
    }
}

fn fields(out: &mut Vec<(String, u64)>) {
    let now = crate::frame::current();
    exec::account_reads();
    let s = state().lock();
    out.push(("devmem.dispatches".into(), DISPATCHES.load(Relaxed)));
    out.push(("devmem.granules".into(), s.ledger.len() as u64));
    for (k, v) in s.ledger.census(now, s.policy.quiet_frames) {
        out.push((format!("devmem.bytes.{k}"), v));
    }
    let plan = policy::candidates(&s.ledger, &s.policy, now, s.policy.budget, &|_| false);
    out.push(("devmem.plan.runs".into(), plan.len() as u64));
    out.push(("devmem.plan.bytes".into(), plan.iter().map(|r| r.end - r.start).sum()));
    out.push(("devmem.plan.largest".into(), plan.iter().map(|r| r.end - r.start).max().unwrap_or(0)));
    bitmap_fields(out);
    exec::fields(out);
    hot::fields(out);
    pool::fields(out);
    let _ = GRANULE;
}

/// A compute dispatch is being recorded on `list`.
pub(crate) fn on_dispatch(list: usize, compute: bool) {
    if mode() == Mode::Off {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    exec::start();
    let frame = crate::frame::current();
    let (writes, reads) = crate::taint::written_and_read(list, compute);
    DISPATCHES.fetch_add(1, Relaxed);
    let mut s = state().lock();
    for (a, n) in writes {
        s.ledger.note_gpu(a, n, true, frame, class(a));
    }
    for (a, n) in reads {
        s.ledger.note_gpu(a, n, false, frame, class(a));
    }
}

/// A draw is being recorded (roots flushed): one in `VICTORY_DEVMEM_DRAW_SAMPLE` is resolved like a
/// dispatch and counted with that weight, reads only (a draw's writes are render targets).
pub(crate) fn on_draw(list: usize) {
    if mode() == Mode::Off || !hot::sample_draw() {
        return;
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| crate::counters::register_provider(fields));
    exec::start();
    let frame = crate::frame::current();
    let (_, reads) = crate::taint::written_and_read(list, false);
    let w = hot::draw_sample() as u32;
    let mut s = state().lock();
    for (a, n) in reads {
        s.ledger.note_read_heat(a, n, frame, w);
    }
}

static BITMAP_AT: AtomicU64 = AtomicU64::new(0);
static BITMAP_POLLS: AtomicU64 = AtomicU64::new(0);
static BITMAP_GRANULES: AtomicU64 = AtomicU64::new(0);
static BITMAP_AMBIGUOUS: AtomicU64 = AtomicU64::new(0);
static BITMAP_ORPHANS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_DEVMEM_BITMAP=1`: once a second, reads the GPU's write bitmap
/// (guarded stores and atomics of every shader, bindless UAVs included) and
/// feeds the ledger. Runs on whichever thread records a dispatch next.
pub(crate) fn poll_bitmap() {
    if !victory_vulkan::devmem_bitmap::requested() {
        return;
    }
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    if BITMAP_AT.swap(now, Relaxed) == now {
        return;
    }
    let Some(words) = victory_vulkan::devmem_bitmap::take() else { return };
    use victory_devmem::bitmap::{Window, decode};
    let windows: Vec<Window> =
        crate::resource::import_windows().into_iter().map(|(va, device, len)| Window { va, device, len }).collect();
    let d = decode(&words, &windows);
    BITMAP_POLLS.fetch_add(1, Relaxed);
    BITMAP_AMBIGUOUS.fetch_max(d.ambiguous, Relaxed);
    BITMAP_ORPHANS.fetch_max(d.orphan_bits, Relaxed);
    let frame = crate::frame::current();
    let mut s = state().lock();
    for (va, len) in d.written {
        BITMAP_GRANULES.fetch_add(1, Relaxed);
        s.ledger.note_gpu(va, len, true, frame, class(va));
    }
}

pub(crate) fn bitmap_fields(out: &mut Vec<(String, u64)>) {
    out.push(("devmem.bitmap.polls".into(), BITMAP_POLLS.load(Relaxed)));
    out.push(("devmem.bitmap.granule_marks".into(), BITMAP_GRANULES.load(Relaxed)));
    out.push(("devmem.bitmap.ambiguous_max".into(), BITMAP_AMBIGUOUS.load(Relaxed)));
    out.push(("devmem.bitmap.orphan_bits_max".into(), BITMAP_ORPHANS.load(Relaxed)));
}

/// Whether our own code may read title memory `addr..addr+len` by its title address without taking
/// the executor's fault path. A read of a promoted granule is served (VRAM read back, granule
/// demoted: pinned to the host after two), so a telemetry read of GPU-written data (the indirect
/// arguments the culling kernels write, read by `indirect_stats` at every `ExecuteIndirect`) would
/// send the most valuable granules home for good. Lock-free and conservative: `false` when any
/// 2 MiB bucket the range touches holds a protected granule (bucket collisions included).
pub(crate) fn host_may_read(addr: u64, len: u64) -> bool {
    let Some(trap) = host::TRAP.get() else { return true };
    !crate::phys::vram::span_watched(trap, addr, addr.saturating_add(len.max(1)))
}

/// The signal hook's answer; false while the executor is off.
pub(crate) fn fault(address: u64) -> bool {
    {
        // `held::any` is a thread-local read: fine in a signal handler.
        host::TRAP.get().is_some_and(|t| t.on_fault_held(address, crate::held::any()))
    }
}

/// [`fault`] with the handler's context (async-signal-safe: `gettid` is a plain syscall).
pub(crate) fn fault_ctx(address: u64, rip: u64, rsp: u64, write: bool) -> bool {
    let Some(t) = host::TRAP.get() else { return false };
    // A service thread that faults parks on its own slot: only a sibling server can answer it (counted).
    if svc::in_service() {
        svc::note_self_fault();
    }
    #[cfg(target_os = "linux")]
    // SAFETY: `gettid` takes no arguments and cannot fail.
    let tid = unsafe { libc::gettid() } as u64;
    #[cfg(not(target_os = "linux"))]
    let tid = 0;
    let begin = critfault::begin();
    // Read before the answer: the count is what the fast path of `on_fault_meta` decides on.
    let watched = t.is_watched(address);
    let (ok, said) = t.on_fault_meta(address, crate::held::any(), victory_devmem::park::Fault { rip, rsp, write, tid });
    critfault::end(begin, rip, ok, said);
    // Nobody answered: a page of ours that no holder counts is opened instead of reaching the title (`orphan.rs`).
    // Read again: the last holder may have let go since.
    ok || orphan::recover(address, watched && t.is_watched(address))
}

/// The title remaps `start..end`: granules of it in VRAM come home first.
pub(crate) fn on_remap(start: u64, end: u64) {
    exec::on_remap(start, end);
}

/// The newest submission value issued per lane (graphics, compute). A retract takes this as
/// its mark: only submissions issued before it can still name the VRAM address.
static ISSUED: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

pub(crate) fn note_issued(compute: bool, value: u64) {
    crate::phys::vram_tiles_wait::on_issued(compute, value);
    ISSUED[usize::from(compute)].fetch_max(value, std::sync::atomic::Ordering::AcqRel);
    crate::phys::vram_tiles::snapshots::rearm();
}

pub(crate) fn issued() -> [u64; 2] {
    use std::sync::atomic::Ordering::Acquire;
    [ISSUED[0].load(Acquire), ISSUED[1].load(Acquire)]
}

/// [`issued`] once every submission queued up to now has *been* issued: one a title queue holds behind
/// a `Wait`, or the release worker has not issued yet (`VICTORY_SUBMIT_ASYNC`), is in no lane's value
/// and still names whatever its lists named. Bounded (2 s, and `VICTORY_DEVMEM_BACKLOG_STALL_MS` ends it early behind a hold that does not move: `backlog.rs`): a hold that never ends must not park a mover.
pub(crate) fn issued_after_backlog() -> [u64; 2] {
    backlog::wait_live();
    issued()
}

/// Retract epochs of command lists (`victory_devmem::epoch`). `ACTIVE` is set once the executor
/// runs; lists that began recording earlier are not tracked (nothing was published yet).
static EPOCHS: victory_devmem::epoch::Epochs = victory_devmem::epoch::Epochs::new();
static ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn epochs() -> &'static victory_devmem::epoch::Epochs {
    &EPOCHS
}


pub(crate) fn set_active() {
    ACTIVE.store(true, std::sync::atomic::Ordering::Release);
}

/// A command list's registration for as long as its recording is alive (until reset or drop).
#[derive(Default)]
pub(crate) struct Recording(Option<u64>);

impl Recording {
    /// The list appended a command: registers at the first one after a reset.
    #[inline]
    pub(crate) fn touch(&mut self) {
        if self.0.is_none() && ACTIVE.load(std::sync::atomic::Ordering::Acquire) {
            self.0 = Some(EPOCHS.begin());
        }
    }

    pub(crate) fn release(&mut self) {
        if let Some(e) = self.0.take() {
            EPOCHS.end(e);
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        self.release();
    }
}

#[cfg(test)]
mod epoch_tests {
    use super::*;

    #[test]
    fn a_list_recorded_before_a_retract_holds_it_back_until_reset() {
        let _serial = crate::test_serial::lock();
        set_active();
        let mut list = crate::record::List::new();
        list.push(victory_vulkan::stream::Command::Barrier(vec![]));
        let r = EPOCHS.retract();
        assert!(!EPOCHS.drained(r), "recording began before the retract");
        // Submitting does not release it: the title may submit it again.
        list.reset();
        assert!(EPOCHS.drained(r));
        // A list that begins after is not held against r.
        list.push(victory_vulkan::stream::Command::Barrier(vec![]));
        assert!(EPOCHS.drained(r));
        drop(list);
    }
}
