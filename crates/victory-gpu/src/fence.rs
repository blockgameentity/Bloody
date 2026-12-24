//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::BTreeMap;
use std::ffi::c_void;
use parking_lot::Mutex;
use smallvec::SmallVec;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence as atomic_fence};

use crate::object::{self, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

mod latency;
mod wake;

pub use latency::use_site_probe;
pub(crate) use latency::counts as latency_counts;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Number of entries in `waiters`, allowing `set`/`written` to skip locking
    /// `waiters` when empty (paired via `SeqCst` fence with `set_event_on_completion`).
    waiter_count: AtomicU32,
    /// Events to set once the value reaches theirs (handles as integers).
    waiters: Mutex<Vec<(u64, usize, std::time::Instant)>>,
    /// The highest value a queue `Signal` named for it (told or not yet): `GetCompletedValue`
    /// below it is a poll that saw the GPU behind.
    signalled: AtomicU64,
    /// Monotonic ns (`crate::mono`) of the last move of the value (`set`, a list's write), and of the
    /// first `GetCompletedValue` that saw it behind the highest signalled value since (0 = none):
    /// the pair measures how long after being told the title looked (`poll_seen_*`).
    told_ns: AtomicU64,
    behind_ns: AtomicU64,
}

type ReadyWaiters = SmallVec<[(usize, std::time::Instant); 4]>;

#[inline]
fn value_addr(fence_ptr: usize) -> usize {
    fence_ptr.wrapping_add(std::mem::offset_of!(Fence, value))
}

/// Title events registered with a value the fence had not reached (`SetEventOnCompletion`), the
/// ones set since, and the microseconds they waited: how often and how long the title waits on its
/// own fence. Fences told early (the default) are set at the title's `Signal`, so a wait there is
/// the title waiting on its own submission order; with `VICTORY_QUEUE_OVERLAP` (told after the
/// GPU) the same counters include the GPU: compare `event_wait_us` per frame between the two.
static EVENT_PENDING: AtomicU64 = AtomicU64::new(0);
/// `GetCompletedValue` calls, and those that answered below the highest queue `Signal` value.
static POLLS: AtomicU64 = AtomicU64::new(0);
static POLLS_BEHIND: AtomicU64 = AtomicU64::new(0);
static EVENT_READY: AtomicU64 = AtomicU64::new(0);
static EVENT_TOLD: AtomicU64 = AtomicU64::new(0);
static EVENT_WAIT_US: AtomicU64 = AtomicU64::new(0);
static EVENT_WAIT_MAX_US: AtomicU64 = AtomicU64::new(0);

fn told_late_at(since: std::time::Instant, now: std::time::Instant) {
    let us = now.saturating_duration_since(since).as_micros() as u64;
    EVENT_TOLD.fetch_add(1, Ordering::Relaxed);
    EVENT_WAIT_US.fetch_add(us, Ordering::Relaxed);
    EVENT_WAIT_MAX_US.fetch_max(us, Ordering::Relaxed);
}

fn fire_ready(ready: ReadyWaiters) {
    if ready.is_empty() {
        return;
    }
    let now = std::time::Instant::now();
    for (event, since) in ready {
        told_late_at(since, now);
        set_event(event);
    }
}

/// `(name, value)` of the title-event counters (`fence.*` in `counters-*.json`).
pub(crate) fn counts() -> [(&'static str, u64); 7] {
    [
        ("polls", POLLS.load(Ordering::Relaxed)),
        ("polls_behind", POLLS_BEHIND.load(Ordering::Relaxed)),
        ("event_ready", EVENT_READY.load(Ordering::Relaxed)),
        ("event_pending", EVENT_PENDING.load(Ordering::Relaxed)),
        ("event_told", EVENT_TOLD.load(Ordering::Relaxed)),
        ("event_wait_us", EVENT_WAIT_US.load(Ordering::Relaxed)),
        ("event_wait_max_us", EVENT_WAIT_MAX_US.load(Ordering::Relaxed)),
    ]
}

/// Live fences by the address of their value, which titles also write
/// through a list's bottom-of-pipe writes ([`written`]).
static LIVE: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

impl Drop for Fence {
    fn drop(&mut self) {
        LIVE.lock().remove(&((&raw const self.value) as usize));
        victory_core::critpath::park::unregister((&raw const self.value) as u64);
        if let Some(shared) = crate::record::shared_if_open() {
            shared.xq().forget_fence((&raw const *self) as usize);
        }
    }
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "win64" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiter_count: AtomicU32::new(0),
        waiters: Mutex::new(Vec::new()),
        signalled: AtomicU64::new(initial),
        told_ns: AtomicU64::new(0),
        behind_ns: AtomicU64::new(0),
    });
    LIVE.lock()
        .insert((&raw const fence.value) as usize, &raw const *fence as usize);
    // A title thread that spins on this value with `Sleep(0)` may sleep until it is written (`VICTORY_FENCE_SPIN_PARK`).
    victory_core::critpath::park::register((&raw const fence.value) as u64);
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

/// How an event handle is signalled, when the host's synchronisation objects
/// are ours rather than the OS's (`victory-hle`'s `w32_synch`).
///
/// On Windows this is `SetEvent` itself. Everywhere else the event a title
/// passes here is a handle in [`victory_hle`]'s own table, and there is no
/// `SetEvent` to call: without this hook `SetEventOnCompletion` registered a
/// waiter on an event nothing in the process could ever signal, so a title
/// that waited on it parked forever. That is the shape of the ~38 s freeze
/// (a title thread inside our `read` of an auto-reset event it made itself,
/// `VICTORY_WAIT_TRACE=1`: "signalled 47x" and never a 48th).
static EVENT_SETTER: std::sync::OnceLock<fn(usize)> = std::sync::OnceLock::new();

/// Names the function that signals a host event handle (the runtime's own
/// `SetEvent`). Called once, before any fence exists.
pub fn use_event_setter(set: fn(usize)) {
    let _ = EVENT_SETTER.set(set);
}

fn set_event(event: usize) {
    if event == 0 {
        return;
    }
    match EVENT_SETTER.get().copied() {
        Some(set) => set(event),
        None => {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(
                    handle = format_args!("{event:#x}"),
                    "a fence reached a value whose event nothing can signal: no event setter is registered"
                );
            }
        }
    }
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}
pub(crate) extern "win64" fn completed(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
/// The title's `GetCompletedValue`.
extern "win64" fn completed_called(this: This) -> u64 {
    let f = fence(this);
    let value = f.value.load(Ordering::Acquire);
    POLLS.fetch_add(1, Ordering::Relaxed);
    let signalled = f.signalled.load(Ordering::Relaxed);
    let behind = value < signalled;
    if behind {
        POLLS_BEHIND.fetch_add(1, Ordering::Relaxed);
    }
    let frame = 0u8;
    let marker = std::hint::black_box(&frame) as *const u8 as usize;
    latency::polled(&f.told_ns, &f.behind_ns, behind, marker);
    if victory_core::critpath::on() {
        let site = latency::site_of(marker);
        victory_core::critpath::poll(value, signalled, site);
    }
    value
}
extern "win64" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let fence = fence(this);
    let cur = fence.value.load(Ordering::Acquire);
    if cur >= value {
        victory_core::critpath::arm(value, event as u64, true);
        if !event.is_null() {
            EVENT_READY.fetch_add(1, Ordering::Relaxed);
            set_event(event as usize);
        }
        return S_OK;
    }
    if event.is_null() {
        victory_core::critpath::arm(value, 0, false);
        block_until(fence, value);
        return S_OK;
    }
    let mut waiters = fence.waiters.lock();
    let cur = fence.value.load(Ordering::Acquire);
    victory_core::critpath::arm(value, event as u64, cur >= value);
    if cur >= value {
        drop(waiters);
        EVENT_READY.fetch_add(1, Ordering::Relaxed);
        set_event(event as usize);
        return S_OK;
    }
    let since = std::time::Instant::now();
    waiters.push((value, event as usize, since));
    // Paired with `atomic_fence(SeqCst)` + `waiter_count.load(Relaxed)` in `set` / `written`:
    // if a concurrent advance missed this increment, our Acquire re-read observes it.
    fence.waiter_count.fetch_add(1, Ordering::SeqCst);
    atomic_fence(Ordering::SeqCst);
    if fence.value.load(Ordering::Acquire) >= value {
        let popped = waiters.pop();
        fence.waiter_count.fetch_sub(1, Ordering::SeqCst);
        drop(waiters);
        if let Some((_, ev, reg_at)) = popped {
            EVENT_PENDING.fetch_add(1, Ordering::Relaxed);
            told_late_at(reg_at, std::time::Instant::now());
            set_event(ev);
        }
        return S_OK;
    }
    EVENT_PENDING.fetch_add(1, Ordering::Relaxed);
    S_OK
}

/// After this long a blocking wait says so in the log, once, and runs what
/// queues still hold as a present would: the thread blocked here cannot
/// present.
const BLOCKED_LONG: std::time::Duration = std::time::Duration::from_secs(2);

/// A null event: the call "will not return until the specified fence
/// value(s) have been reached" (`ID3D12Fence::SetEventOnCompletion`). It
/// waits in slices, and between them sends on and settles what may set the
/// value: submissions sent to the card and not waited for
/// (`crate::host::late`), and what queues hold behind a wait.
fn block_until(fence: &Fence, value: u64) {
    if fence.value.load(Ordering::Acquire) >= value {
        return;
    }
    let _budget = crate::counters::time(crate::counters::Stage::FenceBlock);
    let start = std::time::Instant::now();
    let mut said = false;
    loop {
        wake::park(fence, value);
        if fence.value.load(Ordering::Acquire) >= value {
            return;
        }
        if !said && start.elapsed() >= BLOCKED_LONG {
            said = true;
            tracing::warn!(
                value,
                now = fence.value.load(Ordering::Acquire),
                "a blocking fence wait has not been met for two seconds: what queues hold runs, and the wait goes on"
            );
        }
    }
}

/// Drains all waiters satisfied by `value` without invoking external callbacks
/// while holding any lock.
fn drain_ready_waiters(fence: &Fence, value: u64) -> ReadyWaiters {
    let mut ready = ReadyWaiters::new();
    // Dekker pair with `set_event_on_completion`: callers store `fence.value`
    // (or complete the bottom-of-pipe write) before calling us.
    atomic_fence(Ordering::SeqCst);
    if fence.waiter_count.load(Ordering::Relaxed) == 0 {
        return ready;
    }
    let mut waiters = fence.waiters.lock();
    let mut removed = 0u32;
    waiters.retain(|&(wanted, event, since)| {
        let reached = wanted <= value;
        if reached {
            ready.push((event, since));
            removed += 1;
        }
        !reached
    });
    if removed > 0 {
        fence.waiter_count.fetch_sub(removed, Ordering::Relaxed);
    }
    ready
}

#[inline]
fn note_told_if_behind(fence: &Fence) {
    if fence.behind_ns.load(Ordering::Acquire) != 0 {
        fence.told_ns.store(crate::mono::ns(), Ordering::Release);
    }
}

/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    fence.value.store(value, Ordering::Release);
    // What a title thread spinning on the value (`+0x4fb0ad0`) waits for: the critical-path trace names its writer by this.
    victory_core::critpath::value_write((&raw const fence.value) as u64, value, 8, victory_core::critpath::event::value_flags::FENCE);
    note_told_if_behind(fence);
    let ready = drain_ready_waiters(fence, value);
    fire_ready(ready);
    wake::notify();
    reached_on_cpu(this as usize, value);
}

/// A title queue held behind a `Wait` on this fence may go on
/// (`crate::record::xqueue`; free when nothing is held).
fn reached_on_cpu(fence: usize, value: u64) {
    if let Some(shared) = crate::record::shared_if_open() {
        shared.xq().cpu_reached(fence, value);
    }
}

/// The value of the fence at `fence_ptr`, or `None` when it has been released.
pub(crate) fn value_if_live(fence_ptr: usize) -> Option<u64> {
    let live = LIVE.lock();
    if live.get(&value_addr(fence_ptr)) != Some(&fence_ptr) {
        return None;
    }
    // SAFETY: live under the lock held here (see `set_if_live`).
    Some(unsafe { &*(fence_ptr as *const Fence) }.value.load(Ordering::Acquire))
}
/// [`set`] for a fence that may have been released since it was named
/// (`crate::fence_async` tells a value once the GPU is past it): nothing when
/// the fence is gone, and never a value lower than the one it holds.
pub(crate) fn set_if_live(fence_ptr: usize, value: u64) -> bool {
    let (advanced, ready) = {
        let live = LIVE.lock();
        if live.get(&value_addr(fence_ptr)) != Some(&fence_ptr) {
            return false;
        }
        // SAFETY: live under the lock held here (a dropping fence leaves `LIVE`
        // under it first).
        let fence = unsafe { &*(fence_ptr as *const Fence) };
        if fence.value.load(Ordering::Acquire) >= value {
            return true;
        }
        fence.value.store(value, Ordering::Release);
        victory_core::critpath::value_write(
            (&raw const fence.value) as u64,
            value,
            8,
            victory_core::critpath::event::value_flags::FENCE,
        );
        note_told_if_behind(fence);
        (true, drain_ready_waiters(fence, value))
    };
    if advanced {
        fire_ready(ready);
        wake::notify();
        reached_on_cpu(fence_ptr, value);
    }
    true
}

/// A list's bottom-of-pipe write of `bytes` at `at` has landed
/// (`crate::queue::Written::write`). If it went into a fence's value (the
/// console hands out its address), the events waiting for what the fence
/// holds now are set, as a signal sets them.
pub(crate) fn written(at: usize, bytes: usize) {
    let (fence_ptr, value, ready) = {
        let live = LIVE.lock();
        let Some((&start, &fence_ptr)) = live.range(..at + bytes).next_back() else {
            return;
        };
        if start + size_of::<u64>() <= at {
            return;
        }
        // SAFETY: a live fence: one being dropped is taken off the list first,
        // under the lock held here.
        let fence = unsafe { &*(fence_ptr as *const Fence) };
        let value = fence.value.load(Ordering::Acquire);
        note_told_if_behind(fence);
        let ready = drain_ready_waiters(fence, value);
        (fence_ptr, value, ready)
    };
    fire_ready(ready);
    wake::notify();
    reached_on_cpu(fence_ptr, value);
}
/// A queue `Signal` named `value` for the fence (before it is told).
pub(crate) fn note_signalled(this: This, value: u64) {
    fence(this).signalled.fetch_max(value, Ordering::Relaxed);
}
pub(crate) extern "win64" fn signal(this: This, value: u64) -> HRESULT {
    let _called = crate::timeline::span("a fence set");
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    S_OK
}

extern "win64" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "win64" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed_called as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests;


#[cfg(test)]
mod spin_tests;
