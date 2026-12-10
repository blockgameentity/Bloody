//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::BTreeMap;
use std::ffi::c_void;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{self, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

mod wake;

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
    /// Events to set once the value reaches theirs (handles as integers).
    waiters: Mutex<Vec<(u64, usize)>>,
}

/// Live fences by the address of their value, which titles also write
/// through a list's bottom-of-pipe writes ([`written`]).
static LIVE: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

impl Drop for Fence {
    fn drop(&mut self) {
        LIVE.lock().remove(&((&raw const self.value) as usize));
        if let Some(shared) = crate::record::shared_if_open() {
            shared.bridge().forget_fence((&raw const *self) as usize);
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
        waiters: Mutex::new(Vec::new()),
    });
    LIVE.lock()
        .insert((&raw const fence.value) as usize, &raw const *fence as usize);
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
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(not(windows))]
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
    let value = completed(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::polled(this as usize, value);
    value
}
extern "win64" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let fence = fence(this);
    let mut waiters = fence.waiters.lock();
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("an event asked for", this as usize, value);
    if event.is_null() {
        drop(waiters);
        block_until(fence, value);
        return S_OK;
    }
    waiters.push((value, event as usize));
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
    let _budget = crate::counters::time(crate::counters::Stage::FenceBlock);
    let start = std::time::Instant::now();
    let mut said = false;
    loop {
        #[cfg(windows)]
        if crate::host::late() {
            crate::queue::before_sync();
            crate::host::settle_for_fence();
        }
        let current = fence.value.load(Ordering::Acquire);
        if current >= value {
            return;
        }
        #[cfg(windows)]
        // SAFETY: waits on the fence's value until a write wakes it
        // (`WakeByAddressAll`) or 10 ms pass.
        unsafe {
            windows_sys::Win32::System::Threading::WaitOnAddress(
                (&raw const fence.value).cast(),
                (&raw const current).cast(),
                size_of::<u64>(),
                10,
            );
        }
        #[cfg(not(windows))]
        wake::park(fence, value);
        if fence.value.load(Ordering::Acquire) >= value {
            return;
        }
        #[cfg(windows)]
        crate::queue::release_held(false);
        if !said && start.elapsed() >= BLOCKED_LONG {
            said = true;
            tracing::warn!(
                value,
                now = fence.value.load(Ordering::Acquire),
                "a blocking fence wait has not been met for two seconds: what queues hold runs, and the wait goes on"
            );
            #[cfg(windows)]
            crate::queue::release_forced();
        }
    }
}
/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("a fence set", this as usize, value);
    let mut waiters = fence.waiters.lock();
    fence.value.store(value, Ordering::Release);
    waiters.retain(|&(wanted, event)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
        }
        !reached
    });
    drop(waiters);
    wake::notify();
    #[cfg(windows)]
    // SAFETY: wake any guest thread polling/blocking via WaitOnAddress on the fence's GPU VA.
    unsafe {
        windows_sys::Win32::System::Threading::WakeByAddressAll((&raw const fence.value).cast());
    }
}
/// A list's bottom-of-pipe write of `bytes` at `at` has landed
/// (`crate::queue::Written::write`). If it went into a fence's value (the
/// console hands out its address), the events waiting for what the fence
/// holds now are set, as a signal sets them.
pub(crate) fn written(at: usize, bytes: usize) {
    let live = LIVE.lock();
    let Some((&start, &fence)) = live.range(..at + bytes).next_back() else {
        return;
    };
    if start + size_of::<u64>() <= at {
        return;
    }
    // SAFETY: a live fence: one being dropped is taken off the list first,
    // under the lock held here.
    let fence = unsafe { &*(fence as *const Fence) };
    let mut waiters = fence.waiters.lock();
    let value = fence.value.load(Ordering::Acquire);
    waiters.retain(|&(wanted, event)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
        }
        !reached
    });
    drop(waiters);
    wake::notify();
}
pub(crate) extern "win64" fn signal(this: This, value: u64) -> HRESULT {
    let _called = crate::timeline::span("a fence set");
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    #[cfg(windows)]
    crate::queue::release_held(false);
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

