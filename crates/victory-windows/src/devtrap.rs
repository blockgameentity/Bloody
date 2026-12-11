//! `VICTORY_DEVMEM`: a hook the vectored exception handler asks first about a faulting address
//! (protected title memory whose bytes live in VRAM). The hook is
//! `victory_devmem::park::Trap::on_fault` (allocation- and lock-free: one lookup, a
//! `WaitOnAddress` park while a service thread brings the granule home). `true` = the page is
//! accessible again, retry (`EXCEPTION_CONTINUE_EXECUTION`); `false` = not ours, the handler goes on
//! as before. Same shape as `victory-loader`'s Linux `devtrap` (`set` / `clear`).

use std::sync::atomic::{AtomicUsize, Ordering};

use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS;

static HOOK: AtomicUsize = AtomicUsize::new(0);

/// Registers the hook (once is enough; a later call replaces it).
pub fn set(hook: fn(u64) -> bool) {
    HOOK.store(hook as usize, Ordering::Release);
}

/// Clears the hook (the feature was switched off at run time).
pub fn clear() {
    HOOK.store(0, Ordering::Release);
}

/// Asks the hook about `address`; `false` with no hook.
pub fn take(address: usize) -> bool {
    let h = HOOK.load(Ordering::Acquire);
    if h == 0 {
        return false;
    }
    // SAFETY: only `set` stores here, and it stores a `fn(u64) -> bool`.
    let f: fn(u64) -> bool = unsafe { std::mem::transmute::<usize, fn(u64) -> bool>(h) };
    f(address as u64)
}

/// Called first from the vectored handler: `true` = the access was served, continue execution.
/// Reads two words of the exception record and nothing else on the miss path.
///
/// # Safety
/// `info` comes from the system, for the exception being dispatched.
pub(crate) unsafe fn on_exception(info: *const EXCEPTION_POINTERS) -> bool {
    if HOOK.load(Ordering::Acquire) == 0 {
        return false;
    }
    // SAFETY: the system passes a valid record.
    let r = unsafe { &*(*info).ExceptionRecord };
    // ExceptionInformation[0]: 0 read, 1 write, 8 execute; [1]: the address.
    r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r.NumberParameters >= 2 && take(r.ExceptionInformation[1])
}
