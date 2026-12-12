//! `VICTORY_DEVMEM`: a hook the SIGSEGV handler asks first about a faulting
//! address (protected title memory whose bytes live in VRAM). The hook is
//! `victory_devmem::park::Trap::on_fault` (async-signal-safe: one lookup, a
//! futex park while a service thread brings the granule home). `true` = the
//! page is accessible again, retry; `false` = not ours.

use std::sync::atomic::{AtomicUsize, Ordering};

static HOOK: AtomicUsize = AtomicUsize::new(0);

/// Registers the hook (once is enough; a later call replaces it).
pub fn set(hook: fn(u64) -> bool) {
    HOOK.store(hook as usize, Ordering::Release);
}

/// Clears the hook (the feature was switched off at run time).
pub fn clear() {
    HOOK.store(0, Ordering::Release);
}

static HOOK_CTX: AtomicUsize = AtomicUsize::new(0);

/// Registers a hook that is also told the faulting instruction, stack pointer and whether the
/// access wrote (`fn(address, rip, rsp, write)`); asked before the plain hook.
pub fn set_ctx(hook: fn(u64, u64, u64, bool) -> bool) {
    HOOK_CTX.store(hook as usize, Ordering::Release);
}

/// Called from the signal handler.
pub(super) fn take_ctx(address: usize, rip: u64, rsp: u64, write: bool) -> bool {
    let h = HOOK_CTX.load(Ordering::Acquire);
    if h == 0 {
        return take(address);
    }
    // SAFETY: only `set_ctx` stores here, and it stores a `fn(u64, u64, u64, bool) -> bool`.
    let f: fn(u64, u64, u64, bool) -> bool = unsafe { std::mem::transmute::<usize, fn(u64, u64, u64, bool) -> bool>(h) };
    f(address as u64, rip, rsp, write)
}

/// Called from the signal handler.
pub(super) fn take(address: usize) -> bool {
    let h = HOOK.load(Ordering::Acquire);
    if h == 0 {
        return false;
    }
    // SAFETY: only `set` stores here, and it stores a `fn(u64) -> bool`.
    let f: fn(u64) -> bool = unsafe { std::mem::transmute::<usize, fn(u64) -> bool>(h) };
    f(address as u64)
}
