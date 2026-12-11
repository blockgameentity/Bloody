//! The OS half of [`crate::park`]: a futex-style wait/wake on an `AtomicU32`, a doorbell the
//! service thread sleeps on, and a yield. Everything the fault side calls is async-signal-safe
//! (Linux) / allocation- and lock-free (Windows vectored handler).

use std::sync::atomic::AtomicU32;

#[cfg(unix)]
mod imp {
    use super::AtomicU32;

    pub fn wait(a: &AtomicU32, val: u32) {
        // SAFETY: a futex call on a live atomic; errors (EAGAIN, EINTR) mean "look again".
        unsafe {
            libc::syscall(libc::SYS_futex, a as *const AtomicU32, libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG, val, 0usize, 0usize, 0u32);
        }
    }

    pub fn wake(a: &AtomicU32) {
        // SAFETY: as above.
        unsafe {
            libc::syscall(libc::SYS_futex, a as *const AtomicU32, libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG, 1, 0usize, 0usize, 0u32);
        }
    }

    pub fn yield_now() {
        // SAFETY: sched_yield is async-signal-safe.
        unsafe { libc::sched_yield() };
    }

    /// An eventfd: `ring` from the fault side, `wait` on the service thread.
    pub struct Bell(i32);

    impl Bell {
        pub fn new() -> std::io::Result<Bell> {
            // SAFETY: plain syscall.
            let efd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
            if efd < 0 { Err(std::io::Error::last_os_error()) } else { Ok(Bell(efd)) }
        }
        pub fn ring(&self) {
            let one = 1u64;
            // SAFETY: write(2) of 8 bytes to our eventfd.
            unsafe { libc::write(self.0, (&one as *const u64).cast(), 8) };
        }
        pub fn wait(&self) {
            let mut n = 0u64;
            // SAFETY: read(2) of 8 bytes from our eventfd.
            unsafe { libc::read(self.0, (&mut n as *mut u64).cast(), 8) };
        }
    }

    impl Drop for Bell {
        fn drop(&mut self) {
            // SAFETY: our own fd.
            unsafe { libc::close(self.0) };
        }
    }
}

#[cfg(windows)]
mod imp {
    use std::sync::atomic::Ordering::*;

    use super::AtomicU32;
    use windows_sys::Win32::System::Threading::{INFINITE, Sleep, WaitOnAddress, WakeByAddressSingle};

    pub fn wait(a: &AtomicU32, val: u32) {
        // SAFETY: WaitOnAddress on a live atomic; it returns at once when the value differs.
        unsafe { WaitOnAddress(a as *const AtomicU32 as *const _, &val as *const u32 as *const _, 4, INFINITE) };
    }

    pub fn wake(a: &AtomicU32) {
        // SAFETY: a wake on a live address.
        unsafe { WakeByAddressSingle(a as *const AtomicU32 as *const _) };
    }

    pub fn yield_now() {
        // SAFETY: Sleep(0) yields the rest of the slice.
        unsafe { Sleep(0) };
    }

    /// A doorbell on an address (no handle, nothing to create or close): `ring` sets it and wakes
    /// the service thread, `wait` sleeps until it is set and clears it (an eventfd's semantics:
    /// several rings before a wait are one wake, which `serve_once` covers by scanning every slot).
    pub struct Bell(AtomicU32);

    impl Bell {
        pub fn new() -> std::io::Result<Bell> {
            Ok(Bell(AtomicU32::new(0)))
        }
        pub fn ring(&self) {
            self.0.store(1, Release);
            wake(&self.0);
        }
        pub fn wait(&self) {
            while self.0.swap(0, AcqRel) == 0 {
                wait(&self.0, 0);
            }
        }
    }
}

pub use imp::*;
