//! Memory of our own within a 32-bit displacement of the title's image: code pages the title can run
//! and not write, and data pages behind them.
//!
//! VI-Ultrawide also uses the unused end of the title's last code page. That is `int3` padding on
//! Windows and zeros on Linux (our loader copies a section's virtual size), so nothing goes there.

use super::plan::CODE;

/// Placement granularity of both hosts (Windows' allocation granularity).
const STEP: usize = 0x1_0000;
/// How far from the image's base our block may end, with room to spare below 2 GiB.
const REACH: usize = 0x7f00_0000;

/// A block of our own. Kept for the life of the process unless it is [`release`](Self::release)d.
pub struct Near {
    base: usize,
    len: usize,
}

impl Near {
    /// `len` zeroed, writable bytes above the image of `size` bytes at `image`.
    pub fn reserve(image: usize, size: usize, len: usize) -> Option<Self> {
        let len = len.next_multiple_of(STEP);
        let first = (image + size).next_multiple_of(STEP);
        let last = image + REACH - len;
        (first..=last)
            .step_by(STEP)
            .find_map(|at| host::map(at, len).then_some(Self { base: at, len }))
    }

    pub fn base(&self) -> usize {
        self.base
    }

    /// Writes `code` at the start and `data` at [`CODE`], then makes the pages before it executable
    /// and read-only.
    pub fn fill(&self, code: &[u8], data: &[u8]) -> Result<(), &'static str> {
        assert!(code.len() <= CODE && CODE + data.len() <= self.len);
        // SAFETY: inside the block, which is ours, writable, and used by nobody yet.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), self.base as *mut u8, code.len());
            std::ptr::copy_nonoverlapping(data.as_ptr(), (self.base + CODE) as *mut u8, data.len());
        }
        host::make_code(self.base, self.len)
    }

    /// Gives the block back. Nothing may lead to it any more.
    pub fn release(self) {
        host::unmap(self.base, self.len);
    }
}

#[cfg(target_os = "linux")]
mod host {
    use super::CODE;
    use crate::linux::vm;

    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;

    /// Maps `len` bytes at exactly `at`, if nothing is there.
    pub fn map(at: usize, len: usize) -> bool {
        // SAFETY: a mapping at a free address, or a refusal: `MAP_FIXED_NOREPLACE` never replaces.
        let got = unsafe {
            libc::mmap(
                at as *mut libc::c_void,
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if got == libc::MAP_FAILED {
            return false;
        }
        if got as usize != at {
            // An old kernel that takes the address as a hint.
            // SAFETY: the mapping just made.
            unsafe { libc::munmap(got, len) };
            return false;
        }
        true
    }

    pub fn make_code(at: usize, len: usize) -> Result<(), &'static str> {
        // SAFETY: pages of the block `map` made.
        let done = unsafe {
            libc::mprotect(
                at as *mut libc::c_void,
                CODE,
                libc::PROT_READ | libc::PROT_EXEC,
            )
        };
        if done != 0 {
            return Err("mprotect would not make our code executable");
        }
        // The title's `VirtualQuery` and `VirtualProtect` see it like the rest of the image.
        vm::adopt(at, CODE, PAGE_EXECUTE_READ);
        vm::adopt(at + CODE, len - CODE, PAGE_READWRITE);
        Ok(())
    }

    pub fn unmap(at: usize, len: usize) {
        vm::forget(at);
        vm::forget(at + CODE);
        // SAFETY: the block `map` made.
        unsafe { libc::munmap(at as *mut libc::c_void, len) };
    }
}

#[cfg(windows)]
mod host {
    use super::CODE;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    /// Maps `len` bytes at exactly `at`, if nothing is there.
    pub fn map(at: usize, len: usize) -> bool {
        // SAFETY: Windows refuses an address that is taken.
        let got = unsafe {
            VirtualAlloc(
                at as *const _,
                len,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        got as usize == at
    }

    pub fn make_code(at: usize, _len: usize) -> Result<(), &'static str> {
        let mut old = 0;
        // SAFETY: pages of the block `map` made.
        unsafe {
            if VirtualProtect(at as *const _, CODE, PAGE_EXECUTE_READ, &mut old) == 0 {
                return Err("Windows would not make our code executable");
            }
            FlushInstructionCache(GetCurrentProcess(), at as *const _, CODE);
        }
        Ok(())
    }

    pub fn unmap(at: usize, _len: usize) {
        // SAFETY: the block `map` made.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}
