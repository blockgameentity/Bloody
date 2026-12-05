//! Writing over the title's code at load, before any of it runs: the one
//! platform-specific step of [`crate::frame_rate`] and [`crate::boot_patches`].

/// Why a site's bytes were not the ones expected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Mismatch {
    /// The site runs past the image.
    Outside,
    /// Another build: what the bytes there hash to instead (XXH3-128, hex).
    Differs(String),
}

/// Whether the `len` bytes at `at` (image offset) of the image of `size`
/// bytes at `base` hash to `hash` (XXH3-128, hex).
///
/// # Safety
/// The image is mapped at `base` for `size` bytes.
pub(crate) unsafe fn matches(
    base: usize,
    size: usize,
    at: usize,
    len: usize,
    hash: &str,
) -> Result<(), Mismatch> {
    if at.checked_add(len).is_none_or(|end| end > size) {
        return Err(Mismatch::Outside);
    }
    // SAFETY: inside the mapped image (checked above).
    let there = unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) };
    let found = victory_core::hash::hash(there).to_hex();
    if found.as_str() == hash {
        Ok(())
    } else {
        Err(Mismatch::Differs(found.to_string()))
    }
}

/// Writes `code` at the address `at`, which is executable code of the title,
/// and leaves the page executable again.
///
/// # Safety
/// `at..at + code.len()` is inside the mapped image, and no thread runs those
/// bytes while they are written.
#[cfg(any(windows, target_os = "linux"))]
pub(crate) unsafe fn write(at: usize, code: &[u8]) -> Result<(), &'static str> {
    let len = code.len();
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut old = 0;
        // SAFETY: the caller's bytes, made writable for this and put back.
        unsafe {
            if VirtualProtect(at as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                return Err("Windows would not make it writable");
            }
            std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, len);
            VirtualProtect(at as *const _, len, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, len);
        }
    }
    #[cfg(target_os = "linux")]
    {
        let page_size = 4096usize;
        let page = at & !(page_size - 1);
        let span = (at + len).next_multiple_of(page_size) - page;
        // SAFETY: the caller's bytes, made writable for this and put back.
        unsafe {
            if libc::mprotect(
                page as *mut libc::c_void,
                span,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            ) != 0
            {
                return Err("mprotect would not make it writable");
            }
            std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, len);
            libc::mprotect(
                page as *mut libc::c_void,
                span,
                libc::PROT_READ | libc::PROT_EXEC,
            );
        }
    }
    Ok(())
}
