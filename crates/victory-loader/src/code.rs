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

/// Writes `code` at the address `at` of the title's image, code or data, and
/// gives its pages the protection they had. An error about putting that back
/// means the bytes are written.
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
            let back = VirtualProtect(at as *const _, len, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, len);
            if back == 0 {
                return Err("written, but Windows would not put the protection back");
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        use crate::linux::vm::PAGE;
        let page = at & !(PAGE - 1);
        let end = (at + len).next_multiple_of(PAGE);
        let own = protections(page, end)?;
        // SAFETY: the caller's bytes, made writable for this and put back.
        unsafe {
            if libc::mprotect(
                page as *mut libc::c_void,
                end - page,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            ) != 0
            {
                // It may have changed the first of several mappings.
                restore(&own);
                return Err("mprotect would not make it writable");
            }
            std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, len);
            if !restore(&own) {
                return Err("written, but mprotect would not put the protection back");
            }
        }
    }
    Ok(())
}

/// Pages from the first to the second address, and their `PROT_*`.
#[cfg(target_os = "linux")]
type Protected = (usize, usize, libc::c_int);

/// The protection of each run of pages in `page..end`: a section's own, as the
/// loader recorded it, or the host's for memory it did not map.
#[cfg(target_os = "linux")]
fn protections(page: usize, end: usize) -> Result<Vec<Protected>, &'static str> {
    use crate::linux::vm;
    let mut runs = Vec::new();
    let mut from = page;
    while from < end {
        let info = vm::query(from).map_err(|_| "its protection is not known")?;
        if info.state != vm::MEM_COMMIT || info.region_size == 0 {
            return Err("it is not mapped");
        }
        let prot = vm::native_protect(info.protect).ok_or("its protection is not known")?;
        let to = end.min(from + info.region_size);
        runs.push((from, to, prot));
        from = to;
    }
    Ok(runs)
}

/// Gives every run its protection back; whether all of them took it.
///
/// # Safety
/// The runs are what [`protections`] said of memory that is still mapped.
#[cfg(target_os = "linux")]
unsafe fn restore(runs: &[Protected]) -> bool {
    let mut all = true;
    for &(from, to, prot) in runs {
        // SAFETY: the caller's pages, back to what they were.
        all &= unsafe { libc::mprotect(from as *mut libc::c_void, to - from, prot) } == 0;
    }
    all
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::linux::vm::{
        self, PAGE, PAGE_EXECUTE_READ, PAGE_EXECUTE_WRITECOPY, PAGE_READONLY, PAGE_READWRITE,
        PAGE_WRITECOPY,
    };

    /// Three pages as the loader leaves an image: code, constants, data.
    fn image() -> (memmap2::MmapMut, usize) {
        let map = memmap2::MmapMut::map_anon(3 * PAGE).expect("memory");
        let base = map.as_ptr() as usize;
        vm::adopt(base, 3 * PAGE, PAGE_EXECUTE_WRITECOPY);
        for (i, own) in [PAGE_EXECUTE_READ, PAGE_READONLY, PAGE_WRITECOPY]
            .into_iter()
            .enumerate()
        {
            let at = base + i * PAGE;
            vm::adopt(at, PAGE, own);
            let prot = vm::native_protect(own).expect("one protection");
            // SAFETY: a page of ours.
            assert_eq!(
                unsafe { libc::mprotect(at as *mut libc::c_void, PAGE, prot) },
                0
            );
        }
        (map, base)
    }

    /// What the host says of the three pages, past the loader's records.
    fn host(base: usize) -> [u32; 3] {
        vm::forget(base);
        [0, 1, 2].map(|i| vm::query(base + i * PAGE).expect("mapped").protect)
    }

    const OWN: [u32; 3] = [PAGE_EXECUTE_READ, PAGE_READONLY, PAGE_READWRITE];

    #[test]
    fn a_patched_page_keeps_its_sections_protection() {
        let (map, base) = image();
        for i in 0..3 {
            // SAFETY: our own memory, and nothing runs it.
            unsafe { write(base + i * PAGE + 8, &[1, 2, 3]) }.expect("written");
            assert_eq!(map[i * PAGE + 8..][..3], [1, 2, 3]);
        }
        assert_eq!(
            host(base),
            OWN,
            "constants stay not executable, data stays writable"
        );
    }

    #[test]
    fn a_patch_over_two_sections_keeps_both_protections() {
        let (map, base) = image();
        // SAFETY: as above.
        unsafe { write(base + PAGE - 2, &[1, 2, 3, 4]) }.expect("written");
        assert_eq!(map[PAGE - 2..][..4], [1, 2, 3, 4]);
        assert_eq!(host(base), OWN);
    }

    #[test]
    fn a_protection_that_cannot_be_put_back_is_reported() {
        // Above every address a process can map.
        let nowhere = 0xffff_8000_0000_0000;
        // SAFETY: the kernel refuses the range.
        assert!(!unsafe { restore(&[(nowhere, nowhere + PAGE, libc::PROT_READ)]) });
        // SAFETY: refused before anything is written.
        assert!(unsafe { write(nowhere, &[0]) }.is_err());
    }
}
