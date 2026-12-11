//! Windows memory primitives for the devmem host glue (the Linux twins are `mprotect`, a memfd
//! with `fallocate(PUNCH_HOLE)` and uffd-wp, which `victory-gpu::devmem` calls directly).
//!
//! * [`protect_none`] / [`unprotect`]: `VirtualProtect` (`PAGE_NOACCESS` / `PAGE_READWRITE`) on a
//!   committed range, the guard the trap ([`crate::park::Trap`]) serves.
//! * [`Backing`]: title memory whose host pages can be given back. Windows cannot punch a hole in a
//!   section, so the backing is **one pagefile section per 64 KiB granule**, mapped into placeholders
//!   (`VirtualAlloc2` + `MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)`), one placeholder run per view (the
//!   title's view, aliases, our side view). `release` unmaps the granule from every view
//!   (`MEM_PRESERVE_PLACEHOLDER`: the address range stays reserved, an access is an access
//!   violation the trap catches); the section had no handle left, so its pages are freed at once.
//!   `restore` makes a fresh zero-filled section and maps it back; the caller then writes the
//!   bytes through any view (the VRAM readback) and unprotects.
//! * Dirty tracking (`GetWriteWatch`): see [`crate::dirty::Dirty`] and [`alloc_write_watch`].

use std::ffi::c_void;

use parking_lot::Mutex;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3, PAGE_NOACCESS,
    PAGE_READWRITE, UnmapViewOfFile2, VirtualAlloc2, VirtualFree, VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::GRANULE;

fn last(what: &str) -> String {
    format!("{what}: {}", std::io::Error::last_os_error())
}

fn protect(ranges: &[(u64, u64)], prot: u32, what: &str) -> Result<(), String> {
    for &(a, l) in ranges {
        let mut old = 0u32;
        // SAFETY: a range of the caller's own committed memory; failure is a Win32 error.
        if unsafe { VirtualProtect(a as *const c_void, l as usize, prot, &mut old) } == 0 {
            return Err(last(what));
        }
    }
    Ok(())
}

/// Makes the ranges inaccessible (`PAGE_NOACCESS`): the next touch is `EXCEPTION_ACCESS_VIOLATION`.
pub fn protect_none(ranges: &[(u64, u64)]) -> Result<(), String> {
    protect(ranges, PAGE_NOACCESS, "VirtualProtect(PAGE_NOACCESS)")
}

/// Makes the ranges readable and writable again.
pub fn unprotect(ranges: &[(u64, u64)]) -> Result<(), String> {
    protect(ranges, PAGE_READWRITE, "VirtualProtect(PAGE_READWRITE)")
}

fn query(addr: u64) -> Option<MEMORY_BASIC_INFORMATION> {
    // SAFETY: VirtualQuery writes one struct.
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(addr as *const c_void, &mut mbi, std::mem::size_of_val(&mbi)) };
    (n != 0).then_some(mbi)
}

/// Bytes of `addr..addr+len` that are committed (backed: `MEM_COMMIT`), as `VirtualQuery` sees them.
/// A released granule (a bare placeholder) is `MEM_RESERVE` and counts 0.
pub fn committed_bytes(addr: u64, len: u64) -> u64 {
    let (mut at, end, mut sum) = (addr, addr + len, 0);
    while at < end {
        let Some(m) = query(at) else { break };
        let region_end = (m.BaseAddress as u64 + m.RegionSize as u64).min(end);
        if m.State == MEM_COMMIT {
            sum += region_end - at;
        }
        at = region_end;
    }
    sum
}

/// Whether touching `addr` would fault: not committed, or `PAGE_NOACCESS`.
pub fn is_guarded(addr: u64) -> bool {
    query(addr).is_none_or(|m| m.State != MEM_COMMIT || m.Protect & PAGE_NOACCESS != 0)
}

/// `VirtualAlloc(MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH)`: the only memory `GetWriteWatch`
/// ([`crate::dirty::Dirty`]) can read. A mapped view (section) cannot be write-watched.
pub fn alloc_write_watch(len: u64) -> Result<u64, String> {
    use windows_sys::Win32::System::Memory::VirtualAlloc;
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    // SAFETY: a fresh private allocation.
    let p = unsafe { VirtualAlloc(std::ptr::null(), len as usize, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
    if p.is_null() { Err(last("VirtualAlloc(MEM_WRITE_WATCH)")) } else { Ok(p as u64) }
}

/// Frees an [`alloc_write_watch`] allocation.
pub fn free(addr: u64) {
    // SAFETY: the base of an allocation of ours.
    unsafe { VirtualFree(addr as *mut c_void, 0, MEM_RELEASE) };
}

/// Granule-wise releasable backing mapped into `views` identical windows of `n` granules.
pub struct Backing {
    views: Vec<u64>,
    n: u64,
    resident: Mutex<Vec<bool>>,
}

// SAFETY: plain addresses and a lock; the mappings are process-wide.
unsafe impl Send for Backing {}
unsafe impl Sync for Backing {}

fn map_granule(at: u64, section: HANDLE) -> Result<(), String> {
    // SAFETY: `at` is a granule-sized placeholder of ours.
    let v = unsafe {
        MapViewOfFile3(section, GetCurrentProcess(), at as *const c_void, 0, GRANULE as usize, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0)
    };
    if v.Value.is_null() { Err(last("MapViewOfFile3")) } else { Ok(()) }
}

fn unmap_granule(at: u64) -> Result<(), String> {
    // SAFETY: a view of ours; the placeholder is kept.
    let ok = unsafe { UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }, MEM_PRESERVE_PLACEHOLDER) };
    if ok == 0 { Err(last("UnmapViewOfFile2")) } else { Ok(()) }
}

/// A fresh zero-filled pagefile section of one granule. Its handle is closed by the caller once
/// every view is mapped: the views keep the section alive and the last unmap frees its pages.
fn new_section() -> Result<HANDLE, String> {
    // SAFETY: an anonymous pagefile-backed section.
    let h = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, GRANULE as u32, std::ptr::null()) };
    if h.is_null() { Err(last("CreateFileMappingW")) } else { Ok(h) }
}

impl Backing {
    /// `n` granules, mapped read-write and zero-filled in each of `views` windows.
    pub fn new(n: u64, views: usize) -> Result<Backing, String> {
        let mut b = Backing { views: Vec::new(), n, resident: Mutex::new(vec![false; n as usize]) };
        for _ in 0..views {
            // SAFETY: a fresh placeholder reservation (64 KiB aligned by the allocator).
            let base = unsafe {
                VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), (n * GRANULE) as usize, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0)
            } as u64;
            if base == 0 {
                return Err(last("VirtualAlloc2(placeholder)"));
            }
            b.views.push(base);
            for i in 0..n.saturating_sub(1) {
                // Split one granule off the front of the remaining placeholder.
                // SAFETY: splitting a placeholder of ours.
                if unsafe { VirtualFree((base + i * GRANULE) as *mut c_void, GRANULE as usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0 {
                    return Err(last("VirtualFree(split placeholder)"));
                }
            }
        }
        for g in 0..n {
            b.restore(g, false)?;
        }
        Ok(b)
    }

    pub fn view(&self, i: usize) -> u64 {
        self.views[i]
    }

    pub fn granules(&self) -> u64 {
        self.n
    }

    pub fn is_resident(&self, g: u64) -> bool {
        self.resident.lock()[g as usize]
    }

    pub fn resident_granules(&self) -> u64 {
        self.resident.lock().iter().filter(|r| **r).count() as u64
    }

    /// Gives granule `g`'s host pages back to the OS. Every view of it becomes an inaccessible
    /// reserved placeholder. Idempotent.
    pub fn release(&self, g: u64) -> Result<(), String> {
        let mut r = self.resident.lock();
        if !r[g as usize] {
            return Ok(());
        }
        for v in &self.views {
            unmap_granule(v + g * GRANULE)?;
        }
        r[g as usize] = false;
        Ok(())
    }

    /// Backs granule `g` again with fresh zeroed pages (read-write, in every view); the caller
    /// writes the bytes through the last view. `guard`: every view but the last (the host's side
    /// view) comes back `PAGE_NOACCESS`, so the title cannot read zeros between this call and its
    /// own `unprotect`. Idempotent (a resident granule is left alone, bytes and protection kept).
    pub fn restore(&self, g: u64, guard: bool) -> Result<(), String> {
        let mut r = self.resident.lock();
        if r[g as usize] {
            return Ok(());
        }
        let section = new_section()?;
        let mapped: Result<(), String> = self.views.iter().try_for_each(|v| map_granule(v + g * GRANULE, section));
        // SAFETY: our handle; the views keep the section alive.
        unsafe { CloseHandle(section) };
        if mapped.is_err() {
            for v in &self.views {
                let _ = unmap_granule(v + g * GRANULE); // a view that did not map fails: fine
            }
        }
        mapped?;
        r[g as usize] = true;
        if guard {
            let n = self.views.len().saturating_sub(1);
            let guarded: Vec<(u64, u64)> = self.views[..n].iter().map(|v| (v + g * GRANULE, GRANULE)).collect();
            protect_none(&guarded)?;
        }
        Ok(())
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        for g in 0..self.n {
            let _ = self.release(g);
        }
        for v in &self.views {
            for g in 0..self.n {
                // SAFETY: each granule is its own placeholder of ours.
                unsafe { VirtualFree((v + g * GRANULE) as *mut c_void, 0, MEM_RELEASE) };
            }
        }
    }
}
