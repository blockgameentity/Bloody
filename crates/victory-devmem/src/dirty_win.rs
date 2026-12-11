//! Windows CPU-write evidence: `GetWriteWatch` / `ResetWriteWatch`, the native and cheaper twin of
//! the Linux userfaultfd-wp + `PAGEMAP_SCAN` pair. No fault is taken and nothing is protected: the
//! kernel keeps a per-page written bit for memory allocated with `MEM_WRITE_WATCH`, and a scan
//! with `WRITE_WATCH_FLAG_RESET` reads and re-arms it in one call.
//!
//! Limit: only `VirtualAlloc(MEM_WRITE_WATCH)` memory (see `winmem::alloc_write_watch`) has the
//! bit. A mapped view of a section (what `XMemVirtualAlloc` aliases would be) has none, so
//! [`Dirty::arm`] fails there and [`Dirty::written`] counts the view in `failed` (the host then
//! promotes nothing from it, exactly as on a kernel without uffd-wp). The title's allocator
//! (victory-hle xmem) must allocate the canonical, single-view pages of a range it wants watched
//! with `MEM_WRITE_WATCH`; a range with several views cannot be seen through its aliases.

use std::collections::BTreeSet;

use windows_sys::Win32::System::Memory::{GetWriteWatch, ResetWriteWatch};

use crate::dirty::{PAGE, fold};

const WRITE_WATCH_FLAG_RESET: u32 = 1;

pub struct Dirty {
    buf: Vec<*mut core::ffi::c_void>,
    /// Ranges armed so far (a range new to `written` is armed, not scanned).
    armed: std::collections::BTreeSet<(u64, u64)>,
}

// SAFETY: the buffer holds scratch addresses only.
unsafe impl Send for Dirty {}

impl Dirty {
    /// Always available (no kernel feature to probe); per-range `arm` says if memory is watchable.
    pub fn new() -> Result<Dirty, String> {
        Ok(Dirty { buf: vec![std::ptr::null_mut(); 4096], armed: Default::default() })
    }

    /// Clears the written bits of `addr..addr+len` (rounded out to pages). `Err` = not write-watch memory.
    pub fn arm(&mut self, addr: u64, len: u64) -> Result<(), String> {
        let start = addr & !(PAGE - 1);
        let end = (addr + len).next_multiple_of(PAGE);
        // SAFETY: a range query; failure is a nonzero return.
        if unsafe { ResetWriteWatch(start as *const _, (end - start) as usize) } != 0 {
            return Err(format!("ResetWriteWatch {start:#x}+{:#x}: {}", end - start, std::io::Error::last_os_error()));
        }
        Ok(())
    }

    /// Written pages of `addr..addr+len` as `(start, end)` byte ranges (adjacent pages merged);
    /// they are re-armed by the same call.
    pub fn scan(&mut self, addr: u64, len: u64, mut each: impl FnMut(u64, u64)) -> Result<(), String> {
        let end = (addr + len).next_multiple_of(PAGE);
        let mut at = addr & !(PAGE - 1);
        let mut run: Option<(u64, u64)> = None;
        while at < end {
            let mut count = self.buf.len();
            let mut gran = 0u32;
            // SAFETY: `buf` holds `count` slots; the kernel fills at most that many.
            let r = unsafe { GetWriteWatch(WRITE_WATCH_FLAG_RESET, at as *const _, (end - at) as usize, self.buf.as_mut_ptr(), &mut count, &mut gran) };
            if r != 0 {
                return Err(format!("GetWriteWatch {at:#x}: {}", std::io::Error::last_os_error()));
            }
            for &p in &self.buf[..count] {
                let (s, e) = (p as u64, p as u64 + PAGE);
                match &mut run {
                    Some(r) if r.1 == s => r.1 = e,
                    _ => {
                        if let Some(r) = run.replace((s, e)) {
                            each(r.0, r.1);
                        }
                    }
                }
            }
            if count == self.buf.len() {
                at = self.buf[count - 1] as u64 + PAGE; // a full buffer: go on after the last page (those are reset)
            } else {
                break;
            }
        }
        if let Some(r) = run {
            each(r.0, r.1);
        }
        Ok(())
    }

    /// As the Linux `Dirty::written`: the canonical granules of `va..` written since the last call,
    /// seen through `views`; a view that cannot be watched is counted in `failed`.
    pub fn written(&mut self, va: u64, views: &[(u64, u64)]) -> (BTreeSet<u64>, usize) {
        let mut hits = Vec::new();
        let mut failed = 0;
        for (i, &(a, l)) in views.iter().enumerate() {
            // A range new to us is armed first (everything written before is not evidence), as the
            // Linux `arm` does: the first answer for it is empty.
            let r = if self.armed.contains(&(a, l)) {
                self.scan(a, l, |s, e| hits.push((i, s, e)))
            } else {
                self.arm(a, l).map(|()| {
                    self.armed.insert((a, l));
                })
            };
            if r.is_err() {
                self.armed.remove(&(a, l));
                failed += 1;
            }
        }
        (fold(va, views, hits), failed)
    }
}
