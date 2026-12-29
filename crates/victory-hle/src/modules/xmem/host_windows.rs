//! The Windows half of the page backing: what `memfd` and `mmap(MAP_FIXED)` are
//! on Linux, over a pagefile-backed section and placeholders.
//!
//! * **Backing** = one `CreateFileMappingW(INVALID_HANDLE_VALUE, SEC_COMMIT)` section
//!   per `XMemAllocatePhysicalPages` call (committed whole: `GetWriteWatch`-free,
//!   and a Vulkan host-pointer import of a view needs every page committed). Its
//!   `HANDLE` is the id the GPU side gets (`PhysRun::fd`, see [`Backing::id`]).
//! * **Showing pages** = a placeholder (`MEM_RESERVE_PLACEHOLDER`, made by
//!   `XMemVirtualAlloc` for the title's 64 KiB-page reservations) replaced by a view
//!   (`MapViewOfFile3` + `MEM_REPLACE_PLACEHOLDER`). The range is cut out of its
//!   placeholder first (`VirtualFree` + `MEM_PRESERVE_PLACEHOLDER`).
//! * **Unshowing** = `UnmapViewOfFile2` + `MEM_PRESERVE_PLACEHOLDER`: the range is a
//!   placeholder again. A view cannot be cut, so a map over part of a view unmaps
//!   all of it and shows the rest again ([`PIECES`] remembers what each view shows).
//! * Zero pages (a null entry of a map) = a private committed allocation that
//!   replaces the placeholder.
//!
//! Placeholders are never coalesced here (the kernel keeps one per cut); a range
//! that spans several is shown page by page.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
    MapViewOfFile3, PAGE_READWRITE, SEC_COMMIT, UnmapViewOfFile, UnmapViewOfFile2, VirtualAlloc2,
    VirtualFree,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::pages::{PAGE, PageSlice};

/// The physical pages of one `XMemAllocatePhysicalPages` call.
pub(super) struct Backing {
    handle: usize,
    pub(super) size: usize,
    /// A view of the whole section, kept: DirectStorage writes through it
    /// ([`Backing::write_at`]) whether or not the pages are shown anywhere.
    window: OnceLock<usize>,
}

impl Backing {
    /// A pagefile-backed section of `size` bytes.
    pub(super) fn create(size: usize) -> Option<Arc<Backing>> {
        // SAFETY: plain section creation.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                (size as u64 >> 32) as u32,
                size as u32,
                std::ptr::null(),
            )
        };
        if handle.is_null() {
            tracing::warn!(size, error = %std::io::Error::last_os_error(), "creating a physical-page section failed");
            return None;
        }
        Some(Arc::new(Backing {
            handle: handle as usize,
            size,
            window: OnceLock::new(),
        }))
    }

    /// What the GPU side is told the backing is (`PhysRun::fd`): the section's
    /// `HANDLE`. Handles are 32-bit significant on Windows, so it round-trips as
    /// `id as isize as HANDLE`. Valid while `PhysRun::keep` is held; the GPU side
    /// maps it privately (`MapViewOfFile3`) and does not close it.
    pub(super) fn id(&self) -> i32 {
        self.handle as i32
    }

    /// The section's handle.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(super) fn handle(&self) -> HANDLE {
        self.handle as HANDLE
    }

    fn window(&self) -> Option<*mut u8> {
        let base = *self.window.get_or_init(|| {
            // SAFETY: the whole of a section we own.
            unsafe { MapViewOfFile(self.handle as HANDLE, FILE_MAP_WRITE, 0, 0, self.size) }.Value
                as usize
        });
        (base != 0).then_some(base as *mut u8)
    }

    /// Writes `bytes` at byte `start` of the backing, whether or not it is
    /// shown anywhere: one view of the section, kept, instead of a map, commit
    /// and unmap per write under the process's address-space lock.
    pub(super) fn write_at(&self, start: usize, bytes: &[u8]) -> bool {
        let Some(end) = start.checked_add(bytes.len()).filter(|&e| e <= self.size) else {
            return false;
        };
        let Some(base) = self.window() else {
            return false;
        };
        let _ = end;
        // SAFETY: inside the kept view, which lives as long as `self`.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(start), bytes.len()) };
        true
    }
}

// SAFETY: a section handle and its view may be used from any thread.
unsafe impl Send for Backing {}
// SAFETY: as above.
unsafe impl Sync for Backing {}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Some(&base) = self.window.get()
            && base != 0
        {
            // SAFETY: our own view.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut c_void }) };
        }
        // SAFETY: our handle; views mapped from it keep the section alive.
        unsafe { CloseHandle(self.handle as HANDLE) };
    }
}

/// What a range this module made shows.
enum Kind {
    /// A view of a section from this byte offset (the `Arc` keeps the handle
    /// open for showing the rest again).
    View(Arc<Backing>, usize),
    /// A private committed allocation: zeros.
    Zero,
}

struct Piece {
    len: usize,
    kind: Kind,
}

/// Every view and zero allocation made here, by base.
static PIECES: Mutex<BTreeMap<usize, Piece>> = Mutex::new(BTreeMap::new());

fn split(base: usize, len: usize) {
    // SAFETY: acts only on a placeholder (fails harmlessly on anything else).
    unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) };
}

/// Maps a view over exactly the placeholder `[base, base + len)`.
fn try_view(base: usize, len: usize, backing: &Backing, offset: usize) -> bool {
    // SAFETY: acts only on a placeholder.
    let view = unsafe {
        MapViewOfFile3(
            backing.handle as HANDLE,
            GetCurrentProcess(),
            base as *const c_void,
            offset as u64,
            len,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    };
    view.Value as usize == base
}

fn try_zero(base: usize, len: usize) -> bool {
    // SAFETY: acts only on a placeholder.
    let at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base as *const c_void,
            len,
            MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    };
    at as usize == base
}

/// Returns every piece touching `[a, b)` to placeholders; what stuck out of
/// the range is returned to be shown again.
fn clear(pieces: &mut BTreeMap<usize, Piece>, a: usize, b: usize) -> Vec<(usize, usize, Kind)> {
    let first = pieces
        .range(..=a)
        .next_back()
        .filter(|(at, p)| **at + p.len > a)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(pieces.range(a + 1..b).map(|(at, _)| *at))
        .collect();
    let mut again = Vec::new();
    for at in hit {
        let Some(Piece { len, kind }) = pieces.remove(&at) else { continue };
        let end = at + len;
        match &kind {
            Kind::View(..) => {
                // SAFETY: a view we mapped; it becomes a placeholder again.
                unsafe {
                    UnmapViewOfFile2(
                        GetCurrentProcess(),
                        MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void },
                        MEM_PRESERVE_PLACEHOLDER,
                    )
                };
            }
            Kind::Zero => {
                // SAFETY: a private allocation that replaced a placeholder.
                unsafe { VirtualFree(at as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) };
            }
        }
        let piece = |from: usize, to: usize| match &kind {
            Kind::View(backing, offset) => (from, to - from, Kind::View(backing.clone(), offset + (from - at))),
            Kind::Zero => (from, to - from, Kind::Zero),
        };
        if at < a {
            again.push(piece(at, a));
        }
        if end > b {
            again.push(piece(b, end));
        }
    }
    again
}

/// Shows `[base, base + len)` as `kind`, in place of what is there; false when
/// the range is not placeholder space. Callers hold [`PIECES`].
fn put(pieces: &mut BTreeMap<usize, Piece>, base: usize, len: usize, kind: Kind) -> bool {
    let one = |at: usize, n: usize, kind: &Kind, from: usize| match kind {
        Kind::View(backing, offset) => try_view(at, n, backing, offset + (at - from)),
        Kind::Zero => try_zero(at, n),
    };
    // Whole range in one go: exactly one placeholder, or cut out of a bigger one.
    let whole = one(base, len, &kind, base) || {
        split(base, len);
        one(base, len, &kind, base)
    };
    if whole {
        pieces.insert(base, Piece { len, kind });
        return true;
    }
    // A range that spans several placeholders: page by page.
    let mut ok = true;
    for at in (base..base + len).step_by(PAGE) {
        let done = one(at, PAGE, &kind, base) || {
            split(at, PAGE);
            one(at, PAGE, &kind, base)
        };
        if done {
            let page_kind = match &kind {
                Kind::View(backing, offset) => Kind::View(backing.clone(), offset + (at - base)),
                Kind::Zero => Kind::Zero,
            };
            pieces.insert(at, Piece { len: PAGE, kind: page_kind });
        } else {
            ok = false;
        }
    }
    ok
}

fn replace(base: usize, len: usize, kind: Option<Kind>) -> bool {
    let mut pieces = PIECES.lock();
    let again = clear(&mut pieces, base, base + len);
    let ok = match kind {
        Some(kind) => put(&mut pieces, base, len, kind),
        None => true,
    };
    for (at, n, kind) in again {
        put(&mut pieces, at, n, kind);
    }
    ok
}

/// Shows `len` bytes of `backing` from `offset` at `addr`, in place of
/// whatever is there.
pub(super) fn map_shared(addr: usize, len: usize, backing: &Arc<Backing>, offset: usize) -> bool {
    replace(addr, len, Some(Kind::View(backing.clone(), offset)))
}

/// Fresh zero pages at `[addr, addr + len)`.
pub(super) fn map_zero(addr: usize, len: usize) -> bool {
    replace(addr, len, Some(Kind::Zero))
}

/// Windows has no cheap way to ask whether a placeholder range already shows these pages: the
/// caller maps as before.
pub(super) fn kernel_shows(_addr: usize, _len: usize, _backing: &Backing, _offset: usize) -> Option<bool> {
    None
}

/// No in-place zeroing on Windows.
pub(super) fn zero_in_place(_addr: usize, _len: usize) -> bool {
    false
}

/// `[addr, addr + len)` shows nothing and is not accessible, but stays
/// reserved (a placeholder).
pub(super) fn map_none(addr: usize, len: usize) {
    replace(addr, len, None);
}

/// Gives every piece in `[addr, addr + len)` back (the title released the
/// reservation): all placeholders, nothing shown again.
pub(super) fn release(addr: usize, len: usize) {
    let mut pieces = PIECES.lock();
    clear(&mut pieces, addr, addr + len);
}

/// What is shown at `addr`, for tests: `(base, len, section handle, offset)`.
#[cfg(test)]
#[allow(dead_code)]
pub(super) fn piece_at(addr: usize) -> Option<(usize, usize, Option<usize>, usize)> {
    let pieces = PIECES.lock();
    let (at, p) = pieces.range(..=addr).next_back().filter(|(at, p)| **at + p.len > addr)?;
    Some(match &p.kind {
        Kind::View(b, o) => (*at, p.len, Some(b.handle), *o),
        Kind::Zero => (*at, p.len, None, 0),
    })
}

/// A contiguous writable window onto pages. Here only a run of one backing
/// (the kept view of the section, no mapping at all); a scatter list is `None`
/// and the caller falls back to [`Backing::write_at`] per run.
pub(super) struct Window {
    ptr: *mut u8,
}

impl Window {
    pub(super) fn new(slices: &[PageSlice]) -> Option<Window> {
        let first = slices.first()?;
        if super::pages::run_len(slices) != slices.len() {
            return None;
        }
        let base = first.backing.window()?;
        let start = first.index * PAGE;
        (start + slices.len() * PAGE <= first.backing.size).then(|| Window {
            // SAFETY: inside the kept view of the section.
            ptr: unsafe { base.add(start) },
        })
    }

    pub(super) fn ptr(&self) -> *mut u8 {
        self.ptr
    }
}

/// Freed pages stay in their section until it goes (a view cannot be punched).
#[allow(dead_code)]
pub(super) fn punch(_backing: &Backing, _index: usize, _run: usize) {}
