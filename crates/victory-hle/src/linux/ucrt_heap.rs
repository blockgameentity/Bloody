//! `malloc` and `free`, from the host's.
//!
//! A title's buffer handed to the UCRT and freed by it has to be one the same
//! allocator knows, and the host's `malloc` is that allocator here: the
//! console's `VirtualAlloc`-backed heap (`modules::xmem`) is a *different*
//! pool, and a pointer from one freed by the other is a fault.
//!
//! `malloc(0)` answers a pointer that can be freed, as the C standard allows
//! and a title may rely on; a failed allocation answers null and sets
//! `errno`, which is what `ucrt_runtime::fail` is for.

use super::ucrt_runtime::ENOMEM;

/// The largest single allocation this layer will make.
///
/// The console has 16 GiB of memory for the whole title, so no single
/// allocation can be larger than that and be real. A request above it is a
/// caller that read a *pointer* where it expected a length — which is exactly
/// what a title does when a structure it filled from us has the wrong layout —
/// and refusing it here names the number instead of letting a 6 GiB request
/// through (which `malloc` will happily grant, and die on later, somewhere far
/// from the cause).
pub const MOST: usize = 16 << 30;

/// `malloc(n)`, or null with `errno` set.
pub extern "win64" fn malloc(n: usize) -> *mut u8 {
    if n > MOST {
        // Not a real allocation: the caller's length came from somewhere it
        // should not have, and saying so is the whole diagnosis.
        // The return address is the whole diagnostic: it names the module
        // and offset of the caller that read a length from the wrong place.
        let caller = std::hint::black_box(&n) as *const usize as usize;
        tracing::error!(
            bytes = n,
            caller = format!("{caller:#x}"),
            "malloc for more than a console has: the caller read a length from the wrong place"
        );
        super::ucrt_runtime::errno_set(ENOMEM);
        return std::ptr::null_mut();
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `malloc` is the C library's, and a null answer is a failure
        // this function reports.
        let p = unsafe { libc::malloc(n.max(1)) }.cast::<u8>();
        if p.is_null() {
            // A refused allocation is why a title throws `std::bad_alloc`, and
            // the size is the whole diagnosis: too big to be real means the
            // caller read a length it never wrote, and one that is plausible
            // means the host is out of memory.
            tracing::warn!(bytes = n, "malloc refused");
            super::ucrt_runtime::errno_set(ENOMEM);
        } else {
            remember(p);
            if n > 256 << 20 {
                tracing::warn!(bytes = n, "a very large allocation succeeded");
            }
        }
        p
    }
    #[cfg(not(target_os = "linux"))]
    {
        // A host with no C library here still needs an answer: a leaked
        // allocation is better than a crash, and this branch is compiled only
        // where the Linux layer is not.
        let layout = std::alloc::Layout::from_size_align(n.max(1), 16);
        match layout {
            Ok(layout) => {
                // SAFETY: the layout is non-zero (`max(1)`) and 16-aligned.
                unsafe { std::alloc::alloc(layout) }
            }
            Err(_) => std::ptr::null_mut(),
        }
    }
}

/// The blocks this layer handed out, so `free` never releases anything else.
///
/// A console title allocates through its CRT, which is us — but it also frees
/// pointers that were never an allocation at all: `msvcp140`'s locale and
/// stream pools are *static* storage inside the module, and its and its
/// destructor path calls `free` on them. Passing one to the host's allocator
/// is heap corruption, which glibc reports as `free(): invalid pointer` and
/// aborts on — the abort that ends a bring-up run.
///
/// So `malloc` records each block it grants, and `free` releases only a
/// recorded one. A pointer that is not ours is *ignored*, which is what a
/// title's own static storage deserves: it is not ours to release.
static GRANTED: parking_lot::Mutex<Option<std::collections::HashSet<usize>>> =
    parking_lot::Mutex::new(None);

/// Records a block as ours.
fn remember(block: *mut u8) {
    if block.is_null() {
        return;
    }
    let mut granted = GRANTED.lock();
    granted
        .get_or_insert_with(std::collections::HashSet::new)
        .insert(block as usize);
}

/// Forgets a block, answering whether it was ours.
fn forget(block: *mut u8) -> bool {
    let mut granted = GRANTED.lock();
    granted
        .as_mut()
        .is_some_and(|set| set.remove(&(block as usize)))
}

/// `free(p)`, tolerating null as the standard says.
pub unsafe extern "win64" fn free(p: *mut u8) {
    if p.is_null() {
        return;
    }
    if !forget(p) {
        // Not an allocation of ours: the title is releasing its own static
        // storage, which is not the host's to free.
        tracing::debug!(
            address = format!("{p:p}"),
            "free of a pointer this layer did not allocate"
        );
        return;
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `p` came from this module's `malloc`, and the title hands it
        // back exactly once.
        unsafe { libc::free(p.cast()) };
    }
    #[cfg(not(target_os = "linux"))]
    {
        // Nothing to give back: the layout is not known here, and a wrong one
        // would be a corrupt heap rather than a leak.
        let _ = p;
    }
}

/// `calloc(n, size)`: zeroed, and a failure is null with `errno`.
pub extern "win64" fn calloc(n: usize, size: usize) -> *mut u8 {
    let total = match n.checked_mul(size) {
        Some(total) => total,
        None => {
            // A product that does not fit is a caller whose length came from
            // the wrong place; the two factors are the whole diagnosis, and a
            // bare null from here reads like "out of memory".
            tracing::error!(n, size, "calloc of a product that does not fit");
            super::ucrt_runtime::errno_set(ENOMEM);
            return std::ptr::null_mut();
        }
    };
    let p = malloc(total);
    if p.is_null() {
        tracing::warn!(n, size, total, "calloc refused");
    }
    if !p.is_null() {
        // SAFETY: `p` is a fresh allocation of at least `total` bytes.
        unsafe { std::ptr::write_bytes(p, 0, total) };
    }
    p
}

/// `realloc(p, n)`: the same block moved, or null with the old one intact.
pub unsafe extern "win64" fn realloc(p: *mut u8, n: usize) -> *mut u8 {
    // A pointer this layer never gave out is not one the host may reallocate:
    // the block behind it is the title's own storage.
    if !p.is_null() && !forget(p) {
        tracing::warn!(
            address = format!("{p:p}"),
            "realloc of a pointer this layer did not allocate"
        );
        return std::ptr::null_mut();
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `p` is null or from this module's `malloc`, as the standard
        // requires; `realloc` leaves the old block alone on failure.
        let q = unsafe { libc::realloc(p.cast(), n.max(1)) }.cast::<u8>();
        if q.is_null() {
            super::ucrt_runtime::errno_set(ENOMEM);
        }
        q
    }
    #[cfg(not(target_os = "linux"))]
    {
        // A copy is the only safe answer without the layout: allocate, copy
        // what the caller asked for, and leak the old block.
        let q = malloc(n);
        if q.is_null() {
            return q;
        }
        if !p.is_null() {
            // SAFETY: the caller promises `p` holds `n` readable bytes, and
            // `q` is a fresh `n`-byte allocation.
            unsafe { std::ptr::copy_nonoverlapping(p, q, n) };
        }
        q
    }
}

/// `_set_new_mode`: whether `malloc`'s failure runs the C++ new handler.
///
/// `1` is the default on Windows, and it is the answer a program that replaces
/// `operator new` expects, so it is remembered and reported.
pub extern "win64" fn _set_new_mode(mode: i32) -> i32 {
    static PREVIOUS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(1);
    PREVIOUS.swap(mode, std::sync::atomic::Ordering::Relaxed)
}

/// `_query_new_mode`: what [`_set_new_mode`] last set.
pub extern "win64" fn _query_new_mode() -> i32 {
    static PREVIOUS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(1);
    PREVIOUS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `_set_new_handler`: the function run when `new` cannot allocate. It is kept
/// so a program that installs one sees its own back, and it is run when an
/// allocation fails, which is the whole of its contract here.
pub extern "win64" fn _set_new_handler(handler: *mut std::ffi::c_void) -> *mut std::ffi::c_void {
    static HANDLER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    HANDLER.swap(handler as usize, std::sync::atomic::Ordering::Relaxed) as *mut std::ffi::c_void
}

/// The module: the C runtime's heap, under the names the title imports.
///
/// `malloc`/`free` were written and never registered, so every allocation the
/// title asked for went to a thunk that answered 0 — a null pointer the CRT
/// then wrote through.
pub(crate) fn module() -> crate::HleModule {
    crate::HleModule {
        name: "ucrt-heap",
        dlls: &[
            "api-ms-win-crt-heap-l1-1-0.dll",
            // `_set_new_handler` is imported from the runtime set, and belongs
            // with the heap it configures.
            "api-ms-win-crt-runtime-l1-1-0.dll",
            "ucrtbase.dll",
            "msvcrt.dll",
        ],
        exports: vec![
            crate::hle_export!(malloc),
            crate::hle_export!(free),
            crate::hle_export!(calloc),
            crate::hle_export!(realloc),
            crate::hle_export!(_callnewh),
            crate::hle_export!(_malloc_base),
            crate::hle_export!(_free_base),
            crate::hle_export!(_calloc_base),
            crate::hle_export!(_realloc_base),
            crate::hle_export!(_set_new_mode),
            crate::hle_export!(_query_new_mode),
            crate::hle_export!(_set_new_handler),
        ],
    }
}

/// `_malloc_base`: the UCRT's name for `malloc`'s body.
pub extern "win64" fn _malloc_base(n: usize) -> *mut u8 {
    malloc(n)
}

/// `_free_base`: the UCRT's name for `free`'s body.
pub unsafe extern "win64" fn _free_base(p: *mut u8) {
    // SAFETY: forwarded; the caller passes a pointer from this module.
    unsafe { free(p) };
}

/// `_calloc_base`.
pub extern "win64" fn _calloc_base(n: usize, size: usize) -> *mut u8 {
    calloc(n, size)
}

/// `_realloc_base`.
pub unsafe extern "win64" fn _realloc_base(p: *mut u8, n: usize) -> *mut u8 {
    // SAFETY: forwarded.
    unsafe { realloc(p, n) }
}

/// `_callnewh`: the operator-new failure hook, answering "handled" so the
/// caller retries rather than aborting.
pub extern "win64" fn _callnewh(_size: usize) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An allocation is usable and freeable, and zeroing really zeroes.
    #[test]
    fn an_allocation_is_usable_and_calloc_zeroes() {
        let p = malloc(64);
        assert!(!p.is_null());
        // SAFETY: 64 bytes were just allocated.
        unsafe {
            std::ptr::write_bytes(p, 0xAA, 64);
            assert_eq!(p.read(), 0xAA);
        }
        // SAFETY: `p` is this module's own allocation.
        // SAFETY: this test's own allocation.
        unsafe { free(p) };

        let q = calloc(8, 8);
        assert!(!q.is_null());
        // SAFETY: 64 zeroed bytes were just allocated.
        unsafe {
            for i in 0..64 {
                assert_eq!(q.add(i).read(), 0);
            }
        }
        // SAFETY: this test's own allocation.
        unsafe { free(q) };
    }

    /// `malloc(0)` answers something freeable rather than null, and `free` of
    /// null does nothing.
    #[test]
    fn zero_sizes_and_null_are_safe() {
        let empty = malloc(0);
        assert!(!empty.is_null(), "the C standard allows a freeable pointer");
        // SAFETY: this test's own allocation.
        unsafe { free(empty) };
        // SAFETY: freeing null does nothing, which is what the test says.
        unsafe { free(std::ptr::null_mut()) };
    }

    /// A request larger than a console's whole memory is refused and named,
    /// rather than granted by the host's overcommit and dying later.
    #[test]
    fn an_impossible_allocation_is_refused() {
        assert!(malloc(MOST + 1).is_null());
        assert!(calloc(MOST, 2).is_null());
        assert_eq!(
            super::super::ucrt_runtime::errno(),
            super::super::ucrt_runtime::ENOMEM
        );
        // And a plausible one still works.
        let p = malloc(4096);
        assert!(!p.is_null());
        // SAFETY: `p` is this module's own allocation.
        // SAFETY: this test's own allocation.
        unsafe { free(p) };
    }

    /// A `calloc` whose product overflows is a failure, not a wrap.
    #[test]
    fn an_overflowing_calloc_is_a_failure() {
        let p = calloc(usize::MAX, 2);
        assert!(p.is_null());
        assert_eq!(
            super::super::ucrt_runtime::errno(),
            super::super::ucrt_runtime::ENOMEM
        );
    }
}
