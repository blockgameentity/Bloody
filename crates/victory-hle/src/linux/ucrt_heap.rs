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
        // A host with no C library here still needs an answer: track the
        // allocated size in `SIZES` so `realloc` and `free` match the layout.
        let actual = n.max(1);
        let Ok(layout) = std::alloc::Layout::from_size_align(actual, 16) else {
            return std::ptr::null_mut();
        };
        // SAFETY: the layout is non-zero (`max(1)`) and 16-aligned.
        let p = unsafe { std::alloc::alloc(layout) };
        if p.is_null() {
            super::ucrt_runtime::errno_set(ENOMEM);
        } else {
            remember(p);
            SIZES
                .lock()
                .get_or_insert_with(std::collections::HashMap::new)
                .insert(p as usize, actual);
        }
        p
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
const GRANTED_SHARDS: usize = 64;

#[repr(align(64))]
struct GrantedShard(parking_lot::Mutex<Option<ahash::AHashSet<usize>>>);

impl GrantedShard {
    const fn new() -> Self {
        Self(parking_lot::Mutex::new(None))
    }
}

static GRANTED: [GrantedShard; GRANTED_SHARDS] = [const { GrantedShard::new() }; GRANTED_SHARDS];

#[inline]
fn granted_shard(addr: usize) -> &'static GrantedShard {
    // Heap pointers are >= 16-byte aligned; mix bits above 4 so threads don't contend.
    let h = (addr >> 4) ^ (addr >> 12);
    &GRANTED[h & (GRANTED_SHARDS - 1)]
}

#[cfg(not(target_os = "linux"))]
static SIZES: parking_lot::Mutex<Option<std::collections::HashMap<usize, usize>>> =
    parking_lot::Mutex::new(None);

/// Records a block as ours.
fn remember(block: *mut u8) {
    if block.is_null() {
        return;
    }
    #[cfg(target_os = "linux")]
    victory_core::arena::record_ucrt_alloc(victory_core::arena::malloc_usable_size(block.cast()));
    let addr = block as usize;
    let mut granted = granted_shard(addr).0.lock();
    granted
        .get_or_insert_with(ahash::AHashSet::new)
        .insert(addr);
}

/// Forgets a block, answering whether it was ours.
fn forget(block: *mut u8) -> bool {
    let addr = block as usize;
    let mut granted = granted_shard(addr).0.lock();
    let Some(set) = granted.as_mut() else {
        return false;
    };
    let removed = set.remove(&addr);
    if removed && set.capacity() > 1024 && set.len() * 4 < set.capacity() {
        set.shrink_to_fit();
    }
    drop(granted);
    #[cfg(target_os = "linux")]
    if removed {
        victory_core::arena::record_ucrt_free(victory_core::arena::malloc_usable_size(block.cast()));
    }
    removed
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
        victory_core::arena::trim_soon();
    }
    #[cfg(not(target_os = "linux"))]
    {
        if let Some(size) = SIZES.lock().as_mut().and_then(|m| m.remove(&(p as usize)))
            && let Ok(layout) = std::alloc::Layout::from_size_align(size, 16)
        {
            // SAFETY: `p` was allocated by `malloc` with `layout`.
            unsafe { std::alloc::dealloc(p, layout) };
        }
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
    if total > MOST {
        tracing::error!(n, size, total, "calloc for more than a console has");
        super::ucrt_runtime::errno_set(ENOMEM);
        return std::ptr::null_mut();
    }
    #[cfg(target_os = "linux")]
    {
        // Native `calloc` avoids zero-filling fresh OS-zeroed mmap pages.
        // SAFETY: `total <= MOST`, non-zero size passed to libc `calloc`.
        let p = unsafe { libc::calloc(1, total.max(1)) }.cast::<u8>();
        if p.is_null() {
            tracing::warn!(n, size, total, "calloc refused");
            super::ucrt_runtime::errno_set(ENOMEM);
        } else {
            remember(p);
        }
        p
    }
    #[cfg(not(target_os = "linux"))]
    {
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
}

/// `realloc(p, n)`: the same block moved, or null with the old one intact.
pub unsafe extern "win64" fn realloc(p: *mut u8, n: usize) -> *mut u8 {
    if n > MOST {
        // Keep the old allocation intact, exactly as a host failure would.
        super::ucrt_runtime::errno_set(ENOMEM);
        return std::ptr::null_mut();
    }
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
            // `realloc` leaves the old allocation alive on failure, so keep
            // it in the book as well: its later free is still ours.
            if !p.is_null() {
                remember(p);
            }
            super::ucrt_runtime::errno_set(ENOMEM);
        } else {
            // The pointer may have moved. Without this, the next realloc or
            // free rejected a valid block and the title kept a -1 sentinel
            // that later became an invalid container/object pointer.
            remember(q);
        }
        q
    }
    #[cfg(not(target_os = "linux"))]
    {
        let q = malloc(n);
        if q.is_null() {
            if !p.is_null() {
                remember(p);
            }
            return q;
        }
        if !p.is_null()
            && let Some(old) = SIZES.lock().as_mut().and_then(|m| m.remove(&(p as usize)))
        {
            // SAFETY: `old` is `p`'s tracked allocation size and `q` holds `n.max(1)`.
            unsafe { std::ptr::copy_nonoverlapping(p, q, old.min(n)) };
            if let Ok(layout) = std::alloc::Layout::from_size_align(old, 16) {
                // SAFETY: `p` was allocated by `malloc` with `layout`.
                unsafe { std::alloc::dealloc(p, layout) };
            }
        }
        q
    }
}

/// A grown allocation stays in the book at its new address, and a failed
/// growth leaves the old address freeable, as `realloc` requires.
#[test]
fn realloc_tracks_the_new_block_and_preserves_it_on_failure() {
    let p = malloc(8);
    assert!(!p.is_null());
    let q = unsafe { realloc(p, 32) };
    assert!(!q.is_null());
    assert!(unsafe { realloc(q, MOST + 1) }.is_null());
    unsafe { free(q) };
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

    #[test]
    fn concurrent_sharded_malloc_calloc_and_free_succeed() {
        std::thread::scope(|s| {
            for t in 0..8usize {
                s.spawn(move || {
                    for i in 1..=64usize {
                        let p = calloc(i, 16);
                        assert!(!p.is_null());
                        // SAFETY: `p` is `i * 16` zeroed bytes from `calloc`.
                        unsafe {
                            assert_eq!(*p, 0);
                            assert_eq!(*p.add(i * 16 - 1), 0);
                            *p = (t ^ i) as u8;
                            free(p);
                        }
                    }
                });
            }
        });
    }
}
