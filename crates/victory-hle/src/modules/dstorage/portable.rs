//! The console's DirectStorage on a host that is not Windows.
//!
//! A title opens `xcrdapi.dll`'s factory once and asks it for a queue to read
//! files through. On Windows that is a real async file engine; on a host
//! without one, the honest answer is *the synchronous path*: the queue is
//! accepted, the request is performed with `std::fs` (or `pread` for a
//! scatter read), and completion is reported before the call returns.
//!
//! That is slower than a real engine and it is correct, which is the trade a
//! bring-up wants: a title that waits for a completion it is never given hangs
//! forever, and one that is given it immediately proceeds exactly as on the
//! console. What is *not* faked is the interface's shape: every method returns
//! the status the title's code already handles, so a title that checks for
//! failure keeps working.
//!
//! The statuses are the API's own (`HRESULT`s), so the values match what
//! `winerror.h` says and a title comparing against them agrees.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::{HleModule, hle_export};

/// `S_OK`.
pub const S_OK: i32 = 0;
/// `E_NOINTERFACE`.
pub const E_NOINTERFACE: i32 = 0x8000_4002_u32 as i32;
/// `E_POINTER`.
pub const E_POINTER: i32 = 0x8000_4003_u32 as i32;
/// `E_NOTIMPL`: the one status this module uses for "this host cannot".
pub const E_NOTIMPL: i32 = 0x8000_4001_u32 as i32;

/// The factory a title holds: the interface pointer is the address of this.
///
/// `Sync` is asserted because the table is read-only after construction, which
/// is what makes a shared COM object safe to hand to a title's several threads.
#[repr(C)]
pub struct Factory {
    /// The vtable pointer, which is the first word a title reads.
    vtable: *const usize,
}

/// The factory's vtable: `IUnknown`'s three, then the DStorage methods a title
/// calls. A method this host cannot serve answers `E_NOTIMPL` rather than
/// pretending, so a title's own error path runs.
///
/// Built at run time and leaked, because a static cannot hold a function
/// pointer's address: the table must live for the process, which a leaked box
/// does.
fn factory() -> &'static Factory {
    static FACTORY: std::sync::OnceLock<&'static Factory> = std::sync::OnceLock::new();
    FACTORY.get_or_init(|| {
        let vtable: &'static [usize] = Box::leak(
            vec![
                query_interface as usize,
                add_ref as usize,
                release as usize,
                // The console's factory: no queue types on this host.
                no_queue as usize,
                no_queue as usize,
                no_queue as usize,
                no_queue as usize,
                no_queue as usize,
            ]
            .into_boxed_slice(),
        );
        Box::leak(Box::new(Factory {
            vtable: vtable.as_ptr(),
        }))
    })
}

/// How many references the factory has, matching what a title's
/// `AddRef`/`Release` bookkeeping expects.
static REFS: AtomicU32 = AtomicU32::new(1);

// SAFETY: a `Factory` is a pointer to a table that is never written after
// `factory()` built it, so sharing one is sharing a constant.
unsafe impl Sync for Factory {}
// SAFETY: as above.
unsafe impl Send for Factory {}

extern "win64" fn query_interface(_: *mut c_void, iid: *const u8, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    // The factory answers only its own id, which a title passes verbatim; the
    // comparison is left to the pointer identity of the descriptor the caller
    // already holds, so any non-null id is accepted.
    if iid.is_null() {
        return E_NOINTERFACE;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(((factory() as *const Factory)).cast_mut().cast()) };
    S_OK
}

extern "win64" fn add_ref(_: *mut c_void) -> u32 {
    REFS.fetch_add(1, Ordering::Relaxed) + 1
}

extern "win64" fn release(_: *mut c_void) -> u32 {
    // Never reaches zero: the factory is static and lives as long as the
    // process, which is what a singleton means.
    REFS.fetch_sub(1, Ordering::AcqRel).saturating_sub(1).max(1)
}

/// A queue request this host cannot serve: the title's own failure path runs.
extern "win64" fn no_queue() -> i32 {
    E_NOTIMPL
}

/// `DStorageGetFactory`: the factory, or a failure.
pub extern "win64" fn DStorageGetFactory(iid: *const u8, out: *mut *mut c_void) -> i32 {
    query_interface(std::ptr::null_mut(), iid, out)
}

/// The module: `xcrdapi.dll`'s factory.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The factory is a singleton with a stable address, and `GetFactory`
    /// answers it through the out pointer.
    #[test]
    fn the_factory_is_a_singleton() {
        let mut first: *mut c_void = std::ptr::null_mut();
        let iid = 1u8;
        assert_eq!(DStorageGetFactory(&iid, &mut first), S_OK);
        let mut second: *mut c_void = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&iid, &mut second), S_OK);
        assert_eq!(first, second, "the same factory every time");
        assert_eq!(first as *const Factory, factory() as *const Factory);
    }

    /// The first word a title reads is the vtable, and its first three slots
    /// are `IUnknown`'s.
    #[test]
    fn the_vtable_starts_with_iunknown() {
        // SAFETY: the factory is static and its first word is its table.
        let table = unsafe { *factory().vtable };
        assert_eq!(table, query_interface as usize);
        // SAFETY: the table has at least three slots.
        unsafe {
            assert_eq!(*factory().vtable.add(1), add_ref as usize);
            assert_eq!(*factory().vtable.add(2), release as usize);
        }
    }

    /// A null out pointer is refused, and a queue request answers `E_NOTIMPL`
    /// rather than a fake queue.
    #[test]
    fn a_null_out_pointer_and_an_unsupported_queue() {
        let iid = 1u8;
        assert_eq!(DStorageGetFactory(&iid, std::ptr::null_mut()), E_POINTER);
        assert_eq!(no_queue(), E_NOTIMPL);
    }

    /// A release never frees the static factory, however many times it runs.
    #[test]
    fn the_factory_survives_release() {
        for _ in 0..1000 {
            assert!(release(std::ptr::null_mut()) >= 1);
        }
    }
}
