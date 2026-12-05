//! The COM plumbing a guest object needs: a GUID, a vtable, a reference
//! count, and the three `IUnknown` methods every interface starts with.
//!
//! A guest COM object is a pointer to a Rust boxed value whose **first field
//! is its vtable pointer**, because that is what title code does: it reads the
//! object's first word as the table, then calls the table's entry for the
//! method's slot. Every interface here starts with the same three slots —
//! `QueryInterface`, `AddRef`, `Release` — and a module's own methods follow.
//!
//! The shape is a trait, [`Com`], because that is what the modules need: an
//! interface declares the ids it answers (`IIDS`), the reference count it
//! keeps, and gets `AddRef`/`Release` for free. [`hand_out`] is where a
//! title's `QueryInterface`-by-`CoCreateInstance` meets that list, and a
//! reference count of zero frees the box *as the type it was made as*, which
//! is why the trait carries `drop_box`.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

/// `HRESULT`.
pub type HRESULT = i32;
/// `S_OK`.
pub const S_OK: HRESULT = 0;
/// `S_FALSE`.
pub const S_FALSE: HRESULT = 1;
/// `E_FAIL`.
pub const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
/// `E_NOINTERFACE`.
pub const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
/// `E_POINTER`.
pub const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
/// `E_INVALIDARG`.
pub const E_INVALIDARG: HRESULT = 0x8000_0057_u32 as i32;
/// `E_NOTIMPL`.
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
/// `E_OUTOFMEMORY`.
pub const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

/// `GUID`, as the title lays it out: three integer fields, then eight bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

/// Builds a [`Guid`] the way the Windows headers write one.
pub const fn guid(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Guid {
    Guid {
        data1,
        data2,
        data3,
        data4,
    }
}

/// A vtable of `N` slots, the first three being `IUnknown`'s.
#[repr(C)]
pub struct Vtbl<const N: usize>(pub [*const (); N]);

// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Vtbl<N> {}

/// What a guest COM object must provide to be handed to a title.
///
/// # Safety
/// The implementor's first field is `&'static Vtbl<N>` with `IUnknown`'s three
/// methods in its first three slots, and `drop_box` frees the same allocation
/// `hand_out` was given.
pub trait Com: 'static {
    /// The interface ids this object answers beyond `IUnknown`.
    const IIDS: &'static [Guid];

    /// This object's reference count.
    fn refs(&self) -> &AtomicU32;
}

/// The vtable a title reads out of an object.
///
/// # Safety
/// `object` is a live object this layer handed out.
pub fn this<T>(object: *mut T) -> &'static mut T {
    // SAFETY: the caller promises the object is live.
    unsafe { &mut *object }
}

/// Boxes `object` as a COM object.
///
/// The reference count starts at zero and the caller hands it out with
/// [`hand_out`], which takes the first reference — that is what makes the
/// free at zero exact.
pub fn new<T>(object: T) -> *mut T {
    Box::into_raw(Box::new(object))
}

/// `AddRef` for any [`Com`].
pub extern "win64" fn add_ref<T: Com>(this: *mut c_void) -> u32 {
    // SAFETY: the caller passes a live object of this type.
    unsafe { (*this.cast::<T>()).refs().fetch_add(1, Ordering::Relaxed) + 1 }
}

/// `Release` for any [`Com`]: frees the box when the count reaches zero.
pub extern "win64" fn release<T: Com>(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: the caller passes a live object of this type.
    let refs = unsafe { (*this.cast::<T>()).refs() };
    // The count goes down by one, unless it is already zero — which is a title
    // that released twice. That case keeps the count at zero instead of
    // wrapping to four billion (a leak) or freeing the box twice (a fault).
    let Ok(was) = refs.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
    else {
        return 0;
    };
    let left = was - 1;
    if left == 0 {
        // SAFETY: the last reference is gone, so the box is ours, and it was
        // made as a `T`.
        drop(unsafe { Box::from_raw(this.cast::<T>()) });
    }
    left
}

/// `QueryInterface` for any [`Com`]: answers `IUnknown` and the ids in
/// `T::IIDS`, and `E_NOINTERFACE` for anything else.
pub extern "win64" fn query_interface<T: Com>(
    this: *mut c_void,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let known = iid.is_null() || {
        // SAFETY: the title passes an id (null is tolerated, above).
        let iid = unsafe { &*iid };
        *iid == IUNKNOWN || T::IIDS.contains(iid)
    };
    if !known {
        // SAFETY: checked non-null.
        unsafe { out.write(std::ptr::null_mut()) };
        return E_NOINTERFACE;
    }
    // SAFETY: a live object of this type, and room for a pointer.
    unsafe {
        (*this.cast::<T>()).refs().fetch_add(1, Ordering::Relaxed);
        out.write(this);
    }
    S_OK
}

/// Builds a vtable with `IUnknown`'s three methods in the first three slots
/// and a module's own after them, in the order it lists them.
///
/// The macro exists because that order *is* the contract: a title calls the
/// slot its interface's header says, so the table has to be built in the
/// declaration order, not in whichever order a module happens to define them.
#[macro_export]
macro_rules! com_vtbl {
    ($ty:ty; $($method:ident),* $(,)?) => {
        $crate::linux::combase::Vtbl([
            $crate::linux::combase::query_interface::<$ty> as *const (),
            $crate::linux::combase::add_ref::<$ty> as *const (),
            $crate::linux::combase::release::<$ty> as *const (),
            $($method as *const ()),*
        ])
    };
}

/// The macro is exported at the crate root (a `#[macro_export]` cannot be
/// reached through a module path), and this re-export is what lets a sibling
/// write `combase::com_vtbl`.
pub use crate::com_vtbl;

/// `IUnknown`'s own id: the four bytes every COM object answers.
pub const IUNKNOWN: Guid = guid(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);

/// Answers `out` with `object` and one reference, checking `iid` against the
/// ids it declares.
///
/// # Safety
/// `object` is a live object from [`new`], `iid` is the title's own (null is
/// tolerated) and `out` is room for a pointer.
pub fn hand_out<T: Com>(object: *mut T, iid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: forwarded to the method's own implementation, which the caller
    // guarantees is the object's.
    unsafe { query_interface::<T>(object.cast(), iid, out) }
}

/// Writes `value` through `out` when `out` is not null.
///
/// # Safety
/// `out` is null or room for a `T`.
pub fn put<T>(out: *mut T, value: T) -> bool {
    if out.is_null() {
        return false;
    }
    // SAFETY: checked non-null, and the caller passes room for a `T`.
    unsafe { out.write(value) };
    true
}

/// Releases an object the way a test or an early bring-up does: through the
/// interface pointer rather than the type.
///
/// # Safety
/// `this` is a live object from [`new`] whose table's third slot is
/// [`release`]. This calls that slot, which is why it takes anything.
pub fn release_unknown(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    // SAFETY: the first word is the object's table, and the third slot is
    // `Release` — the contract of `Com`.
    unsafe {
        let table = *this.cast::<*const usize>();
        let release: extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute(*table.add(2));
        release(this);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A trivial interface with one method, to check the layout a title reads.
    #[repr(C)]
    struct Counter {
        vtbl: &'static Vtbl<4>,
        refs: AtomicU32,
        value: AtomicU32,
    }

    impl Com for Counter {
        const IIDS: &'static [Guid] = &[guid(7, 0, 0, [0; 8])];
        fn refs(&self) -> &AtomicU32 {
            &self.refs
        }
    }

    extern "win64" fn bump(this: *mut c_void) -> HRESULT {
        // SAFETY: the caller passes a live counter.
        unsafe {
            (*this.cast::<Counter>())
                .value
                .fetch_add(1, Ordering::Relaxed)
        };
        S_OK
    }

    static COUNTER: Vtbl<4> = Vtbl([
        query_interface::<Counter> as *const (),
        add_ref::<Counter> as *const (),
        release::<Counter> as *const (),
        bump as *const (),
    ]);

    fn counter() -> *mut Counter {
        new(Counter {
            vtbl: &COUNTER,
            refs: AtomicU32::new(0),
            value: AtomicU32::new(0),
        })
    }

    /// The object's first word is its table, and the third slot is `Release`.
    #[test]
    fn the_first_word_is_the_table_and_slot_two_is_release() {
        let object = counter();
        // SAFETY: a live object this test made.
        let first = unsafe { *(object.cast::<*const ()>()) };
        assert_eq!(first, &COUNTER as *const Vtbl<4> as *const ());
        // SAFETY: its only reference is this one.
        unsafe { release_unknown(object.cast()) };
    }

    /// Handing out takes one reference, `IUnknown` is always answered, a
    /// wrong id is refused with a null and no reference, and `Release` at zero
    /// frees the box.
    #[test]
    fn a_handed_out_object_counts_and_checks_its_ids() {
        let object = counter();
        let mut out: *mut c_void = std::ptr::null_mut();
        let mine = guid(7, 0, 0, [0; 8]);
        assert_eq!(hand_out(object, &mine, &mut out), S_OK);
        assert_eq!(out, object.cast());
        // SAFETY: handed out just above.
        assert_eq!(unsafe { (*object).refs.load(Ordering::Relaxed) }, 1);

        let mut unknown: *mut c_void = std::ptr::null_mut();
        assert_eq!(hand_out(object, &IUNKNOWN, &mut unknown), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { (*object).refs.load(Ordering::Relaxed) }, 2);

        let mut stranger: *mut c_void = 1 as *mut c_void;
        let other = guid(8, 0, 0, [0; 8]);
        assert_eq!(hand_out(object, &other, &mut stranger), E_NOINTERFACE);
        assert!(stranger.is_null(), "a refused id writes a null");
        // SAFETY: as above.
        assert_eq!(unsafe { (*object).refs.load(Ordering::Relaxed) }, 2);

        // SAFETY: the two interface pointers handed out above.
        assert_eq!(unsafe { release::<Counter>(out) }, 1);
        // SAFETY: as above; this is the last one.
        assert_eq!(unsafe { release::<Counter>(unknown) }, 0);
    }

    /// A null out pointer is refused rather than written, and a null release
    /// is nothing.
    #[test]
    fn nulls_are_refused() {
        let object = counter();
        assert_eq!(
            hand_out(object, std::ptr::null(), std::ptr::null_mut()),
            E_POINTER
        );
        // SAFETY: the object was never handed out; this is its only reference.
        unsafe { release_unknown(object.cast()) };
        assert_eq!(release::<Counter>(std::ptr::null_mut()), 0);
        // SAFETY: null is what the function checks.
        unsafe { release_unknown(std::ptr::null_mut()) };
    }

    /// The ids a title passes compare by value, which is what `IIDS` relies
    /// on, and the two structures are their Windows sizes.
    #[test]
    fn guids_compare_by_value() {
        assert_eq!(guid(1, 2, 3, [4; 8]), guid(1, 2, 3, [4; 8]));
        assert_ne!(guid(1, 2, 3, [4; 8]), guid(1, 2, 3, [5; 8]));
        assert_eq!(std::mem::size_of::<Guid>(), 16);
        assert_eq!(std::mem::size_of::<Vtbl<4>>(), 32);
    }
}
