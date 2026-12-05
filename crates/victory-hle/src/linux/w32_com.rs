//! COM, the GUIDs, and the crypto randomness a title asks for at start-up.
//!
//! There is no COM apartment here and no server to activate: `CoInitializeEx`
//! succeeds (the thread is initialised, which is all a caller checks), and
//! `CoCreateInstance` answers `REGDB_E_CLASSNOTREG` — the honest answer for a
//! class this host does not have — which every caller handles by falling back.
//! `CoTaskMemAlloc`/`CoTaskMemFree` are the system heap, because that is what
//! they are, and a title's `CoTaskMemFree` on our `CoTaskMemAlloc` has to work.
//!
//! `BCryptGenRandom` is the host's `/dev/urandom`, which is what the API is: a
//! cryptographically strong random fill, and a title's saves and session ids
//! are built on it. `CertOpenSystemStoreW` opens nothing, because this host
//! has no system certificate store — its TLS trust is the files under
//! `/etc/ssl`, and a title asking for the store is asking for a Windows
//! concept.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use victory_loader::linux::teb;

use crate::linux::combase::{Guid, guid};
use crate::{HleModule, hle_export};

/// `S_OK`.
const S_OK: i32 = 0;
/// `S_FALSE`.
const S_FALSE: i32 = 1;
/// `E_NOINTERFACE`.
const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
/// `REGDB_E_CLASSNOTREG`.
const REGDB_E_CLASSNOTREG: i32 = 0x8004_0154u32 as i32;
/// `E_INVALIDARG`.
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
/// `E_POINTER`.
const E_POINTER: i32 = 0x8000_4003u32 as i32;
/// `COINIT_APARTMENTTHREADED` and `COINIT_MULTITHREADED`.
const COINIT_APARTMENTTHREADED: u32 = 2;
const COINIT_MULTITHREADED: u32 = 0;
/// `RPC_E_CHANGED_MODE`: the apartment was already different.
const RPC_E_CHANGED_MODE: i32 = 0x8001_0106u32 as i32;
/// `CO_E_NOTINITIALIZED`.
const CO_E_NOTINITIALIZED: i32 = 0x8004_01F0u32 as i32;

/// The apartment this thread joined, if any.
static APARTMENT: parking_lot::Mutex<Vec<(u32, u32)>> = parking_lot::Mutex::new(Vec::new());

fn this_thread() -> u32 {
    // SAFETY: this thread's own identity, which the host always has.
    unsafe { libc::pthread_self() as usize as u32 }
}

/// `CoInitializeEx`: the thread joins an apartment.
pub extern "win64" fn CoInitializeEx(_reserved: *mut c_void, model: u32) -> i32 {
    let model = model
        & !(0x4 | 0x8 | 0x10 | 0x20) // COINIT_DISABLE_OLE1DDE, SPEED_OVER_MEMORY, ...
        & 0xFF;
    let model = match model {
        COINIT_APARTMENTTHREADED => COINIT_APARTMENTTHREADED,
        COINIT_MULTITHREADED => COINIT_MULTITHREADED,
        // An unknown model is the free-threaded one, which is the default.
        _ => COINIT_MULTITHREADED,
    };
    let mut apartments = APARTMENT.lock();
    match apartments
        .iter()
        .find(|(thread, ..)| *thread == this_thread())
    {
        Some((_, joined)) if *joined == model => S_FALSE,
        Some(..) => RPC_E_CHANGED_MODE,
        None => {
            apartments.push((this_thread(), model));
            S_OK
        }
    }
}

/// `CoUninitialize`: the thread leaves, if it joined.
pub extern "win64" fn CoUninitialize() {
    let me = this_thread();
    APARTMENT.lock().retain(|(thread, ..)| *thread != me);
}

/// `CoCreateInstance`: there is no class table, so no class is registered.
pub unsafe extern "win64" fn CoCreateInstance(
    class: *const Guid,
    _outer: *mut c_void,
    _context: u32,
    interface: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    // The classes this host serves: the audio endpoint enumerator (the title's
    // own audio engine creates one at start-up).
    // SAFETY: the caller passes a class id.
    if !class.is_null()
        && let Some(answer) = crate::linux::wasapi::create(unsafe { &*class }, interface, out)
    {
        return answer;
    }
    if !out.is_null() {
        // SAFETY: the caller passes room for the interface pointer.
        unsafe { out.write_unaligned(std::ptr::null_mut()) };
    }
    REGDB_E_CLASSNOTREG
}

/// `CoTaskMemAlloc`: the system heap, which is what the COM allocator is.
pub extern "win64" fn CoTaskMemAlloc(size: usize) -> *mut c_void {
    if size == 0 {
        // A zero-size allocation still has to be freeable, as the API says.
        // SAFETY: `malloc(1)` is the smallest allocation that can be freed.
        return unsafe { libc::malloc(1) };
    }
    // SAFETY: the system allocator, and `size` bytes.
    unsafe { libc::malloc(size) }
}

/// `CoTaskMemFree`: the same heap.
pub unsafe extern "win64" fn CoTaskMemFree(memory: *mut c_void) {
    if !memory.is_null() {
        // SAFETY: a block from `CoTaskMemAlloc`, freed once.
        unsafe { libc::free(memory) };
    }
}

/// `CoTaskMemRealloc`.
pub unsafe extern "win64" fn CoTaskMemRealloc(memory: *mut c_void, size: usize) -> *mut c_void {
    // SAFETY: a block from `CoTaskMemAlloc`, or null.
    unsafe { libc::realloc(memory, size) }
}

/// `StringFromGUID2`: the brace form, `{XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX}`.
pub unsafe extern "win64" fn StringFromGUID2(id: *const Guid, out: *mut u16, count: i32) -> i32 {
    if id.is_null() || out.is_null() || count < 39 {
        return 0;
    }
    // SAFETY: the caller's own GUID.
    let at = unsafe { id.read_unaligned() };
    let text = format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        at.data1,
        at.data2,
        at.data3,
        at.data4[0],
        at.data4[1],
        at.data4[2],
        at.data4[3],
        at.data4[4],
        at.data4[5],
        at.data4[6],
        at.data4[7]
    );
    let units: Vec<u16> = text.encode_utf16().chain([0]).collect();
    for (index, unit) in units.iter().enumerate() {
        // SAFETY: the caller offers at least 39 units, checked above.
        unsafe { out.add(index).write_unaligned(*unit) };
    }
    39
}

/// `CoCreateGuid`: a version-4 GUID from the host's random source.
pub unsafe extern "win64" fn CoCreateGuid(out: *mut Guid) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let mut bytes = [0u8; 16];
    // SAFETY: `/dev/urandom`, read once.
    let filled = unsafe {
        let fd = libc::open(c"/dev/urandom".as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC);
        if fd < 0 {
            false
        } else {
            let got = libc::read(fd, bytes.as_mut_ptr().cast(), bytes.len());
            libc::close(fd);
            got == bytes.len() as isize
        }
    };
    if !filled {
        // Nothing secure to hand out: say so rather than inventing one.
        return 0x8000_4005u32 as i32; // E_FAIL
    }
    // Version 4, variant 1, as RFC 4122 lays them in.
    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    let made = guid(
        u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u16::from_be_bytes([bytes[4], bytes[5]]),
        u16::from_be_bytes([bytes[6], bytes[7]]),
        [
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ],
    );
    // SAFETY: the caller passes room for a GUID, checked above.
    unsafe { out.write_unaligned(made) };
    S_OK
}

/// `CoIsEqualGUID`/`IsEqualGUID`: pointer-or-value equality, as a title uses it.
pub unsafe extern "win64" fn IsEqualGUID(first: *const Guid, second: *const Guid) -> i32 {
    if first.is_null() || second.is_null() {
        return 0;
    }
    // SAFETY: the caller's own GUIDs.
    let equal = unsafe { first.read_unaligned() == second.read_unaligned() };
    i32::from(equal)
}

/// `PropVariantClear`: a `PROPVARIANT`'s heap payload, freed and zeroed.
///
/// The type word is the first two bytes: `VT_EMPTY`, `VT_BSTR` (a `CoTaskMemAlloc`'d
/// wide string) and `VT_UNKNOWN`/`VT_DISPATCH` (an interface to release) are the
/// shapes a title's own structures hold, and each is released its own way.
pub unsafe extern "win64" fn PropVariantClear(variant: *mut c_void) -> i32 {
    if variant.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the caller's own PROPVARIANT; the type word is its first two
    // bytes and the payload starts at offset 8.
    let (kind, payload) = unsafe {
        (
            *variant.cast::<u16>(),
            variant.cast::<usize>().add(1).read_unaligned(),
        )
    };
    match kind {
        // VT_BSTR: a wide string from the COM allocator.
        8 => {
            if payload != 0 {
                // SAFETY: a `CoTaskMemAlloc` block, freed once.
                unsafe { libc::free(payload as *mut c_void) };
            }
        }
        // VT_UNKNOWN (13) and VT_DISPATCH (9): an interface pointer.
        13 | 9 => {
            if payload != 0 {
                // SAFETY: the object's own `Release`, its third vtable slot.
                unsafe { crate::linux::combase::release_unknown(payload as *mut c_void) };
            }
        }
        _ => {}
    }
    // The variant is empty afterwards, which is what the API promises.
    // SAFETY: the caller's own structure, cleared in place.
    unsafe { std::ptr::write_bytes(variant.cast::<u8>(), 0, 24) };
    S_OK
}

/// `BCryptGenRandom`: the host's cryptographically strong random source.
pub unsafe extern "win64" fn BCryptGenRandom(
    _algorithm: *mut c_void,
    buffer: *mut u8,
    size: u32,
    _flags: u32,
) -> i32 {
    if buffer.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: `/dev/urandom` and the caller's buffer of `size` bytes.
    let filled = unsafe {
        let fd = libc::open(c"/dev/urandom".as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC);
        if fd < 0 {
            false
        } else {
            let got = libc::read(fd, buffer.cast(), size as usize);
            libc::close(fd);
            got == size as isize
        }
    };
    if filled { S_OK } else { 0x8000_4005u32 as i32 }
}

/// `BCryptOpenAlgorithmProvider`: there is no CNG, so no provider.
pub unsafe extern "win64" fn BCryptOpenAlgorithmProvider(
    out: *mut *mut c_void,
    algorithm: *const u16,
    _implementation: *const u16,
    _flags: u32,
) -> i32 {
    if !algorithm.is_null() {
        // SAFETY: the title passes a NUL-terminated wide string.
        let name = unsafe {
            let len = (0..64)
                .take_while(|&i| algorithm.add(i).read_unaligned() != 0)
                .count();
            String::from_utf16_lossy(std::slice::from_raw_parts(algorithm, len))
        };
        // The one provider there is: `BCryptGenRandom` ignores its handle
        // and reads the host's source (`VICTORY_BCRYPT_RNG=0` refuses it).
        if name == "RNG" && std::env::var_os("VICTORY_BCRYPT_RNG").is_none_or(|v| v != "0") {
            if !out.is_null() {
                // SAFETY: the caller passes room for the handle.
                unsafe { out.write_unaligned(0x524e_4700 as *mut c_void) };
            }
            return 0;
        }
        tracing::info!(%name, "BCryptOpenAlgorithmProvider: refused, no CNG");
    }
    if !out.is_null() {
        // SAFETY: the caller passes room for the handle.
        unsafe { out.write_unaligned(std::ptr::null_mut()) };
    }
    0xC000_0010u32 as i32 // STATUS_NOT_IMPLEMENTED
}

/// `BCryptCloseAlgorithmProvider`.
pub extern "win64" fn BCryptCloseAlgorithmProvider(_provider: *mut c_void, _flags: u32) -> i32 {
    S_OK
}

/// `CertOpenSystemStoreW`: this host's trust is `/etc/ssl`, not a store.
pub extern "win64" fn CertOpenSystemStoreW(_provider: usize, _name: *const u16) -> *mut c_void {
    std::ptr::null_mut()
}

/// `CertCloseStore`.
pub extern "win64" fn CertCloseStore(_store: *mut c_void, _flags: u32) -> i32 {
    1
}

/// `CertFindChainInStore`: nothing to find in no store.
pub extern "win64" fn CertFindChainInStore(
    _store: *mut c_void,
    _kind: u32,
    _flags: u32,
    _search: u32,
    _parameters: *mut c_void,
    _previous: *mut c_void,
) -> *mut c_void {
    std::ptr::null_mut()
}

/// `CertFreeCertificateChain`.
pub extern "win64" fn CertFreeCertificateChain(_chain: *mut c_void) {}

/// The module: COM, GUIDs, the COM allocator, the random source and the
/// certificate store.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "w32-com",
        dlls: &[
            "ole32.dll",
            "api-ms-win-core-com-l1-1-0.dll",
            "api-ms-win-core-com-l1-1-1.dll",
            "api-ms-win-core-com-l2-1-1.dll",
            "bcrypt.dll",
            "crypt32.dll",
        ],
        exports: vec![
            hle_export!(CoInitializeEx),
            hle_export!(CoUninitialize),
            hle_export!(CoCreateInstance),
            hle_export!(CoTaskMemAlloc),
            hle_export!(CoTaskMemFree),
            hle_export!(CoTaskMemRealloc),
            hle_export!(CoCreateGuid),
            hle_export!(StringFromGUID2),
            hle_export!(IsEqualGUID),
            hle_export!(PropVariantClear),
            hle_export!(BCryptGenRandom),
            hle_export!(BCryptOpenAlgorithmProvider),
            hle_export!(BCryptCloseAlgorithmProvider),
            hle_export!(CertOpenSystemStoreW),
            hle_export!(CertCloseStore),
            hle_export!(CertFindChainInStore),
            hle_export!(CertFreeCertificateChain),
        ],
    }
}

#[cfg(test)]
mod tests;
