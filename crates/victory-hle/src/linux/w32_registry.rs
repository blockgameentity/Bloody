//! `ADVAPI32`'s registry and ETW, answered honestly.
//!
//! A title reads the registry for the same three things a console title does:
//! whether a debug build is installed, which locale and which GPU it is on.
//! None of those exist here, so every lookup says "no such key" — `ERROR_FILE_NOT_FOUND`
//! — which is the answer every caller already handles, and which is *not* the
//! zero an unimplemented stub returns: zero is `ERROR_SUCCESS`, and a title that
//! is told it read a key then uses the handle it was never given.
//!
//! ETW is the diagnostic tracing a title registers at start-up. There is no
//! consumer on this host, so registering succeeds and writing is accepted and
//! dropped — which is what `EventRegister` does on a machine with no session
//! listening, and keeps the title's own code path intact.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use victory_loader::linux::teb;

use crate::{HleModule, hle_export};

/// `ERROR_FILE_NOT_FOUND`: the key or value is not there.
const ERROR_FILE_NOT_FOUND: u32 = 2;
/// `ERROR_SUCCESS`.
const ERROR_SUCCESS: u32 = 0;
/// `ERROR_INVALID_HANDLE`.
const ERROR_INVALID_HANDLE: u32 = 6;
/// `ERROR_NOT_ENOUGH_MEMORY`.
const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
/// `ERROR_MORE_DATA`: the buffer was too small, and the size says how big.
#[allow(dead_code)]
const ERROR_MORE_DATA: u32 = 234;

/// The handles this module hands out. A title only compares them and gives
/// them back, so the numbering is ours; each is remembered so a close of one we
/// never opened is reported as such.
static OPEN_KEYS: parking_lot::Mutex<Vec<usize>> = parking_lot::Mutex::new(Vec::new());

#[allow(dead_code)]
fn open_key() -> usize {
    let mut keys = OPEN_KEYS.lock();
    // Small multiples of four, as Windows' own, and never the pseudo-handles.
    let handle = 0x8000 + keys.len() * 4;
    keys.push(handle);
    handle
}

/// `RegOpenKeyExW`: every key is absent, so the answer is "not found".
pub unsafe extern "win64" fn RegOpenKeyExW(
    _key: usize,
    _sub_key: *const u16,
    _options: u32,
    _access: u32,
    result: *mut usize,
) -> u32 {
    if !result.is_null() {
        // SAFETY: the title passes room for a handle.
        unsafe { result.write_unaligned(0) };
    }
    teb::set_last_error(ERROR_FILE_NOT_FOUND);
    ERROR_FILE_NOT_FOUND
}

/// `RegOpenKeyW`: the two-argument form, which asks for all access.
pub unsafe extern "win64" fn RegOpenKeyW(
    key: usize,
    sub_key: *const u16,
    result: *mut usize,
) -> u32 {
    // SAFETY: forwarded, with the access word `RegOpenKeyExW`'s default.
    unsafe { RegOpenKeyExW(key, sub_key, 0, 0x20019, result) }
}

/// `RegCreateKeyExW`: refused for the same reason — a key that does not exist
/// cannot be created by a machine that has no registry.
pub unsafe extern "win64" fn RegCreateKeyExW(
    _key: usize,
    _sub_key: *const u16,
    _reserved: u32,
    _class: *const u16,
    _options: u32,
    _access: u32,
    _attributes: *mut c_void,
    result: *mut usize,
    disposition: *mut u32,
) -> u32 {
    if !result.is_null() {
        // SAFETY: the title passes room for a handle.
        unsafe { result.write_unaligned(0) };
    }
    if !disposition.is_null() {
        // SAFETY: as above, for the "was it created" word.
        unsafe { disposition.write_unaligned(0) };
    }
    teb::set_last_error(ERROR_FILE_NOT_FOUND);
    ERROR_FILE_NOT_FOUND
}

/// `RegQueryValueExW`: no value, and the size is zero when asked for.
pub unsafe extern "win64" fn RegQueryValueExW(
    _key: usize,
    _value: *const u16,
    _reserved: *mut u32,
    kind: *mut u32,
    data: *mut u8,
    size: *mut u32,
) -> u32 {
    if !size.is_null() {
        // SAFETY: the title passes room for the length.
        unsafe { size.write_unaligned(0) };
    }
    if !kind.is_null() {
        // SAFETY: as above, for the type.
        unsafe { kind.write_unaligned(0) };
    }
    let _ = data;
    teb::set_last_error(ERROR_FILE_NOT_FOUND);
    ERROR_FILE_NOT_FOUND
}

/// `RegCloseKey`: a key we handed out closes once; anything else was never
/// open, and Windows says so.
pub extern "win64" fn RegCloseKey(key: usize) -> u32 {
    let mut keys = OPEN_KEYS.lock();
    match keys.iter().position(|open| *open == key) {
        Some(index) => {
            keys.swap_remove(index);
            ERROR_SUCCESS
        }
        None => {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            ERROR_INVALID_HANDLE
        }
    }
}

/// `EventRegister`: a provider handle, and a registration that costs nothing.
pub unsafe extern "win64" fn EventRegister(
    _provider: *const c_void,
    _enable_callback: *mut c_void,
    _context: *mut c_void,
    registration: *mut u64,
) -> u32 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    if registration.is_null() {
        return ERROR_NOT_ENOUGH_MEMORY;
    }
    // SAFETY: the title passes room for the handle.
    unsafe {
        registration.write_unaligned(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    };
    ERROR_SUCCESS
}

/// `EventSetInformation`: accepted, and there is nothing to configure.
pub extern "win64" fn EventSetInformation(
    _registration: u64,
    _class: u32,
    _information: *mut c_void,
    _length: u32,
) -> u32 {
    ERROR_SUCCESS
}

/// `EventWriteTransfer`: an accepted event that no session records.
pub extern "win64" fn EventWriteTransfer(
    _registration: u64,
    _descriptor: *const c_void,
    _activity: *const c_void,
    _related: *const c_void,
    _count: u32,
    _data: *const c_void,
) -> u32 {
    ERROR_SUCCESS
}

/// `EventUnregister`: the handle is released, if it was ours.
pub extern "win64" fn EventUnregister(_registration: u64) -> u32 {
    ERROR_SUCCESS
}

/// The module: `ADVAPI32`'s registry and tracing.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "advapi",
        dlls: &[
            "advapi32.dll",
            "api-ms-win-eventing-provider-l1-1-0.dll",
            "api-ms-win-core-registry-l1-1-0.dll",
            "api-ms-win-core-registry-l2-1-0.dll",
        ],
        exports: vec![
            hle_export!(RegOpenKeyExW),
            hle_export!(RegOpenKeyW),
            hle_export!(RegCreateKeyExW),
            hle_export!(RegQueryValueExW),
            hle_export!(RegCloseKey),
            hle_export!(EventRegister),
            hle_export!(EventSetInformation),
            hle_export!(EventWriteTransfer),
            hle_export!(EventUnregister),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A key that is not there is reported as missing, with the handle zeroed:
    /// a title that reads it as success would use a handle nobody gave it.
    #[test]
    fn an_absent_key_is_not_found() {
        let mut key: usize = 0xdead;
        // SAFETY: room for a handle.
        let answer = unsafe { RegOpenKeyW(0, std::ptr::null(), &mut key) };
        assert_eq!(answer, ERROR_FILE_NOT_FOUND);
        assert_eq!(key, 0);
    }

    /// Closing a key we never opened is an error, not silence.
    #[test]
    fn closing_a_stranger_is_an_error() {
        assert_eq!(RegCloseKey(0x8000_0000), ERROR_INVALID_HANDLE);
    }
}
