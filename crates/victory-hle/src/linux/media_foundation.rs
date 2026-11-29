//! Media Foundation on a host that has none.
//!
//! A title starts Media Foundation at launch and shuts it down at exit; those
//! two are answered as the API's own no-op-with-a-reference-count. Everything
//! else here is an object factory, and there is no object to make: the source
//! resolver, the attribute store and the media type are host interfaces a
//! title would fill with its own settings, and this host's media path is its
//! own (see `modules::media`, which handles the resolver for the Windows host).
//!
//! So each factory answers `REGDB_E_CLASSNOTREG`: a class that is not
//! registered. That is a code every caller of these APIs already handles,
//! because a machine without a codec returns exactly it.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use crate::{HleModule, hle_export};

/// `S_OK`.
const S_OK: i32 = 0;
/// `REGDB_E_CLASSNOTREG`: no such class.
const REGDB_E_CLASSNOTREG: i32 = 0x8004_0154u32 as i32;

/// `MFStartup`: the platform is up, which costs nothing here.
pub extern "win64" fn MFStartup(_version: u32, _flags: u32) -> i32 {
    static STARTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    STARTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    S_OK
}

/// `MFShutdown`: the reference goes down, and the platform stays usable.
pub extern "win64" fn MFShutdown() -> i32 {
    S_OK
}

/// `MFGetSystemTime`: the platform's own clock, in 100-ns units.
pub extern "win64" fn MFGetSystemTime() -> i64 {
    /// 1970-01-01 in 100-ns units since 1601.
    const EPOCH: u64 = 116_444_736_000_000_000;
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| (since.as_nanos() as u64 / 100 + EPOCH) as i64)
}

/// `MFCreateAttributes`: no attribute store to hand out.
pub unsafe extern "win64" fn MFCreateAttributes(out: *mut *mut c_void, _count: u32) -> i32 {
    // SAFETY: the caller's own out-parameter.
    unsafe { refuse(out) }
}

/// `MFCreateMediaType`: no media type to hand out.
pub unsafe extern "win64" fn MFCreateMediaType(out: *mut *mut c_void) -> i32 {
    // SAFETY: as above.
    unsafe { refuse(out) }
}

/// `MFCreateSourceResolver`: no resolver to hand out.
pub unsafe extern "win64" fn MFCreateSourceResolver(out: *mut *mut c_void) -> i32 {
    // SAFETY: as above.
    unsafe { refuse(out) }
}

/// `MFCreateSourceReaderFromMediaSource`: no reader to hand out.
pub unsafe extern "win64" fn MFCreateSourceReaderFromMediaSource(
    _source: *mut c_void,
    _attributes: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    // SAFETY: as above.
    unsafe { refuse(out) }
}

/// Clears the caller's pointer and answers "no such class".
unsafe fn refuse(out: *mut *mut c_void) -> i32 {
    if !out.is_null() {
        // SAFETY: the caller passes room for the interface pointer.
        unsafe { out.write_unaligned(std::ptr::null_mut()) };
    }
    REGDB_E_CLASSNOTREG
}

/// The module: Media Foundation's start-up pair and its factories.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "media-foundation",
        dlls: &[
            "mfplat.dll",
            "mfreadwrite.dll",
            "mf.dll",
            "api-ms-win-media-foundation-l1-1-0.dll",
        ],
        exports: vec![
            hle_export!(MFStartup),
            hle_export!(MFShutdown),
            hle_export!(MFGetSystemTime),
            hle_export!(MFCreateAttributes),
            hle_export!(MFCreateMediaType),
            hle_export!(MFCreateSourceResolver),
            hle_export!(MFCreateSourceReaderFromMediaSource),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The platform starts and stops, and there is no object to hand out.
    #[test]
    fn the_platform_starts_and_factories_refuse() {
        assert_eq!(MFStartup(0x0002_0070, 0), S_OK);
        // SAFETY: room for the interface pointer.
        let mut out: *mut c_void = 1 as *mut c_void;
        // SAFETY: as above.
        let answer = unsafe { MFCreateSourceResolver(&mut out) };
        assert_eq!(answer, REGDB_E_CLASSNOTREG);
        assert!(out.is_null(), "the caller's pointer is cleared");
        assert_eq!(MFShutdown(), S_OK);
    }

    /// The platform's clock is the console's unit: 100 ns since 1601.
    #[test]
    fn the_clock_is_in_hundred_nanoseconds() {
        let now = MFGetSystemTime();
        assert!(now > 133_000_000_000_000_000, "after 2022");
    }
}
