//! The display and what the system shell does for a title: HDR mode, screen
//! timeout deferrals, launching URIs, screenshots.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, NOT_SUPPORTED, Object, add_ref, missing, text,
};
#[cfg(windows)]
use super::xgameruntime::put;

/// HDR mode; asked for with this interface id since 2020.
pub const HDR_PROVIDER: Guid = Guid::new(
    0x03f0_fe74,
    0xfdd9,
    0x4e5c,
    [0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5],
);
pub const HDR_IID: Guid = Guid::new(
    0x35f0_7670,
    0x706e,
    0x4bfb,
    [0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3],
);
/// Launching URIs and screen timeout deferrals; the interface id is the
/// provider's.
pub const SHELL: Guid = Guid::new(
    0x1b33_9674,
    0x328d,
    0x4283,
    [0xa2, 0x00, 0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39],
);
/// Screenshots and clips.
pub const CAPTURE_PROVIDER: Guid = Guid::new(
    0xa4f1_aee2,
    0x4bf1,
    0x4485,
    [0xb0, 0x08, 0xa7, 0xc2, 0x6d, 0x52, 0xac, 0x27],
);
/// As the title (2026) asks for it; it calls 0x28 (take a
/// screenshot) with the public API's arguments.
pub const CAPTURE_IID_2026: Guid = Guid::new(
    0x22e6_72d7,
    0xb4e3,
    0x406c,
    [0xbd, 0x50, 0x8f, 0x0d, 0x25, 0x23, 0x6f, 0x9e],
);

pub static HDR_OBJECT: Object = Object::new("hdr", &HDR_VTABLE);
pub static SHELL_OBJECT: Object = Object::new("shell", &SHELL_VTABLE);
pub static CAPTURE_OBJECT: Object = Object::new("capture", &CAPTURE_VTABLE);

pub const INTERFACES: &[Interface] = &[
    (HDR_PROVIDER, HDR_IID, &HDR_OBJECT),
    (SHELL, SHELL, &SHELL_OBJECT),
    (CAPTURE_PROVIDER, CAPTURE_IID_2026, &CAPTURE_OBJECT),
];

type This = *const Object;

/// Matches Xbox GDK `XDisplayHdrModeInfo`: tone-map luminances in nits.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HdrModeInfo {
    pub min_tone_map_luminance: f32,
    pub max_tone_map_luminance: f32,
    pub max_full_frame_tone_map_luminance: f32,
}

/// Matches Xbox GDK `XDisplayHdrModeResult` / `XDisplayHdrModeStatus`.
const HDR_MODE_ENABLED: u32 = 1;
const HDR_MODE_DISABLED: u32 = 2;

/// Returns the honest H3 disabled reason (`"display has no HDR"`) when HDR is unavailable.
pub fn hdr_disabled_reason() -> Option<String> {
    victory_gpu::queue::hdr_disabled_reason()
}

/// Returns a startup fallback notice when saved `auto`/`on` starts on an SDR display.
pub fn hdr_startup_notice() -> Option<String> {
    victory_gpu::queue::hdr_startup_notice()
}

fn try_enable_hdr_with(
    preference: u32,
    info: *mut c_void,
    host_luminance: Option<(f32, f32, f32)>,
    disabled_reason: Option<&str>,
) -> u32 {
    if let Some((min_nits, max_nits, max_fall_nits)) = host_luminance {
        if !info.is_null() {
            let mode_info = HdrModeInfo {
                min_tone_map_luminance: min_nits,
                max_tone_map_luminance: max_nits,
                max_full_frame_tone_map_luminance: max_fall_nits,
            };
            // SAFETY: caller provides a writable `XDisplayHdrModeInfo` out-pointer.
            unsafe { info.cast::<HdrModeInfo>().write_unaligned(mode_info) };
        }
        tracing::info!(
            preference,
            min_nits,
            max_nits,
            max_fall_nits,
            "HDR mode: enabled (HDR10)"
        );
        return HDR_MODE_ENABLED;
    }
    tracing::info!(
        preference,
        reason = disabled_reason.unwrap_or("display has no HDR"),
        "HDR mode: disabled (SDR presentation)"
    );
    HDR_MODE_DISABLED
}

extern "win64" fn try_enable_hdr(_: This, preference: u32, info: *mut c_void) -> u32 {
    let luminance = victory_gpu::queue::hdr_mode_luminance();
    let reason = if luminance.is_none() {
        victory_gpu::queue::hdr_disabled_reason()
    } else {
        None
    };
    try_enable_hdr_with(preference, info, luminance, reason.as_deref())
}

/// Nothing launches URIs for the title: no store, browser or console app
/// exists here, and the console's are online services.
extern "win64" fn launch_uri(_: This, _user: *const c_void, uri: *const c_char) -> HRESULT {
    tracing::info!(uri = text(uri).unwrap_or_default(), "URI not launched");
    NOT_SUPPORTED
}

/// A deferral keeps the host display on, as on the console, through a
/// power request; the handle is that request.
#[cfg(windows)]
extern "win64" fn acquire_deferral(_: This, out: *mut *mut c_void) -> HRESULT {
    use windows_sys::Win32::System::Power::{
        PowerCreateRequest, PowerRequestDisplayRequired, PowerSetRequest,
    };
    use windows_sys::Win32::System::Threading::{
        POWER_REQUEST_CONTEXT_SIMPLE_STRING, REASON_CONTEXT,
    };
    if out.is_null() {
        return super::xasync::E_INVALIDARG;
    }
    let mut reason: Vec<u16> = "Title display deferral\0".encode_utf16().collect();
    let mut context = REASON_CONTEXT {
        Flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
        ..Default::default()
    };
    context.Reason.SimpleReasonString = reason.as_mut_ptr();
    // SAFETY: a valid context; the string is copied by the call.
    let request = unsafe { PowerCreateRequest(&context) };
    if request as isize == -1 {
        return last_error();
    }
    // SAFETY: the request we just created.
    if unsafe { PowerSetRequest(request, PowerRequestDisplayRequired) } == 0 {
        let hr = last_error();
        // SAFETY: as above; not handed out.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(request) };
        return hr;
    }
    put(out, request)
}

#[cfg(windows)]
extern "win64" fn close_deferral(_: This, handle: *mut c_void) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Power::{PowerClearRequest, PowerRequestDisplayRequired};
    if !handle.is_null() {
        // SAFETY: a request from `acquire_deferral`.
        unsafe {
            PowerClearRequest(handle, PowerRequestDisplayRequired);
            CloseHandle(handle);
        }
    }
}

#[cfg(windows)]
fn last_error() -> HRESULT {
    // SAFETY: no preconditions.
    let code = unsafe { windows_sys::Win32::Foundation::GetLastError() };
    (0x8007_0000 | (code & 0xffff)) as i32
}

// shortcut: screenshots fail as if capture were unavailable. Taking one needs
// a hook in the GPU side: the last presented frame read back as BGRA8 (size,
// row pitch, bytes) on request, e.g. `victory_gpu::last_frame() ->
// Option<Frame>`, copied from the back buffer after `PresentX`.
extern "win64" fn take_screenshot(_: This, _user: *const c_void, _result: *mut c_void) -> HRESULT {
    tracing::info!("screenshot not taken");
    NOT_SUPPORTED
}

static HDR_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),
    try_enable_hdr as *const (), // 0x20
]);

#[cfg(windows)]
static SHELL_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    launch_uri as *const (),       // 0x18
    acquire_deferral as *const (), // 0x20
    close_deferral as *const (),   // 0x28
]);
// The same shape as the Windows table, and it has to be: a title indexes a
// method by *offset*, not by name, so `[shell + 0x20]` is slot 4 whatever the
// host. A 4-slot table made that read land past the end of the array, on
// whatever static data happened to follow, and calling it jumped into padding --
// the `int3` at `+0x2219650` that the title never recovers from (2026-11-30).
// An absent method answers through `missing::<N>`, which reports the slot and
// returns NOT_IMPLEMENTED; it is never a shorter array.
#[cfg(not(windows))]
static SHELL_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    launch_uri as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
]);

static CAPTURE_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),    // 0x18 diagnostic screenshot
    missing::<4> as *const (),    // 0x20 diagnostic clip
    take_screenshot as *const (), // 0x28
]);

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::{S_OK, method};

    #[test]
    fn sdr_and_display_deferrals() {
        type Hdr = extern "win64" fn(This, u32, *mut c_void) -> u32;
        assert_eq!(
            method::<Hdr>(&HDR_OBJECT, 0x20)(&HDR_OBJECT, 0, std::ptr::null_mut()),
            2
        );
        type Acquire = extern "win64" fn(This, *mut *mut c_void) -> HRESULT;
        type Close = extern "win64" fn(This, *mut c_void);
        let mut handle = std::ptr::null_mut();
        match method::<Acquire>(&SHELL_OBJECT, 0x20)(&SHELL_OBJECT, &mut handle) {
            S_OK => {
                assert!(!handle.is_null());
                method::<Close>(&SHELL_OBJECT, 0x28)(&SHELL_OBJECT, handle);
            }
            // Windows can reject display power requests on some hosts.
            NOT_SUPPORTED => assert!(handle.is_null()),
            hr => panic!("unexpected display deferral HRESULT {:#010x}", hr as u32),
        }
    }
}

#[cfg(test)]
mod hdr_tests {
    use super::*;
    use crate::modules::xgameruntime::method;

    #[test]
    fn try_enable_hdr_populates_real_luminance_only_when_host_supports_hdr() {
        let mut out = HdrModeInfo::default();
        let res_off = try_enable_hdr_with(
            0,
            (&raw mut out).cast(),
            None,
            Some("display has no HDR"),
        );
        assert_eq!(res_off, HDR_MODE_DISABLED);
        assert_eq!(out, HdrModeInfo::default());

        let res_on = try_enable_hdr_with(
            0,
            (&raw mut out).cast(),
            Some((0.005, 800.0, 400.0)),
            None,
        );
        assert_eq!(res_on, HDR_MODE_ENABLED);
        assert_eq!(
            out,
            HdrModeInfo {
                min_tone_map_luminance: 0.005,
                max_tone_map_luminance: 800.0,
                max_full_frame_tone_map_luminance: 400.0,
            }
        );

        // Null out-pointer remains safe.
        assert_eq!(
            try_enable_hdr_with(0, std::ptr::null_mut(), Some((0.0, 1000.0, 500.0)), None),
            HDR_MODE_ENABLED
        );
    }

    #[test]
    fn vtable_try_enable_hdr_defaults_to_disabled_without_hdr_display() {
        type Hdr = extern "win64" fn(This, u32, *mut c_void) -> u32;
        assert_eq!(
            method::<Hdr>(&HDR_OBJECT, 0x20)(&HDR_OBJECT, 0, std::ptr::null_mut()),
            HDR_MODE_DISABLED
        );
    }
}
