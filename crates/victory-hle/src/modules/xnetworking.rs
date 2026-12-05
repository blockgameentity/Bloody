//! XNetworking as an online console answers it: the network stack is up and
//! the connectivity hint says internet (level 3), which the title needs to
//! open its UDP transport (the legal screen's Next waits on that socket).
//! The hint never changes, and the services behind it (the title's security
//! allow list, tokens, Rockstar/Xbox Live endpoints) are not reached: they
//! fail with documented "unreachable" results the title handles.
//! `VICTORY_NET_LEVEL=1` answers as an offline console.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

use super::xasync::{self, AsyncBlock};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, add_ref, missing, put, text, token,
};

pub const PROVIDER: Guid = Guid::new(
    0x37e5_6907,
    0x2f10,
    0x41e8,
    [0xb7, 0x2f, 0x36, 0xed, 0xb1, 0x85, 0x33, 0x1a],
);

/// As the title (2026) asks for it; the slots it calls (0x18-0x88)
/// take the same arguments as under the provider's own id (older titles).
pub const IID_2026: Guid = Guid::new(
    0xbf23_46b2,
    0x39af,
    0x4658,
    [0xb5, 0xea, 0x44, 0x71, 0x3c, 0x7e, 0x83, 0xb3],
);

pub static OBJECT: Object = Object::new("networking", &VTABLE);
pub const INTERFACES: &[Interface] =
    &[(PROVIDER, PROVIDER, &OBJECT), (PROVIDER, IID_2026, &OBJECT)];

/// `HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE)`: what needs the service.
pub const UNREACHABLE: HRESULT = 0x8007_04CF_u32 as i32;

/// The documented default for the preferred local UDP multiplayer port.
const UDP_PORT: u16 = 3074;

/// The connectivity hint: level, cost, interface type, then four flags.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnectivityHint {
    pub level: u32,
    pub cost: u32,
    pub interface_type: u32,
    pub initialized: bool,
    pub approaching_data_limit: bool,
    pub over_data_limit: bool,
    pub roaming: bool,
}

/// Initialized, internet connectivity (level 3), cost unknown (0). The
/// service behind it is not reached: see the module doc.
const ONLINE: ConnectivityHint = ConnectivityHint {
    level: 3,
    cost: 0,
    interface_type: 0,
    initialized: true,
    approaching_data_limit: false,
    over_data_limit: false,
    roaming: false,
};

type This = *const Object;

extern "win64" fn udp_port(_: This, out: *mut u16) -> HRESULT {
    put(out, UDP_PORT)
}

/// Tells our port queries apart from other calls on the same block.
static PORT: u8 = 0;

extern "win64" fn udp_port_async(_: This, block: *mut AsyncBlock) -> HRESULT {
    xasync::finished_with(block, (&raw const PORT).cast(), Ok(xasync::bytes(UDP_PORT)))
}
extern "win64" fn udp_port_result(_: This, block: *mut AsyncBlock, out: *mut u16) -> HRESULT {
    xasync::result(block, (&raw const PORT).cast(), out)
}

static SECURITY: u8 = 0;

fn wide(text: *const u16) -> Option<String> {
    // SAFETY: the title passes a NUL-terminated UTF-16 string or null.
    (!text.is_null()).then(|| unsafe {
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(text, len))
    })
}

/// `XNetworkingSecurityInformation`: protocol flags (TLS 1.0-1.2), no
/// thumbprints.
#[repr(C)]
#[derive(Clone, Copy)]
struct SecurityInfo {
    protocols: u32,
    thumbprints: u32,
    list: *const c_void,
}

/// The allow list comes from the service: unreachable offline; under
/// `VICTORY_ONLINE=fake` a single local dummy thumbprint, so the title has a
/// valid entry to read instead of a null list it dereferences and crashes on.
///
/// The result is `SecurityInfo` followed by one zeroed thumbprint entry.
/// `security_info_result` fixes `list` to point at that entry inside the
/// title's buffer (not at a temporary), which is the address the title reads.
fn security(block: *mut AsyncBlock) -> HRESULT {
    if super::online_fake() {
        let info = SecurityInfo {
            protocols: 0xa80,
            thumbprints: 1,
            list: std::ptr::null(),
        };
        let mut bytes = xasync::bytes(info);
        // One zeroed thumbprint entry, 16 bytes (two u64s), appended after the
        // structure. The entry's content does not matter offline; its address
        // does -- `list` is fixed to it in `security_info_result`.
        bytes.extend_from_slice(&[0u8; 16]);
        return xasync::finished_with(block, (&raw const SECURITY).cast(), Ok(bytes));
    }
    xasync::finished(block, (&raw const SECURITY).cast(), UNREACHABLE)
}

extern "win64" fn security_info_async(
    _: This,
    url: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    tracing::info!(
        url = text(url).unwrap_or_default(),
        "security information requested"
    );
    security(block)
}
extern "win64" fn security_info_utf16_async(
    _: This,
    url: *const u16,
    block: *mut AsyncBlock,
) -> HRESULT {
    tracing::info!(
        url = wide(url).unwrap_or_default(),
        "security information requested (utf16)"
    );
    security(block)
}
extern "win64" fn security_info_size(_: This, block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    xasync::XAsyncGetResultSize(block, out)
}
extern "win64" fn security_info_result(
    _: This,
    block: *mut AsyncBlock,
    size: usize,
    used: *mut usize,
    buffer: *mut u8,
    info: *mut *const c_void,
) -> HRESULT {
    let hr = xasync::XAsyncGetResult(
        block,
        (&raw const SECURITY).cast(),
        size,
        buffer.cast(),
        used,
    );
    if hr >= 0 && !info.is_null() && !buffer.is_null() {
        // SAFETY: checked non-null; the structure is in the title's buffer.
        unsafe { info.write(buffer.cast()) };
        // The thumbprint list is the 16-byte entry appended after the
        // `SecurityInfo` (see `security`). Point `list` at it *inside the
        // title's buffer*, so the title reads a valid entry instead of the
        // null pointer that crashed it (`0xc0000005` on the vtable call into
        // the security object).
        if size >= std::mem::size_of::<SecurityInfo>() + 16 {
            let list_at = unsafe { buffer.add(std::mem::size_of::<SecurityInfo>()) };
            let info_struct = buffer.cast::<SecurityInfo>();
            unsafe {
                (*info_struct).list = list_at.cast();
            }
        }
    }
    hr
}

/// No security information can exist offline, so no certificate passes.
extern "win64" fn verify_certificate(
    _: This,
    _request: *mut c_void,
    _info: *const c_void,
) -> HRESULT {
    UNREACHABLE
}

/// `VICTORY_NET_LEVEL=<0..4>` overrides the hint's level (default 3; 0 unknown, 1 none,
/// 2 local, 3 internet, 4 constrained internet).
fn level() -> u32 {
    static LEVEL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("VICTORY_NET_LEVEL")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|l| *l <= 4)
            .unwrap_or(ONLINE.level)
    })
}

extern "win64" fn connectivity_hint(_: This, out: *mut ConnectivityHint) -> HRESULT {
    put(out, ConnectivityHint { level: level(), ..ONLINE })
}

/// The hint and preferred port never change offline, so callbacks never run.
extern "win64" fn register(
    _: This,
    _queue: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    put(out, token())
}
extern "win64" fn unregister(_: This, _token: u64, _wait: bool) -> bool {
    true
}

static VTABLE: Methods<18> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    udp_port as *const (),                  // 0x18
    udp_port_async as *const (),            // 0x20
    udp_port_result as *const (),           // 0x28
    register as *const (),                  // 0x30 port changed (never)
    unregister as *const (),                // 0x38
    security_info_async as *const (),       // 0x40
    security_info_size as *const (),        // 0x48
    security_info_result as *const (),      // 0x50
    security_info_utf16_async as *const (), // 0x58
    security_info_size as *const (),        // 0x60
    security_info_result as *const (),      // 0x68
    verify_certificate as *const (),        // 0x70
    connectivity_hint as *const (),         // 0x78
    register as *const (),                  // 0x80 hint changed (never)
    unregister as *const (),                // 0x88
]);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::{S_OK, method};

    fn block() -> AsyncBlock {
        AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }
    }

    #[test]
    fn online_and_initialized() {
        let this: This = &OBJECT;
        type Hint = extern "win64" fn(This, *mut ConnectivityHint) -> HRESULT;
        let mut hint = ONLINE;
        hint.initialized = false;
        assert_eq!(method::<Hint>(&OBJECT, 0x78)(this, &mut hint), S_OK);
        assert!(hint.initialized && hint.level == 3);
        assert_eq!(size_of::<ConnectivityHint>(), 16);

        type Begin = extern "win64" fn(This, *mut AsyncBlock) -> HRESULT;
        type Port = extern "win64" fn(This, *mut AsyncBlock, *mut u16) -> HRESULT;
        let mut b = block();
        assert_eq!(method::<Begin>(&OBJECT, 0x20)(this, &mut b), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        let mut port = 0;
        assert_eq!(method::<Port>(&OBJECT, 0x28)(this, &mut b, &mut port), S_OK);
        assert_eq!(port, 3074);

        type Register = extern "win64" fn(
            This,
            *const c_void,
            *mut c_void,
            *const c_void,
            *mut u64,
        ) -> HRESULT;
        type Unregister = extern "win64" fn(This, u64, bool) -> bool;
        let mut token = 0;
        assert_eq!(
            method::<Register>(&OBJECT, 0x30)(
                this,
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut token,
            ),
            S_OK
        );
        assert_ne!(token, 0);
        assert!(method::<Unregister>(&OBJECT, 0x38)(this, token, false));

        type Url = extern "win64" fn(This, *const c_char, *mut AsyncBlock) -> HRESULT;
        type Size = extern "win64" fn(This, *mut AsyncBlock, *mut usize) -> HRESULT;
        let mut b = block();
        let url = c"https://example.invalid/";
        assert_eq!(
            method::<Url>(&OBJECT, 0x40)(this, url.as_ptr(), &mut b),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), UNREACHABLE);
        let mut size = 0;
        assert_eq!(
            method::<Size>(&OBJECT, 0x48)(this, &mut b, &mut size),
            UNREACHABLE
        );

        type UrlUtf16 = extern "win64" fn(This, *const u16, *mut AsyncBlock) -> HRESULT;
        let mut b = block();
        let url_utf16: Vec<u16> = "https://example.invalid/\0".encode_utf16().collect();
        assert_eq!(
            method::<UrlUtf16>(&OBJECT, 0x58)(this, url_utf16.as_ptr(), &mut b),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), UNREACHABLE);
        let mut size = 0;
        assert_eq!(
            method::<Size>(&OBJECT, 0x60)(this, &mut b, &mut size),
            UNREACHABLE
        );

        token = 0;
        assert_eq!(
            method::<Register>(&OBJECT, 0x80)(
                this,
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut token,
            ),
            S_OK
        );
        assert_ne!(token, 0);
        assert!(method::<Unregister>(&OBJECT, 0x88)(this, token, false));
    }
}
