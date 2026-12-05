//! XUser: one offline local user, signed in, never a guest, with every
//! privilege. Served as the user provider's objects from `QueryApiImpl`;
//! adding a user completes through `xasync` like any other async call. The
//! input devices `gameinput` hands out are the user's.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

use super::xasync::{self, AsyncBlock, ProviderData};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing, put, put_string, text, token,
};

/// The user provider.
pub const PROVIDER: Guid = Guid {
    data1: 0x01ac_d177,
    data2: 0x91f9,
    data3: 0x4763,
    data4: [0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0],
};

/// Its main interface.
pub const IID: Guid = Guid {
    data1: 0xeb9b_f948,
    data2: 0x18dc,
    data3: 0x4d82,
    data4: [0xbb, 0xcc, 0x40, 0xe0, 0xa8, 0x09, 0xc4, 0xc0],
};

/// The interface titles ask for to read a gamertag.
pub const GAMERTAG_IID: Guid = Guid {
    data1: 0xcef4_fac0,
    data2: 0x7676,
    data3: 0x4a94,
    data4: [0xa1, 0x19, 0x4c, 0x43, 0xf9, 0xeb, 0x5b, 0x74],
};

/// The user's devices and audio endpoints.
pub const DEVICE_PROVIDER: Guid = Guid::new(
    0x7d82_4997,
    0x10dc,
    0x45ab,
    [0x86, 0xb7, 0x27, 0x37, 0x76, 0x7c, 0x0b, 0xf1],
);

/// The device interface as Minecraft (2022) asks for it.
pub const DEVICE_IID: Guid = Guid::new(
    0x0cc6_a956,
    0xe7e1,
    0x4fdf,
    [0x93, 0x41, 0x9d, 0x5d, 0xa6, 0x49, 0xeb, 0xc8],
);

/// The documented "no such user" error.
pub const USER_NOT_FOUND: HRESULT = 0x8924_5104_u32 as i32;

pub const XUID: u64 = 0x0009_0000_0000_0001;
pub const LOCAL_ID: u64 = 1;
const GAMERTAG: &str = "Player";

/// The only user; a handle is its address, duplicating and closing are free.
pub struct User;
static USER: User = User;
type Handle = *const User;

fn user() -> Handle {
    &USER
}

fn found(found: bool, out: *mut Handle) -> HRESULT {
    if found {
        put(out, user())
    } else {
        USER_NOT_FOUND
    }
}

pub static OBJECT: Object = Object::new("user", &VTABLE);
pub static GAMERTAG_OBJECT: Object = Object::new("user gamertag", &GAMERTAG_VTABLE);
pub static DEVICE_OBJECT: Object = Object::new("user devices", &DEVICE_VTABLE);

pub const INTERFACES: &[Interface] = &[
    (PROVIDER, IID, &OBJECT),
    // The title (2026) asks with the provider's id; its thunks call
    // the same slots with the same arguments (0x108/0x110 change events).
    (PROVIDER, PROVIDER, &OBJECT),
    (PROVIDER, GAMERTAG_IID, &GAMERTAG_OBJECT),
    (DEVICE_PROVIDER, DEVICE_IID, &DEVICE_OBJECT),
];

type This = *const Object;
extern "win64" fn duplicate(_: This, _: Handle, out: *mut Handle) -> HRESULT {
    put(out, user())
}
extern "win64" fn close(_: This, _: Handle) {}
extern "win64" fn compare(_: This, a: Handle, b: Handle) -> i32 {
    i32::from(a != b)
}

/// The async provider for adding a user: done at once, the result is a
/// handle.
extern "win64" fn add_provider(op: u32, data: *const ProviderData) -> HRESULT {
    const BEGIN: u32 = 0;
    const GET_RESULT: u32 = 2;
    // SAFETY: the async runtime passes valid provider data.
    let data = unsafe { &*data };
    match op {
        BEGIN => xasync::XAsyncComplete(data.block, S_OK, size_of::<Handle>()),
        GET_RESULT => return put(data.buffer.cast::<Handle>(), user()),
        _ => {}
    }
    S_OK
}

/// Tells our add calls apart from other async calls on the same block.
static ADD: u8 = 0;

/// Any options add the one user, silently.
extern "win64" fn add_async(_: This, options: u32, block: *mut AsyncBlock) -> HRESULT {
    tracing::info!(options, "XUserAddAsync: the offline local user");
    xasync::XAsyncBegin(
        block,
        std::ptr::null_mut(),
        (&raw const ADD).cast(),
        std::ptr::null(),
        Some(add_provider),
    )
}
extern "win64" fn add_result(_: This, block: *mut AsyncBlock, out: *mut Handle) -> HRESULT {
    xasync::XAsyncGetResult(
        block,
        (&raw const ADD).cast(),
        size_of::<Handle>(),
        out.cast(),
        std::ptr::null_mut(),
    )
}
extern "win64" fn get_local_id(_: This, _: Handle, out: *mut u64) -> HRESULT {
    put(out, LOCAL_ID)
}
extern "win64" fn find_by_local_id(_: This, id: u64, out: *mut Handle) -> HRESULT {
    found(id == LOCAL_ID, out)
}
extern "win64" fn get_id(_: This, _: Handle, out: *mut u64) -> HRESULT {
    put(out, XUID)
}
extern "win64" fn find_by_id(_: This, id: u64, out: *mut Handle) -> HRESULT {
    found(id == XUID, out)
}
extern "win64" fn get_is_guest(_: This, _: Handle, out: *mut bool) -> HRESULT {
    put(out, false)
}
/// 0: signed in.
extern "win64" fn get_state(_: This, _: Handle, out: *mut u32) -> HRESULT {
    put(out, 0)
}
/// The user's gamertag as the component asked for (`XUserGamertagComponent`):
/// it has no suffix, so the modern suffix is empty and every other component
/// (classic, modern, unique modern) is the name itself.
extern "win64" fn get_gamertag(
    _: This,
    _: Handle,
    component: u32,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HRESULT {
    const MODERN_SUFFIX: u32 = 2;
    let text = match component {
        MODERN_SUFFIX => "",
        _ => GAMERTAG,
    };
    put_string(text, size, buffer, used)
}
/// Granted; deny reason 0 (none).
extern "win64" fn check_privilege(
    _: This,
    _: Handle,
    _options: u32,
    _privilege: u32,
    has: *mut bool,
    reason: *mut u32,
) -> HRESULT {
    if !reason.is_null() {
        // SAFETY: checked non-null.
        unsafe { reason.write(0) };
    }
    put(has, true)
}

/// 3: adult.
extern "win64" fn get_age_group(_: This, _: Handle, out: *mut u32) -> HRESULT {
    put(out, 3)
}

static RESOLVE: u8 = 0;
static TOKEN: u8 = 0;

/// Every privilege is granted, so there is nothing to resolve.
extern "win64" fn resolve_privilege_async(
    _: This,
    _: Handle,
    _options: u32,
    _privilege: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    xasync::finished(block, (&raw const RESOLVE).cast(), S_OK)
}
extern "win64" fn resolve_privilege_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(block, (&raw const RESOLVE).cast(), 0, none, none.cast())
}

/// The documented "failed to get token": tokens come from the service.
pub const FAILED_TO_GET_TOKEN: HRESULT = 0x8924_5111_u32 as i32;

#[allow(clippy::too_many_arguments)]
extern "win64" fn token_async(
    _: This,
    _: Handle,
    _options: u32,
    method: *const c_char,
    url: *const c_char,
    header_count: usize,
    headers: *const c_void,
    body_size: usize,
    body: *const c_void,
    block: *mut AsyncBlock,
) -> HRESULT {
    let url = text(url).unwrap_or_default();
    let request = token::describe(text(method), header_count, headers, body_size, body);
    // SAFETY: the title's async block.
    let callback = unsafe { block.as_ref() }
        .and_then(|b| b.callback)
        .map_or(0, |c| c as usize);
    tracing::info!(
        callback = format_args!("{callback:#x}"),
        "token and signature: completion callback"
    );
    if token::online() {
        tracing::info!(%url, %request, "token and signature: fake");
        return xasync::finished_with(block, (&raw const TOKEN).cast(), Ok(token::data(&url)));
    }
    tracing::info!(%url, %request, "token and signature: offline");
    xasync::finished(block, (&raw const TOKEN).cast(), FAILED_TO_GET_TOKEN)
}
extern "win64" fn token_size(_: This, block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    tracing::info!("token and signature: result size asked");
    xasync::XAsyncGetResultSize(block, out)
}
extern "win64" fn token_result(
    _: This,
    block: *mut AsyncBlock,
    size: usize,
    buffer: *mut c_void,
    data: *mut *const c_void,
    used: *mut usize,
) -> HRESULT {
    // Offline the call fails with `FAILED_TO_GET_TOKEN` and `fix_pointers`
    // never runs, so the caller's `data` pointer would be left uninitialized
    // -- and the title then dereferences it and crashes (`0xc0000005` on the
    // auth/service object). Null it up front, so a failed token read leaves a
    // defined null rather than a wild pointer.
    if !data.is_null() {
        unsafe { data.write(std::ptr::null()) };
    }
    let hr = xasync::XAsyncGetResult(block, (&raw const TOKEN).cast(), size, buffer, used);
    tracing::info!(size, hr, "token and signature: result read");
    if hr >= 0 {
        token::fix_pointers(buffer, data);
    }
    hr
}

/// The user never changes, and its devices are its from the start, so
/// these callbacks are never called.
extern "win64" fn register(
    this: This,
    queue: *const c_void,
    context: *mut c_void,
    callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::info!(
        object = format_args!("{this:p}"),
        queue = format_args!("{queue:p}"),
        context = format_args!("{context:p}"),
        callback = format_args!("{callback:p}"),
        "the title registers for a user or device change event (never raised)"
    );
    put(out, token())
}

/// The user change event registration (`XUserRegisterForChangeEvent`): its
/// callback is `(context, XUserLocalId, XUserChangeEvent)`.
///
/// `VICTORY_XUSER_EVENT=<event>@<ms>` (an experiment): raise that event
/// (0 `SignedInAgain`, 2 `SignedOut`, 5 `Privileges`, ...) for the user on
/// the title's queue `ms` after it registers.
extern "win64" fn register_user(
    this: This,
    queue: *const c_void,
    context: *mut c_void,
    callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    let result = register(this, queue, context, callback, out);
    let asked = std::env::var("VICTORY_XUSER_EVENT").ok().and_then(|v| {
        let (event, ms) = v.split_once('@').unwrap_or((v.as_str(), "0"));
        Some((
            event.trim().parse::<u32>().ok()?,
            ms.trim().parse::<u32>().ok()?,
        ))
    });
    if let Some((event, ms)) = asked
        && !callback.is_null()
    {
        /// The title's callback with what it is told, carried through the
        /// queue's `(context, canceled)` call.
        struct Raised {
            callback: usize,
            context: usize,
            event: u32,
        }
        extern "win64" fn raise(raised: *mut c_void, canceled: bool) {
            // SAFETY: boxed below and handed over once.
            let raised = unsafe { Box::from_raw(raised.cast::<Raised>()) };
            if canceled {
                return;
            }
            type Change = extern "win64" fn(*mut c_void, u64, u32);
            // SAFETY: the callback the title registered, with its signature.
            let callback: Change = unsafe { std::mem::transmute(raised.callback) };
            tracing::info!(event = raised.event, "a user change event is raised");
            callback(raised.context as *mut c_void, LOCAL_ID, raised.event);
        }
        let raised = Box::into_raw(Box::new(Raised {
            callback: callback as usize,
            context: context as usize,
            event,
        }));
        let submitted = xasync::submit_completion(queue, ms, raised.cast(), raise);
        tracing::info!(
            event,
            ms,
            submitted,
            "a user change event will be raised (VICTORY_XUSER_EVENT)"
        );
    }
    result
}

extern "win64" fn unregister(_: This, _token: u64, _wait: bool) -> bool {
    true
}

/// The default user is signed in silently, and the system's devices are
/// that user's (`XUserAddAsync`): every device `gameinput` hands out.
extern "win64" fn find_for_device(_: This, device: *const [u8; 32], out: *mut Handle) -> HRESULT {
    // SAFETY: the title passes its APP_LOCAL_DEVICE_ID (null tolerated).
    match unsafe { device.as_ref() } {
        Some(id) => found(super::gameinput::is_device_id(id), out),
        None => xasync::E_INVALIDARG,
    }
}

// Unset slots (no title seen calls them): maximum users, gamer pictures,
// the UTF-16 token calls, issue resolution.
static VTABLE: Methods<35> = Methods([
    missing::<0> as *const (),             // 0x00 QueryInterface
    add_ref as *const (),                  // 0x08 AddRef
    add_ref as *const (),                  // 0x10 Release: the object is static
    duplicate as *const (),                // 0x18
    close as *const (),                    // 0x20
    compare as *const (),                  // 0x28
    missing::<6> as *const (),             // 0x30 maximum users
    add_async as *const (),                // 0x38
    add_result as *const (),               // 0x40
    get_local_id as *const (),             // 0x48
    find_by_local_id as *const (),         // 0x50
    get_id as *const (),                   // 0x58
    find_by_id as *const (),               // 0x60
    get_is_guest as *const (),             // 0x68
    get_state as *const (),                // 0x70
    get_gamertag as *const (),             // 0x78 older gamertag slot
    missing::<16> as *const (),            // 0x80 gamer picture: begin
    missing::<17> as *const (),            // 0x88 result size
    missing::<18> as *const (),            // 0x90 result
    get_age_group as *const (),            // 0x98
    check_privilege as *const (),          // 0xa0
    resolve_privilege_async as *const (),  // 0xa8 with UI
    resolve_privilege_result as *const (), // 0xb0
    token_async as *const (),              // 0xb8 token and signature
    token_size as *const (),               // 0xc0
    token_result as *const (),             // 0xc8
    missing::<26> as *const (),            // 0xd0 the same, UTF-16: begin
    missing::<27> as *const (),            // 0xd8 result size
    missing::<28> as *const (),            // 0xe0 result
    missing::<29> as *const (),            // 0xe8 resolve issue with UI: begin
    missing::<30> as *const (),            // 0xf0 result
    missing::<31> as *const (),            // 0xf8 the same, UTF-16: begin
    missing::<32> as *const (),            // 0x100 result
    register_user as *const (),            // 0x108 change event
    unregister as *const (),               // 0x110
]);

static GAMERTAG_VTABLE: Methods<4> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    get_gamertag as *const (), // 0x18
]);

static DEVICE_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    find_for_device as *const (), // 0x18
    register as *const (),        // 0x20 device association changed
    unregister as *const (),      // 0x28
]);

#[path = "xuser/token.rs"]
mod token;

#[cfg(test)]
#[path = "xuser/tests.rs"]
mod tests;
