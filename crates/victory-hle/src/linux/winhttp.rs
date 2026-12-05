//! WinHTTP, offline, as `modules::net` makes it on Windows: sessions open,
//! but `WinHttpConnect` fails with `ERROR_WINHTTP_CANNOT_CONNECT` for every
//! server, so no request handle ever exists and the request functions see
//! invalid handles. `WinHttpCrackUrl` is real: titles parse URLs with it.
// ponytail: loopback servers are not reachable either (Windows lets those
// through); add a connection when a title talks HTTP to itself.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use victory_loader::linux::teb;

use super::winhttp_fake as fake;
use crate::{HleModule, hle_export};

pub(super) type Hinternet = usize;
pub(super) type Callback = extern "win64" fn(Hinternet, usize, u32, *mut c_void, u32);

const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_WINHTTP_INVALID_URL: u32 = 12005;
const ERROR_WINHTTP_UNRECOGNIZED_SCHEME: u32 = 12006;
const ERROR_WINHTTP_INCORRECT_HANDLE_TYPE: u32 = 12018;
const ERROR_WINHTTP_CANNOT_CONNECT: u32 = 12029;

const WINHTTP_OPTION_CONTEXT_VALUE: u32 = 45;
const WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING: u32 = 0x800;
/// `WINHTTP_INVALID_STATUS_CALLBACK`.
const INVALID_CALLBACK: usize = usize::MAX;

#[derive(Default)]
struct Session {
    callback: usize,
    notifications: u32,
    context: usize,
}

static SESSIONS: Mutex<Option<HashMap<Hinternet, Session>>> = Mutex::new(None);

fn sessions<R>(f: impl FnOnce(&mut HashMap<Hinternet, Session>) -> R) -> R {
    let mut s = SESSIONS.lock();
    f(s.get_or_insert_with(HashMap::new))
}

fn fail<T>(code: u32, value: T) -> T {
    teb::set_last_error(code);
    value
}

pub extern "win64" fn WinHttpOpen(
    _agent: *const u16,
    _access: u32,
    _proxy: *const u16,
    _bypass: *const u16,
    _flags: u32,
) -> Hinternet {
    static NEXT: AtomicUsize = AtomicUsize::new(0x5100);
    let h = NEXT.fetch_add(4, Ordering::Relaxed);
    sessions(|s| s.insert(h, Session::default()));
    h
}

pub extern "win64" fn WinHttpCloseHandle(h: Hinternet) -> i32 {
    if fake::owns(h) {
        return i32::from(fake::close(h));
    }
    let Some(session) = sessions(|s| s.remove(&h)) else {
        return fail(ERROR_INVALID_HANDLE, 0);
    };
    if session.callback != 0 && session.notifications & WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING != 0
    {
        // SAFETY: the title's WINHTTP_STATUS_CALLBACK.
        let cb: Callback = unsafe { std::mem::transmute::<usize, Callback>(session.callback) };
        let mut handle = h;
        cb(
            h,
            session.context,
            WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING,
            (&mut handle as *mut usize).cast(),
            8,
        );
    }
    1
}

/// No network: there is no server to reach.
pub extern "win64" fn WinHttpConnect(
    session: Hinternet,
    server: *const u16,
    port: u16,
    _reserved: u32,
) -> Hinternet {
    if !sessions(|s| s.contains_key(&session)) {
        return fail(ERROR_INVALID_HANDLE, 0);
    }
    let name = wide(server).unwrap_or_default();
    if fake::active() {
        let (cb, mask) = sessions(|s| {
            s.get(&session)
                .map(|x| (x.callback, x.notifications))
                .unwrap_or_default()
        });
        return fake::connect(&name, port, cb, mask);
    }
    tracing::info!(server = %name, port, "WinHttpConnect refused: no network");
    fail(ERROR_WINHTTP_CANNOT_CONNECT, 0)
}

pub extern "win64" fn WinHttpSetStatusCallback(
    h: Hinternet,
    callback: usize,
    notifications: u32,
    _reserved: usize,
) -> usize {
    if let Some(old) = fake::set_callback(h, callback, notifications) {
        return old;
    }
    sessions(|s| match s.get_mut(&h) {
        Some(session) => {
            session.notifications = notifications;
            std::mem::replace(&mut session.callback, callback)
        }
        None => fail(ERROR_INVALID_HANDLE, INVALID_CALLBACK),
    })
}

pub extern "win64" fn WinHttpSetOption(
    h: Hinternet,
    option: u32,
    buffer: *const c_void,
    len: u32,
) -> i32 {
    if let Some(ok) = fake::set_option(h, option, buffer, len) {
        return ok;
    }
    sessions(|s| match s.get_mut(&h) {
        Some(session) => {
            if option == WINHTTP_OPTION_CONTEXT_VALUE
                && !buffer.is_null()
                && len as usize >= size_of::<usize>()
            {
                // SAFETY: a DWORD_PTR from the title.
                session.context = unsafe { buffer.cast::<usize>().read_unaligned() };
            }
            1
        }
        None => fail(ERROR_INVALID_HANDLE, 0),
    })
}

pub extern "win64" fn WinHttpQueryOption(
    h: Hinternet,
    _option: u32,
    _buffer: *mut c_void,
    _len: *mut u32,
) -> i32 {
    let known = sessions(|s| s.contains_key(&h));
    fail(
        if known {
            ERROR_WINHTTP_INCORRECT_HANDLE_TYPE
        } else {
            ERROR_INVALID_HANDLE
        },
        0,
    )
}

pub extern "win64" fn WinHttpSetTimeouts(
    h: Hinternet,
    _resolve: i32,
    _connect: i32,
    _send: i32,
    _receive: i32,
) -> i32 {
    if sessions(|s| s.contains_key(&h)) || fake::owns(h) {
        1
    } else {
        fail(ERROR_INVALID_HANDLE, 0)
    }
}

// No connection handle exists, so no request handle can: every request
// function sees an invalid handle.

pub extern "win64" fn WinHttpOpenRequest(
    connect: Hinternet,
    verb: *const u16,
    object: *const u16,
    _version: *const u16,
    _referrer: *const u16,
    _accept: *const *const u16,
    flags: u32,
) -> Hinternet {
    if fake::owns(connect) {
        return fake::open_request(connect, verb, object, flags);
    }
    fail(ERROR_INVALID_HANDLE, 0)
}

pub extern "win64" fn WinHttpAddRequestHeaders(
    request: Hinternet,
    headers: *const u16,
    len: u32,
    _modifiers: u32,
) -> i32 {
    if fake::owns(request) {
        return fake::add_headers(request, headers, len);
    }
    fail(ERROR_INVALID_HANDLE, 0)
}

pub extern "win64" fn WinHttpSendRequest(
    request: Hinternet,
    headers: *const u16,
    headers_len: u32,
    optional: *const c_void,
    optional_len: u32,
    _total: u32,
    context: usize,
) -> i32 {
    if fake::owns(request) {
        return fake::send(
            request,
            headers,
            headers_len,
            optional,
            optional_len,
            context,
        );
    }
    fail(ERROR_INVALID_HANDLE, 0)
}

pub extern "win64" fn WinHttpReceiveResponse(request: Hinternet, _reserved: *mut c_void) -> i32 {
    if fake::owns(request) {
        return fake::receive(request);
    }
    fail(ERROR_INVALID_HANDLE, 0)
}

pub extern "win64" fn WinHttpQueryHeaders(
    request: Hinternet,
    level: u32,
    _name: *const u16,
    buffer: *mut c_void,
    len: *mut u32,
    _index: *mut u32,
) -> i32 {
    if fake::owns(request) {
        return fake::query_headers(request, level, buffer, len);
    }
    fail(ERROR_INVALID_HANDLE, 0)
}

pub extern "win64" fn WinHttpQueryDataAvailable(request: Hinternet, available: *mut u32) -> i32 {
    if fake::owns(request) {
        return fake::available(request, available);
    }
    fail(ERROR_INVALID_HANDLE, 0)
}

pub extern "win64" fn WinHttpReadData(
    request: Hinternet,
    buffer: *mut c_void,
    len: u32,
    read: *mut u32,
) -> i32 {
    if fake::owns(request) {
        return fake::read(request, buffer, len, read);
    }
    fail(ERROR_INVALID_HANDLE, 0)
}

pub extern "win64" fn WinHttpWriteData(
    request: Hinternet,
    buffer: *const c_void,
    len: u32,
    written: *mut u32,
) -> i32 {
    if fake::owns(request) {
        return fake::write(request, buffer, len, written);
    }
    fail(ERROR_INVALID_HANDLE, 0)
}

// ---- URLs ----

pub(super) fn wide(text: *const u16) -> Option<String> {
    // SAFETY: the title passes a NUL-terminated string or null.
    (!text.is_null()).then(|| unsafe {
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(text, len))
    })
}

/// `URL_COMPONENTS`: a pointer and a length per part, plus the scheme
/// number and the port.
#[repr(C)]
pub struct UrlComponents {
    size: u32,
    scheme: *mut u16,
    scheme_len: u32,
    scheme_id: i32,
    host: *mut u16,
    host_len: u32,
    port: u16,
    user: *mut u16,
    user_len: u32,
    password: *mut u16,
    password_len: u32,
    path: *mut u16,
    path_len: u32,
    extra: *mut u16,
    extra_len: u32,
}

/// Where each part of a URL is, in UTF-16 units: `(start, len)`.
#[derive(Debug, PartialEq)]
struct Parts {
    scheme: (usize, usize),
    scheme_id: i32,
    user: (usize, usize),
    password: (usize, usize),
    host: (usize, usize),
    port: u16,
    path: (usize, usize),
    extra: (usize, usize),
}

fn crack(url: &[u16]) -> Result<Parts, u32> {
    let find = |from: usize, to: usize, c: u8| (from..to).find(|&i| url[i] == u16::from(c));
    let colon = find(0, url.len(), b':').ok_or(ERROR_WINHTTP_UNRECOGNIZED_SCHEME)?;
    let scheme = String::from_utf16_lossy(&url[..colon]).to_ascii_lowercase();
    let (scheme_id, default_port) = match scheme.as_str() {
        "http" => (1, 80),
        "https" => (2, 443),
        _ => return Err(ERROR_WINHTTP_UNRECOGNIZED_SCHEME),
    };
    if url.get(colon + 1..colon + 3) != Some(&[u16::from(b'/'), u16::from(b'/')][..]) {
        return Err(ERROR_WINHTTP_INVALID_URL);
    }
    let start = colon + 3;
    let end = (start..url.len())
        .find(|&i| b"/?#".iter().any(|&c| url[i] == u16::from(c)))
        .unwrap_or(url.len());
    let (mut user, mut password) = ((start, 0), (start, 0));
    let mut host_start = start;
    if let Some(at) = (start..end).rev().find(|&i| url[i] == u16::from(b'@')) {
        match find(start, at, b':') {
            Some(c) => {
                user = (start, c - start);
                password = (c + 1, at - c - 1);
            }
            None => user = (start, at - start),
        }
        host_start = at + 1;
    }
    let (host, port) = match find(host_start, end, b':') {
        Some(c) => {
            let digits = String::from_utf16_lossy(&url[c + 1..end]);
            let port = digits
                .parse::<u16>()
                .map_err(|_| ERROR_WINHTTP_INVALID_URL)?;
            ((host_start, c - host_start), port)
        }
        None => ((host_start, end - host_start), default_port),
    };
    if host.1 == 0 {
        return Err(ERROR_WINHTTP_INVALID_URL);
    }
    let extra_start = find(end, url.len(), b'?')
        .or_else(|| find(end, url.len(), b'#'))
        .unwrap_or(url.len());
    Ok(Parts {
        scheme: (0, colon),
        scheme_id,
        user,
        password,
        host,
        port,
        path: (end, extra_start - end),
        extra: (extra_start, url.len() - extra_start),
    })
}

pub extern "win64" fn WinHttpCrackUrl(
    url: *const u16,
    len: u32,
    _flags: u32,
    out: *mut UrlComponents,
) -> i32 {
    if url.is_null() || out.is_null() {
        return fail(ERROR_INVALID_PARAMETER, 0);
    }
    let len = if len == 0 {
        // SAFETY: a NUL-terminated URL when no length is given.
        (0..).take_while(|&i| unsafe { *url.add(i) } != 0).count()
    } else {
        len as usize
    };
    // SAFETY: `len` units of URL.
    let text = unsafe { std::slice::from_raw_parts(url, len) };
    let parts = match crack(text) {
        Ok(p) => p,
        Err(code) => return fail(code, 0),
    };
    // SAFETY: the title's URL_COMPONENTS.
    let c = unsafe { &mut *out };
    if (c.size as usize) < size_of::<UrlComponents>() {
        return fail(ERROR_INVALID_PARAMETER, 0);
    }
    c.scheme_id = parts.scheme_id;
    c.port = parts.port;
    let mut short = false;
    for (ptr, plen, (start, n)) in [
        (&mut c.scheme, &mut c.scheme_len, parts.scheme),
        (&mut c.host, &mut c.host_len, parts.host),
        (&mut c.user, &mut c.user_len, parts.user),
        (&mut c.password, &mut c.password_len, parts.password),
        (&mut c.path, &mut c.path_len, parts.path),
        (&mut c.extra, &mut c.extra_len, parts.extra),
    ] {
        if *plen == 0 {
            continue; // not wanted
        }
        if ptr.is_null() {
            // A pointer into the URL itself.
            *ptr = text[start..].as_ptr() as *mut u16;
            *plen = n as u32;
        } else if (*plen as usize) <= n {
            *plen = n as u32 + 1;
            short = true;
        } else {
            // SAFETY: the title's buffer of `*plen` units, more than `n`.
            unsafe {
                std::ptr::copy_nonoverlapping(text[start..].as_ptr(), *ptr, n);
                *ptr.add(n) = 0;
            }
            *plen = n as u32;
        }
    }
    if short {
        fail(ERROR_INSUFFICIENT_BUFFER, 0)
    } else {
        1
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "winhttp",
        dlls: &["winhttp.dll"],
        exports: vec![
            hle_export!(WinHttpOpen),
            hle_export!(WinHttpCloseHandle),
            hle_export!(WinHttpConnect),
            hle_export!(WinHttpSetStatusCallback),
            hle_export!(WinHttpSetOption),
            hle_export!(WinHttpQueryOption),
            hle_export!(WinHttpSetTimeouts),
            hle_export!(WinHttpOpenRequest),
            hle_export!(WinHttpAddRequestHeaders),
            hle_export!(WinHttpSendRequest),
            hle_export!(WinHttpReceiveResponse),
            hle_export!(WinHttpQueryHeaders),
            hle_export!(WinHttpQueryDataAvailable),
            hle_export!(WinHttpReadData),
            hle_export!(WinHttpWriteData),
            hle_export!(WinHttpCrackUrl),
        ],
    }
}

#[cfg(test)]
mod tests;
