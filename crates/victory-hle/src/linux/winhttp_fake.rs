//! `VICTORY_ONLINE=fake`: WinHTTP connects to a server made here. Nothing
//! leaves the machine: every request is logged (verb, URL, headers, body) and
//! answered with `VICTORY_ONLINE_HTTP=<status>[:<body>]` (default `503`).
//! Sync and async (status callback) use are both served; callbacks run on a
//! thread of ours, as WinHTTP's do.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use victory_loader::linux::teb;

use super::winhttp::{Callback, Hinternet, wide};

const SENDREQUEST_COMPLETE: u32 = 0x40_0000;
const HEADERS_AVAILABLE: u32 = 0x2_0000;
const DATA_AVAILABLE: u32 = 0x4_0000;
const READ_COMPLETE: u32 = 0x8_0000;
const WRITE_COMPLETE: u32 = 0x10_0000;
const QUERY_STATUS_CODE: u32 = 19;
const QUERY_STATUS_TEXT: u32 = 20;
const QUERY_RAW_HEADERS: u32 = 21;
const QUERY_RAW_HEADERS_CRLF: u32 = 22;
const QUERY_CONTENT_LENGTH: u32 = 5;
const QUERY_FLAG_NUMBER: u32 = 0x2000_0000;
const OPTION_CONTEXT_VALUE: u32 = 45;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_NO_MORE_ITEMS: u32 = 259;

enum Kind {
    Connection { server: String, port: u16 },
    Request(Box<Request>),
}

#[derive(Default)]
struct Request {
    verb: String,
    url: String,
    headers: String,
    body: Vec<u8>,
    callback: usize,
    notifications: u32,
    context: usize,
    answer: Option<(u32, Vec<u8>)>,
    read: usize,
    avail: u32,
    #[allow(dead_code)]
    wrote: u32,
}

static HANDLES: Mutex<Option<HashMap<Hinternet, Kind>>> = Mutex::new(None);
static NEXT: AtomicUsize = AtomicUsize::new(0x7000);

fn handles<R>(f: impl FnOnce(&mut HashMap<Hinternet, Kind>) -> R) -> R {
    f(HANDLES.lock().get_or_insert_with(HashMap::new))
}

pub fn active() -> bool {
    crate::modules::online_fake()
}

/// Whether `h` is one of ours.
pub fn owns(h: Hinternet) -> bool {
    handles(|m| m.contains_key(&h))
}

fn answer_for() -> (u32, Vec<u8>) {
    let v = std::env::var("VICTORY_ONLINE_HTTP").unwrap_or_default();
    let (status, body) = v.split_once(':').unwrap_or((v.as_str(), ""));
    (status.parse().unwrap_or(503), body.as_bytes().to_vec())
}

pub fn connect(server: &str, port: u16, callback: usize, notifications: u32) -> Hinternet {
    let h = NEXT.fetch_add(4, Ordering::Relaxed);
    tracing::info!(server, port, "WinHttpConnect: fake server");
    handles(|m| {
        m.insert(
            h,
            Kind::Connection {
                server: server.into(),
                port,
            },
        );
    });
    // Remembered for the requests opened on it.
    CALLBACK.lock().insert(h, (callback, notifications));
    h
}

static CALLBACK: Mutex<std::collections::BTreeMap<Hinternet, (usize, u32)>> =
    Mutex::new(std::collections::BTreeMap::new());

pub fn open_request(
    conn: Hinternet,
    verb: *const u16,
    object: *const u16,
    flags: u32,
) -> Hinternet {
    let Some((server, port)) = handles(|m| match m.get(&conn) {
        Some(Kind::Connection { server, port }) => Some((server.clone(), *port)),
        _ => None,
    }) else {
        teb::set_last_error(6);
        return 0;
    };
    let secure = flags & 0x0080_0000 != 0;
    let scheme = if secure || port == 443 {
        "https"
    } else {
        "http"
    };
    let port_text = if port == 0 || port == 443 || port == 80 {
        String::new()
    } else {
        format!(":{port}")
    };
    let (callback, notifications) = CALLBACK.lock().get(&conn).copied().unwrap_or((0, 0));
    let request = Request {
        verb: wide(verb).unwrap_or_else(|| "GET".into()),
        url: format!(
            "{scheme}://{server}{port_text}{}",
            wide(object).unwrap_or_default()
        ),
        callback,
        notifications,
        ..Request::default()
    };
    let h = NEXT.fetch_add(4, Ordering::Relaxed);
    handles(|m| m.insert(h, Kind::Request(Box::new(request))));
    h
}

fn with_request<R>(h: Hinternet, f: impl FnOnce(&mut Request) -> R) -> Option<R> {
    handles(|m| match m.get_mut(&h) {
        Some(Kind::Request(r)) => Some(f(r)),
        _ => None,
    })
}

pub fn add_headers(h: Hinternet, headers: *const u16, len: u32) -> i32 {
    let text = if headers.is_null() {
        String::new()
    } else if len == u32::MAX {
        wide(headers).unwrap_or_default()
    } else {
        // SAFETY: `len` UTF-16 units from the title.
        String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(headers, len as usize) })
    };
    let ok = with_request(h, |r| {
        r.headers.push_str(text.trim_end_matches('\0'));
        r.headers.push_str("\r\n");
    });
    i32::from(ok.is_some())
}

fn free_owned_info(status: u32, info: usize) {
    if matches!(status, WRITE_COMPLETE | DATA_AVAILABLE) && info != 0 {
        // SAFETY: owned by this notification (see `write` and `available`).
        drop(unsafe { Box::from_raw(info as *mut u32) });
    }
}

/// Runs `status` for `h` on a thread of ours when the title subscribed.
fn notify(h: Hinternet, status: u32, info: usize, len: u32) {
    let Some((cb, mask, ctx)) = with_request(h, |r| (r.callback, r.notifications, r.context))
    else {
        free_owned_info(status, info);
        return;
    };
    tracing::debug!(
        h,
        status = format_args!("{status:#x}"),
        cb = format_args!("{cb:#x}"),
        mask = format_args!("{mask:#x}"),
        "fake WinHTTP notify"
    );
    if cb == 0 || mask & status == 0 {
        free_owned_info(status, info);
        return;
    }
    std::thread::spawn(move || {
        crate::modules::xasync::guest_thread();
        // SAFETY: the title's WINHTTP_STATUS_CALLBACK.
        let cb: Callback = unsafe { std::mem::transmute::<usize, Callback>(cb) };
        cb(h, ctx, status, info as *mut c_void, len);
        free_owned_info(status, info);
    });
}

pub fn send(
    h: Hinternet,
    headers: *const u16,
    headers_len: u32,
    optional: *const c_void,
    optional_len: u32,
    context: usize,
) -> i32 {
    if !headers.is_null() {
        add_headers(h, headers, headers_len);
    }
    let body = if optional.is_null() || optional_len == 0 {
        Vec::new()
    } else {
        // SAFETY: the title's `optional_len` bytes.
        unsafe { std::slice::from_raw_parts(optional.cast::<u8>(), optional_len as usize) }.to_vec()
    };
    let known = with_request(h, |r| {
        r.body.extend_from_slice(&body);
        if context != 0 {
            r.context = context;
        }
        // Without a body in this call the title writes it with `WriteData`.
        if optional_len > 0 || !r.verb.eq_ignore_ascii_case("POST") {
            log(r);
        }
    });
    if known.is_none() {
        teb::set_last_error(6);
        return 0;
    }
    notify(h, SENDREQUEST_COMPLETE, 0, 0);
    1
}

fn log(r: &mut Request) {
    let body = String::from_utf8_lossy(&r.body[..r.body.len().min(600)]).into_owned();
    tracing::info!(
        verb = %r.verb,
        url = %r.url,
        headers = %r.headers.replace("\r\n", " | "),
        body_len = r.body.len(),
        %body,
        "fake WinHTTP request"
    );
    r.answer = Some(answer_for());
}

pub fn write(h: Hinternet, buffer: *const c_void, len: u32, written: *mut u32) -> i32 {
    let ok = with_request(h, |r| {
        if !buffer.is_null() {
            // SAFETY: the title's `len` bytes.
            r.body.extend_from_slice(unsafe {
                std::slice::from_raw_parts(buffer.cast::<u8>(), len as usize)
            });
        }
    });
    if ok.is_none() {
        teb::set_last_error(6);
        return 0;
    }
    if !written.is_null() {
        // SAFETY: checked non-null.
        unsafe { written.write(len) };
    }
    // The callback runs after the request map is unlocked. A pointer into
    // the stored Request would dangle if another request makes it rehash.
    let cell = Box::into_raw(Box::new(len)) as usize;
    notify(h, WRITE_COMPLETE, cell, 4);
    1
}

pub fn receive(h: Hinternet) -> i32 {
    let ok = with_request(h, |r| {
        if r.answer.is_none() {
            log(r);
        }
    });
    if ok.is_none() {
        teb::set_last_error(6);
        return 0;
    }
    notify(h, HEADERS_AVAILABLE, 0, 0);
    1
}

fn put_wide(text: &str, buffer: *mut c_void, len: *mut u32) -> i32 {
    let units: Vec<u16> = text.encode_utf16().chain([0]).collect();
    let need = (units.len() * 2) as u32;
    if len.is_null() {
        return 0;
    }
    // SAFETY: the title's length cell and, if big enough, its buffer.
    unsafe {
        if buffer.is_null() || len.read() < need {
            len.write(need);
            teb::set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        std::ptr::copy_nonoverlapping(units.as_ptr(), buffer.cast::<u16>(), units.len());
        len.write(need - 2);
    }
    1
}

pub fn query_headers(h: Hinternet, level: u32, buffer: *mut c_void, len: *mut u32) -> i32 {
    let Some(Some((status, body))) = with_request(h, |r| r.answer.clone()) else {
        teb::set_last_error(6);
        return 0;
    };
    let kind = level & !QUERY_FLAG_NUMBER;
    let raw = format!(
        "HTTP/1.1 {status} X\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    if level & QUERY_FLAG_NUMBER != 0 {
        let value = match kind {
            QUERY_STATUS_CODE => status,
            QUERY_CONTENT_LENGTH => body.len() as u32,
            _ => {
                teb::set_last_error(ERROR_NO_MORE_ITEMS);
                return 0;
            }
        };
        if buffer.is_null() || len.is_null() {
            return 0;
        }
        // SAFETY: a DWORD buffer, as the flag asks.
        unsafe {
            buffer.cast::<u32>().write_unaligned(value);
            len.write(4);
        }
        return 1;
    }
    match kind {
        QUERY_STATUS_CODE => put_wide(&status.to_string(), buffer, len),
        QUERY_STATUS_TEXT => put_wide("X", buffer, len),
        QUERY_CONTENT_LENGTH => put_wide(&body.len().to_string(), buffer, len),
        QUERY_RAW_HEADERS | QUERY_RAW_HEADERS_CRLF => put_wide(&raw, buffer, len),
        _ => {
            teb::set_last_error(ERROR_NO_MORE_ITEMS);
            0
        }
    }
}

pub fn available(h: Hinternet, out: *mut u32) -> i32 {
    let Some(n) = with_request(h, |r| {
        let left = r
            .answer
            .as_ref()
            .map_or(0, |a| a.1.len().saturating_sub(r.read)) as u32;
        r.avail = left;
        left
    }) else {
        teb::set_last_error(6);
        return 0;
    };
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(n) };
    }
    let cell = Box::into_raw(Box::new(n)) as usize;
    notify(h, DATA_AVAILABLE, cell, 4);
    1
}

pub fn read(h: Hinternet, buffer: *mut c_void, len: u32, out: *mut u32) -> i32 {
    let Some(n) = with_request(h, |r| {
        let data = r.answer.as_ref().map_or(&[][..], |a| &a.1[..]);
        let n = data.len().saturating_sub(r.read).min(len as usize);
        if !buffer.is_null() {
            // SAFETY: the title's `len` bytes; `n <= len`.
            unsafe {
                std::ptr::copy_nonoverlapping(data[r.read..].as_ptr(), buffer.cast::<u8>(), n)
            };
        }
        r.read += n;
        n as u32
    }) else {
        teb::set_last_error(6);
        return 0;
    };
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(n) };
    }
    notify(h, READ_COMPLETE, buffer as usize, n);
    1
}

pub fn set_option(h: Hinternet, option: u32, buffer: *const c_void, len: u32) -> Option<i32> {
    if owns(h) {
        tracing::debug!(h, option, len, "fake WinHTTP set option");
    }
    with_request(h, |r| {
        if option == OPTION_CONTEXT_VALUE && !buffer.is_null() && len as usize >= 8 {
            // SAFETY: a DWORD_PTR from the title.
            r.context = unsafe { buffer.cast::<usize>().read_unaligned() };
        }
        1
    })
    .or_else(|| owns(h).then_some(1))
}

pub fn set_callback(h: Hinternet, callback: usize, notifications: u32) -> Option<usize> {
    if let Some(old) = with_request(h, |r| {
        r.notifications = notifications;
        std::mem::replace(&mut r.callback, callback)
    }) {
        return Some(old);
    }
    owns(h).then(|| {
        let old = CALLBACK.lock().insert(h, (callback, notifications));
        old.map_or(0, |o| o.0)
    })
}

pub fn close(h: Hinternet) -> bool {
    CALLBACK.lock().remove(&h);
    let Some(kind) = handles(|m| m.remove(&h)) else {
        return false;
    };
    if let Kind::Request(r) = kind
        && r.callback != 0
        && r.notifications & 0x800 != 0
    {
        // HANDLE_CLOSING, on the closing thread as WinHTTP does it.
        // SAFETY: the title's WINHTTP_STATUS_CALLBACK.
        let cb: Callback = unsafe { std::mem::transmute::<usize, Callback>(r.callback) };
        let mut handle = h;
        cb(h, r.context, 0x800, (&raw mut handle).cast(), 8);
    }
    true
}
