//! `winhttp`'s tests: URL cracking and the handle rules.

use super::*;

fn w(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

#[test]
fn sessions_open_and_connections_fail() {
    let s = WinHttpOpen(
        std::ptr::null(),
        1,
        std::ptr::null(),
        std::ptr::null(),
        0x1000_0000,
    );
    assert_ne!(s, 0);
    assert_eq!(WinHttpSetTimeouts(s, 0, 0, 0, 0), 1);
    assert_eq!(WinHttpConnect(s, w("example.com").as_ptr(), 443, 0), 0);
    assert_eq!(teb::last_error(), ERROR_WINHTTP_CANNOT_CONNECT);
    assert_eq!(
        WinHttpOpenRequest(
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            0
        ),
        0
    );
    assert_eq!(teb::last_error(), ERROR_INVALID_HANDLE);
    assert_eq!(WinHttpCloseHandle(s), 1);
    assert_eq!(WinHttpCloseHandle(s), 0);
}

static CLOSED: AtomicUsize = AtomicUsize::new(0);
extern "win64" fn on_status(
    h: Hinternet,
    context: usize,
    status: u32,
    _info: *mut c_void,
    _len: u32,
) {
    assert_eq!(
        (status, context),
        (WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING, 77)
    );
    CLOSED.store(h, Ordering::Relaxed);
}

#[test]
fn closing_an_async_session_calls_back() {
    let s = WinHttpOpen(
        std::ptr::null(),
        1,
        std::ptr::null(),
        std::ptr::null(),
        0x1000_0000,
    );
    assert_eq!(
        WinHttpSetStatusCallback(s, on_status as *const () as usize, 0x800, 0),
        0
    );
    let context = 77usize;
    assert_eq!(
        WinHttpSetOption(
            s,
            WINHTTP_OPTION_CONTEXT_VALUE,
            (&context as *const usize).cast(),
            8
        ),
        1
    );
    assert_eq!(WinHttpCloseHandle(s), 1);
    assert_eq!(CLOSED.load(Ordering::Relaxed), s);
}

#[test]
fn urls_crack_into_their_parts() {
    let url: Vec<u16> = "https://user:pw@example.com:8443/a/b?q=1#f"
        .encode_utf16()
        .collect();
    let p = crack(&url).unwrap();
    let text = |(s, n): (usize, usize)| String::from_utf16_lossy(&url[s..s + n]);
    assert_eq!(p.scheme_id, 2);
    assert_eq!(p.port, 8443);
    assert_eq!(text(p.scheme), "https");
    assert_eq!(text(p.user), "user");
    assert_eq!(text(p.password), "pw");
    assert_eq!(text(p.host), "example.com");
    assert_eq!(text(p.path), "/a/b");
    assert_eq!(text(p.extra), "?q=1#f");
    assert_eq!(
        crack(&"ftp://x".encode_utf16().collect::<Vec<_>>()),
        Err(ERROR_WINHTTP_UNRECOGNIZED_SCHEME)
    );
    let bare = crack(&"http://host".encode_utf16().collect::<Vec<_>>()).unwrap();
    assert_eq!((bare.port, bare.path.1, bare.extra.1), (80, 0, 0));

    // Through the API: one part pointed at, one copied, one too small.
    let full = w("http://example.com/path");
    let mut host = [0u16; 4];
    let mut c = UrlComponents {
        size: size_of::<UrlComponents>() as u32,
        scheme: std::ptr::null_mut(),
        scheme_len: 1,
        scheme_id: 0,
        host: host.as_mut_ptr(),
        host_len: 4,
        port: 0,
        user: std::ptr::null_mut(),
        user_len: 0,
        password: std::ptr::null_mut(),
        password_len: 0,
        path: std::ptr::null_mut(),
        path_len: 1,
        extra: std::ptr::null_mut(),
        extra_len: 0,
    };
    assert_eq!(WinHttpCrackUrl(full.as_ptr(), 0, 0, &mut c), 0);
    assert_eq!(teb::last_error(), ERROR_INSUFFICIENT_BUFFER);
    assert_eq!(c.host_len, 12);
    assert_eq!((c.scheme, c.scheme_len), (full.as_ptr() as *mut u16, 4));
    assert_eq!((c.path_len, c.port, c.scheme_id), (5, 80, 1));
}

#[test]
fn url_components_layout_is_windows() {
    assert_eq!(size_of::<UrlComponents>(), 104);
    assert_eq!(std::mem::offset_of!(UrlComponents, port), 36);
    assert_eq!(std::mem::offset_of!(UrlComponents, extra_len), 96);
}
