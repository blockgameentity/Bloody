//! `VICTORY_ONLINE=fake`: `XUserGetTokenAndSignature` succeeds with a
//! made-up token and signature (nothing leaves the machine; the title's
//! request is only logged). Unset or `off`, the call fails as offline.
//!
//! The result is `XUserGetTokenAndSignatureData` followed by its strings:
//! `{ size_t tokenCount; size_t signatureCount; char* token; char* signature }`
//! with the pointers stored as offsets until the title's buffer is known.

use std::ffi::{c_char, c_void};

use super::text;

/// Whether `VICTORY_ONLINE=fake` is set.
pub fn online() -> bool {
    crate::modules::online_fake()
}

const HEADER: usize = 32;

/// The result bytes for a token request to `url`.
pub fn data(url: &str) -> Vec<u8> {
    let token = format!(
        "XBL3.0 x=9007199254740993;victory-fake-token-for-{}",
        url.len()
    );
    let signature = "AAAAAQHbVictoryFakeSignature==";
    let mut out = vec![0u8; HEADER];
    out[0..8].copy_from_slice(&(token.len() as u64).to_le_bytes());
    out[8..16].copy_from_slice(&(signature.len() as u64).to_le_bytes());
    out[16..24].copy_from_slice(&(HEADER as u64).to_le_bytes());
    out.extend_from_slice(token.as_bytes());
    out.push(0);
    let sig_at = out.len() as u64;
    out[24..32].copy_from_slice(&sig_at.to_le_bytes());
    out.extend_from_slice(signature.as_bytes());
    out.push(0);
    out
}

/// Turns the stored offsets into pointers into `buffer`, and reports it.
pub fn fix_pointers(buffer: *mut c_void, data: *mut *const c_void) {
    if buffer.is_null() {
        return;
    }
    let words = buffer.cast::<u64>();
    // SAFETY: a result of `data()`, copied whole into the title's buffer.
    unsafe {
        for i in [2, 3] {
            let at = words.add(i);
            at.write(at.read() + buffer as u64);
        }
        if !data.is_null() {
            data.write(buffer);
        }
    }
}

/// The request as a line: method, headers, body (what the title signs).
pub fn describe(
    method: Option<String>,
    count: usize,
    headers: *const c_void,
    size: usize,
    body: *const c_void,
) -> String {
    let mut out = format!("{} body={size}B", method.unwrap_or_default());
    if !headers.is_null() {
        for i in 0..count.min(32) {
            // SAFETY: the title passes `count` {name, value} string pairs.
            let pair = unsafe { headers.cast::<[*const c_char; 2]>().add(i).read() };
            out += &format!(
                " [{}: {}]",
                text(pair[0]).unwrap_or_default(),
                text(pair[1]).unwrap_or_default()
            );
        }
    }
    if !body.is_null() && size > 0 {
        // SAFETY: the title's request body of `size` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(body.cast::<u8>(), size.min(512)) };
        out += &format!(" body={:?}", String::from_utf8_lossy(bytes));
    }
    out
}
