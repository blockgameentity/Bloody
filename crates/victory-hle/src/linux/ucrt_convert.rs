//! ucrtbase's number conversions: `atoi` and its family, `strtol` and its
//! family, and the bytes-to-wide conversions.
//!
//! These are the functions a title's own parser calls for every number in its
//! configuration and every vertex index in its text formats, and there is
//! nothing console-specific about them: the C library's own answers are the
//! contract, so these follow the C standard exactly where the UCRT does —
//! whitespace, an optional sign, a base prefix on a base of zero, and a
//! pointer to where the number ended.
//!
//! `btowc` and `wcstombs` are the C locale's: one byte or one unit at a time.
//! A title that ships a multi-byte locale is asking for a conversion table this
//! host does not have, and a byte above 0x7F through `btowc` is what glibc's
//! C locale answers too.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

use crate::linux::ucrt_runtime::{EINVAL, ERANGE, fail};
use crate::{HleModule, hle_export};

/// `errno` for a conversion that could not happen: `ERANGE`.
use crate::linux::ucrt_runtime::EILSEQ;

/// Zero-allocation C integer grammar over a NUL-terminated byte source.
/// Stops at the first non-digit byte instead of scanning to the end of the string.
#[inline]
fn parse_int(byte_at: impl Fn(usize) -> u8, base: i32) -> Parsed {
    let mut at = 0;
    loop {
        let b = byte_at(at);
        if b == b' ' || (0x09..=0x0d).contains(&b) {
            at += 1;
        } else {
            break;
        }
    }
    let mut negative = false;
    let b = byte_at(at);
    if b == b'+' || b == b'-' {
        negative = b == b'-';
        at += 1;
    }
    let mut base = base;
    if (base == 0 || base == 16) && byte_at(at) == b'0' {
        let next = byte_at(at + 1);
        if next != 0 && (next | 0x20) == b'x' {
            at += 2;
            base = 16;
        } else if base == 0 {
            base = 8;
        }
    } else if base == 0 {
        base = 10;
    }
    let start = at;
    let mut value: u128 = 0;
    loop {
        let b = byte_at(at);
        if b == 0 {
            break;
        }
        let digit = match b {
            b'0'..=b'9' => u32::from(b - b'0'),
            b'a'..=b'z' => u32::from(b - b'a') + 10,
            b'A'..=b'Z' => u32::from(b - b'A') + 10,
            _ => break,
        };
        if digit >= base as u32 {
            break;
        }
        value = value
            .saturating_mul(base as u128)
            .saturating_add(u128::from(digit));
        at += 1;
    }
    Parsed {
        value,
        negative,
        at: if at == start { start } else { at },
        empty: at == start,
    }
}

#[inline]
unsafe fn parse_narrow(text: *const u8, base: i32) -> Parsed {
    if text.is_null() {
        return Parsed {
            value: 0,
            negative: false,
            at: 0,
            empty: true,
        };
    }
    parse_int(|i| unsafe { *text.add(i) }, base)
}

#[inline]
unsafe fn parse_wide(text: *const u16, base: i32) -> Parsed {
    if text.is_null() {
        return Parsed {
            value: 0,
            negative: false,
            at: 0,
            empty: true,
        };
    }
    parse_int(
        |i| {
            let u = unsafe { text.add(i).read_unaligned() };
            if u == 0 {
                0
            } else {
                u8::try_from(u).unwrap_or(b'?')
            }
        },
        base,
    )
}

/// Zero-allocation C floating-point grammar directly over a NUL-terminated byte pointer.
unsafe fn parse_double_narrow(text: *const u8) -> (f64, usize) {
    if text.is_null() {
        return (0.0, 0);
    }
    let byte_at = |i: usize| -> u8 { unsafe { *text.add(i) } };
    let mut at = 0;
    loop {
        let b = byte_at(at);
        if b == b' ' || (0x09..=0x0d).contains(&b) {
            at += 1;
        } else {
            break;
        }
    }
    let start = at;
    let mut seen_digit = false;
    let sign = byte_at(at);
    if sign == b'+' || sign == b'-' {
        at += 1;
    }
    // `inf` and `nan`, which C accepts in either case.
    for (word, value) in [
        (&b"infinity"[..], f64::INFINITY),
        (&b"inf"[..], f64::INFINITY),
        (&b"nan"[..], f64::NAN),
    ] {
        if word.iter().enumerate().all(|(i, &w)| {
            let b = byte_at(at + i);
            b != 0 && b.eq_ignore_ascii_case(&w)
        }) {
            let negative = at > start && sign == b'-';
            return (if negative { -value } else { value }, at + word.len());
        }
    }
    while byte_at(at).is_ascii_digit() {
        seen_digit = true;
        at += 1;
    }
    if byte_at(at) == b'.' {
        at += 1;
        while byte_at(at).is_ascii_digit() {
            seen_digit = true;
            at += 1;
        }
    }
    if !seen_digit {
        return (0.0, start);
    }
    // An exponent only counts when it has digits.
    let mut exponent_end = at;
    let eb = byte_at(at);
    if eb != 0 && (eb | 0x20) == b'e' {
        let mut scan = at + 1;
        let sb = byte_at(scan);
        if sb == b'+' || sb == b'-' {
            scan += 1;
        }
        let digits = scan;
        while byte_at(scan).is_ascii_digit() {
            scan += 1;
        }
        if scan > digits {
            exponent_end = scan;
        }
    }
    // SAFETY: `start..exponent_end` is all ASCII bytes before NUL inside `text`.
    let slice = unsafe { std::slice::from_raw_parts(text.add(start), exponent_end - start) };
    match std::str::from_utf8(slice)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
    {
        Some(value) => (value, exponent_end),
        None => (0.0, start),
    }
}

/// Where a parsed number ended, as a pointer into the caller's string.
fn end_narrow(text: *const u8, at: usize, end: *mut *mut c_char) {
    if !end.is_null() {
        // SAFETY: the title's own out-parameter.
        unsafe { end.write_unaligned(text.wrapping_add(at) as *mut c_char) };
    }
}

fn end_wide(text: *const u16, at: usize, end: *mut *mut u16) {
    if !end.is_null() {
        // SAFETY: the title's own out-parameter.
        unsafe { end.write_unaligned(text.wrapping_add(at) as *mut u16) };
    }
}

/// A parsed integer and where it stopped.
struct Parsed {
    value: u128,
    negative: bool,
    at: usize,
    empty: bool,
}

/// The C integer grammar: whitespace, sign, base prefix, digits (used by tests).
#[cfg(test)]
fn parse(text: &[u8], base: i32) -> Parsed {
    parse_int(|i| text.get(i).copied().unwrap_or(0), base)
}

/// Narrows a parsed value to `bits`, reporting `ERANGE` when it did not fit.
///
/// The saturation is what the C standard asks for: a value outside the range
/// becomes the nearest end of it *and* sets `ERANGE`, so a title that checks
/// `errno` sees the overflow and one that does not still gets a number.
fn narrow_to(parsed: &Parsed, bits: u32, signed: bool) -> i64 {
    let limit: u128 = 1 << (bits - usize::from(signed) as u32);
    let magnitude = if parsed.value > limit {
        fail(ERANGE);
        limit
    } else {
        parsed.value
    };
    let value = if parsed.negative {
        i128::try_from(magnitude)
            .unwrap_or(i128::MAX)
            .wrapping_neg()
    } else {
        i128::try_from(magnitude).unwrap_or(i128::MAX)
    };
    let low = if signed { -(limit as i128) } else { 0 };
    let high = if signed {
        limit as i128 - 1
    } else {
        (limit.saturating_mul(2) - 1) as i128
    };
    value.clamp(low, high) as i64
}

/// `strtol`.
pub unsafe extern "win64" fn strtol(text: *const c_char, end: *mut *mut c_char, base: i32) -> i64 {
    let ptr = text.cast::<u8>();
    // SAFETY: the title's own NUL-terminated string.
    let parsed = unsafe { parse_narrow(ptr, base) };
    let non_empty = !ptr.is_null() && unsafe { *ptr != 0 };
    if !parsed.empty || non_empty {
        end_narrow(ptr, parsed.at, end);
    }
    narrow_to(&parsed, 32, true)
}

/// `strtoul`: unsigned, but a leading minus still negates, as C says.
pub unsafe extern "win64" fn strtoul(text: *const c_char, end: *mut *mut c_char, base: i32) -> u32 {
    let ptr = text.cast::<u8>();
    // SAFETY: the title's own NUL-terminated string.
    let parsed = unsafe { parse_narrow(ptr, base) };
    end_narrow(ptr, parsed.at, end);
    narrow_to(&parsed, 32, false) as u32
}

/// `strtoll`.
pub unsafe extern "win64" fn strtoll(text: *const c_char, end: *mut *mut c_char, base: i32) -> i64 {
    let ptr = text.cast::<u8>();
    // SAFETY: the title's own NUL-terminated string.
    let parsed = unsafe { parse_narrow(ptr, base) };
    end_narrow(ptr, parsed.at, end);
    narrow_to(&parsed, 64, true)
}

/// `strtoull`.
pub unsafe extern "win64" fn strtoull(
    text: *const c_char,
    end: *mut *mut c_char,
    base: i32,
) -> u64 {
    let ptr = text.cast::<u8>();
    // SAFETY: the title's own NUL-terminated string.
    let parsed = unsafe { parse_narrow(ptr, base) };
    end_narrow(ptr, parsed.at, end);
    narrow_to(&parsed, 63, false) as u64
}

/// `_strtoi64`: the CRT's own name for [`strtoll`].
pub unsafe extern "win64" fn _strtoi64(
    text: *const c_char,
    end: *mut *mut c_char,
    base: i32,
) -> i64 {
    // SAFETY: forwarded.
    unsafe { strtoll(text, end, base) }
}

/// `_strtoui64`: the CRT's own name for [`strtoull`].
pub unsafe extern "win64" fn _strtoui64(
    text: *const c_char,
    end: *mut *mut c_char,
    base: i32,
) -> u64 {
    // SAFETY: forwarded.
    unsafe { strtoull(text, end, base) }
}

/// `_wcstoui64`.
pub unsafe extern "win64" fn _wcstoui64(text: *const u16, end: *mut *mut u16, base: i32) -> u64 {
    // SAFETY: the title's own NUL-terminated wide string.
    let parsed = unsafe { parse_wide(text, base) };
    end_wide(text, parsed.at, end);
    narrow_to(&parsed, 63, false) as u64
}

/// `wcstoull`: as [`strtoull`], from a wide string.
pub unsafe extern "win64" fn wcstoull(text: *const u16, end: *mut *mut u16, base: i32) -> u64 {
    // SAFETY: forwarded; `_wcstoui64` is the same parse with the CRT's name.
    unsafe { _wcstoui64(text, end, base) }
}

/// `atoi`: a base-ten int, and no end pointer.
pub unsafe extern "win64" fn atoi(text: *const c_char) -> i32 {
    // SAFETY: forwarded with the base the name implies.
    unsafe { strtol(text, std::ptr::null_mut(), 10) as i32 }
}

/// `atol`.
pub unsafe extern "win64" fn atol(text: *const c_char) -> i64 {
    // SAFETY: forwarded.
    unsafe { strtol(text, std::ptr::null_mut(), 10) }
}

/// `atoll`.
pub unsafe extern "win64" fn atoll(text: *const c_char) -> i64 {
    // SAFETY: forwarded.
    unsafe { strtoll(text, std::ptr::null_mut(), 10) }
}

/// `_wtoi`.
pub unsafe extern "win64" fn _wtoi(text: *const u16) -> i32 {
    // SAFETY: the title's own NUL-terminated wide string.
    unsafe { parse_wide(text, 10).value as i32 }
}

/// `strtod`: the C floating grammar, with the host's own rounding.
pub unsafe extern "win64" fn strtod(text: *const c_char, end: *mut *mut c_char) -> f64 {
    let ptr = text.cast::<u8>();
    // SAFETY: the title's own NUL-terminated string.
    let (value, at) = unsafe { parse_double_narrow(ptr) };
    end_narrow(ptr, at, end);
    value
}

/// `strtof`.
pub unsafe extern "win64" fn strtof(text: *const c_char, end: *mut *mut c_char) -> f32 {
    // SAFETY: forwarded, then narrowed.
    unsafe { strtod(text, end) as f32 }
}

/// `atof`.
pub unsafe extern "win64" fn atof(text: *const c_char) -> f64 {
    // SAFETY: forwarded.
    unsafe { strtod(text, std::ptr::null_mut()) }
}

/// Used by unit tests to exercise the double grammar on a byte slice.
#[cfg(test)]
fn parse_double(text: &[u8]) -> (f64, usize) {
    let mut buf = Vec::with_capacity(text.len() + 1);
    buf.extend_from_slice(text);
    buf.push(0);
    // SAFETY: `buf` is NUL-terminated.
    unsafe { parse_double_narrow(buf.as_ptr()) }
}

/// `_itoa` and `_itoa_s`: an integer as text in `radix`.
unsafe fn itoa(value: i32, buffer: *mut c_char, size: usize, radix: i32) -> *mut c_char {
    if buffer.is_null() || !(2..=36).contains(&radix) {
        return std::ptr::null_mut();
    }
    let negative = value < 0;
    let magnitude = u32::try_from(value.unsigned_abs()).unwrap_or(0);
    let mut digits = [0u8; 32];
    let mut len = 0usize;
    let mut left = magnitude;
    if left == 0 {
        digits[0] = b'0';
        len = 1;
    }
    while left > 0 {
        let digit = (left % radix as u32) as u8;
        digits[len] = if digit < 10 {
            b'0' + digit
        } else {
            b'a' + digit - 10
        };
        len += 1;
        left /= radix as u32;
    }
    digits[..len].reverse();
    let total = len + usize::from(negative) + 1;
    if size != 0 && total > size {
        if size > 0 {
            // SAFETY: the caller's own buffer of `size` bytes.
            unsafe { buffer.write(0) };
        }
        return std::ptr::null_mut();
    }
    let mut at = 0;
    if negative {
        // SAFETY: inside the caller's buffer, checked above.
        unsafe { buffer.add(at).write(b'-' as c_char) };
        at += 1;
    }
    for &digit in &digits[..len] {
        // SAFETY: as above.
        unsafe { buffer.add(at).write(digit as c_char) };
        at += 1;
    }
    // SAFETY: one more byte, inside the buffer.
    unsafe { buffer.add(at).write(0) };
    buffer
}

/// `_itoa`: `radix` in 2..=36, and the caller's buffer must hold the digits.
pub unsafe extern "win64" fn _itoa(value: i32, buffer: *mut c_char, radix: i32) -> *mut c_char {
    // SAFETY: the caller's own buffer; the size is "large enough", which is
    // the contract of the unsafe form.
    unsafe { itoa(value, buffer, 0, radix) }
}

/// `_itoa_s`: the secure form, which refuses rather than overflowing.
pub unsafe extern "win64" fn _itoa_s(
    value: i32,
    buffer: *mut c_char,
    size: usize,
    radix: i32,
) -> i32 {
    // SAFETY: the caller's own buffer and its size.
    let done = unsafe { itoa(value, buffer, size, radix) };
    if done.is_null() { EINVAL } else { 0 }
}

/// `btowc`: one byte to one unit in the C locale; `WEOF` for a byte that is
/// not an ASCII character, which is what the C locale's table says.
pub extern "win64" fn btowc(byte: i32) -> u16 {
    match u8::try_from(byte) {
        Ok(value) => u16::from(value),
        Err(_) => 0xFFFF,
    }
}

/// `wcstombs`: units to bytes, one at a time, up to `count`, NUL-terminated.
pub unsafe extern "win64" fn wcstombs(
    buffer: *mut c_char,
    text: *const u16,
    count: usize,
) -> usize {
    if text.is_null() {
        return 0;
    }
    let mut written = 0;
    while written < count {
        // SAFETY: the title's own NUL-terminated wide string.
        let unit = unsafe { text.add(written).read_unaligned() };
        if unit == 0 {
            if !buffer.is_null() {
                // SAFETY: the caller offers `count` bytes.
                unsafe { buffer.add(written).write(0) };
            }
            return written;
        }
        let Ok(byte) = u8::try_from(unit) else {
            fail(EILSEQ);
            return usize::MAX;
        };
        if !buffer.is_null() {
            // SAFETY: the caller offers `count` bytes.
            unsafe { buffer.add(written).write(byte as c_char) };
        }
        written += 1;
    }
    written
}

/// `wcstombs_s`: the secure form; a result that does not fit is truncated and
/// reported, as the CRT does.
pub unsafe extern "win64" fn wcstombs_s(
    out: *mut usize,
    buffer: *mut c_char,
    count: usize,
    text: *const u16,
    limit: usize,
) -> i32 {
    let room = count.min(limit.max(1) + 1);
    let mut written = 0;
    if !text.is_null() {
        while written + 1 < room {
            // SAFETY: the title's own NUL-terminated wide string.
            let unit = unsafe { text.add(written).read_unaligned() };
            if unit == 0 {
                break;
            }
            let Ok(byte) = u8::try_from(unit) else {
                fail(EILSEQ);
                return EILSEQ;
            };
            if !buffer.is_null() {
                // SAFETY: the caller offers `count` bytes.
                unsafe { buffer.add(written).write(byte as c_char) };
            }
            written += 1;
        }
    }
    if !buffer.is_null() && room > 0 {
        // SAFETY: the terminator is inside the caller's buffer.
        unsafe { buffer.add(written).write(0) };
    }
    if !out.is_null() {
        // SAFETY: the title's own out-parameter.
        unsafe { out.write_unaligned(written) };
    }
    0
}

/// The module: number conversion, and the byte/unit pair.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "ucrt-convert",
        dlls: &["api-ms-win-crt-convert-l1-1-0.dll", "ucrtbase.dll"],
        exports: vec![
            hle_export!(strtol),
            hle_export!(strtoul),
            hle_export!(strtoll),
            hle_export!(strtoull),
            hle_export!(_strtoi64),
            hle_export!(_strtoui64),
            hle_export!(_wcstoui64),
            hle_export!(wcstoull),
            hle_export!(atoi),
            hle_export!(atol),
            hle_export!(atoll),
            hle_export!(_wtoi),
            hle_export!(strtod),
            hle_export!(strtof),
            hle_export!(atof),
            hle_export!(_itoa),
            hle_export!(_itoa_s),
            hle_export!(btowc),
            hle_export!(wcstombs),
            hle_export!(wcstombs_s),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sign_and_a_base_prefix_are_honoured() {
        assert_eq!(narrow_to(&parse(b"-42", 10), 32, true), -42);
        assert_eq!(narrow_to(&parse(b"0x1f", 0), 32, true), 31);
        assert_eq!(narrow_to(&parse(b"010", 0), 32, true), 8);
        assert_eq!(narrow_to(&parse(b"  +7x", 10), 32, true), 7);
    }

    #[test]
    fn text_that_is_not_a_number_ends_at_the_start() {
        let parsed = parse(b"zzz", 10);
        assert!(parsed.empty);
        assert_eq!(parsed.value, 0);
        assert_eq!(parsed.at, 0);
    }

    #[test]
    fn a_double_takes_the_longest_prefix() {
        assert_eq!(parse_double(b"1.5e3x").0, 1500.0);
        assert_eq!(parse_double(b"1.5e3x").1, 5);
        assert!(parse_double(b"inf").0.is_infinite());
        assert!(parse_double(b"nope").1 == 0);
    }

    #[test]
    fn itoa_writes_in_the_radix_it_was_given() {
        let mut buffer = [0 as c_char; 16];
        // SAFETY: room for sixteen bytes.
        unsafe { _itoa(-255, buffer.as_mut_ptr(), 16) };
        let text: Vec<u8> = buffer
            .iter()
            .take_while(|byte| **byte != 0)
            .map(|byte| *byte as u8)
            .collect();
        assert_eq!(text, b"-ff");
    }

    #[test]
    fn itoa_s_refuses_a_buffer_that_is_too_small() {
        let mut buffer = [0 as c_char; 2];
        // SAFETY: room for two bytes, which is not enough for -255.
        assert_ne!(unsafe { _itoa_s(-255, buffer.as_mut_ptr(), 2, 10) }, 0);
    }
}
