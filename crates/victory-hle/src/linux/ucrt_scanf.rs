//! UCRT `__stdio_common_vsscanf` and `__stdio_common_vswscanf`.
//!
//! Implements C/MSVC `sscanf` parsing over Win64 `va_list` (`*const u64`),
//! including `_CRT_INTERNAL_SCANF_SECURECRT` (`options & 1`) buffer-size args.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

const SECURE_CRT: u64 = 1;

struct VaList {
    next: *const u64,
}

impl VaList {
    unsafe fn word(&mut self) -> u64 {
        if self.next.is_null() {
            return 0;
        }
        let v = unsafe { self.next.read_unaligned() };
        self.next = unsafe { self.next.add(1) };
        v
    }

    unsafe fn ptr<T>(&mut self) -> *mut T {
        unsafe { self.word() as usize as *mut T }
    }
}

/// `__stdio_common_vsscanf`.
pub unsafe extern "win64" fn __stdio_common_vsscanf(
    options: u64,
    buffer: *const c_char,
    buffer_count: usize,
    format: *const c_char,
    _locale: *const c_void,
    arglist: *const u64,
) -> i32 {
    if buffer.is_null() || format.is_null() {
        return -1;
    }
    let input = unsafe { read_narrow(buffer.cast(), buffer_count) };
    let fmt = unsafe { read_narrow(format.cast(), usize::MAX) };
    let mut va = VaList { next: arglist };
    unsafe { scan_bytes(&input, &fmt, (options & SECURE_CRT) != 0, &mut va) }
}

/// `__stdio_common_vswscanf`.
pub unsafe extern "win64" fn __stdio_common_vswscanf(
    options: u64,
    buffer: *const u16,
    buffer_count: usize,
    format: *const u16,
    _locale: *const c_void,
    arglist: *const u64,
) -> i32 {
    if buffer.is_null() || format.is_null() {
        return -1;
    }
    let input = unsafe { read_wide_ascii(buffer, buffer_count) };
    let fmt = unsafe { read_wide_ascii(format, usize::MAX) };
    let mut va = VaList { next: arglist };
    unsafe { scan_bytes(&input, &fmt, (options & SECURE_CRT) != 0, &mut va) }
}

unsafe fn read_narrow(ptr: *const u8, max_len: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < max_len {
        let b = unsafe { *ptr.add(i) };
        if b == 0 {
            break;
        }
        out.push(b);
        i += 1;
    }
    out
}

unsafe fn read_wide_ascii(ptr: *const u16, max_len: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < max_len {
        let u = unsafe { ptr.add(i).read_unaligned() };
        if u == 0 {
            break;
        }
        out.push(u8::try_from(u).unwrap_or(b'?'));
        i += 1;
    }
    out
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

unsafe fn scan_bytes(input: &[u8], fmt: &[u8], secure: bool, va: &mut VaList) -> i32 {
    let mut fi = 0usize;
    let mut ii = 0usize;
    let mut assigned = 0i32;

    while fi < fmt.len() {
        if is_ws(fmt[fi]) {
            while fi < fmt.len() && is_ws(fmt[fi]) {
                fi += 1;
            }
            while ii < input.len() && is_ws(input[ii]) {
                ii += 1;
            }
            continue;
        }
        if fmt[fi] != b'%' {
            if ii >= input.len() || input[ii] != fmt[fi] {
                break;
            }
            fi += 1;
            ii += 1;
            continue;
        }
        fi += 1;
        if fi >= fmt.len() {
            break;
        }
        if fmt[fi] == b'%' {
            if ii >= input.len() || input[ii] != b'%' {
                break;
            }
            fi += 1;
            ii += 1;
            continue;
        }
        let suppress = if fmt[fi] == b'*' {
            fi += 1;
            true
        } else {
            false
        };
        let mut width: Option<usize> = None;
        while fi < fmt.len() && fmt[fi].is_ascii_digit() {
            let d = usize::from(fmt[fi] - b'0');
            width = Some(width.unwrap_or(0) * 10 + d);
            fi += 1;
        }
        let mut bits: u8 = 32;
        let mut is_long_float = false;
        while fi < fmt.len() {
            match fmt[fi] {
                b'h' => {
                    if fmt.get(fi + 1) == Some(&b'h') {
                        bits = 8;
                        fi += 2;
                    } else {
                        bits = 16;
                        fi += 1;
                    }
                }
                b'l' => {
                    if fmt.get(fi + 1) == Some(&b'l') {
                        bits = 64;
                        fi += 2;
                    } else {
                        is_long_float = true;
                        fi += 1;
                    }
                }
                b'I' => {
                    if fmt.get(fi + 1..fi + 3) == Some(b"64") {
                        bits = 64;
                        fi += 3;
                    } else if fmt.get(fi + 1..fi + 3) == Some(b"32") {
                        bits = 32;
                        fi += 3;
                    } else {
                        bits = 64;
                        fi += 1;
                    }
                }
                b'z' | b'j' | b't' => {
                    bits = 64;
                    fi += 1;
                }
                b'L' => {
                    is_long_float = true;
                    fi += 1;
                }
                _ => break,
            }
        }
        if fi >= fmt.len() {
            break;
        }
        let conv = fmt[fi];
        fi += 1;

        match conv {
            b'n' => {
                if !suppress {
                    let dst = unsafe { va.ptr::<u8>() };
                    if !dst.is_null() {
                        unsafe { write_int(dst, bits, ii as i64) };
                    }
                }
            }
            b's' => {
                while ii < input.len() && is_ws(input[ii]) {
                    ii += 1;
                }
                if ii >= input.len() {
                    return if assigned == 0 { -1 } else { assigned };
                }
                let start = ii;
                let max = width.unwrap_or(usize::MAX);
                while ii < input.len() && !is_ws(input[ii]) && ii - start < max {
                    ii += 1;
                }
                let slice = &input[start..ii];
                if !suppress {
                    let dst = unsafe { va.ptr::<u8>() };
                    let cap = if secure {
                        unsafe { va.word() as u32 as usize }
                    } else {
                        usize::MAX
                    };
                    if dst.is_null() || cap == 0 {
                        break;
                    }
                    let take = slice.len().min(cap.saturating_sub(1));
                    unsafe {
                        std::ptr::copy_nonoverlapping(slice.as_ptr(), dst, take);
                        *dst.add(take) = 0;
                    }
                    assigned += 1;
                }
            }
            b'c' => {
                let count = width.unwrap_or(1);
                if ii + count > input.len() {
                    return if assigned == 0 { -1 } else { assigned };
                }
                let slice = &input[ii..ii + count];
                ii += count;
                if !suppress {
                    let dst = unsafe { va.ptr::<u8>() };
                    let cap = if secure {
                        unsafe { va.word() as u32 as usize }
                    } else {
                        usize::MAX
                    };
                    if dst.is_null() || cap < count {
                        break;
                    }
                    unsafe { std::ptr::copy_nonoverlapping(slice.as_ptr(), dst, count) };
                    assigned += 1;
                }
            }
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' | b'p' => {
                while ii < input.len() && is_ws(input[ii]) {
                    ii += 1;
                }
                if ii >= input.len() {
                    return if assigned == 0 { -1 } else { assigned };
                }
                let base = match conv {
                    b'd' | b'u' => 10,
                    b'o' => 8,
                    b'x' | b'X' | b'p' => 16,
                    _ => 0,
                };
                let max = width.unwrap_or(usize::MAX);
                let limit = (ii.saturating_add(max)).min(input.len());
                let Some((val, used)) = parse_int(&input[ii..limit], base) else {
                    break;
                };
                ii += used;
                let write_bits = if conv == b'p' { 64 } else { bits };
                if !suppress {
                    let dst = unsafe { va.ptr::<u8>() };
                    if dst.is_null() {
                        break;
                    }
                    unsafe { write_int(dst, write_bits, val) };
                    assigned += 1;
                }
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                while ii < input.len() && is_ws(input[ii]) {
                    ii += 1;
                }
                if ii >= input.len() {
                    return if assigned == 0 { -1 } else { assigned };
                }
                let max = width.unwrap_or(usize::MAX);
                let limit = (ii.saturating_add(max)).min(input.len());
                let Some((val, used)) = parse_float(&input[ii..limit]) else {
                    break;
                };
                ii += used;
                if !suppress {
                    let dst = unsafe { va.ptr::<u8>() };
                    if dst.is_null() {
                        break;
                    }
                    unsafe {
                        if is_long_float {
                            dst.cast::<f64>().write_unaligned(val);
                        } else {
                            dst.cast::<f32>().write_unaligned(val as f32);
                        }
                    }
                    assigned += 1;
                }
            }
            _ => break,
        }
    }
    assigned
}

unsafe fn write_int(dst: *mut u8, bits: u8, val: i64) {
    unsafe {
        match bits {
            8 => dst.write_unaligned(val as u8),
            16 => dst.cast::<u16>().write_unaligned(val as u16),
            64 => dst.cast::<u64>().write_unaligned(val as u64),
            _ => dst.cast::<u32>().write_unaligned(val as u32),
        }
    }
}

fn parse_int(s: &[u8], mut base: u32) -> Option<(i64, usize)> {
    let mut i = 0usize;
    let neg = if s.get(i) == Some(&b'-') {
        i += 1;
        true
    } else if s.get(i) == Some(&b'+') {
        i += 1;
        false
    } else {
        false
    };
    if (base == 0 || base == 16)
        && s.get(i) == Some(&b'0')
        && s.get(i + 1).is_some_and(|&c| c == b'x' || c == b'X')
    {
        i += 2;
        base = 16;
    } else if base == 0 {
        base = if s.get(i) == Some(&b'0') { 8 } else { 10 };
    }
    let start = i;
    let mut val = 0u64;
    while i < s.len() {
        let d = match s[i] {
            b'0'..=b'9' => u32::from(s[i] - b'0'),
            b'a'..=b'z' => u32::from(s[i] - b'a') + 10,
            b'A'..=b'Z' => u32::from(s[i] - b'A') + 10,
            _ => break,
        };
        if d >= base {
            break;
        }
        val = val.wrapping_mul(u64::from(base)).wrapping_add(u64::from(d));
        i += 1;
    }
    if i == start {
        return None;
    }
    let signed = if neg {
        (val as i64).wrapping_neg()
    } else {
        val as i64
    };
    Some((signed, i))
}

fn parse_float(s: &[u8]) -> Option<(f64, usize)> {
    let mut i = 0usize;
    if matches!(s.get(i), Some(b'+' | b'-')) {
        i += 1;
    }
    let mut digits = 0usize;
    while i < s.len() && s[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if s.get(i) == Some(&b'.') {
        i += 1;
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    if matches!(s.get(i), Some(b'e' | b'E')) {
        let save = i;
        i += 1;
        if matches!(s.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let exp_start = i;
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            i = save;
        }
    }
    let text = std::str::from_utf8(&s[..i]).ok()?;
    let val = text.parse::<f64>().ok()?;
    Some((val, i))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_strings_and_version_numbers() {
        let mut buf = [0u8; 32];
        let args = [buf.as_mut_ptr() as u64];
        let n = unsafe {
            __stdio_common_vsscanf(
                0,
                b"[VERSION_NUMBER]\0".as_ptr().cast(),
                usize::MAX,
                b"%s\0".as_ptr().cast(),
                std::ptr::null(),
                args.as_ptr(),
            )
        };
        assert_eq!(n, 1);
        assert_eq!(&buf[..16], b"[VERSION_NUMBER]");

        let (mut a, mut b, mut c) = (0u32, 0u32, 0u32);
        let args2 = [
            (&raw mut a) as u64,
            (&raw mut b) as u64,
            (&raw mut c) as u64,
        ];
        let n2 = unsafe {
            __stdio_common_vsscanf(
                0,
                b"930.048.020\0".as_ptr().cast(),
                usize::MAX,
                b"%u.%u.%u\0".as_ptr().cast(),
                std::ptr::null(),
                args2.as_ptr(),
            )
        };
        assert_eq!(n2, 3);
        assert_eq!((a, b, c), (930, 48, 20));
    }
}
