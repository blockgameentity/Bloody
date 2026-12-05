//! Localisation: the locale and code page, the string comparisons and the
//! message formatting.
//!
//! A title asks for these at start-up to pick its language, and its answer is
//! what "en-US" is on this host: the C locale's tables, one code page (UTF-8,
//! with `CP_ACP` reporting it), and comparisons that are the ordinal ones.
//! That is not a missing feature — it is the locale a program gets when it
//! asks for nothing, and it keeps a title's own text path working exactly.
//!
//! `FormatMessageA` is the interesting one: it formats the *system*'s message
//! text for an error code, and the text a title shows for a missing file is
//! that message. The strings here are our own, and they say the same thing.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use victory_loader::linux::teb;

use crate::{HleModule, hle_export};

/// `CSTR_LESS_THAN`, `CSTR_EQUAL`, `CSTR_GREATER_THAN`.
const LESS: i32 = 1;
const EQUAL: i32 = 2;
const GREATER: i32 = 3;

/// `CP_ACP` and `CP_OEMCP` are this host's UTF-8.
const CP_UTF8: u32 = 65001;
/// `CT_CTYPE1`: the character classes `GetStringTypeW` reports.
const CT_CTYPE1: u32 = 1;
/// The class bits, as the CRT defines them.
const C1_UPPER: u16 = 0x0001;
const C1_LOWER: u16 = 0x0002;
const C1_DIGIT: u16 = 0x0004;
const C1_SPACE: u16 = 0x0008;
const C1_PUNCT: u16 = 0x0010;
const C1_CNTRL: u16 = 0x0020;
const C1_BLANK: u16 = 0x0040;
const C1_XDIGIT: u16 = 0x0080;
const C1_ALPHA: u16 = 0x0100;

/// `CPINFO`: the four words a code page advertises.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CodePageInfo {
    pub max_char_size: u32,
    pub default_char: [u8; 2],
    pub lead_byte: [u8; 12],
}

/// `LOCALE_NAME_MAX_LENGTH`.
const LOCALE_NAME_MAX_LENGTH: u32 = 85;
/// `ERROR_INSUFFICIENT_BUFFER`.
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
/// `ERROR_INVALID_PARAMETER`.
const ERROR_INVALID_PARAMETER: u32 = 87;
/// `ERROR_SUCCESS`.
#[allow(dead_code)]
const ERROR_SUCCESS: u32 = 0;

/// Reads a wide string.
fn wide(text: *const u16, count: i32) -> Vec<u16> {
    if text.is_null() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut at = 0usize;
    loop {
        if count >= 0 && at as i32 >= count {
            break;
        }
        // SAFETY: the title's own string, `count` units or NUL-terminated.
        let unit = unsafe { text.add(at).read_unaligned() };
        if unit == 0 && count < 0 {
            break;
        }
        out.push(unit);
        at += 1;
        if count >= 0 && at as i32 >= count {
            break;
        }
    }
    out
}

/// Folds the ASCII letters, which is the C locale's case mapping.
fn fold(unit: u16) -> u16 {
    match unit {
        0x41..=0x5A => unit + 0x20,
        _ => unit,
    }
}

/// The class bits of one unit.
fn classes(unit: u16) -> u16 {
    let ascii = u8::try_from(unit).ok();
    let mut bits = 0u16;
    if let Some(byte) = ascii {
        if byte.is_ascii_uppercase() {
            bits |= C1_UPPER;
        }
        if byte.is_ascii_lowercase() {
            bits |= C1_LOWER;
        }
        if byte.is_ascii_digit() {
            bits |= C1_DIGIT;
            bits |= C1_XDIGIT;
        }
        if byte.is_ascii_hexdigit() {
            bits |= C1_XDIGIT;
        }
        if matches!(byte, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
            bits |= C1_SPACE;
        }
        if matches!(byte, b' ' | b'\t') {
            bits |= C1_BLANK;
        }
        if byte.is_ascii_control() {
            bits |= C1_CNTRL;
        }
        if byte.is_ascii_punctuation() {
            bits |= C1_PUNCT;
        }
        if byte.is_ascii_alphabetic() {
            bits |= C1_ALPHA;
        }
    }
    bits
}

/// `CompareStringEx`: the ordinal comparison, folded when asked.
pub unsafe extern "win64" fn CompareStringEx(
    _locale: *const u16,
    flags: u32,
    first: *const u16,
    first_count: i32,
    second: *const u16,
    second_count: i32,
    _version: *mut c_void,
    _reserved: *mut c_void,
    _parameter: isize,
) -> i32 {
    let left = wide(first, first_count);
    let right = wide(second, second_count);
    // `NORM_IGNORECASE` is 1.
    let fold_case = flags & 1 != 0;
    for index in 0..left.len().max(right.len()) {
        let a = left
            .get(index)
            .copied()
            .map(|u| if fold_case { fold(u) } else { u });
        let b = right
            .get(index)
            .copied()
            .map(|u| if fold_case { fold(u) } else { u });
        match a.cmp(&b) {
            std::cmp::Ordering::Less => return LESS,
            std::cmp::Ordering::Greater => return GREATER,
            std::cmp::Ordering::Equal => {}
        }
    }
    EQUAL
}

/// `LCMapStringEx`: the case mapping, which the C locale does per unit.
pub unsafe extern "win64" fn LCMapStringEx(
    _locale: *const u16,
    flags: u32,
    source: *const u16,
    source_count: i32,
    destination: *mut u16,
    destination_count: i32,
    _version: *mut c_void,
    _reserved: *mut c_void,
    _parameter: isize,
) -> i32 {
    let units = wide(source, source_count);
    // `LCMAP_UPPERCASE` is 0x200, `LCMAP_LOWERCASE` is 0x100.
    let mapped: Vec<u16> = units
        .iter()
        .map(|unit| {
            if flags & 0x200 != 0 {
                match *unit {
                    0x61..=0x7A => *unit - 0x20,
                    other => other,
                }
            } else if flags & 0x100 != 0 {
                fold(*unit)
            } else {
                *unit
            }
        })
        .collect();
    if destination.is_null() || destination_count <= 0 {
        return (mapped.len() + 1) as i32;
    }
    let copy = mapped.len().min(destination_count as usize - 1);
    for (index, unit) in mapped.iter().take(copy).enumerate() {
        // SAFETY: the caller offers `destination_count` units.
        unsafe { destination.add(index).write_unaligned(*unit) };
    }
    // SAFETY: one terminator inside the buffer.
    unsafe { destination.add(copy).write_unaligned(0) };
    copy as i32
}

/// `GetStringTypeW`: the character classes, one per unit.
pub unsafe extern "win64" fn GetStringTypeW(
    kind: u32,
    source: *const u16,
    count: i32,
    out: *mut u16,
) -> i32 {
    if kind != CT_CTYPE1 || out.is_null() {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let units = wide(source, count);
    for (index, unit) in units.iter().enumerate() {
        // SAFETY: the caller offers as many words as there are units.
        unsafe { out.add(index).write_unaligned(classes(*unit)) };
    }
    1
}

/// `GetCPInfo`: the code page's shape — one byte per character, `?` for a
/// byte it cannot represent.
pub unsafe extern "win64" fn GetCPInfo(code_page: u32, info: *mut CodePageInfo) -> i32 {
    if info.is_null() || !matches!(code_page, 0 | 1 | 2 | 3 | 65001) {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let _ = CP_UTF8;
    let filled = CodePageInfo {
        max_char_size: 1,
        default_char: [b'?', 0],
        lead_byte: [0; 12],
    };
    // SAFETY: the caller passes its own structure.
    unsafe { info.write_unaligned(filled) };
    1
}

/// `GetLocaleInfoEx`: this host's locale is `en-US` in the invariant sense,
/// and every measurement is its English one.
pub unsafe extern "win64" fn GetLocaleInfoEx(
    _locale: *const u16,
    kind: u32,
    out: *mut u16,
    count: i32,
) -> i32 {
    // The `LOCALE_S*` names a title asks for, and their invariant answers.
    let text: &str = match kind & 0xFFFF {
        0x0002 => "English",       // LOCALE_SLANGUAGE
        0x0001 => "en-US",         // LOCALE_SNAME
        0x0059 => "United States", // LOCALE_SCOUNTRY
        0x1003 => "MM/dd/yyyy",    // LOCALE_SSHORTDATE
        0x1006 => "h:mm:ss tt",    // LOCALE_STIMEFORMAT
        0x000E => "AM",            // LOCALE_S1159
        0x000F => "PM",            // LOCALE_S2359
        0x0004 => "3",             // LOCALE_SGROUPING
        0x0014 => "2",             // LOCALE_IDIGITS
        0x000D => ",",             // LOCALE_STHOUSAND
        0x0016 => ".",             // LOCALE_SDECIMAL
        _ => "",
    };
    let units: Vec<u16> = text.encode_utf16().collect();
    if out.is_null() || count <= 0 {
        return (units.len() + 1) as i32;
    }
    let copy = units.len().min(count as usize - 1);
    for (index, unit) in units.iter().take(copy).enumerate() {
        // SAFETY: the caller offers `count` units.
        unsafe { out.add(index).write_unaligned(*unit) };
    }
    // SAFETY: one terminator inside the buffer.
    unsafe { out.add(copy).write_unaligned(0) };
    (copy + 1) as i32
}

/// `GetUserDefaultLocaleName`: `en-US`.
pub unsafe extern "win64" fn GetUserDefaultLocaleName(out: *mut u16, count: i32) -> i32 {
    let name: Vec<u16> = "en-US".encode_utf16().chain([0]).collect();
    if out.is_null() || count <= 0 || (count as usize) < name.len() {
        teb::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    for (index, unit) in name.iter().enumerate() {
        // SAFETY: the caller offers `count` units, checked above.
        unsafe { out.add(index).write_unaligned(*unit) };
    }
    name.len() as i32
}

/// `GetUserDefaultGeoName`: the same country, by its ISO code.
pub unsafe extern "win64" fn GetUserDefaultGeoName(out: *mut u16, count: i32) -> i32 {
    let name: Vec<u16> = "US".encode_utf16().chain([0]).collect();
    if out.is_null() || (count as usize) < name.len() {
        teb::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    for (index, unit) in name.iter().enumerate() {
        // SAFETY: the caller offers `count` units, checked above.
        unsafe { out.add(index).write_unaligned(*unit) };
    }
    name.len() as i32
}

/// `LocaleNameToLCID`: `en-US`'s numeric id, which is `0x0409`.
pub unsafe extern "win64" fn LocaleNameToLCID(name: *const u16, _flags: u32) -> u32 {
    let units = wide(name, -1);
    let text = String::from_utf16_lossy(&units).to_ascii_lowercase();
    if text.starts_with("en") {
        0x0409
    } else {
        0x0409
    }
}

/// `FormatMessageA`: the system's own text for an error code.
///
/// A title shows this text in a failure dialog; ours is the same sentence in
/// the same words, and `FORMAT_MESSAGE_SYSTEM_MESSAGE` (0x1000) is ignored
/// because there is no message table to read.
pub unsafe extern "win64" fn FormatMessageA(
    flags: u32,
    _source: *const c_void,
    id: u32,
    _language: u32,
    buffer: *mut u8,
    size: u32,
    arguments: *const *const u8,
) -> u32 {
    // A title may also pass its own message in `source` (0x200: from a
    // module's table, which we do not have) — only the `%1` insertion is
    // shared, and that is all that matters here.
    let text = if flags & 0x0200 != 0 {
        // The caller's own format string, with no arguments resolved.
        "an error".to_owned()
    } else {
        system_message(id)
    };
    let _ = arguments;
    let bytes = text.as_bytes();
    if buffer.is_null() || (size as usize) < bytes.len() + 1 {
        teb::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return (bytes.len() + 1) as u32;
    }
    for (index, byte) in bytes.iter().enumerate() {
        // SAFETY: the caller offers `size` bytes, checked above.
        unsafe { buffer.add(index).write_unaligned(*byte) };
    }
    // SAFETY: one terminator inside the buffer.
    unsafe { buffer.add(bytes.len()).write_unaligned(0) };
    bytes.len() as u32
}

/// The text for an error code: the sentence a failing call leads with.
fn system_message(id: u32) -> String {
    let text = match id {
        2 => "The system cannot find the file specified.",
        3 => "The system cannot find the path specified.",
        5 => "Access is denied.",
        6 => "The handle is invalid.",
        8 => "Not enough memory resources are available to process this command.",
        12 => "The access code is invalid.",
        13 => "The data is invalid.",
        14 => "Not enough storage is available to complete this operation.",
        18 => "There are no more files.",
        19 => "The media is write protected.",
        21 => "The device is not ready.",
        32 => "The process cannot access the file because it is being used by another process.",
        38 => "Reached the end of the file.",
        39 => "The disk is full.",
        50 => "The request is not supported.",
        87 => "The parameter is incorrect.",
        122 => "The data area passed to a system call is too small.",
        126 => "The specified module could not be found.",
        127 => "The specified procedure could not be found.",
        145 => "The directory is not empty.",
        183 => "Cannot create a file when that file already exists.",
        1008 => "An attempt was made to reference a token that does not exist.",
        1009 => "The configuration registry key is not found.",
        1265 => "The system cannot find the message id specified.",
        1813 => "The specified resource type cannot be found in the image file.",
        _ => return format!("Unknown error (0x{id:x})."),
    };
    text.to_owned()
}

/// `GetDateFormatEx`: `MM/dd/yyyy`, or whatever the caller's format asks for
/// that is a literal.
pub unsafe extern "win64" fn GetDateFormatEx(
    _locale: *const u16,
    flags: u32,
    time: *const c_void,
    format: *const u16,
    out: *mut u16,
    count: i32,
    _calendar: *const u16,
) -> i32 {
    let _ = flags;
    // The date comes from the caller's own SYSTEMTIME.
    let at = time.cast::<crate::linux::w32_file::SystemTime>();
    let (year, month, day) = if at.is_null() {
        (1970, 1, 1)
    } else {
        // SAFETY: the caller passes its own SYSTEMTIME.
        let value = unsafe { at.read_unaligned() };
        (value.year, value.month, value.day)
    };
    let template = if format.is_null() {
        "MM/dd/yyyy".to_owned()
    } else {
        String::from_utf16_lossy(&wide(format, -1))
    };
    let text = template
        .replace("yyyy", &format!("{year:04}"))
        .replace("MM", &format!("{month:02}"))
        .replace("dd", &format!("{day:02}"));
    write_text(&text, out, count)
}

/// `GetTimeFormatEx`: `h:mm:ss tt`, or the caller's own literal.
pub unsafe extern "win64" fn GetTimeFormatEx(
    _locale: *const u16,
    flags: u32,
    time: *const c_void,
    format: *const u16,
    out: *mut u16,
    count: i32,
) -> i32 {
    let _ = flags;
    let at = time.cast::<crate::linux::w32_file::SystemTime>();
    let (hour, minute, second) = if at.is_null() {
        (0, 0, 0)
    } else {
        // SAFETY: the caller passes its own SYSTEMTIME.
        let value = unsafe { at.read_unaligned() };
        (value.hour, value.minute, value.second)
    };
    let template = if format.is_null() {
        "h:mm:ss tt".to_owned()
    } else {
        String::from_utf16_lossy(&wide(format, -1))
    };
    let meridiem = if hour >= 12 { "PM" } else { "AM" };
    let hour12 = match hour % 12 {
        0 => 12,
        other => other,
    };
    let text = template
        .replace("tt", meridiem)
        .replace("hh", &format!("{hour:02}"))
        .replace("h", &hour12.to_string())
        .replace("mm", &format!("{minute:02}"))
        .replace("ss", &format!("{second:02}"));
    write_text(&text, out, count)
}

/// Writes `text` into a caller's wide buffer, answering the count written.
fn write_text(text: &str, out: *mut u16, count: i32) -> i32 {
    let units: Vec<u16> = text.encode_utf16().collect();
    if out.is_null() || count <= 0 {
        return (units.len() + 1) as i32;
    }
    if (count as usize) < units.len() + 1 {
        teb::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    for (index, unit) in units.iter().enumerate() {
        // SAFETY: the caller offers `count` units, checked above.
        unsafe { out.add(index).write_unaligned(*unit) };
    }
    // SAFETY: one terminator inside the buffer.
    unsafe { out.add(units.len()).write_unaligned(0) };
    (units.len() + 1) as i32
}

/// The module: the locale, the code pages and the message text.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "w32-localization",
        dlls: &[
            "kernel32.dll",
            "api-ms-win-core-localization-l1-2-0.dll",
            "api-ms-win-core-localization-l1-2-1.dll",
            "api-ms-win-core-localization-l1-2-2.dll",
            "api-ms-win-core-localization-l1-2-3.dll",
            "api-ms-win-core-localization-obsolete-l1-2-0.dll",
            "api-ms-win-core-string-l1-1-0.dll",
            "api-ms-win-core-string-l2-1-0.dll",
            "api-ms-win-core-datetime-l1-1-1.dll",
            "api-ms-win-core-datetime-l1-2-0.dll",
        ],
        exports: vec![
            hle_export!(CompareStringEx),
            hle_export!(LCMapStringEx),
            hle_export!(GetStringTypeW),
            hle_export!(GetCPInfo),
            hle_export!(GetLocaleInfoEx),
            hle_export!(GetUserDefaultLocaleName),
            hle_export!(GetUserDefaultGeoName),
            hle_export!(LocaleNameToLCID),
            hle_export!(FormatMessageA),
            hle_export!(GetDateFormatEx),
            hle_export!(GetTimeFormatEx),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The comparison answers the three `CSTR_*` words, not `strcmp`'s numbers.
    #[test]
    fn a_comparison_answers_the_three_words() {
        let left: Vec<u16> = "abc".encode_utf16().chain([0]).collect();
        let right: Vec<u16> = "abd".encode_utf16().chain([0]).collect();
        // SAFETY: three NUL-terminated strings, one of them twice.
        let answer = unsafe {
            CompareStringEx(
                std::ptr::null(),
                0,
                left.as_ptr(),
                -1,
                right.as_ptr(),
                -1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(answer, LESS);
    }

    /// Case folding is what `NORM_IGNORECASE` adds.
    #[test]
    fn ignoring_case_makes_them_equal() {
        let left: Vec<u16> = "ABC".encode_utf16().chain([0]).collect();
        let right: Vec<u16> = "abc".encode_utf16().chain([0]).collect();
        // SAFETY: as above.
        let answer = unsafe {
            CompareStringEx(
                std::ptr::null(),
                1,
                left.as_ptr(),
                -1,
                right.as_ptr(),
                -1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(answer, EQUAL);
    }

    /// The character classes are the CRT's bits.
    #[test]
    fn a_character_has_its_classes() {
        assert_eq!(classes(u16::from(b'A')) & C1_UPPER, C1_UPPER);
        assert_eq!(classes(u16::from(b'7')) & C1_DIGIT, C1_DIGIT);
        assert_eq!(classes(u16::from(b' ')) & C1_SPACE, C1_SPACE);
        assert_eq!(classes(u16::from(b',')) & C1_PUNCT, C1_PUNCT);
        assert_eq!(classes(u16::from(b'e')) & C1_ALPHA, C1_ALPHA);
    }

    /// The system's own text for the commonest failure.
    #[test]
    fn a_missing_file_has_its_sentence() {
        assert_eq!(
            system_message(2),
            "The system cannot find the file specified."
        );
        assert!(system_message(0x1234).contains("0x1234"));
    }
}
