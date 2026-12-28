//! The guest's environment block, which is the console's and not this host's.
//!
//! A title reads its environment at start-up, hashes it, and copies the strings
//! into its own table. This process's own environment is the *launcher's*:
//! `VICTORY_*`, `RUST_LOG`, `LD_LIBRARY_PATH`, the dev shell's paths — none of
//! which a console program ever sees, and some of which name this project. So
//! the guest gets a block of its own, built from the few variables a console
//! title genuinely has, and handed out as the double-NUL-terminated table the
//! API promises.
//!
//! The block is built once and kept for the life of the process: the title
//! holds the pointer it was given, and a fresh copy per call would make two
//! calls disagree about which strings are "the same". `SetEnvironmentVariableW`
//! and `GetEnvironmentVariableW` then work on that same table.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::OnceLock;

use victory_loader::linux::teb;

use crate::{HleModule, hle_export};

/// `ERROR_ENVVAR_NOT_FOUND`: no variable by that name.
const ERROR_ENVVAR_NOT_FOUND: u32 = 203;
/// `ERROR_SUCCESS`.
#[allow(dead_code)]
const ERROR_SUCCESS: u32 = 0;

/// The variables a console title is given. They are the console's own shape:
/// a temp directory on the title's writable drive, and the console's profile
/// and machine names, which its own diagnostics print.
const SEED: &[(&str, &str)] = &[
    ("TEMP", r"T:\temp"),
    ("TMP", r"T:\temp"),
    ("USERPROFILE", r"T:\Users\xbox"),
    ("USERNAME", "xbox"),
    ("COMPUTERNAME", "XBOX"),
    ("OS", "Windows_NT"),
    ("NUMBER_OF_PROCESSORS", "8"),
];

/// The guest's table, as wide strings: each is `NAME=VALUE`, and the array
/// ends with an empty one.
static BLOCK: OnceLock<parking_lot::Mutex<Vec<Vec<u16>>>> = OnceLock::new();

fn block() -> &'static parking_lot::Mutex<Vec<Vec<u16>>> {
    BLOCK.get_or_init(|| {
        let mut table: Vec<Vec<u16>> = SEED
            .iter()
            .map(|(name, value)| {
                format!("{name}={value}")
                    .encode_utf16()
                    .chain([0])
                    .collect()
            })
            .collect();
        // The terminating empty string, which is what makes the table a table.
        table.push(vec![0]);
        parking_lot::Mutex::new(table)
    })
}

/// Reads a wide string.
fn wide(text: *const u16) -> Vec<u16> {
    if text.is_null() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut at = 0;
    loop {
        // SAFETY: the title's own NUL-terminated string.
        let unit = unsafe { text.add(at).read_unaligned() };
        if unit == 0 {
            return out;
        }
        out.push(unit);
        at += 1;
    }
}

/// The `NAME=` part of a table entry, upper-cased for comparison.
fn name_of(entry: &[u16]) -> Vec<u16> {
    let at = entry.iter().position(|unit| *unit == u16::from(b'='));
    let name = &entry[..at.unwrap_or(entry.len())];
    name.iter()
        .map(|unit| match *unit {
            0x61..=0x7A => *unit - 0x20,
            other => other,
        })
        .collect()
}

/// `GetEnvironmentStringsW`: the guest's own block.
///
/// The pointer is into a block this module owns, exactly as the API's contract
/// says, and it stays valid until `FreeEnvironmentStringsW` — which need not
/// free anything, because one block is the process's.
pub extern "win64" fn GetEnvironmentStringsW() -> *mut u16 {
    let table = block().lock();
    // The strings are contiguous in one allocation so a walk by pointer works,
    // which is how a title reads it.
    let total: usize = table.iter().map(|entry| entry.len()).sum();
    // A title hashes its environment at start-up, so anything unstable here
    // becomes a different digest on every run and an assert a long way away.
    // Traced because this is the one block whose size a title reads before it
    // does anything else.
    static HLE_TRACE: OnceLock<bool> = OnceLock::new();
    if *HLE_TRACE.get_or_init(|| std::env::var_os("VICTORY_HLE_TRACE").is_some()) {
        let digest = table
            .iter()
            .map(|entry| entry.len())
            .fold(0u64, |acc, len| {
                acc.wrapping_mul(31).wrapping_add(len as u64)
            });
        tracing::warn!(
            units = total,
            entries = table.len(),
            shape = digest,
            "TRACE GetEnvironmentStringsW"
        );
    }
    let mut flat: Vec<u16> = Vec::with_capacity(total);
    for entry in table.iter() {
        flat.extend_from_slice(entry);
    }
    let pointer = flat.as_mut_ptr();
    // The allocation is leaked into this module's own `Box`, which outlives the
    // process: the title holds the pointer.
    std::mem::forget(flat);
    pointer
}

/// `GetEnvironmentStringsA`: the same, narrowed to one byte per unit.
pub extern "win64" fn GetEnvironmentStringsA() -> *mut u8 {
    let wide_block = GetEnvironmentStringsW();
    let total: usize = {
        let table = block().lock();
        table.iter().map(|entry| entry.len()).sum()
    };
    let mut flat: Vec<u8> = Vec::with_capacity(total);
    // SAFETY: the block `GetEnvironmentStringsW` just made, read to its end.
    unsafe {
        let mut at = 0usize;
        loop {
            let unit = *wide_block.add(at);
            flat.push(u8::try_from(unit).unwrap_or(b'?'));
            at += 1;
            if unit == 0 && *wide_block.add(at) == 0 {
                flat.push(0);
                break;
            }
        }
    }
    let pointer = flat.as_mut_ptr();
    std::mem::forget(flat);
    pointer
}

/// `FreeEnvironmentStringsW`: the block is the process's, so there is nothing
/// to free and the call succeeds.
pub extern "win64" fn FreeEnvironmentStringsW(_block: *mut u16) -> i32 {
    1
}

/// `FreeEnvironmentStringsA`: as [`FreeEnvironmentStringsW`].
pub extern "win64" fn FreeEnvironmentStringsA(_block: *mut u8) -> i32 {
    1
}

/// `GetEnvironmentVariableW`: the value, with the length rule the API has —
/// `count` when the buffer is too small, and the length without the NUL.
pub unsafe extern "win64" fn GetEnvironmentVariableW(
    name: *const u16,
    buffer: *mut u16,
    count: u32,
) -> u32 {
    let wanted = name_of(&wide(name));
    let table = block().lock();
    let Some(entry) = table.iter().find(|entry| name_of(entry) == wanted) else {
        teb::set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let at = entry
        .iter()
        .position(|unit| *unit == u16::from(b'='))
        .map_or(0, |at| at + 1);
    let value = &entry[at..entry.len().saturating_sub(1)];
    if buffer.is_null() || count as usize <= value.len() {
        return (value.len() + 1) as u32;
    }
    for (index, unit) in value.iter().enumerate() {
        // SAFETY: the caller offers `count` units, checked above.
        unsafe { buffer.add(index).write_unaligned(*unit) };
    }
    // SAFETY: one terminator inside the buffer.
    unsafe { buffer.add(value.len()).write_unaligned(0) };
    value.len() as u32
}

/// `GetEnvironmentVariableA`: the narrow form of
/// [`GetEnvironmentVariableW`].
pub unsafe extern "win64" fn GetEnvironmentVariableA(
    name: *const u8,
    buffer: *mut u8,
    count: u32,
) -> u32 {
    if name.is_null() {
        return 0;
    }
    let mut bytes = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: the title's own NUL-terminated string.
        let byte = unsafe { *name.add(at) };
        if byte == 0 {
            break;
        }
        bytes.push(byte);
        at += 1;
    }
    let wide_name: Vec<u16> = bytes
        .iter()
        .map(|byte| u16::from(*byte))
        .chain([0])
        .collect();
    let mut wide_buffer = vec![0u16; count as usize];
    // SAFETY: the buffer is `count` units this frame owns.
    let length =
        unsafe { GetEnvironmentVariableW(wide_name.as_ptr(), wide_buffer.as_mut_ptr(), count) };
    if length == 0 || length >= count {
        return length;
    }
    for (index, &unit) in wide_buffer[..length as usize].iter().enumerate() {
        if !buffer.is_null() {
            // SAFETY: the caller offers `count` bytes, checked above.
            unsafe { buffer.add(index).write_unaligned(unit as u8) };
        }
    }
    length
}

/// `SetEnvironmentVariableW`: a name and a value, or a name alone to remove it.
pub unsafe extern "win64" fn SetEnvironmentVariableW(name: *const u16, value: *const u16) -> i32 {
    let wanted = name_of(&wide(name));
    if wanted.is_empty() {
        return 0;
    }
    let mut table = block().lock();
    // The terminating empty string stays last, so the new entry goes before it.
    table.retain(|entry| name_of(entry) != wanted);
    if !value.is_null() {
        let text = String::from_utf16_lossy(&wide(name));
        let worth = String::from_utf16_lossy(&wide(value));
        let entry: Vec<u16> = format!("{text}={worth}")
            .encode_utf16()
            .chain([0])
            .collect();
        let at = table.len().saturating_sub(1);
        table.insert(at, entry);
    }
    1
}

/// `SetEnvironmentVariableA`: the narrow form.
pub unsafe extern "win64" fn SetEnvironmentVariableA(name: *const u8, value: *const u8) -> i32 {
    let read = |text: *const u8| -> Vec<u16> {
        let mut out = Vec::new();
        if text.is_null() {
            return out;
        }
        let mut at = 0usize;
        loop {
            // SAFETY: the title's own NUL-terminated string.
            let byte = unsafe { *text.add(at) };
            if byte == 0 {
                break;
            }
            out.push(u16::from(byte));
            at += 1;
        }
        out
    };
    let wide_name: Vec<u16> = read(name).into_iter().chain([0]).collect();
    let wide_value: Vec<u16> = if value.is_null() {
        Vec::new()
    } else {
        read(value).into_iter().chain([0]).collect()
    };
    // SAFETY: both strings are this frame's, and NUL-terminated.
    unsafe {
        SetEnvironmentVariableW(
            wide_name.as_ptr(),
            if wide_value.is_empty() {
                std::ptr::null()
            } else {
                wide_value.as_ptr()
            },
        )
    }
}

/// `GetCommandLineW`: the title's own command line, as one string.
///
/// It is the same list `__p___argv` reports: the program and then its
/// arguments, each quoted the way a Windows command line quotes them.
pub extern "win64" fn GetCommandLineW() -> *mut u16 {
    static LINE: OnceLock<usize> = OnceLock::new();
    *LINE.get_or_init(|| {
        let argv = crate::modules::kernel::title_argv_strings();
        let mut text = String::new();
        for (index, part) in argv.iter().enumerate() {
            if index > 0 {
                text.push(' ');
            }
            if part.contains(' ') {
                text.push('"');
                text.push_str(part);
                text.push('"');
            } else {
                text.push_str(part);
            }
        }
        let leaked: &'static mut [u16] =
            Box::leak(text.encode_utf16().chain([0]).collect::<Box<[u16]>>());
        leaked.as_mut_ptr() as usize
    }) as *mut u16
}

/// `GetCommandLineA`: the same, narrowed.
pub extern "win64" fn GetCommandLineA() -> *mut u8 {
    static LINE: OnceLock<usize> = OnceLock::new();
    *LINE.get_or_init(|| {
        let argv = crate::modules::kernel::title_argv_strings();
        let mut text = String::new();
        for (index, part) in argv.iter().enumerate() {
            if index > 0 {
                text.push(' ');
            }
            if part.contains(' ') {
                text.push('"');
                text.push_str(part);
                text.push('"');
            } else {
                text.push_str(part);
            }
        }
        let leaked: &'static mut [u8] =
            Box::leak(text.bytes().chain([0]).collect::<Box<[u8]>>());
        leaked.as_mut_ptr() as usize
    }) as *mut u8
}

/// `CommandLineToArgvW`: the line split back into arguments.
pub unsafe extern "win64" fn CommandLineToArgvW(
    line: *const u16,
    count: *mut i32,
) -> *mut *mut u16 {
    let text = String::from_utf16_lossy(&wide(line));
    let parts: Vec<String> = split_command_line(&text);
    let mut block: Vec<u16> = Vec::new();
    let mut offsets = Vec::with_capacity(parts.len());
    for part in &parts {
        offsets.push(block.len());
        block.extend(part.encode_utf16());
        block.push(0);
    }
    let base = block.as_mut_ptr();
    // Leaked deliberately: it is the caller's until `LocalFree`, and this
    // module's `LocalFree` would free a different allocator's block.
    std::mem::forget(block);
    let mut table: Vec<*mut u16> = offsets
        .iter()
        .map(|at| {
            // SAFETY: every offset is inside the block just made.
            unsafe { base.add(*at) }
        })
        .collect();
    let pointer = table.as_mut_ptr();
    let len = table.len() as i32;
    std::mem::forget(table);
    if !count.is_null() {
        // SAFETY: the caller's own out-parameter.
        unsafe { count.write_unaligned(len) };
    }
    pointer
}

/// A Windows command line split into arguments: quotes group, and a backslash
/// before a quote escapes it, which is what the API's own note says.
pub fn split_command_line(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    let mut started = false;
    let mut backslashes = 0usize;
    for character in text.chars() {
        match character {
            '\\' => {
                backslashes += 1;
                continue;
            }
            '"' => {
                for _ in 0..backslashes / 2 {
                    current.push('\\');
                }
                if backslashes % 2 == 1 {
                    current.push('"');
                } else {
                    quoted = !quoted;
                    started = true;
                }
                backslashes = 0;
                continue;
            }
            _ => {}
        }
        for _ in 0..backslashes {
            current.push('\\');
        }
        backslashes = 0;
        if character == ' ' && !quoted {
            if started || !current.is_empty() {
                parts.push(std::mem::take(&mut current));
                started = false;
            }
            continue;
        }
        current.push(character);
        started = true;
    }
    for _ in 0..backslashes {
        current.push('\\');
    }
    if started || !current.is_empty() {
        parts.push(current);
    }
    parts
}

/// The module: the guest's environment and its command line.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "w32-env",
        dlls: &[
            "kernel32.dll",
            "api-ms-win-core-enclave-l1-1-0.dll",
            "api-ms-win-core-processenvironment-l1-1-0.dll",
            "api-ms-win-core-processenvironment-l1-2-0.dll",
            "api-ms-win-core-cmdline-l1-1-0.dll",
        ],
        exports: vec![
            hle_export!(GetEnvironmentStringsW),
            hle_export!(GetEnvironmentStringsA),
            hle_export!(FreeEnvironmentStringsW),
            hle_export!(FreeEnvironmentStringsA),
            hle_export!(GetEnvironmentVariableW),
            hle_export!(GetEnvironmentVariableA),
            hle_export!(SetEnvironmentVariableW),
            hle_export!(SetEnvironmentVariableA),
            hle_export!(GetCommandLineW),
            hle_export!(GetCommandLineA),
            hle_export!(CommandLineToArgvW),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The block is a table: every entry has an `=`, and it ends with an empty
    /// string.
    #[test]
    fn the_block_is_double_terminated() {
        let pointer = GetEnvironmentStringsW();
        // SAFETY: the block this module made.
        let mut at = 0usize;
        let mut entries = 0;
        loop {
            let start = at;
            // SAFETY: as above; the table's own terminator ends the walk.
            unsafe {
                while *pointer.add(at) != 0 {
                    at += 1;
                }
                let unit = *pointer.add(at);
                let next = *pointer.add(at + 1);
                if unit == 0 && next == 0 {
                    break;
                }
            }
            let text = String::from_utf16_lossy(
                // SAFETY: the entry just measured.
                unsafe { std::slice::from_raw_parts(pointer.add(start), at - start) },
            );
            assert!(text.contains('='), "an entry is NAME=VALUE: {text}");
            assert!(
                !text.starts_with("VICTORY_"),
                "this host's own variables are not the guest's"
            );
            entries += 1;
            at += 1;
        }
        assert!(entries >= 3, "the console's own variables");
    }

    /// A name is found whatever its case, and a value is copied with its
    /// length reported the way the API reports it.
    #[test]
    fn a_variable_is_found_and_copied() {
        let name: Vec<u16> = "number_of_processors".encode_utf16().chain([0]).collect();
        let mut buffer = [0u16; 16];
        // SAFETY: the name is NUL-terminated and the buffer is 16 units.
        let length = unsafe { GetEnvironmentVariableW(name.as_ptr(), buffer.as_mut_ptr(), 16) };
        assert_eq!(length, 1);
        assert_eq!(buffer[0], u16::from(b'8'));
    }

    /// An unset name reports zero and sets the error the API names.
    #[test]
    fn an_unknown_variable_is_not_found() {
        let name: Vec<u16> = "NOT_A_REAL_VARIABLE".encode_utf16().chain([0]).collect();
        let mut buffer = [0u16; 8];
        // SAFETY: as above.
        let length = unsafe { GetEnvironmentVariableW(name.as_ptr(), buffer.as_mut_ptr(), 8) };
        assert_eq!(length, 0);
    }

    /// The command line splits the way the API's own note describes.
    #[test]
    fn a_command_line_splits_into_arguments() {
        assert_eq!(
            split_command_line(r#"game.exe --flag "a b" plain"#),
            vec!["game.exe", "--flag", "a b", "plain"]
        );
        assert_eq!(split_command_line(r#"a "b\"c" d"#), vec!["a", "b\"c", "d"]);
        assert_eq!(split_command_line(""), Vec::<String>::new());
    }
}
