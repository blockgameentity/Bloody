//! ucrtbase's filesystem calls: the ones that take a wide path.
//!
//! Every one of these is a host filesystem operation on a title's path, so
//! each goes through the console's drive model (`volumes::path_of`) exactly as
//! `w32_file` does, and answers the C runtime's own `errno` when it fails.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_char;

use crate::linux::ucrt_runtime::{EINVAL, ENOENT, fail};
use crate::{HleModule, hle_export};

/// Reads a wide path.
fn wide(text: *const u16) -> Option<Vec<u16>> {
    if text.is_null() {
        return None;
    }
    let mut out = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: the title's own NUL-terminated string.
        let unit = unsafe { text.add(at).read_unaligned() };
        if unit == 0 {
            return Some(out);
        }
        out.push(unit);
        at += 1;
    }
}

/// A title path as a host path.
fn host_path(text: *const u16) -> Option<std::path::PathBuf> {
    let units = wide(text)?;
    if units.is_empty() {
        return None;
    }
    if let Some(path) = crate::volumes::path_of(&units) {
        return Some(path);
    }
    Some(std::path::PathBuf::from(String::from_utf16_lossy(&units)))
}

/// The `errno` a host I/O failure is reported as.
fn errno_of(error: &std::io::Error) -> i32 {
    match error.kind() {
        std::io::ErrorKind::NotFound => ENOENT,
        std::io::ErrorKind::PermissionDenied => 13, // EACCES
        std::io::ErrorKind::AlreadyExists => 17,    // EEXIST
        _ => EINVAL,
    }
}

/// `_wrename`: `MoveFileExW` with the C runtime's answer.
pub unsafe extern "win64" fn _wrename(from: *const u16, to: *const u16) -> i32 {
    let (Some(from), Some(to)) = (host_path(from), host_path(to)) else {
        return fail(EINVAL);
    };
    match std::fs::rename(&from, &to) {
        Ok(()) => 0,
        Err(error) => fail(errno_of(&error)),
    }
}

/// `_wremove`: delete a file.
pub unsafe extern "win64" fn _wremove(path: *const u16) -> i32 {
    let Some(path) = host_path(path) else {
        return fail(EINVAL);
    };
    match std::fs::remove_file(&path) {
        Ok(()) => 0,
        Err(error) => fail(errno_of(&error)),
    }
}

/// `remove`: the narrow form of [`_wremove`].
pub unsafe extern "win64" fn remove(path: *const c_char) -> i32 {
    if path.is_null() {
        return fail(EINVAL);
    }
    let mut bytes = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: the title's own NUL-terminated string.
        let byte = unsafe { *path.add(at) };
        if byte == 0 {
            break;
        }
        bytes.push(byte as u8);
        at += 1;
    }
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let wide: Vec<u16> = text.encode_utf16().chain([0]).collect();
    // SAFETY: the path was just converted, and is NUL-terminated.
    unsafe { _wremove(wide.as_ptr()) }
}

/// `_wrmdir`: remove a directory.
pub unsafe extern "win64" fn _wrmdir(path: *const u16) -> i32 {
    let Some(path) = host_path(path) else {
        return fail(EINVAL);
    };
    match std::fs::remove_dir(&path) {
        Ok(()) => 0,
        Err(error) => fail(errno_of(&error)),
    }
}

/// `_wchdir`: the process's working directory.
pub unsafe extern "win64" fn _wchdir(path: *const u16) -> i32 {
    let Some(path) = host_path(path) else {
        return fail(EINVAL);
    };
    match std::env::set_current_dir(&path) {
        Ok(()) => 0,
        Err(error) => fail(errno_of(&error)),
    }
}

/// `_wgetcwd`: the working directory, as a wide path.
pub unsafe extern "win64" fn _wgetcwd(buffer: *mut u16, count: i32) -> *mut u16 {
    let Ok(directory) = std::env::current_dir() else {
        fail(ENOENT);
        return std::ptr::null_mut();
    };
    let units: Vec<u16> = directory
        .to_string_lossy()
        .encode_utf16()
        .chain([0])
        .collect();
    if buffer.is_null() || count <= 0 {
        // The CRT's "how much do you need" form is not part of this symbol;
        // a caller with no buffer gets the answer it would have written.
        fail(EINVAL);
        return std::ptr::null_mut();
    }
    if (count as usize) < units.len() {
        fail(34); // ERANGE
        return std::ptr::null_mut();
    }
    for (index, unit) in units.iter().enumerate() {
        // SAFETY: the caller offers `count` units, checked above.
        unsafe { buffer.add(index).write_unaligned(*unit) };
    }
    buffer
}

/// `_wstat64`: the file's size and times, in the `struct _stat64` a title lays
/// out: device, inode, mode, links, size, three times.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Stat {
    pub device: u32,
    pub inode: u16,
    pub mode: u16,
    pub links: i16,
    pub size: i64,
    pub accessed: i64,
    pub modified: i64,
    pub created: i64,
}

const S_IFDIR: u16 = 0o040000;
const S_IFREG: u16 = 0o100000;

pub unsafe extern "win64" fn _wstat64(path: *const u16, out: *mut Stat) -> i32 {
    if out.is_null() {
        return fail(EINVAL);
    }
    let Some(path) = host_path(path) else {
        return fail(EINVAL);
    };
    let Ok(meta) = std::fs::metadata(&path) else {
        return fail(ENOENT);
    };
    let seconds = |time: std::io::Result<std::time::SystemTime>| -> i64 {
        time.ok()
            .and_then(|at| at.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |since| since.as_secs() as i64)
    };
    let filled = Stat {
        device: 0,
        inode: 0,
        mode: if meta.is_dir() {
            S_IFDIR | 0o755
        } else {
            S_IFREG | 0o644
        },
        links: 1,
        size: meta.len() as i64,
        accessed: seconds(meta.accessed()),
        modified: seconds(meta.modified()),
        created: seconds(meta.created()),
    };
    // SAFETY: the caller passes room for the structure.
    unsafe { out.write_unaligned(filled) };
    0
}

/// The module: the C runtime's own filesystem calls.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "ucrt-filesystem",
        dlls: &[
            "api-ms-win-crt-filesystem-l1-1-0.dll",
            // The working directory is imported from the environment set.
            "api-ms-win-crt-environment-l1-1-0.dll",
            "ucrtbase.dll",
        ],
        exports: vec![
            hle_export!(_wrename),
            hle_export!(_wremove),
            hle_export!(remove),
            hle_export!(_wrmdir),
            hle_export!(_wchdir),
            hle_export!(_wgetcwd),
            hle_export!(_wstat64),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A path that does not exist is `ENOENT`, and the answer is the code.
    #[test]
    fn a_missing_file_is_enoent() {
        let path: Vec<u16> = "/definitely/not/here".encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated path.
        let answer = unsafe { _wremove(path.as_ptr()) };
        assert_eq!(answer, ENOENT);
    }

    /// The working directory is readable as a wide path.
    #[test]
    fn the_working_directory_is_reported() {
        let mut buffer = [0u16; 4096];
        // SAFETY: room for 4096 units.
        let got = unsafe { _wgetcwd(buffer.as_mut_ptr(), 4096) };
        assert!(!got.is_null());
        let end = buffer.iter().position(|unit| *unit == 0).unwrap_or(0);
        assert!(end > 0, "a non-empty path");
    }
}
