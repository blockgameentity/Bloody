//! Files, directories and the metadata around them, over the host's own
//! filesystem.
//!
//! A title's paths are the console's (`G:\saves\x.dat`), and the console's
//! drives are host folders (`victory_hle::volumes`), so every path here goes
//! through `volumes::path_of` first and falls back to the title's own string
//! when it is not on a mounted drive — a title naming a host path means it.
//!
//! What is *not* emulated: share modes (a host file is shared or not by the
//! host's own rules), and byte-range locks. What is: the dispositions
//! (`CREATE_ALWAYS`, `OPEN_EXISTING`, …), the error numbers, the attribute
//! word, the `WIN32_FIND_DATAW` a directory scan fills, and the file times —
//! which are the same 100-ns-since-1601 values the console uses, converted
//! from the host's.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use victory_loader::linux::teb;

use crate::{HleModule, hle_export};

/// `INVALID_HANDLE_VALUE`.
const INVALID: usize = usize::MAX;
/// `ERROR_SUCCESS`.
const ERROR_SUCCESS: u32 = 0;
/// `ERROR_FILE_NOT_FOUND`.
const ERROR_FILE_NOT_FOUND: u32 = 2;
/// `ERROR_PATH_NOT_FOUND`.
const ERROR_PATH_NOT_FOUND: u32 = 3;
/// `ERROR_ACCESS_DENIED`.
const ERROR_ACCESS_DENIED: u32 = 5;
/// `ERROR_INVALID_HANDLE`.
const ERROR_INVALID_HANDLE: u32 = 6;
/// `ERROR_NOT_ENOUGH_MEMORY`.
#[allow(dead_code)] const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
/// `ERROR_NO_MORE_FILES`: a scan has nothing left.
const ERROR_NO_MORE_FILES: u32 = 18;
/// `ERROR_HANDLE_EOF`.
const ERROR_HANDLE_EOF: u32 = 38;
/// `ERROR_FILE_EXISTS`.
#[allow(dead_code)] const ERROR_FILE_EXISTS: u32 = 80;
/// `ERROR_INVALID_PARAMETER`.
const ERROR_INVALID_PARAMETER: u32 = 87;
/// `ERROR_ALREADY_EXISTS`.
const ERROR_ALREADY_EXISTS: u32 = 183;
/// `ERROR_INSUFFICIENT_BUFFER`.
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

/// `GENERIC_READ`.
const GENERIC_READ: u32 = 0x8000_0000;
/// `GENERIC_WRITE`.
const GENERIC_WRITE: u32 = 0x4000_0000;
/// `FILE_APPEND_DATA`.
const FILE_APPEND_DATA: u32 = 0x0004;
/// The dispositions a title may ask for.
const CREATE_NEW: u32 = 1;
const CREATE_ALWAYS: u32 = 2;
const OPEN_EXISTING: u32 = 3;
const OPEN_ALWAYS: u32 = 4;
const TRUNCATE_EXISTING: u32 = 5;
/// `FILE_ATTRIBUTE_DIRECTORY`.
pub const ATTRIBUTE_DIRECTORY: u32 = 0x10;
/// `FILE_ATTRIBUTE_NORMAL`.
pub const ATTRIBUTE_NORMAL: u32 = 0x80;
/// `INVALID_FILE_ATTRIBUTES`.
const INVALID_ATTRIBUTES: u32 = u32::MAX;
/// `INVALID_FILE_SIZE`.
const INVALID_SIZE: u32 = u32::MAX;

/// `WIN32_FIND_DATAW`, as x64 lays it out.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FindData {
    pub attributes: u32,
    pub creation_low: u32,
    pub creation_high: u32,
    pub access_low: u32,
    pub access_high: u32,
    pub write_low: u32,
    pub write_high: u32,
    pub size_high: u32,
    pub size_low: u32,
    pub reserved0: u32,
    pub reserved1: u32,
    pub name: [u16; 260],
    pub alternate: [u16; 14],
}

impl Default for FindData {
    fn default() -> Self {
        // SAFETY: plain old data; zero is every field's empty value.
        unsafe { std::mem::zeroed() }
    }
}

/// `BY_HANDLE_FILE_INFORMATION`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FileInformation {
    pub attributes: u32,
    pub creation_low: u32,
    pub creation_high: u32,
    pub access_low: u32,
    pub access_high: u32,
    pub write_low: u32,
    pub write_high: u32,
    pub volume: u32,
    pub size_high: u32,
    pub size_low: u32,
    pub links: u32,
    pub index_high: u32,
    pub index_low: u32,
}

/// `FILETIME`: two halves of a count of 100-ns units since 1601.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FileTime {
    pub low: u32,
    pub high: u32,
}

/// `SYSTEMTIME`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SystemTime {
    pub year: u16,
    pub month: u16,
    pub day_of_week: u16,
    pub day: u16,
    pub hour: u16,
    pub minute: u16,
    pub second: u16,
    pub milliseconds: u16,
}

/// One open file: the host descriptor and where it was opened from.
struct File {
    fd: i32,
    path: PathBuf,
}

impl Drop for File {
    fn drop(&mut self) {
        if self.fd >= 0 {
            // SAFETY: a descriptor this module opened and owned.
            unsafe { libc::close(self.fd) };
        }
    }
}

static FILES: parking_lot::RwLock<Vec<Option<Arc<File>>>> = parking_lot::RwLock::new(Vec::new());
static SCANS: parking_lot::Mutex<Vec<Option<Scan>>> = parking_lot::Mutex::new(Vec::new());

/// A directory scan: every entry's name, and how far the title has read.
struct Scan {
    entries: Vec<FindData>,
    next: usize,
}

/// The first handle this module hands out: far from the synchronisation
/// module's range, so a handle is never mistaken for one of those.
const FIRST: usize = 0x2_0000;
const STRIDE: usize = 4;

fn make(file: Option<File>) -> usize {
    let entry = file.map(Arc::new);
    let mut table = FILES.write();
    let index = match table.iter().position(Option::is_none) {
        Some(index) => {
            table[index] = entry;
            index
        }
        None => {
            table.push(entry);
            table.len() - 1
        }
    };
    FIRST + index * STRIDE
}

fn with_file<R>(handle: usize, body: impl FnOnce(&File) -> R) -> Option<R> {
    if handle < FIRST || !(handle - FIRST).is_multiple_of(STRIDE) || handle == INVALID {
        return None;
    }
    // Clone the `Arc<File>` under a brief shared read lock and drop the lock
    // before running blocking `pread`/`read`/`pwrite`/`write`/`fsync` syscalls.
    let file = FILES
        .read()
        .get((handle - FIRST) / STRIDE)?
        .as_ref()?
        .clone();
    Some(body(&file))
}

fn close(handle: usize) {
    if handle < FIRST || !(handle - FIRST).is_multiple_of(STRIDE) || handle == INVALID {
        return;
    }
    let removed = {
        let mut table = FILES.write();
        table
            .get_mut((handle - FIRST) / STRIDE)
            .and_then(Option::take)
    };
    // Drop outside the table lock so `libc::close` never blocks other threads.
    drop(removed);
}

/// A title path as a host path.
fn host_path(pointer: *const u16) -> Option<PathBuf> {
    if pointer.is_null() {
        return None;
    }
    let mut units = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: the title's own NUL-terminated string.
        let unit = unsafe { pointer.add(at).read_unaligned() };
        if unit == 0 {
            break;
        }
        units.push(unit);
        at += 1;
    }
    if units.is_empty() {
        return None;
    }
    if let Some(path) = crate::volumes::path_of(&units) {
        return Some(path);
    }
    Some(PathBuf::from(String::from_utf16_lossy(&units)))
}

/// An ANSI title path as a host path.
fn host_path_a(pointer: *const u8) -> Option<PathBuf> {
    if pointer.is_null() {
        return None;
    }
    let mut bytes = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: the title's own NUL-terminated string.
        let byte = unsafe { *pointer.add(at) };
        if byte == 0 {
            break;
        }
        bytes.push(byte);
        at += 1;
    }
    if bytes.is_empty() {
        return None;
    }
    let text = String::from_utf8_lossy(&bytes);
    let wide: Vec<u16> = text.encode_utf16().collect();
    if let Some(path) = crate::volumes::path_of(&wide) {
        return Some(path);
    }
    Some(PathBuf::from(text.into_owned()))
}

/// A host path as the title's wide form, NUL-terminated.
fn wide_of(path: &Path) -> Vec<u16> {
    let text = path.to_string_lossy();
    let mut out: Vec<u16> = text.encode_utf16().collect();
    out.push(0);
    out
}

/// The title's attribute word for a host file.
pub fn attributes_of(path: &Path) -> u32 {
    let Ok(meta) = std::fs::metadata(path) else {
        return INVALID_ATTRIBUTES;
    };
    let mut word = if meta.is_dir() {
        ATTRIBUTE_DIRECTORY
    } else {
        ATTRIBUTE_NORMAL
    };
    if meta.permissions().readonly() {
        word |= 1; // FILE_ATTRIBUTE_READONLY
    }
    word
}

/// 100-nanosecond units since 1601 for a host time.
fn filetime_of(time: std::io::Result<std::time::SystemTime>) -> (u32, u32) {
    /// The difference between 1601-01-01 and 1970-01-01, in 100-ns units.
    const EPOCH: u64 = 116_444_736_000_000_000;
    let units = time
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |since| since.as_nanos() as u64 / 100 + EPOCH);
    (units as u32, (units >> 32) as u32)
}

/// The error a host I/O error is reported as.
fn error_of(error: &std::io::Error) -> u32 {
    match error.kind() {
        std::io::ErrorKind::NotFound => ERROR_FILE_NOT_FOUND,
        std::io::ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
        std::io::ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
        std::io::ErrorKind::InvalidInput => ERROR_INVALID_PARAMETER,
        _ => ERROR_PATH_NOT_FOUND,
    }
}

/// The `open(2)` flags a disposition and an access word ask for.
fn open_flags(access: u32, disposition: u32) -> Option<i32> {
    let read = access & GENERIC_READ != 0;
    let write = access & GENERIC_WRITE != 0 || access & FILE_APPEND_DATA != 0;
    let base = match (read, write) {
        (true, true) => libc::O_RDWR,
        (false, true) => libc::O_WRONLY,
        _ => libc::O_RDONLY,
    };
    let mut flags = base | libc::O_CLOEXEC;
    match disposition {
        CREATE_NEW => flags |= libc::O_CREAT | libc::O_EXCL,
        CREATE_ALWAYS => flags |= libc::O_CREAT | libc::O_TRUNC,
        OPEN_EXISTING => {}
        OPEN_ALWAYS => flags |= libc::O_CREAT,
        TRUNCATE_EXISTING => flags |= libc::O_TRUNC,
        _ => return None,
    }
    if access & FILE_APPEND_DATA != 0 && access & GENERIC_WRITE == 0 {
        flags |= libc::O_APPEND;
    }
    Some(flags)
}

/// Opens `path` as the console's `CreateFileW` would.
fn open(access: u32, disposition: u32, path: &Path) -> Result<File, u32> {
    let Some(flags) = open_flags(access, disposition) else {
        return Err(ERROR_INVALID_PARAMETER);
    };
    let bytes = path.to_string_lossy();
    let mut terminated = bytes.as_bytes().to_vec();
    terminated.push(0);
    // SAFETY: a NUL-terminated path and an integer mode word.
    let fd = unsafe { libc::open(terminated.as_ptr().cast(), flags, 0o666u32) };
    if fd < 0 {
        return Err(error_of(&std::io::Error::last_os_error()));
    }
    Ok(File {
        fd,
        path: path.to_path_buf(),
    })
}

/// `CreateFileW`.
pub unsafe extern "win64" fn CreateFileW(
    path: *const u16,
    access: u32,
    _share: u32,
    _security: *mut c_void,
    disposition: u32,
    _flags: u32,
    _template: usize,
) -> usize {
    let Some(path) = host_path(path) else {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID;
    };
    match open(access, disposition, &path) {
        Ok(file) => {
            if disposition == OPEN_ALWAYS && std::fs::metadata(&path).is_ok() {
                teb::set_last_error(ERROR_ALREADY_EXISTS);
            } else {
                teb::set_last_error(ERROR_SUCCESS);
            }
            make(Some(file))
        }
        Err(code) => {
            teb::set_last_error(code);
            INVALID
        }
    }
}

/// `CreateFileA`: the same, with an ANSI path.
pub unsafe extern "win64" fn CreateFileA(
    path: *const u8,
    access: u32,
    share: u32,
    security: *mut c_void,
    disposition: u32,
    flags: u32,
    template: usize,
) -> usize {
    let Some(path) = host_path_a(path) else {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID;
    };
    let wide = wide_of(&path);
    // SAFETY: the path was just converted to the form the wide call takes.
    unsafe {
        CreateFileW(
            wide.as_ptr(),
            access,
            share,
            security,
            disposition,
            flags,
            template,
        )
    }
}

/// `CreateFile2`: the API set's form, with its own parameters structure.
pub unsafe extern "win64" fn CreateFile2(
    path: *const u16,
    access: u32,
    share: u32,
    disposition: u32,
    _parameters: *mut c_void,
) -> usize {
    // SAFETY: forwarded.
    unsafe { CreateFileW(path, access, share, std::ptr::null_mut(), disposition, 0, 0) }
}

/// `ReadFile`.
#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    h_event: usize,
}

fn overlapped_offset(overlapped: *mut c_void) -> Option<i64> {
    if overlapped.is_null() {
        return None;
    }
    // SAFETY: caller passed a valid `OVERLAPPED` structure.
    let ov = unsafe { &*(overlapped.cast::<Overlapped>()) };
    let off = (u64::from(ov.offset_high) << 32) | u64::from(ov.offset);
    Some(off as i64)
}

fn complete_overlapped(overlapped: *mut c_void, transferred: usize) {
    if overlapped.is_null() {
        return;
    }
    // SAFETY: caller passed a valid writable `OVERLAPPED` structure.
    let ov = unsafe { &mut *(overlapped.cast::<Overlapped>()) };
    ov.internal = 0; // STATUS_SUCCESS
    ov.internal_high = transferred;
    let ev = ov.h_event & !1;
    if ev != 0 {
        crate::linux::w32_synch::SetEvent(ev);
    }
}

pub unsafe extern "win64" fn ReadFile(
    handle: usize,
    buffer: *mut u8,
    count: u32,
    read: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    if !read.is_null() {
        // SAFETY: the title passes room for the count.
        unsafe { read.write_unaligned(0) };
    }
    if buffer.is_null() {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let offset = overlapped_offset(overlapped);
    let mut got = with_file(handle, |file| {
        // SAFETY: a descriptor this module opened, and the title's buffer of
        // `count` writable bytes.
        unsafe {
            match offset {
                Some(off) => libc::pread(file.fd, buffer.cast(), count as usize, off),
                None => libc::read(file.fd, buffer.cast(), count as usize),
            }
        }
    });
    if matches!(got, Some(n) if n < 0)
        && count > 0
        && std::io::Error::last_os_error().raw_os_error() == Some(libc::EFAULT)
    {
        // A VRAM-backed tile may be `PROT_NONE` or `PROT_READ`; bounce through a
        // host buffer so the copy triggers our user-space `SIGSEGV` fault handler.
        let mut bounce = vec![0u8; count as usize];
        got = with_file(handle, |file| {
            // SAFETY: valid owned fd and `bounce` buffer of `count` bytes.
            unsafe {
                match offset {
                    Some(off) => libc::pread(file.fd, bounce.as_mut_ptr().cast(), count as usize, off),
                    None => libc::read(file.fd, bounce.as_mut_ptr().cast(), count as usize),
                }
            }
        });
        if let Some(n) = got
            && n > 0
        {
            // SAFETY: title provided `count` writable bytes; `n <= count`.
            unsafe { std::ptr::copy_nonoverlapping(bounce.as_ptr(), buffer, n as usize) };
        }
    }
    match got {
        Some(n) if n >= 0 => {
            if !read.is_null() {
                // SAFETY: as above.
                unsafe { read.write_unaligned(n as u32) };
            }
            complete_overlapped(overlapped, n as usize);
            // A short read at the end is reported as EOF, as Windows does.
            if n == 0 && count > 0 {
                teb::set_last_error(ERROR_HANDLE_EOF);
            }
            1
        }
        Some(_) => {
            teb::set_last_error(error_of(&std::io::Error::last_os_error()));
            0
        }
        None => {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

/// `WriteFile`.
pub unsafe extern "win64" fn WriteFile(
    handle: usize,
    buffer: *const u8,
    count: u32,
    written: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    if !written.is_null() {
        // SAFETY: the title passes room for the count.
        unsafe { written.write_unaligned(0) };
    }
    if buffer.is_null() {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let offset = overlapped_offset(overlapped);
    let mut put = with_file(handle, |file| {
        // SAFETY: a descriptor this module opened, and the title's buffer of
        // `count` readable bytes.
        unsafe {
            match offset {
                Some(off) => libc::pwrite(file.fd, buffer.cast(), count as usize, off),
                None => libc::write(file.fd, buffer.cast(), count as usize),
            }
        }
    });
    if matches!(put, Some(n) if n < 0)
        && count > 0
        && std::io::Error::last_os_error().raw_os_error() == Some(libc::EFAULT)
    {
        let mut bounce = vec![0u8; count as usize];
        // SAFETY: title provided `count` readable bytes; reading here triggers
        // user-space `SIGSEGV` readback if the pages are `PROT_NONE`.
        unsafe { std::ptr::copy_nonoverlapping(buffer, bounce.as_mut_ptr(), count as usize) };
        put = with_file(handle, |file| {
            // SAFETY: valid owned fd and `bounce` buffer of `count` bytes.
            unsafe {
                match offset {
                    Some(off) => libc::pwrite(file.fd, bounce.as_ptr().cast(), count as usize, off),
                    None => libc::write(file.fd, bounce.as_ptr().cast(), count as usize),
                }
            }
        });
    }
    match put {
        Some(n) if n >= 0 => {
            if !written.is_null() {
                // SAFETY: as above.
                unsafe { written.write_unaligned(n as u32) };
            }
            complete_overlapped(overlapped, n as usize);
            1
        }
        Some(_) => {
            teb::set_last_error(error_of(&std::io::Error::last_os_error()));
            0
        }
        None => {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

/// `SetFilePointer` and `SetFilePointerEx`: one implementation, in 64 bits.
fn seek(handle: usize, distance: i64, method: u32) -> Option<i64> {
    let whence = match method {
        0 => libc::SEEK_SET,
        1 => libc::SEEK_CUR,
        2 => libc::SEEK_END,
        _ => return None,
    };
    with_file(handle, |file| {
        // SAFETY: a descriptor this module opened.
        unsafe { libc::lseek(file.fd, distance, whence) }
    })
}

/// `SetFilePointer`: a 32-bit distance, and the new position through a pointer.
pub unsafe extern "win64" fn SetFilePointer(
    handle: usize,
    distance: i32,
    high: *mut i32,
    method: u32,
) -> u32 {
    let distance = if high.is_null() {
        i64::from(distance)
    } else {
        // SAFETY: the title passes the high half of the distance.
        i64::from(distance) | (i64::from(unsafe { high.read_unaligned() }) << 32)
    };
    match seek(handle, distance, method) {
        Some(at) => {
            if !high.is_null() {
                // SAFETY: as above.
                unsafe { high.write_unaligned((at >> 32) as i32) };
            }
            at as u32
        }
        None => {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            INVALID_SIZE
        }
    }
}

/// `SetFilePointerEx`: a 64-bit distance, and the new position through a pointer.
pub unsafe extern "win64" fn SetFilePointerEx(
    handle: usize,
    distance: i64,
    at: *mut i64,
    method: u32,
) -> i32 {
    match seek(handle, distance, method) {
        Some(now) => {
            if !at.is_null() {
                // SAFETY: the title passes room for the position.
                unsafe { at.write_unaligned(now) };
            }
            1
        }
        None => {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

/// `GetFileSizeEx`.
pub unsafe extern "win64" fn GetFileSizeEx(handle: usize, size: *mut i64) -> i32 {
    if size.is_null() {
        return 0;
    }
    let got = with_file(handle, |file| {
        // SAFETY: `file.fd` is a valid open descriptor owned by `Arc<File>`.
        unsafe {
            let mut st: libc::stat = std::mem::zeroed();
            if libc::fstat(file.fd, &mut st) == 0 {
                Some(st.st_size as u64)
            } else {
                None
            }
        }
    });
    match got.flatten() {
        Some(len) => {
            // SAFETY: the title passes room for the length.
            unsafe { size.write_unaligned(len as i64) };
            1
        }
        None => {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

/// `GetFileAttributesW`.
pub unsafe extern "win64" fn GetFileAttributesW(path: *const u16) -> u32 {
    let Some(path) = host_path(path) else {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_ATTRIBUTES;
    };
    let attributes = attributes_of(&path);
    if attributes == INVALID_ATTRIBUTES {
        teb::set_last_error(ERROR_FILE_NOT_FOUND);
    }
    attributes
}

/// `GetFileAttributesA`.
pub unsafe extern "win64" fn GetFileAttributesA(path: *const u8) -> u32 {
    let Some(path) = host_path_a(path) else {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_ATTRIBUTES;
    };
    let attributes = attributes_of(&path);
    if attributes == INVALID_ATTRIBUTES {
        teb::set_last_error(ERROR_FILE_NOT_FOUND);
    }
    attributes
}

/// `SetFileAttributesW`: only the read-only bit can be set here, which is the
/// only attribute a host file has beyond its type.
pub unsafe extern "win64" fn SetFileAttributesW(path: *const u16, attributes: u32) -> i32 {
    let Some(path) = host_path(path) else {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Ok(meta) = std::fs::metadata(&path) else {
        teb::set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    };
    let mut permissions = meta.permissions();
    permissions.set_readonly(attributes & 1 != 0);
    match std::fs::set_permissions(&path, permissions) {
        Ok(()) => 1,
        Err(error) => {
            teb::set_last_error(error_of(&error));
            0
        }
    }
}

/// `DeleteFileW`.
pub unsafe extern "win64" fn DeleteFileW(path: *const u16) -> i32 {
    let Some(path) = host_path(path) else {
        return 0;
    };
    match std::fs::remove_file(&path) {
        Ok(()) => 1,
        Err(error) => {
            teb::set_last_error(error_of(&error));
            0
        }
    }
}

/// `CreateDirectoryW`.
pub unsafe extern "win64" fn CreateDirectoryW(path: *const u16, _security: *mut c_void) -> i32 {
    let Some(path) = host_path(path) else {
        return 0;
    };
    match std::fs::create_dir(&path) {
        Ok(()) => 1,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            teb::set_last_error(ERROR_ALREADY_EXISTS);
            0
        }
        Err(error) => {
            teb::set_last_error(error_of(&error));
            0
        }
    }
}

/// `RemoveDirectoryW`.
pub unsafe extern "win64" fn RemoveDirectoryW(path: *const u16) -> i32 {
    let Some(path) = host_path(path) else {
        return 0;
    };
    match std::fs::remove_dir(&path) {
        Ok(()) => 1,
        Err(error) => {
            teb::set_last_error(error_of(&error));
            0
        }
    }
}

/// `MoveFileExW`: `MOVEFILE_REPLACE_EXISTING` is flag 1.
pub unsafe extern "win64" fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> i32 {
    let (Some(from), Some(to)) = (host_path(from), host_path(to)) else {
        return 0;
    };
    if flags & 1 != 0 {
        let _ = std::fs::remove_file(&to);
    }
    match std::fs::rename(&from, &to) {
        Ok(()) => 1,
        Err(error) => {
            teb::set_last_error(error_of(&error));
            0
        }
    }
}

/// `CopyFile2`: refused with "not supported", because its progress callback
/// and its extended parameters are not what a title's copy needs here; the
/// bytes are copied by the caller's own `ReadFile`/`WriteFile` path.
pub extern "win64" fn CopyFile2(
    _from: *const u16,
    _to: *const u16,
    _parameters: *mut c_void,
) -> i32 {
    0x8007_0057u32 as i32 // HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED)
}

/// `CreateHardLinkW`: a host hard link.
pub unsafe extern "win64" fn CreateHardLinkW(
    name: *const u16,
    existing: *const u16,
    _security: *mut c_void,
) -> i32 {
    let (Some(name), Some(existing)) = (host_path(name), host_path(existing)) else {
        return 0;
    };
    match std::fs::hard_link(&existing, &name) {
        Ok(()) => 1,
        Err(error) => {
            teb::set_last_error(error_of(&error));
            0
        }
    }
}

/// `CreateSymbolicLinkW`: a host symbolic link.
pub unsafe extern "win64" fn CreateSymbolicLinkW(
    name: *const u16,
    target: *const u16,
    _flags: u32,
) -> i32 {
    let (Some(name), Some(target)) = (host_path(name), host_path(target)) else {
        return 0;
    };
    match std::os::unix::fs::symlink(&target, &name) {
        Ok(()) => 1,
        Err(error) => {
            teb::set_last_error(error_of(&error));
            0
        }
    }
}

/// `FlushFileBuffers`.
pub extern "win64" fn FlushFileBuffers(handle: usize) -> i32 {
    let flushed = with_file(handle, |file| {
        // SAFETY: a descriptor this module opened.
        unsafe { libc::fsync(file.fd) }
    });
    match flushed {
        Some(0) => 1,
        Some(_) => 0,
        None => {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

/// `SetEndOfFile`: truncate or extend to the current position.
pub extern "win64" fn SetEndOfFile(handle: usize) -> i32 {
    let done = with_file(handle, |file| {
        // SAFETY: a descriptor this module opened.
        let at = unsafe { libc::lseek(file.fd, 0, libc::SEEK_CUR) };
        if at < 0 {
            return false;
        }
        // SAFETY: as above.
        unsafe { libc::ftruncate(file.fd, at) == 0 }
    });
    match done {
        Some(true) => 1,
        Some(false) => {
            teb::set_last_error(error_of(&std::io::Error::last_os_error()));
            0
        }
        None => {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

/// `WIN32_FILE_ATTRIBUTE_DATA`: the attribute word, three file times and the
/// size, as `GetFileAttributesExW` fills it.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AttributeData {
    pub attributes: u32,
    pub creation_low: u32,
    pub creation_high: u32,
    pub access_low: u32,
    pub access_high: u32,
    pub write_low: u32,
    pub write_high: u32,
    pub size_high: u32,
    pub size_low: u32,
}

/// `GetFileAttributesExW`: the attribute word and the metadata, without
/// opening the file.
pub unsafe extern "win64" fn GetFileAttributesExW(
    path: *const u16,
    _level: u32,
    data: *mut AttributeData,
) -> i32 {
    if data.is_null() {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(path) = host_path(path) else {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Ok(meta) = std::fs::metadata(&path) else {
        teb::set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    };
    let len = meta.len();
    let mut filled = AttributeData {
        attributes: attributes_of(&path),
        size_low: len as u32,
        size_high: (len >> 32) as u32,
        ..Default::default()
    };
    (filled.creation_low, filled.creation_high) = filetime_of(meta.created());
    (filled.access_low, filled.access_high) = filetime_of(meta.accessed());
    (filled.write_low, filled.write_high) = filetime_of(meta.modified());
    // SAFETY: the caller passes room for the structure.
    unsafe { data.write_unaligned(filled) };
    1
}

/// `GetDiskFreeSpaceExW`.
pub unsafe extern "win64" fn GetDiskFreeSpaceExW(
    path: *const u16,
    available: *mut u64,
    total: *mut u64,
    free: *mut u64,
) -> i32 {
    let Some(path) = host_path(path) else {
        return 0;
    };
    // `statvfs` on the nearest existing parent: a title asks about a volume,
    // and a path inside it is what it has.
    let mut at = path.as_path();
    let stats = loop {
        let bytes = at.to_string_lossy();
        let mut terminated = bytes.as_bytes().to_vec();
        terminated.push(0);
        // SAFETY: a NUL-terminated path and room for the statistics.
        let mut stats: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: as above.
        if unsafe { libc::statvfs(terminated.as_ptr().cast(), &mut stats) } == 0 {
            break Some(stats);
        }
        match at.parent() {
            Some(parent) => at = parent,
            None => break None,
        }
    };
    let Some(stats) = stats else {
        teb::set_last_error(ERROR_PATH_NOT_FOUND);
        return 0;
    };
    let unit = stats.f_frsize.max(1);
    let all = stats.f_blocks * unit;
    let free_bytes = stats.f_bfree * unit;
    let usable = stats.f_bavail * unit;
    if !available.is_null() {
        // SAFETY: the title's own out-parameters.
        unsafe { available.write_unaligned(usable) };
    }
    if !total.is_null() {
        // SAFETY: as above.
        unsafe { total.write_unaligned(all) };
    }
    if !free.is_null() {
        // SAFETY: as above.
        unsafe { free.write_unaligned(free_bytes) };
    }
    1
}

/// `GetTempPathW`: this process's temporary directory, as the title's
/// wide string with a trailing separator.
pub unsafe extern "win64" fn GetTempPathW(count: u32, buffer: *mut u16) -> u32 {
    if buffer.is_null() || count == 0 {
        teb::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return (std::env::temp_dir().to_string_lossy().len() + 1) as u32;
    }
    let temp = std::env::temp_dir();
    let mut units: Vec<u16> = temp.to_string_lossy().encode_utf16().collect();
    units.push(0);
    let mut text = host_path(units.as_ptr())
        .unwrap_or(temp)
        .to_string_lossy()
        .into_owned();
    if !text.ends_with('/') {
        text.push('/');
    }
    let wide: Vec<u16> = text.encode_utf16().collect();
    if wide.len() + 1 > count as usize {
        // SAFETY: the title passes room for the length it asked about.
        unsafe { buffer.write_unaligned(0) };
        teb::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return (wide.len() + 1) as u32;
    }
    for (index, unit) in wide.iter().enumerate() {
        // SAFETY: the buffer has room, checked above.
        unsafe { buffer.add(index).write_unaligned(*unit) };
    }
    // SAFETY: one more unit, still inside the buffer.
    unsafe { buffer.add(wide.len()).write_unaligned(0) };
    wide.len() as u32
}

/// `GetFileInformationByHandle`.
pub unsafe extern "win64" fn GetFileInformationByHandle(
    handle: usize,
    info: *mut FileInformation,
) -> i32 {
    if info.is_null() {
        return 0;
    }
    let got = with_file(handle, |file| {
        let meta = std::fs::metadata(&file.path).ok()?;
        let mut information = FileInformation {
            attributes: attributes_of(&file.path),
            links: 1,
            ..Default::default()
        };
        (information.creation_low, information.creation_high) = filetime_of(meta.created());
        (information.access_low, information.access_high) = filetime_of(meta.accessed());
        (information.write_low, information.write_high) = filetime_of(meta.modified());
        let len = meta.len();
        information.size_low = len as u32;
        information.size_high = (len >> 32) as u32;
        Some(information)
    });
    match got.flatten() {
        Some(information) => {
            // SAFETY: the title passes room for the structure.
            unsafe { info.write_unaligned(information) };
            1
        }
        None => {
            teb::set_last_error(ERROR_INVALID_HANDLE);
            0
        }
    }
}

/// `GetFileTime`.
pub unsafe extern "win64" fn GetFileTime(
    handle: usize,
    creation: *mut FileTime,
    accessed: *mut FileTime,
    written: *mut FileTime,
) -> i32 {
    if creation.is_null() && accessed.is_null() && written.is_null() {
        return 1;
    }
    let times = with_file(handle, |file| {
        let meta = std::fs::metadata(&file.path).ok()?;
        Some((
            filetime_of(meta.created()),
            filetime_of(meta.accessed()),
            filetime_of(meta.modified()),
        ))
    });
    let Some((made, read, wrote)) = times.flatten() else {
        teb::set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    for (slot, (low, high)) in [(creation, made), (accessed, read), (written, wrote)] {
        if !slot.is_null() {
            // SAFETY: the title's own out-parameters.
            unsafe { slot.write_unaligned(FileTime { low, high }) };
        }
    }
    1
}

/// `SetFileTime`: accepted and not applied — a host file's timestamps are the
/// host's, and a title that stamps a save writes its own header anyway.
pub unsafe extern "win64" fn SetFileTime(
    _handle: usize,
    _creation: *const FileTime,
    _accessed: *const FileTime,
    _written: *const FileTime,
) -> i32 {
    1
}

/// `FileTimeToSystemTime`: the calendar arithmetic, in UTC.
pub unsafe extern "win64" fn FileTimeToSystemTime(
    time: *const FileTime,
    out: *mut SystemTime,
) -> i32 {
    if time.is_null() || out.is_null() {
        return 0;
    }
    // SAFETY: the title's own values.
    let (low, high) = unsafe { (time.read_unaligned().low, time.read_unaligned().high) };
    let units = (u64::from(high) << 32) | u64::from(low);
    let filled = system_time_of(units);
    // SAFETY: the title's own out-parameter.
    unsafe { out.write_unaligned(filled) };
    1
}

/// `SystemTimeToFileTime`: the same, back.
pub unsafe extern "win64" fn SystemTimeToFileTime(
    time: *const SystemTime,
    out: *mut FileTime,
) -> i32 {
    if time.is_null() || out.is_null() {
        return 0;
    }
    // SAFETY: the title's own values.
    let at = unsafe { time.read_unaligned() };
    let Some(units) = units_of(at) else {
        return 0;
    };
    // SAFETY: the title's own out-parameter.
    unsafe {
        out.write_unaligned(FileTime {
            low: units as u32,
            high: (units >> 32) as u32,
        })
    };
    1
}

/// The 100-ns count a calendar date names, or `None` for a date that is not
/// one.
fn units_of(at: SystemTime) -> Option<u64> {
    let year = i64::from(at.year);
    let month = i64::from(at.month);
    let day = i64::from(at.day);
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    // Days from 1601-01-01 to the given date, by the civil-from-days inverse.
    let year_adjusted = if month <= 2 { year - 1 } else { year };
    let era = if year_adjusted >= 0 {
        year_adjusted
    } else {
        year_adjusted - 399
    } / 400;
    let year_of_era = year_adjusted - era * 400;
    let month_index = (month + 9) % 12;
    let day_of_year = (153 * month_index + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    // 1601-01-01 is 134774 days before 1970-01-01, which is 719468 days after
    // 0000-03-01 in the civil count.
    let days = era * 146097 + day_of_era - 719468 + 134_774;
    let seconds =
        days * 86400 + i64::from(at.hour) * 3600 + i64::from(at.minute) * 60 + i64::from(at.second);
    let units = u64::try_from(seconds).ok()? * 10_000_000 + u64::from(at.milliseconds) * 10_000;
    Some(units)
}

/// The calendar date a 100-ns count from 1601 names.
fn system_time_of(units: u64) -> SystemTime {
    let seconds = (units / 10_000_000) as i64;
    let millis = ((units % 10_000_000) / 10_000) as u16;
    // Days since 1601-01-01, then the civil date of that day.
    let since_1601 = seconds / 86400;
    // `civil_from_days` takes days since 1970-01-01 and adds 719468 itself,
    // so the count handed over stops at the epoch.
    let within = seconds % 86400;
    let civil = civil_from_days(since_1601 - 134_774);
    SystemTime {
        year: civil.0 as u16,
        month: civil.1 as u16,
        // 1601-01-01 was a Monday, so its own weekday is `since_1601 % 7`.
        day_of_week: (since_1601.rem_euclid(7)) as u16,
        day: civil.2 as u16,
        hour: (within / 3600) as u16,
        minute: ((within % 3600) / 60) as u16,
        second: (within % 60) as u16,
        milliseconds: millis,
    }
}

/// The civil date of a day count since 0000-03-01 (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let days = days + 719468;
    let era = if days >= 0 { days } else { days - 146096 } / 146097;
    let day_of_era = days - era * 146097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36524 - day_of_era / 146096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    if month <= 2 {
        year += 1;
    }
    (year, month, day)
}

/// `FileTimeToLocalFileTime` and `LocalFileTimeToFileTime`: the host's own
/// zone is the local one, so the conversion is through the host's offsets.
pub unsafe extern "win64" fn FileTimeToLocalFileTime(
    time: *const FileTime,
    out: *mut FileTime,
) -> i32 {
    if time.is_null() || out.is_null() {
        return 0;
    }
    // SAFETY: the title's own values.
    let at = unsafe { time.read_unaligned() };
    let units = (u64::from(at.high) << 32) | u64::from(at.low);
    let shifted = shift_zone(units, true);
    // SAFETY: the title's own out-parameter.
    unsafe {
        out.write_unaligned(FileTime {
            low: shifted as u32,
            high: (shifted >> 32) as u32,
        })
    };
    1
}

/// See [`FileTimeToLocalFileTime`].
pub unsafe extern "win64" fn LocalFileTimeToFileTime(
    time: *const FileTime,
    out: *mut FileTime,
) -> i32 {
    if time.is_null() || out.is_null() {
        return 0;
    }
    // SAFETY: the title's own values.
    let at = unsafe { time.read_unaligned() };
    let units = (u64::from(at.high) << 32) | u64::from(at.low);
    let shifted = shift_zone(units, false);
    // SAFETY: the title's own out-parameter.
    unsafe {
        out.write_unaligned(FileTime {
            low: shifted as u32,
            high: (shifted >> 32) as u32,
        })
    };
    1
}

/// `units`, moved between UTC and the host's local zone.
fn shift_zone(units: u64, to_local: bool) -> u64 {
    /// The count of seconds from 1601 to 1970.
    const EPOCH: i64 = 11_644_473_600;
    let seconds = (units / 10_000_000) as i64;
    let (unix, rest) = (seconds - EPOCH, units % 10_000_000);
    // SAFETY: a `tm` this frame owns, and the host's own conversion.
    let offset = unsafe {
        let at = unix as libc::time_t;
        let mut local: libc::tm = std::mem::zeroed();
        libc::localtime_r(&at, &mut local);
        local.tm_gmtoff
    };
    let moved = if to_local {
        unix + offset
    } else {
        unix - offset
    };
    ((moved + EPOCH) as u64) * 10_000_000 + rest
}

/// `FindFirstFileW`.
pub unsafe extern "win64" fn FindFirstFileW(pattern: *const u16, data: *mut FindData) -> usize {
    // SAFETY: the title's own pattern and room for the structure.
    unsafe { scan(pattern, data, false) }
}

/// `FindFirstFileExW`: the extended form, with the same result here.
pub unsafe extern "win64" fn FindFirstFileExW(
    pattern: *const u16,
    _level: u32,
    data: *mut FindData,
    _search: u32,
    _filter: *mut c_void,
    _flags: u32,
) -> usize {
    // SAFETY: forwarded with the same arguments the simple form has.
    unsafe { scan(pattern, data, false) }
}

/// The scan both `FindFirstFile` forms share.
unsafe fn scan(pattern: *const u16, data: *mut FindData, _extended: bool) -> usize {
    if data.is_null() {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID;
    }
    let Some(path) = host_path(pattern) else {
        teb::set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID;
    };
    let directory = path.parent().map_or_else(PathBuf::new, Path::to_path_buf);
    let pattern = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "*".into());
    let matcher = glob_of(&pattern);
    let Ok(entries) = std::fs::read_dir(&directory) else {
        teb::set_last_error(ERROR_PATH_NOT_FOUND);
        return INVALID;
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !matcher(&name) {
            continue;
        }
        found.push(describe(&entry.path(), &name));
    }
    if found.is_empty() {
        teb::set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID;
    }
    // SAFETY: the title passes room for the structure.
    unsafe { data.write_unaligned(found[0]) };
    let mut scans = SCANS.lock();
    let index = match scans.iter().position(Option::is_none) {
        Some(index) => {
            scans[index] = Some(Scan {
                entries: found,
                next: 1,
            });
            index
        }
        None => {
            scans.push(Some(Scan {
                entries: found,
                next: 1,
            }));
            scans.len() - 1
        }
    };
    FIRST + index * STRIDE
}

/// `FindNextFileW`.
pub unsafe extern "win64" fn FindNextFileW(handle: usize, data: *mut FindData) -> i32 {
    if data.is_null() || handle < FIRST || !(handle - FIRST).is_multiple_of(STRIDE) || handle == INVALID {
        return 0;
    }
    let mut scans = SCANS.lock();
    let Some(scan) = scans
        .get_mut((handle - FIRST) / STRIDE)
        .and_then(Option::as_mut)
    else {
        return 0;
    };
    match scan.entries.get(scan.next) {
        Some(entry) => {
            // SAFETY: the title passes room for the structure.
            unsafe { data.write_unaligned(*entry) };
            scan.next += 1;
            1
        }
        None => {
            teb::set_last_error(ERROR_NO_MORE_FILES);
            0
        }
    }
}

/// `FindClose`: a scan handle, or a file that was opened on a directory.
pub extern "win64" fn FindClose(handle: usize) -> i32 {
    if handle < FIRST || !(handle - FIRST).is_multiple_of(STRIDE) || handle == INVALID {
        return 0;
    }
    let mut scans = SCANS.lock();
    if let Some(slot) = scans.get_mut((handle - FIRST) / STRIDE) {
        *slot = None;
    }
    drop(scans);
    close(handle);
    1
}

/// One directory entry, as `WIN32_FIND_DATAW` describes it.
fn describe(path: &Path, name: &str) -> FindData {
    let mut data = FindData {
        attributes: attributes_of(path),
        ..Default::default()
    };
    if let Ok(meta) = std::fs::metadata(path) {
        let len = meta.len();
        data.size_low = len as u32;
        data.size_high = (len >> 32) as u32;
        (data.creation_low, data.creation_high) = filetime_of(meta.created());
        (data.access_low, data.access_high) = filetime_of(meta.accessed());
        (data.write_low, data.write_high) = filetime_of(meta.modified());
    }
    for (index, unit) in name.encode_utf16().take(259).enumerate() {
        data.name[index] = unit;
    }
    data
}

/// A path pattern's match test: `*` and `?` only, which is what a title uses.
fn glob_of(pattern: &str) -> impl Fn(&str) -> bool {
    let pattern = pattern.to_lowercase();
    move |name: &str| {
        let name = name.to_lowercase();
        let (pattern, name): (Vec<char>, Vec<char>) =
            (pattern.chars().collect(), name.chars().collect());
        let (mut p, mut n) = (0usize, 0usize);
        let (mut star, mut resume) = (None, 0usize);
        while n < name.len() {
            if p < pattern.len() && (pattern[p] == '?' || pattern[p] == name[n]) {
                p += 1;
                n += 1;
            } else if p < pattern.len() && pattern[p] == '*' {
                star = Some(p);
                resume = n;
                p += 1;
            } else if let Some(at) = star {
                p = at + 1;
                resume += 1;
                n = resume;
            } else {
                return false;
            }
        }
        pattern[p..].iter().all(|c| *c == '*')
    }
}

/// `CloseHandle` for a file: the platform's `kernel32` exports this to every
/// module, and the last one registered wins, so this is the file table's.
pub extern "win64" fn CloseHandle(handle: usize) -> i32 {
    close(handle);
    1
}

/// `AddVectoredExceptionHandler`: the title's own first-chance handler,
/// registered in the loader's list and called by its dispatcher before any
/// frame handler.
///
/// It has to be that list and not a token that pretends to work: Bink2 names
/// its threads by raising `MS_VC_EXCEPTION` and swallowing it in a vectored
/// handler (`cmp [record], 0x406d1388` then `EXCEPTION_CONTINUE_EXECUTION`).
/// A title whose handler never runs dies inside its own thread-naming call,
/// several frames from anything it did wrong. `first` puts it at the head of
/// the list, which is the order Windows calls them in.
pub unsafe extern "win64" fn AddVectoredExceptionHandler(
    first: u32,
    handler: *mut c_void,
) -> *mut c_void {
    if handler.is_null() {
        return std::ptr::null_mut();
    }
    victory_loader::linux::seh::add_vectored_handler(false, first != 0, handler as usize)
        as *mut c_void
}

/// `RemoveVectoredExceptionHandler`: non-zero when the token was one of the
/// handles the loader handed out.
pub extern "win64" fn RemoveVectoredExceptionHandler(token: *mut c_void) -> u32 {
    u32::from(victory_loader::linux::seh::remove_vectored_handler(
        false,
        token as usize,
    ))
}

/// `WerRegisterFile`: the crash reporter is this program's own log, so there
/// is nothing to add to it.
pub unsafe extern "win64" fn WerRegisterFile(_path: *const u16, _kind: u32, _flags: u32) -> i32 {
    0
}

/// `SetNamedPipeHandleState`: there are no named pipes here, and a title that
/// opened one would have failed at `CreateFileW` already.
pub extern "win64" fn SetNamedPipeHandleState(
    _pipe: usize,
    _mode: *mut u32,
    _collect: *mut u32,
    _timeout: *mut u32,
) -> i32 {
    0
}

/// `WaitNamedPipeW`: the same, and "no such pipe".
pub extern "win64" fn WaitNamedPipeW(_name: *const u16, _timeout: u32) -> i32 {
    0
}

/// The module: files, directories, their metadata, and the pipe and reporter
/// calls that have nothing to answer.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "w32-file",
        dlls: &[
            "kernel32.dll",
            "api-ms-win-core-file-l1-1-0.dll",
            "api-ms-win-core-file-l1-1-1.dll",
            "api-ms-win-core-file-l1-2-0.dll",
            "api-ms-win-core-file-l2-1-0.dll",
            "api-ms-win-core-file-l2-1-1.dll",
            // The calendar conversions a title imports from the timezone set.
            "api-ms-win-core-timezone-l1-1-0.dll",
            "api-ms-win-core-namedpipe-l1-1-0.dll",
            "api-ms-win-core-namedpipe-l1-2-0.dll",
            "api-ms-win-core-windowserrorreporting-l1-1-0.dll",
            "api-ms-win-core-errorhandling-l1-1-1.dll",
        ],
        exports: vec![
            hle_export!(CreateFileW),
            hle_export!(CreateFileA),
            hle_export!(CreateFile2),
            hle_export!(ReadFile),
            hle_export!(WriteFile),
            hle_export!(SetFilePointer),
            hle_export!(SetFilePointerEx),
            hle_export!(GetFileSizeEx),
            hle_export!(GetFileAttributesW),
            hle_export!(GetFileAttributesA),
            hle_export!(SetFileAttributesW),
            hle_export!(DeleteFileW),
            hle_export!(CreateDirectoryW),
            hle_export!(RemoveDirectoryW),
            hle_export!(MoveFileExW),
            hle_export!(CopyFile2),
            hle_export!(CreateHardLinkW),
            hle_export!(CreateSymbolicLinkW),
            hle_export!(FlushFileBuffers),
            hle_export!(SetEndOfFile),
            hle_export!(GetDiskFreeSpaceExW),
            hle_export!(GetTempPathW),
            hle_export!(GetFileInformationByHandle),
            hle_export!(GetFileTime),
            hle_export!(SetFileTime),
            hle_export!(FileTimeToSystemTime),
            hle_export!(SystemTimeToFileTime),
            hle_export!(FileTimeToLocalFileTime),
            hle_export!(LocalFileTimeToFileTime),
            hle_export!(FindFirstFileW),
            hle_export!(FindFirstFileExW),
            hle_export!(FindNextFileW),
            hle_export!(FindClose),
            hle_export!(GetFileAttributesExW),
            hle_export!(AddVectoredExceptionHandler),
            hle_export!(RemoveVectoredExceptionHandler),
            hle_export!(WerRegisterFile),
            hle_export!(SetNamedPipeHandleState),
            hle_export!(WaitNamedPipeW),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The round trip between a calendar date and its 100-ns count, which is
    /// what a save file's header goes through.
    #[test]
    fn a_date_survives_its_count() {
        let at = SystemTime {
            year: 2026,
            month: 11,
            day: 29,
            hour: 14,
            minute: 30,
            second: 0,
            milliseconds: 0,
            day_of_week: 0,
        };
        let units = units_of(at).expect("a real date");
        let back = system_time_of(units);
        assert_eq!((back.year, back.month, back.day), (2026, 11, 29));
        assert_eq!((back.hour, back.minute), (14, 30));
    }

    /// A date that does not exist is refused rather than guessed at.
    #[test]
    fn an_impossible_date_is_refused() {
        let at = SystemTime {
            year: 2026,
            month: 13,
            day: 1,
            ..Default::default()
        };
        assert!(units_of(at).is_none());
    }

    /// The glob a directory scan uses: `*` and `?`, case-insensitive.
    #[test]
    fn a_pattern_matches_as_a_title_expects() {
        let matcher = glob_of("*.pak");
        assert!(matcher("data.pak"));
        assert!(matcher("DATA.PAK"));
        assert!(!matcher("data.pakx"));
        let matcher = glob_of("ch?nk");
        assert!(matcher("chunk"));
        assert!(!matcher("cnk"));
    }

    /// A path the console's model does not own is taken as the host's own.
    #[test]
    fn a_host_path_is_left_alone() {
        let path = host_path_a(c"/tmp/x".as_ptr().cast()).expect("a path");
        assert_eq!(path, PathBuf::from("/tmp/x"));
    }

    /// The disposition and access bits become the host's own flags.
    #[test]
    fn a_disposition_becomes_flags() {
        assert!(open_flags(GENERIC_READ, OPEN_EXISTING).is_some_and(|f| f & libc::O_TRUNC == 0));
        assert!(open_flags(GENERIC_WRITE, CREATE_ALWAYS).is_some_and(|f| f & libc::O_CREAT != 0));
        assert!(open_flags(GENERIC_READ, 9).is_none(), "not a disposition");
    }

    #[test]
    fn concurrent_overlapped_reads_and_fstat_file_size_work() {
        use std::io::Write;
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        let payload: Vec<u8> = (0..8192u32).map(|i| (i * 17) as u8).collect();
        tmp.write_all(&payload).expect("write");
        tmp.flush().expect("flush");

        let path_w: Vec<u16> = tmp
            .path()
            .to_string_lossy()
            .encode_utf16()
            .chain([0])
            .collect();
        // SAFETY: valid NUL-terminated UTF-16 path.
        let handle = unsafe {
            CreateFileW(
                path_w.as_ptr(),
                GENERIC_READ,
                0,
                std::ptr::null_mut(),
                OPEN_EXISTING,
                0,
                0,
            )
        };
        assert_ne!(handle, INVALID);

        let mut size = 0i64;
        // SAFETY: valid handle and out pointer.
        assert_eq!(unsafe { GetFileSizeEx(handle, &mut size) }, 1);
        assert_eq!(size as usize, payload.len());

        let expected = std::sync::Arc::new(payload);
        std::thread::scope(|s| {
            for t in 0..8usize {
                let expected = expected.clone();
                s.spawn(move || {
                    let off = (t * 1024) as u32;
                    let mut buf = vec![0u8; 1024];
                    let mut read = 0u32;
                    let mut ov = Overlapped {
                        internal: 0,
                        internal_high: 0,
                        offset: off,
                        offset_high: 0,
                        h_event: 0,
                    };
                    // SAFETY: valid handle, buffer, and OVERLAPPED struct.
                    let ok = unsafe {
                        ReadFile(
                            handle,
                            buf.as_mut_ptr(),
                            1024,
                            &mut read,
                            (&raw mut ov).cast(),
                        )
                    };
                    assert_eq!(ok, 1);
                    assert_eq!(read, 1024);
                    assert_eq!(buf, &expected[off as usize..off as usize + 1024]);
                });
            }
        });
        close(handle);
    }
}
