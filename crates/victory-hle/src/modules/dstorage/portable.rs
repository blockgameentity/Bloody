//! The console's DirectStorage (`XCRDAPI.dll`) on non-Windows hosts.
//!
//! Implements `IDStorageFactoryX` (`OpenFile`, `CreateQueue`, `CreateStatusArray`,
//! `SetStagingBufferSize`) backed by `pread` + `zlib-rs` + `bcpack`
//! execution in [`portable_queue`] (`Submit` returns at once: `VICTORY_DSTORAGE_ASYNC`). Virtual console drives (`G:\`, `T:\`) are
//! resolved through [`crate::volumes::path_of`].

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_char, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use crate::{HleModule, hle_export};

#[path = "portable_direct.rs"]
mod direct;
#[path = "portable_exec.rs"]
mod exec;
#[path = "portable_fast_v2.rs"]
mod fast_v2;
#[path = "inflate_cache.rs"]
mod inflate_cache;
#[path = "portable_latency.rs"]
mod latency;
#[path = "portable_pipe.rs"]
mod pipe;
#[path = "portable_pipeline.rs"]
mod pipeline;
#[path = "portable_reads.rs"]
mod portable_reads;
#[path = "provenance.rs"]
pub mod provenance;
#[path = "portable_queue.rs"]
mod queue;
#[path = "portable_run.rs"]
mod run;
#[path = "portable_async.rs"]
mod submit_async;

use queue::{DStorageFile, Instance, QueueState, StatusArray};

/// `S_OK`.
pub const S_OK: i32 = 0;
/// `E_NOINTERFACE`.
pub const E_NOINTERFACE: i32 = 0x8000_4002_u32 as i32;
/// `E_POINTER`.
pub const E_POINTER: i32 = 0x8000_4003_u32 as i32;
/// `E_NOTIMPL`.
pub const E_NOTIMPL: i32 = 0x8000_4001_u32 as i32;
/// `E_INVALIDARG`.
pub const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
/// `E_PENDING`.
pub const E_PENDING: i32 = 0x8000_000A_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)`.
const E_FILE_NOT_FOUND: i32 = 0x8007_0002_u32 as i32;

/// The singleton factory a title holds: the interface pointer is the address of this.
#[repr(C)]
pub struct Factory {
    vtable: *const usize,
}

unsafe impl Sync for Factory {}
unsafe impl Send for Factory {}

#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

fn factory() -> &'static Factory {
    static FACTORY: OnceLock<&'static Factory> = OnceLock::new();
    FACTORY.get_or_init(|| {
        let vtable: &'static [usize] = Box::leak(
            vec![
                query_interface as *const () as usize,         // 0x00
                add_ref as *const () as usize,                 // 0x08
                release as *const () as usize,                 // 0x10
                create_queue_legacy as *const () as usize,     // 0x18
                open_file as *const () as usize,               // 0x20
                create_status_array as *const () as usize,     // 0x28
                set_cpu_affinity as *const () as usize,        // 0x30
                set_debug_flags as *const () as usize,         // 0x38
                set_staging_buffer_size as *const () as usize, // 0x40
                no_impl as *const () as usize,                 // 0x48
                create_queue as *const () as usize,            // 0x50
                no_impl as *const () as usize,                 // 0x58
                no_impl as *const () as usize,                 // 0x60
                no_impl as *const () as usize,                 // 0x68
                no_impl as *const () as usize,                 // 0x70
                no_impl as *const () as usize,                 // 0x78
            ]
            .into_boxed_slice(),
        );
        Box::leak(Box::new(Factory {
            vtable: vtable.as_ptr(),
        }))
    })
}

static REFS: AtomicU32 = AtomicU32::new(1);

#[inline(never)] // One address: the test compares it with the table.
extern "win64" fn query_interface(_: *mut c_void, iid: *const u8, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if iid.is_null() {
        return E_NOINTERFACE;
    }
    unsafe { out.write((factory() as *const Factory).cast_mut().cast()) };
    S_OK
}

#[inline(never)] // One address: the test compares it with the table.
extern "win64" fn add_ref(_: *mut c_void) -> u32 {
    REFS.fetch_add(1, Ordering::Relaxed) + 1
}

#[inline(never)] // One address: the test compares it with the table.
extern "win64" fn release(_: *mut c_void) -> u32 {
    REFS.fetch_sub(1, Ordering::AcqRel).saturating_sub(1).max(1)
}

#[inline(never)] // One address: the test compares it with the table.
extern "win64" fn open_file(
    _: *mut c_void,
    path: *const u16,
    _iid: *const u8,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    if path.is_null() {
        return E_INVALIDARG;
    }
    let wide = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        std::slice::from_raw_parts(path, len)
    };
    let path_text = String::from_utf16_lossy(wide);
    let host_path = crate::volumes::path_of(wide)
        .unwrap_or_else(|| PathBuf::from(path_text.replace('\\', "/")));
    match std::fs::File::open(&host_path) {
        Ok(file) => {
            tracing::info!(path = %path_text, host = %host_path.display(), "dstorage: file opened");
            let direct = direct::open_if_enabled(&host_path, &file);
            let obj = Instance::create(
                queue::file_vtable(),
                DStorageFile {
                    file,
                    path: path_text,
                    direct,
                },
            );
            unsafe { out.write(obj) };
            S_OK
        }
        Err(error) => {
            tracing::warn!(path = %path_text, host = %host_path.display(), %error, "dstorage: open_file failed");
            unsafe { out.write(std::ptr::null_mut()) };
            E_FILE_NOT_FOUND
        }
    }
}

extern "win64" fn create_status_array(
    _: *mut c_void,
    capacity: u32,
    name: *const c_char,
    _iid: *const u8,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let obj = Instance::create(queue::status_vtable(), StatusArray { entries });
    // The object's address, so a log line about a status can be matched to the
    // array it names: the same 0x18 bytes are what a title polls, and a queue
    // that reported someone else's object would look identical otherwise.
    tracing::info!(
        capacity,
        name = c_name(name),
        at = format_args!("{obj:p}"),
        "dstorage: status array"
    );
    unsafe { out.write(obj) };
    S_OK
}

extern "win64" fn create_queue(
    _: *mut c_void,
    desc: *const QueueDesc,
    _iid: *const u8,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::info!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name = c_name(desc.name),
        "dstorage: queue"
    );
    let state = QueueState::new(desc.source_type, desc.capacity, desc.priority, desc.name);
    let obj = Instance::create(queue::queue_vtable(), state);
    unsafe { out.write(obj) };
    S_OK
}

extern "win64" fn create_queue_legacy(
    this: *mut c_void,
    desc: *const u8,
    iid: *const u8,
    out: *mut *mut c_void,
) -> i32 {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let mut full: QueueDesc = unsafe { std::mem::zeroed() };
    unsafe { desc.copy_to_nonoverlapping((&raw mut full).cast::<u8>(), 0x18) };
    create_queue(this, &full, iid, out)
}

extern "win64" fn set_cpu_affinity(_: *mut c_void, _affinity: u64) -> i32 {
    S_OK
}

extern "win64" fn set_debug_flags(_: *mut c_void, _flags: u32) -> i32 {
    S_OK
}

extern "win64" fn set_staging_buffer_size(_: *mut c_void, size: u32) -> i32 {
    tracing::info!(size, "dstorage: staging buffer size");
    S_OK
}

extern "win64" fn no_impl() -> i32 {
    E_NOTIMPL
}

fn c_name(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

/// `DStorageGetFactory`: returns the singleton factory.
pub extern "win64" fn DStorageGetFactory(iid: *const u8, out: *mut *mut c_void) -> i32 {
    query_interface(std::ptr::null_mut(), iid, out)
}

/// The module: `xcrdapi.dll`'s DirectStorage factory.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_factory_is_a_singleton() {
        let mut first: *mut c_void = std::ptr::null_mut();
        let iid = 1u8;
        assert_eq!(DStorageGetFactory(&iid, &mut first), S_OK);
        let mut second: *mut c_void = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&iid, &mut second), S_OK);
        assert_eq!(first, second, "the same factory every time");
        assert_eq!(first as *const Factory, factory() as *const Factory);
    }

    #[test]
    fn the_vtable_starts_with_iunknown() {
        let table = unsafe { *factory().vtable };
        assert_eq!(table, query_interface as *const () as usize);
        unsafe {
            assert_eq!(*factory().vtable.add(1), add_ref as *const () as usize);
            assert_eq!(*factory().vtable.add(2), release as *const () as usize);
            assert_eq!(*factory().vtable.add(4), open_file as *const () as usize);
        }
    }

    #[test]
    fn a_null_out_pointer_is_refused() {
        let iid = 1u8;
        assert_eq!(DStorageGetFactory(&iid, std::ptr::null_mut()), E_POINTER);
        assert_eq!(no_impl(), E_NOTIMPL);
    }

    #[test]
    fn the_factory_survives_release() {
        for _ in 0..1000 {
            assert!(release(std::ptr::null_mut()) >= 1);
        }
    }
}
