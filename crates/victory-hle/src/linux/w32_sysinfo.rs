//! What this machine is: cores, memory, page size.
//!
//! A title asks before it sizes its thread pools and its heaps, and a whole
//! start-up path hangs off the answers: `GetLogicalProcessorInformation`
//! decides how many worker threads there are, and `GlobalMemoryStatusEx`
//! decides how large an arena it reserves. An unimplemented stub answers zero
//! to both, and a title that believes it has no cores and no memory stops at
//! its own assert — so these report the host's real numbers.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use victory_loader::linux::teb;

use crate::{HleModule, hle_export};

/// `ERROR_INSUFFICIENT_BUFFER`: the caller's buffer is too small, and the size
/// it should have been is reported.
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
/// `ERROR_SUCCESS`.
#[allow(dead_code)]
const ERROR_SUCCESS: u32 = 0;

/// `RelationProcessorCore`: the relationship a title almost always asks for.
const RELATION_PROCESSOR_CORE: u32 = 0;

/// One `SYSTEM_LOGICAL_PROCESSOR_INFORMATION`, as x64 lays it out: a mask,
/// the relationship word, and 16 bytes of union.
#[repr(C)]
struct ProcessorInformation {
    mask: usize,
    relationship: u32,
    _pad: u32,
    _union: [u8; 16],
}

/// `MEMORYSTATUSEX`: the length first, then the two loads and the six sizes.
#[repr(C)]
struct MemoryStatusEx {
    length: u32,
    load: u32,
    total_physical: u64,
    available_physical: u64,
    total_page_file: u64,
    available_page_file: u64,
    total_virtual: u64,
    available_virtual: u64,
    available_extended_virtual: u64,
}

/// `SYSTEM_INFO`: the architecture word, the page size, the two address
/// limits, the processor mask and count, the allocation granularity and the
/// two level words.
#[repr(C)]
struct SystemInfo {
    architecture: u16,
    reserved: u16,
    page_size: u32,
    minimum_address: *mut c_void,
    maximum_address: *mut c_void,
    processor_mask: usize,
    processors: u32,
    processor_type: u32,
    allocation_granularity: u32,
    processor_level: u16,
    processor_revision: u16,
}

/// `PROCESSOR_ARCHITECTURE_AMD64`.
const ARCHITECTURE_AMD64: u16 = 9;

/// The host's page size, which is the granularity a title may rely on.
fn page_size() -> u32 {
    // SAFETY: `sysconf` takes a name and returns a long; no pointers.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    u32::try_from(page).ok().filter(|p| *p != 0).unwrap_or(4096)
}

/// How many processors this process may run on now, never zero.
fn processors() -> u32 {
    let count = std::thread::available_parallelism().map_or(0, |n| n.get());
    u32::try_from(count).ok().filter(|c| *c > 0).unwrap_or(1)
}

/// The host's physical memory, from `/proc/meminfo`.
pub(crate) fn memory() -> (u64, u64) {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let field = |name: &str| -> u64 {
        text.lines()
            .find(|line| line.starts_with(name))
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|kb| kb.parse::<u64>().ok())
            .map_or(0, |kb| kb * 1024)
    };
    (field("MemTotal:"), field("MemAvailable:"))
}

/// `GetLogicalProcessorInformation`: one entry per core, each with its bit.
///
/// A title that asks for anything but cores still gets cores: it is the
/// relationship every scheduler cares about, and answering with an empty array
/// is the one answer that stops a thread pool from being made.
pub unsafe extern "win64" fn GetLogicalProcessorInformation(
    buffer: *mut ProcessorInformation,
    length: *mut u32,
) -> i32 {
    if length.is_null() {
        teb::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let count = processors().min(usize::BITS) as usize;
    let need = u32::try_from(count * std::mem::size_of::<ProcessorInformation>()).unwrap_or(0);
    // SAFETY: the caller passes room for the length.
    let offered = unsafe { length.read_unaligned() };
    if buffer.is_null() || offered < need {
        // SAFETY: as above; this is the size the caller must pass.
        unsafe { length.write_unaligned(need) };
        teb::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    for index in 0..count {
        let entry = ProcessorInformation {
            mask: 1usize << index,
            relationship: RELATION_PROCESSOR_CORE,
            _pad: 0,
            _union: [0; 16],
        };
        // SAFETY: the caller's buffer holds `count` entries, checked above.
        unsafe { buffer.add(index).write_unaligned(entry) };
    }
    // SAFETY: as above.
    unsafe { length.write_unaligned(need) };
    1
}

/// `GlobalMemoryStatusEx`: the host's memory, and the console's virtual space.
///
/// The title's own arena is sized from `ullTotalVirtual`, which on the console
/// is the whole 16 GiB the machine has; on the host the honest answer is the
/// address space a process may use, which is what a 64-bit title expects.
pub unsafe extern "win64" fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32 {
    if status.is_null() {
        return 0;
    }
    // SAFETY: the caller passes its own structure; the length word is read
    // before anything is written, as the API's contract says.
    let offered = unsafe { status.read_unaligned() }.length as usize;
    if offered < std::mem::size_of::<MemoryStatusEx>() {
        return 0;
    }
    let (total, available) = memory();
    let load = if total == 0 {
        0
    } else {
        u32::try_from((total - available) * 100 / total).unwrap_or(0)
    };
    let filled = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        load,
        total_physical: total,
        available_physical: available,
        // The page file is the host's swap, which a title only uses as a
        // backstop: report it as the memory it can grow into.
        total_page_file: total.saturating_add(available),
        available_page_file: available,
        total_virtual: 1 << 47,
        available_virtual: 1 << 46,
        available_extended_virtual: 0,
    };
    // SAFETY: the caller's buffer holds the whole structure, checked above.
    unsafe { status.write_unaligned(filled) };
    1
}

/// `GetSystemInfo`: the same facts, in the older shape.
pub unsafe extern "win64" fn GetSystemInfo(info: *mut SystemInfo) {
    fill(info);
}

/// `GetNativeSystemInfo`: there is one architecture here, so the same answer.
pub unsafe extern "win64" fn GetNativeSystemInfo(info: *mut SystemInfo) {
    fill(info);
}

fn fill(info: *mut SystemInfo) {
    if info.is_null() {
        return;
    }
    let count = processors();
    let filled = SystemInfo {
        architecture: ARCHITECTURE_AMD64,
        reserved: 0,
        page_size: page_size(),
        // The lowest address a title may map: 64 KiB, as Windows' own.
        minimum_address: 0x1_0000usize as *mut c_void,
        // The highest: the top of the guest's 47-bit address space.
        maximum_address: (1usize << 47) as *mut c_void,
        processor_mask: if count >= usize::BITS {
            usize::MAX
        } else {
            (1usize << count) - 1
        },
        processors: count,
        processor_type: 8664, // PROCESSOR_AMD_X8664
        allocation_granularity: page_size().max(64 << 10),
        processor_level: 6,
        processor_revision: 0,
    };
    // SAFETY: the caller passes its own structure, or NULL (checked).
    unsafe { info.write_unaligned(filled) };
}

/// The module: the host's own facts, told to the title.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "sysinfo",
        dlls: &[
            "api-ms-win-core-sysinfo-l1-1-0.dll",
            "api-ms-win-core-sysinfo-l1-2-0.dll",
            "kernel32.dll",
        ],
        exports: vec![
            hle_export!(GetLogicalProcessorInformation),
            hle_export!(GlobalMemoryStatusEx),
            hle_export!(GetSystemInfo),
            hle_export!(GetNativeSystemInfo),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The size query reports what the caller must pass, and a buffer of that
    /// size then gets one entry per core.
    #[test]
    fn logical_processors_are_one_per_core() {
        let mut length: u32 = 0;
        // SAFETY: room for the length word.
        let refused = unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut length) };
        assert_eq!(refused, 0, "a null buffer is refused");
        assert_eq!(
            length as usize,
            processors().min(usize::BITS) as usize * std::mem::size_of::<ProcessorInformation>()
        );
        let mut buffer: Vec<ProcessorInformation> = Vec::new();
        buffer.resize_with(processors().min(usize::BITS) as usize, || {
            ProcessorInformation {
                mask: 0,
                relationship: 0,
                _pad: 0,
                _union: [0; 16],
            }
        });
        // SAFETY: the buffer is exactly the size the query asked for.
        let ok = unsafe { GetLogicalProcessorInformation(buffer.as_mut_ptr(), &mut length) };
        assert_eq!(ok, 1);
        assert_eq!(buffer[0].mask, 1);
        assert_eq!(buffer[0].relationship, RELATION_PROCESSOR_CORE);
    }

    /// Memory is reported as nonzero, with the load a percentage.
    #[test]
    fn memory_is_the_hosts() {
        // SAFETY: zeroed is a length of 0, which is refused before any write.
        let mut status: MemoryStatusEx = unsafe { std::mem::zeroed() };
        status.length = std::mem::size_of::<MemoryStatusEx>() as u32;
        // SAFETY: the structure is whole, and its length word is filled.
        assert_eq!(unsafe { GlobalMemoryStatusEx(&mut status) }, 1);
        assert!(status.total_physical > 0, "the host has memory");
        assert!(status.load <= 100, "a percentage");
    }
}
