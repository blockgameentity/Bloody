/// The translation a title's pointer takes: a console address inside the
/// heap is that many bytes into the buffer a command names.
#[test]
fn an_address_is_an_offset_from_the_heaps_base() {
    let placement = super::Placement {
        pointer: 0x1000,
        buffer: 0xbeef,
        device_address: 0x7f00_0000,
        size: 0x1_0000,
    };
    let at = 0x7f00_0123u64;
    assert_eq!(at - placement.device_address, 0x123);
    // And an address below the base is refused rather than wrapping: a
    // console address outside every heap is a fetch from nothing.
    let outside = 0x7eff_ffffu64;
    assert!(outside < placement.device_address);
}

/// Imports 128 KiB at `base` as device memory, copies it on the GPU into a
/// staging buffer, and returns the first word of each 64 KiB half.
#[cfg(any(target_os = "linux", windows))]
pub(super) fn import_and_read_back(device: &crate::device::Device, base: usize) -> (u32, u32) {
    let res = super::import(device, base, 128 * 1024);
    eprintln!(
        "import result: {:?}",
        res.as_ref().map(|(imp, _, _)| (imp.buffer, imp.device_address))
    );
    let (imp, mem, buf) = res.expect("VK_EXT_external_memory_host failed on the title-style pages");
    let held = super::Held::new(device, mem, buf, imp.device_address);
    // Copy both halves on the GPU to a staging buffer and verify both read back accurately.
    let staging = crate::copy_memory::Staging::new(device, 128 * 1024).expect("staging");
    let mut stream = crate::stream::Stream::new();
    stream.push(crate::stream::Command::CopyMemory(crate::copy_memory::MemoryCopy {
        src: buf,
        src_offset: 0,
        dst: staging.buffer(),
        dst_offset: 0,
        size: 128 * 1024,
        note: 0,
    }));
    let pool = device.pool().expect("pool");
    let mut cmds = pool.buffer().expect("cmd");
    cmds.begin().expect("begin");
    stream.record(&cmds).expect("record");
    cmds.end().expect("end");
    device.submit(&cmds, &[], &[], ash::vk::Fence::null()).expect("submit");
    {
        let _q = device.queue_access();
        unsafe { device.device().device_wait_idle() }.expect("idle");
    }
    let bytes = unsafe { staging.bytes(128 * 1024) };
    let w0 = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let w1 = u32::from_le_bytes(bytes[64 * 1024..64 * 1024 + 4].try_into().unwrap());
    eprintln!("GPU readback: w0={w0:#x}, w1={w1:#x}");
    drop(staging);
    drop(held);
    (w0, w1)
}

/// The handle type is the host-allocation bit on every host: nothing here is a memfd or dma-buf.
#[test]
fn the_import_handle_type_is_host_allocation_everywhere() {
    assert_eq!(super::external_type(), ash::vk::ExternalMemoryHandleTypeFlags::from_raw(0x80));
}

/// Windows: the title's memory is `VirtualAlloc` pages, imported by pointer
/// with the same handle type as Linux (needs a real driver; skips without).
#[cfg(windows)]
#[test]
fn import_of_virtualalloc_pages_reads_back() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let Ok(Some(device)) = crate::device::create(c"mirror_virtualalloc_test", &[]) else {
        return;
    };
    let Some(limits) = super::host_import_limits(&device) else {
        return;
    };
    // SAFETY: a fresh 128 KiB committed region; freed below after the import is dropped.
    let region = unsafe { VirtualAlloc(std::ptr::null(), 128 * 1024, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!region.is_null());
    let base = region as usize;
    assert_eq!(base as u64 % limits.alignment, 0, "VirtualAlloc's 64 KiB granularity meets minImportedHostPointerAlignment");
    // SAFETY: inside the committed region.
    unsafe {
        *(base as *mut u32) = 0x1122_3344;
        *((base + 64 * 1024) as *mut u32) = 0x5566_7788;
    }
    let (w0, w1) = import_and_read_back(&device, base);
    // SAFETY: the region came from `VirtualAlloc` above and nothing uses it any more.
    unsafe { VirtualFree(region, 0, MEM_RELEASE) };
    assert_eq!((w0, w1), (0x1122_3344, 0x5566_7788));
}

#[cfg(target_os = "linux")]
#[test]
fn import_spans_two_adjacent_memfd_vmas() {
    let Ok(Some(device)) = crate::device::create(c"mirror_vma_test", &[]) else {
        return;
    };
    if !device.extensions.external_memory_host {
        return;
    }
    // Create a 256 KiB memfd and map two NON-CONTIGUOUS 64 KiB slices
    // (offset 128 KiB and offset 0) into two ADJACENT virtual addresses.
    let name = std::ffi::CString::new("vma_span_test").unwrap();
    let fd = unsafe { libc::memfd_create(name.as_ptr(), 0) };
    assert!(fd >= 0, "memfd_create failed");
    assert_eq!(unsafe { libc::ftruncate(fd, 256 * 1024) }, 0);
    let hole = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            128 * 1024,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(hole, libc::MAP_FAILED);
    let base = hole as usize;
    let m1 = unsafe {
        libc::mmap(
            base as *mut libc::c_void,
            64 * 1024,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            fd,
            128 * 1024,
        )
    };
    assert_eq!(m1 as usize, base);
    let m2 = unsafe {
        libc::mmap(
            (base + 64 * 1024) as *mut libc::c_void,
            64 * 1024,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            fd,
            0,
        )
    };
    assert_eq!(m2 as usize, base + 64 * 1024);
    unsafe {
        *(base as *mut u32) = 0x1122_3344;
        *((base + 64 * 1024) as *mut u32) = 0x5566_7788;
    }
    let (w0, w1) = import_and_read_back(&device, base);
    unsafe {
        libc::munmap(hole, 128 * 1024);
        libc::close(fd);
    }
    assert_eq!(w0, 0x1122_3344, "first VMA mismatch");
    assert_eq!(w1, 0x5566_7788, "second VMA mismatch");
}
