//! G6: `VK_EXT_external_memory_host` import of a `MAP_SHARED` memfd view
//! (P3's chunk import). Questions, answered with numbers:
//!
//! * does the import work on a shared file mapping (not only anonymous
//!   memory), and does the GPU see what the CPU wrote through *another*
//!   mapping of the same memfd, and the CPU what the GPU wrote;
//! * does the driver fault in or pin the whole range at import (the memfd's
//!   allocated blocks and the process's `RssShmem` before and after), or only
//!   what is touched;
//! * time per import against size: 64 KiB, 1, 16, 256 MiB;
//! * the device's own limits that P3 must respect on other cards (an older
//!   GPU such as a GTX 1060): `minImportedHostPointerAlignment`,
//!   `maxMemoryAllocationSize`, and which memory types accept the pointer.
//!
//! Opt-in (`VICTORY_GATES=G6`), through `scripts/gpu` only. It makes no dma-buf
//! alias and no placed map (the things that hurt the card in G3): every
//! import is plain system memory, and the one GPU pass reads and writes
//! inside the imported buffer.

use std::time::{Duration, Instant};

use ash::vk;

use super::g1_placed::check_transformed;
use super::host::{self, memfd_blocks_kib, rss_shmem_kib};
use super::{Gate, pattern, say};

/// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT`.
fn handle_type() -> vk::ExternalMemoryHandleTypeFlags {
    vk::ExternalMemoryHandleTypeFlags::from_raw(0x80)
}

/// What one import cost and left behind.
pub(super) struct Imported {
    memory: vk::DeviceMemory,
    pub(super) buffer: vk::Buffer,
    pub(super) address: u64,
    /// `vkAllocateMemory` with the host pointer.
    alloc: Duration,
    /// Buffer, bind and device address.
    buffer_time: Duration,
}

impl Gate {
    /// Imports `size` bytes at `at` as one buffer with a device address.
    pub(super) fn import_host(&self, at: *mut u8, size: u64) -> Result<Imported, String> {
        let host = ash::ext::external_memory_host::Device::load(&self.instance, &self.device);
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: `at` is a live mapping the caller owns; the raw entry point
        // because this `ash` has no friendly method for it.
        let code = unsafe {
            (host.fp().get_memory_host_pointer_properties_ext)(
                self.device.handle(),
                handle_type(),
                at.cast(),
                &mut props,
            )
        };
        if code != vk::Result::SUCCESS {
            return Err(format!("vkGetMemoryHostPointerPropertiesEXT: {code:?}"));
        }
        // Host-visible only: the pages are system memory. Device-local if the
        // adapter lists such a type for the pointer (the backend prefers it).
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let ty = self
            .memory_type(
                props.memory_type_bits,
                want | vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .or_else(|| self.memory_type(props.memory_type_bits, want))
            .ok_or_else(|| format!("no host-visible type in {:#x}", props.memory_type_bits))?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let import = vk::ImportMemoryHostPointerInfoEXT {
            handle_type: handle_type(),
            p_host_pointer: at.cast(),
            p_next: std::ptr::from_mut(&mut flags).cast(),
            ..Default::default()
        };
        let mut alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(ty);
        alloc.p_next = std::ptr::from_ref(&import).cast();
        let began = Instant::now();
        // SAFETY: the import and flags nodes are locals alive for the call; the
        // pointer and size satisfy the adapter's alignment (checked by the caller).
        let memory = unsafe { self.device.allocate_memory(&alloc, None) }
            .map_err(|e| format!("vkAllocateMemory(import {size}): {e}"))?;
        let alloc_time = began.elapsed();
        let began = Instant::now();
        let mut external =
            vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type());
        let mut info = vk::BufferCreateInfo::default().size(size).usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_SRC,
        );
        info.p_next = std::ptr::from_mut(&mut external).cast();
        // SAFETY: a valid create info on a live device; `memory` is the import.
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|e| format!("vkCreateBuffer: {e}"))?;
        // SAFETY: as above.
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| format!("vkBindBufferMemory: {e}"))?;
        let address = self.address(buffer);
        Ok(Imported {
            memory,
            buffer,
            address,
            alloc: alloc_time,
            buffer_time: began.elapsed(),
        })
    }

    pub(super) fn drop_import(&self, i: &Imported) {
        // SAFETY: the GPU is idle (every use waited).
        unsafe {
            self.device.destroy_buffer(i.buffer, None);
            self.device.free_memory(i.memory, None);
        }
    }
}

/// The adapter's limits that an import must respect.
pub(super) fn limits(g: &Gate) -> (u64, u64) {
    let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut v11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut tail: *mut std::ffi::c_void = std::ptr::null_mut();
    super::link(&mut tail, &mut host_props);
    super::link(&mut tail, &mut v11);
    let mut query = vk::PhysicalDeviceProperties2 {
        p_next: tail,
        ..Default::default()
    };
    // SAFETY: locals outlive the call.
    unsafe {
        g.instance
            .get_physical_device_properties2(g.physical, &mut query)
    };
    (
        host_props.min_imported_host_pointer_alignment,
        v11.max_memory_allocation_size,
    )
}

fn median(mut v: Vec<Duration>) -> Duration {
    v.sort();
    v[v.len() / 2]
}

#[test]
fn g6_host_pointer_import_of_a_shared_memfd_view() {
    const SIZES: [u64; 4] = [64 << 10, 1 << 20, 16 << 20, 256 << 20];
    const REPEATS: usize = 8;
    let Some(g) = Gate::open("G6", &[vk::EXT_EXTERNAL_MEMORY_HOST_NAME]) else {
        return;
    };
    let (alignment, max_alloc) = limits(&g);
    let alignment = alignment.max(4096);
    let total: u64 = SIZES.iter().sum::<u64>() + 2 * alignment * SIZES.len() as u64;
    let fd = host::memfd(total);
    // View A is what gets imported; view B is another mapping of the same
    // pages (the title's own view in P3): the CPU writes and reads through B.
    let a_raw = host::map_shared(fd, total, None).expect("view A");
    let b = host::map_shared(fd, total, None).expect("view B");
    let mut notes = Vec::new();
    notes.push(format!(
        "min alignment {alignment}, max allocation {max_alloc}"
    ));
    let mut worked = true;
    // The imported pointers must be aligned in the address space, not in the file.
    let lead = (a_raw as usize).next_multiple_of(alignment as usize) as u64 - a_raw as u64;
    let mut offset = lead;
    for size in SIZES {
        if size > max_alloc {
            notes.push(format!(
                "{} MiB: over maxMemoryAllocationSize, skipped",
                size >> 20
            ));
            continue;
        }
        let start = lead + (offset - lead).next_multiple_of(alignment);
        offset = start + size;
        // SAFETY: inside the mapping (`total` was sized for it).
        let (at, via_b) = unsafe { (a_raw.add(start as usize), b.add(start as usize)) };
        let (blocks0, shmem0) = (memfd_blocks_kib(fd), rss_shmem_kib());
        let first = match g.import_host(at, size) {
            Ok(i) => i,
            Err(e) => {
                notes.push(format!("{} MiB: IMPORT REFUSED: {e}", size >> 20));
                worked = false;
                continue;
            }
        };
        let (blocks1, shmem1) = (memfd_blocks_kib(fd), rss_shmem_kib());
        // The GPU reads what the CPU wrote through the *other* view, writes
        // into the second half, and the CPU reads that through the other view.
        let words = (size / 16).min(1 << 20) as usize;
        let src = via_b.cast::<u64>();
        for i in 0..words {
            // SAFETY: inside the region, which is `size` bytes of view B.
            unsafe { src.add(i).write(pattern(i as u64, 6)) };
        }
        let half = size / 2;
        let gpu = g.run_transform(first.address, first.address + half, words as u32);
        // SAFETY: the second half of the region, in view B.
        let dst = unsafe { via_b.add(half as usize) }.cast::<u64>();
        let verdict = check_transformed(dst, words, 6);
        let (blocks2, shmem2) = (memfd_blocks_kib(fd), rss_shmem_kib());
        if verdict.is_err() {
            worked = false;
        }
        // Timing: import and free the same range again, a few times.
        g.drop_import(&first);
        let (mut allocs, mut buffers) = (Vec::new(), Vec::new());
        for _ in 0..REPEATS {
            let again = g
                .import_host(at, size)
                .expect("a second import of the same range");
            allocs.push(again.alloc);
            buffers.push(again.buffer_time);
            g.drop_import(&again);
        }
        notes.push(format!(
            "{} MiB: first import {:?} + buffer {:?}, median of {REPEATS}: {:?} + {:?}; memfd blocks +{} KiB at import, \
             RssShmem +{} KiB; after the GPU pass memfd +{} KiB total; GPU pass {:?}; {:?}",
            size >> 20,
            first.alloc,
            first.buffer_time,
            median(allocs),
            median(buffers),
            blocks1 - blocks0,
            shmem1 as i64 - shmem0 as i64,
            blocks2 - blocks0,
            gpu,
            verdict,
        ));
        let _ = shmem2;
    }
    say(
        "G6",
        if worked { "PASS" } else { "FAIL" },
        &format!("[{}]", notes.join(" | ")),
    );
    // SAFETY: both views were mapped above; the device is idle.
    unsafe {
        libc::munmap(a_raw.cast(), total as usize);
        libc::munmap(b.cast(), total as usize);
        libc::close(fd);
    }
    assert!(worked, "G6: {notes:?}");
}
