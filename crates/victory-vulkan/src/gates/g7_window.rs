//! G7: one sparse `VkBuffer` as the title's GPU address window.
//!
//! Question: can every import (device-local memory *and* host-pointer imports
//! of memfd views) be bound into a sparse-residency buffer at an offset, so
//! that a shader forms `window + offset` and needs no per-access range check:
//! bound pages read the data, unbound pages read 0 and swallow writes
//! (`residencyNonResidentStrict`), and the GPU never faults?
//!
//! Opt-in (`VICTORY_GATES=G7`), through `scripts/gpu` only. Window sizes (MiB)
//! come from `VICTORY_G7_WINDOWS` (default `64,1024,16384,262144,1048576`),
//! tried in order and stopped at the first that cannot be created.
//! `VICTORY_G7_STAGE=query` prints the limits and stops before any GPU work.
//! No dma-buf, no placed map: the same plain imports as G6.

use std::time::Duration;

use ash::vk;

use super::host::{self};
use super::{Gate, pattern, say};

/// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT`.
fn host_handle() -> vk::ExternalMemoryHandleTypeFlags {
    vk::ExternalMemoryHandleTypeFlags::from_raw(0x80)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Device,
    Imported,
    Unbound,
}

fn median(mut v: Vec<Duration>) -> Duration {
    v.sort();
    v[v.len() / 2]
}

impl Gate {
    /// Imports `size` bytes at `at`, in a memory type the sparse buffer
    /// (`sparse_bits`) accepts too.
    fn import_for_sparse(
        &self,
        at: *mut u8,
        size: u64,
        sparse_bits: u32,
    ) -> Result<vk::DeviceMemory, String> {
        let host = ash::ext::external_memory_host::Device::load(&self.instance, &self.device);
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: `at` is a live mapping the caller owns.
        let code = unsafe {
            (host.fp().get_memory_host_pointer_properties_ext)(
                self.device.handle(),
                host_handle(),
                at.cast(),
                &mut props,
            )
        };
        if code != vk::Result::SUCCESS {
            return Err(format!("vkGetMemoryHostPointerPropertiesEXT: {code:?}"));
        }
        let forced = std::env::var_os("VICTORY_G7_FORCE_HOST").is_some();
        let bits = if forced {
            props.memory_type_bits
        } else {
            props.memory_type_bits & sparse_bits
        };
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let ty = self.memory_type(bits, want).ok_or_else(|| {
            format!(
                "no type in host {:#x} & sparse {sparse_bits:#x}",
                props.memory_type_bits
            )
        })?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let import = vk::ImportMemoryHostPointerInfoEXT {
            handle_type: host_handle(),
            p_host_pointer: at.cast(),
            p_next: std::ptr::from_mut(&mut flags).cast(),
            ..Default::default()
        };
        let mut alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(ty);
        alloc.p_next = std::ptr::from_ref(&import).cast();
        // SAFETY: locals alive for the call.
        unsafe { self.device.allocate_memory(&alloc, None) }
            .map_err(|e| format!("vkAllocateMemory(import {size}): {e}"))
    }
}

fn bind(resource: u64, size: u64, memory: vk::DeviceMemory, at: u64) -> vk::SparseMemoryBind {
    vk::SparseMemoryBind::default()
        .resource_offset(resource)
        .size(size)
        .memory(memory)
        .memory_offset(at)
}

/// One window size: correctness of bound/unbound reads and writes. `Err` text
/// names the first thing that failed; `Ok` is the note.
fn correctness(g: &Gate, window: u64) -> Result<String, String> {
    let (buffer, page, bits) = g
        .sparse_buffer(window)
        .map_err(|e| format!("create sparse buffer: {e}"))?;
    let base = g.address(buffer);
    let down = |x: u64| x / page * page;
    let mid = down(window / 2);
    let layout: Vec<(u64, Kind)> = vec![
        (0, Kind::Device),
        (page, Kind::Imported),
        (mid, Kind::Device),
        (mid + page, Kind::Imported),
        (window - page, Kind::Imported),
        (2 * page, Kind::Unbound),
        (down(window / 3), Kind::Unbound),
        (mid + 2 * page, Kind::Unbound),
        (window - 2 * page, Kind::Unbound),
    ];
    let dev_mem = g.plain_memory(2 * page, bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
    let size = 3 * page;
    let fd = host::memfd(size);
    let view = host::map_shared(fd, size, None).map_err(host::errno_text)?;
    let imp_try = g.import_for_sparse(view, size, bits);
    let imp_err = imp_try.as_ref().err().cloned();
    let imp_mem = imp_try.unwrap_or(vk::DeviceMemory::null());
    let have_imp = imp_err.is_none();
    let layout: Vec<(u64, Kind)> = layout
        .into_iter()
        .filter(|(_, k)| have_imp || *k != Kind::Imported)
        .collect();
    let mut binds = vec![bind(0, page, dev_mem, 0), bind(mid, page, dev_mem, page)];
    if have_imp {
        binds.extend([
            bind(page, page, imp_mem, 0),
            bind(mid + page, page, imp_mem, page),
            bind(window - page, page, imp_mem, 2 * page),
        ]);
    }
    let bound = g
        .bind_sparse(buffer, &binds)
        .map_err(|e| format!("vkQueueBindSparse: {e}"))?;
    // Device-local pages hold 0xD0D0D0D0 words; imported ones the host's pattern.
    g.submit_wait(|cb| {
        // SAFETY: the pages are bound; recording into this device's buffer.
        unsafe {
            g.device.cmd_fill_buffer(cb, buffer, 0, page, 0xD0D0_D0D0);
            g.device.cmd_fill_buffer(cb, buffer, mid, page, 0xD0D0_D0D0);
        }
    })
    .map_err(|e| format!("fill: {e}"))?;
    let n = layout.len();
    let mut imported_slots = Vec::new();
    for (i, (offset, kind)) in layout.iter().enumerate() {
        if *kind != Kind::Imported {
            continue;
        }
        let in_mem = if *offset == page {
            0
        } else if *offset == mid + page {
            page
        } else {
            2 * page
        };
        // SAFETY: inside the 3-page view.
        unsafe {
            view.add(in_mem as usize + 8)
                .cast::<u64>()
                .write(pattern(i as u64, 7))
        };
        imported_slots.push((i, in_mem));
    }
    // Probe list, and the two output arrays, in one host-visible buffer.
    let arrays = (n * 8) as u64;
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let (io, io_mem) = g.buffer_with_memory(
        3 * arrays,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        want,
    );
    // SAFETY: host-visible memory mapped whole, freed below.
    let io_ptr = unsafe {
        g.device
            .map_memory(io_mem, 0, 3 * arrays, vk::MemoryMapFlags::empty())
    }
    .map_err(|e| format!("map: {e}"))?
    .cast::<u64>();
    for (i, (offset, _)) in layout.iter().enumerate() {
        // SAFETY: inside the mapped region.
        unsafe {
            io_ptr.add(i).write(*offset);
            io_ptr.add(n + i).write(u64::MAX);
            io_ptr.add(2 * n + i).write(u64::MAX);
        }
    }
    let io_addr = g.address(io);
    g.run_probe(base, io_addr, io_addr + arrays, n as u32, 8);
    g.run_probe(base, io_addr, io_addr + 2 * arrays, n as u32, 16);
    let mut bad = Vec::new();
    for (i, (offset, kind)) in layout.iter().enumerate() {
        // SAFETY: inside the mapped region, written by the GPU and waited.
        let (first, second) = unsafe { (io_ptr.add(n + i).read(), io_ptr.add(2 * n + i).read()) };
        let (want_first, want_second) = match kind {
            Kind::Device => (0xD0D0_D0D0_D0D0_D0D0, 0xAB00 + i as u64),
            Kind::Imported => (pattern(i as u64, 7), 0xAB00 + i as u64),
            Kind::Unbound => (0, 0),
        };
        if first != want_first || second != want_second {
            bad.push(format!(
                "{kind:?}@{offset:#x}: read {first:#x} then {second:#x}, want {want_first:#x} then {want_second:#x}"
            ));
        }
    }
    // The CPU sees the GPU's store to an imported page through its own view.
    for (i, in_mem) in &imported_slots {
        // SAFETY: inside the 3-page view.
        let seen = unsafe { view.add(*in_mem as usize + 16).cast::<u64>().read() };
        if seen != 0xAB00 + *i as u64 {
            bad.push(format!("imported slot {i}: the CPU sees {seen:#x} at +16"));
        }
    }
    // Unbind everything, then probe again: all reads 0.
    let unbinds: Vec<_> = binds
        .iter()
        .map(|b| bind(b.resource_offset, b.size, vk::DeviceMemory::null(), 0))
        .collect();
    let unbound = g
        .bind_sparse(buffer, &unbinds)
        .map_err(|e| format!("unbind: {e}"))?;
    g.run_probe(base, io_addr, io_addr + arrays, n as u32, 8);
    for i in 0..n {
        // SAFETY: as above.
        let v = unsafe { io_ptr.add(n + i).read() };
        if v != 0 {
            bad.push(format!("after unbind slot {i} reads {v:#x}"));
        }
    }
    // SAFETY: the GPU is idle (every run waited); nothing references these.
    unsafe {
        g.device.unmap_memory(io_mem);
        g.device.destroy_buffer(io, None);
        g.device.free_memory(io_mem, None);
        g.device.destroy_buffer(buffer, None);
        g.device.free_memory(dev_mem, None);
        g.device.free_memory(imp_mem, None);
        libc::munmap(view.cast(), size as usize);
        libc::close(fd);
    }
    if bad.is_empty() {
        Ok(format!(
            "{} MiB window (page {page} B, sparse types {bits:#x}, base {base:#x}): {n} probes right; host import: {}; first bind of {} pages {bound:?}, unbind {unbound:?}",
            window >> 20,
            imp_err
                .as_deref()
                .map_or("bound".to_string(), |e| format!("NOT bindable ({e})")),
            binds.len()
        ))
    } else {
        Err(format!("{} MiB window: {}", window >> 20, bad.join("; ")))
    }
}

/// Bind latency of a 64 MiB imported chunk, as 1, 64 and 1024 binds per call.
fn latency(g: &Gate, window: u64) -> Result<String, String> {
    const CHUNK: u64 = 64 << 20;
    let (buffer, page, bits) = g
        .sparse_buffer(window)
        .map_err(|e| format!("create: {e}"))?;
    let fd = host::memfd(CHUNK);
    let view = host::map_shared(fd, CHUNK, None).map_err(host::errno_text)?;
    let imported = g.import_for_sparse(view, CHUNK, bits);
    let kind = if imported.is_ok() {
        "imported"
    } else {
        "device-local"
    };
    let memory = match imported {
        Ok(m) => m,
        Err(_) => g.plain_memory(CHUNK, bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?,
    };
    let at = (window / 2) / CHUNK * CHUNK;
    let mut notes = Vec::new();
    for pieces in [1_u64, 64, 1024] {
        let step = CHUNK / pieces;
        if step < page {
            continue;
        }
        let binds: Vec<_> = (0..pieces)
            .map(|k| bind(at + k * step, step, memory, k * step))
            .collect();
        let unbinds: Vec<_> = (0..pieces)
            .map(|k| bind(at + k * step, step, vk::DeviceMemory::null(), 0))
            .collect();
        let (mut b, mut u) = (Vec::new(), Vec::new());
        for _ in 0..5 {
            b.push(
                g.bind_sparse(buffer, &binds)
                    .map_err(|e| format!("bind x{pieces}: {e}"))?,
            );
            u.push(
                g.bind_sparse(buffer, &unbinds)
                    .map_err(|e| format!("unbind x{pieces}: {e}"))?,
            );
        }
        notes.push(format!(
            "{pieces} bind(s): bind {:?} / unbind {:?}",
            median(b),
            median(u)
        ));
    }
    // A single page, the cheapest unit of change.
    let one = [bind(at, page, memory, 0)];
    let none = [bind(at, page, vk::DeviceMemory::null(), 0)];
    let mut single = Vec::new();
    for _ in 0..9 {
        single.push(g.bind_sparse(buffer, &one).map_err(|e| format!("{e}"))?);
        g.bind_sparse(buffer, &none).map_err(|e| format!("{e}"))?;
    }
    notes.push(format!("1 page: {:?}", median(single)));
    // SAFETY: idle; unbound.
    unsafe {
        g.device.destroy_buffer(buffer, None);
        g.device.free_memory(memory, None);
        libc::munmap(view.cast(), CHUNK as usize);
        libc::close(fd);
    }
    Ok(format!(
        "latency of a 64 MiB {kind} chunk in a {} MiB window: {}",
        window >> 20,
        notes.join(", ")
    ))
}

#[test]
fn g7_sparse_buffer_as_the_title_window() {
    let Some(g) = Gate::open("G7", &[vk::EXT_EXTERNAL_MEMORY_HOST_NAME]) else {
        return;
    };
    let l = g.sparse_limits();
    let mut notes = vec![format!(
        "sparseBinding={} sparseResidencyBuffer={} residencyNonResidentStrict={} sparseAddressSpaceSize={:#x} ({} GiB) maxBufferSize={:#x} sparse queue family={}",
        l.binding,
        l.residency_buffer,
        l.strict,
        l.address_space,
        l.address_space >> 30,
        l.max_buffer,
        l.sparse_queue
    )];
    if !(l.binding && l.residency_buffer && l.sparse_queue) {
        say(
            "G7",
            "FAIL",
            &format!("[{}] sparse buffers are not available", notes[0]),
        );
        panic!("G7: {notes:?}");
    }
    if std::env::var("VICTORY_G7_STAGE").is_ok_and(|s| s == "query") {
        say("G7", "SKIP", &format!("[{}] (query only)", notes[0]));
        return;
    }
    let windows: Vec<u64> = std::env::var("VICTORY_G7_WINDOWS")
        .unwrap_or_else(|_| "64,1024,16384,262144,1048576".into())
        .split(',')
        .filter_map(|s| s.trim().parse::<u64>().ok())
        .map(|mib| mib << 20)
        .collect();
    let mut ok = true;
    let mut latency_window = None;
    for window in windows {
        if window > l.address_space {
            notes.push(format!(
                "{} MiB: over sparseAddressSpaceSize, skipped",
                window >> 20
            ));
            continue;
        }
        match correctness(&g, window) {
            Ok(note) => {
                notes.push(note);
                if window >= 256 << 20 && latency_window.is_none() {
                    latency_window = Some(window);
                }
            }
            Err(e) => {
                notes.push(format!("FAILED {e}"));
                ok = false;
                break;
            }
        }
    }
    if ok && let Some(w) = latency_window {
        match latency(&g, w) {
            Ok(n) => notes.push(n),
            Err(e) => {
                notes.push(format!("latency FAILED {e}"));
                ok = false;
            }
        }
    }
    say(
        "G7",
        if ok { "PASS" } else { "FAIL" },
        &format!("[{}]", notes.join(" | ")),
    );
    assert!(ok, "G7: {notes:?}");
}
