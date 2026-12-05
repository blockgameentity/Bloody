//! G3: can type-4 (ReBAR) memory be exported as a dma-buf and `mmap`ed at a
//! second address, coherent with the first? Every step that can fail says
//! how it failed: the answer is "which step", not just "no".
//!
//! A FAIL here is a driver limitation, the finding the gate exists to make,
//! so it is printed and does not fail the test; only a harness bug panics.

use ash::vk;

use super::host;
use super::{Gate, pattern, say};

/// What one export type did.
fn try_export(
    g: &Gate,
    kind: vk::ExternalMemoryHandleTypeFlags,
    label: &str,
    want: vk::MemoryPropertyFlags,
    size: u64,
) -> (String, bool) {
    let mut notes: Vec<String> = Vec::new();
    // 1. What the driver says it can do.
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let probe = vk::PhysicalDeviceExternalBufferInfo::default()
        .usage(usage)
        .handle_type(kind);
    let mut props = vk::ExternalBufferProperties::default();
    // SAFETY: plain query structs on a live adapter.
    unsafe {
        g.instance
            .get_physical_device_external_buffer_properties(g.physical, &probe, &mut props)
    };
    let ext = props.external_memory_properties;
    notes.push(format!(
        "{label}: features {:?}, exportFromImported {:?}, compatible {:?}",
        ext.external_memory_features,
        ext.export_from_imported_handle_types,
        ext.compatible_handle_types
    ));
    if !ext
        .external_memory_features
        .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
    {
        notes.push(format!(
            "{label}: the driver says buffers are not EXPORTABLE as this handle type"
        ));
        return (notes.join("; "), false);
    }
    // 2. Make the buffer and the exportable memory.
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
    let mut info = vk::BufferCreateInfo::default().size(size).usage(usage);
    info.p_next = std::ptr::from_mut(&mut external).cast();
    // SAFETY: valid create info, locals outlive the call.
    let buffer = match unsafe { g.device.create_buffer(&info, None) } {
        Ok(b) => b,
        Err(e) => return (format!("{} ; vkCreateBuffer: {e}", notes.join("; ")), false),
    };
    // SAFETY: as above.
    let req = unsafe { g.device.get_buffer_memory_requirements(buffer) };
    // "VRAM only" means exactly DEVICE_LOCAL, not the ReBAR type that also has it.
    let found = if want == vk::MemoryPropertyFlags::DEVICE_LOCAL {
        (0..g.mem.memory_type_count).find(|i| {
            req.memory_type_bits & (1 << i) != 0
                && g.mem.memory_types[*i as usize].property_flags == want
        })
    } else {
        g.memory_type(req.memory_type_bits, want)
    };
    let Some(ty) = found else {
        return (
            format!("{}; no memory type for {want:?}", notes.join("; ")),
            false,
        );
    };
    let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(kind);
    let mut flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
    flags.p_next = std::ptr::from_mut(&mut export).cast();
    if ext
        .external_memory_features
        .contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY)
    {
        export.p_next = std::ptr::from_mut(&mut dedicated).cast();
    }
    let mut alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(ty);
    alloc.p_next = std::ptr::from_mut(&mut flags).cast();
    // SAFETY: nodes are locals alive for the call.
    let memory = match unsafe { g.device.allocate_memory(&alloc, None) } {
        Ok(m) => m,
        Err(e) => {
            return (
                format!(
                    "{}; vkAllocateMemory (type {ty}, export): {e}",
                    notes.join("; ")
                ),
                false,
            );
        }
    };
    // SAFETY: the memory fits the buffer.
    if let Err(e) = unsafe { g.device.bind_buffer_memory(buffer, memory, 0) } {
        return (format!("{}; bind: {e}", notes.join("; ")), false);
    }
    // 3. The fd.
    let loader = ash::khr::external_memory_fd::Device::load(&g.instance, &g.device);
    let get = vk::MemoryGetFdInfoKHR::default()
        .memory(memory)
        .handle_type(kind);
    // SAFETY: memory allocated with this export handle type.
    let fd = match unsafe { loader.get_memory_fd(&get) } {
        Ok(fd) => fd,
        Err(e) => {
            return (
                format!("{}; vkGetMemoryFdKHR: {e}", notes.join("; ")),
                false,
            );
        }
    };
    let link = std::fs::read_link(format!("/proc/self/fd/{fd}"))
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    notes.push(format!("{label}: type {ty} fd {fd} -> {link}"));
    // 4. mmap the fd. First attempts at any address, in each protection.
    let mut mapped2: Option<*mut u8> = None;
    for (name, prot) in [
        ("RW", libc::PROT_READ | libc::PROT_WRITE),
        ("R", libc::PROT_READ),
    ] {
        // SAFETY: a shared mapping of an fd we own, kept only if it works.
        let got = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size as usize,
                prot,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if got == libc::MAP_FAILED {
            let e = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            notes.push(format!(
                "{label}: mmap({name}) of the fd failed: {}",
                host::errno_text(e)
            ));
        } else {
            notes.push(format!("{label}: mmap({name}) of the fd worked at {got:p}"));
            if prot & libc::PROT_WRITE != 0 {
                mapped2 = Some(got.cast());
            } else {
                // SAFETY: just mapped.
                unsafe { libc::munmap(got, size as usize) };
            }
        }
    }
    let mut coherent = false;
    if let Some(second) = mapped2 {
        // 5. VA1 = placed vkMapMemory2 (ReBAR type only), VA2 = the fd map.
        let host_visible = g.mem.memory_types[ty as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let first = if host_visible {
            let reserved = host::reserve_below_2_40(size);
            reserved.and_then(|r| g.map_placed(memory, r).ok())
        } else {
            None
        };
        if let Some(first) = first {
            let words = (size / 8) as usize;
            let a = first.cast::<u64>();
            let b = second.cast::<u64>();
            let (mut ab, mut ba, mut aa, mut bb) = (0_u32, 0_u32, 0_u32, 0_u32);
            let mut total = 0_u32;
            let mut first_bad = String::new();
            for i in (0..words).step_by(1021) {
                total += 1;
                // SAFETY: both map the whole 64 MiB. The `sfence` drains the
                // CPU's write-combining buffers: a write through one mapping
                // may otherwise still be in flight when the other reads.
                unsafe {
                    a.add(i).write(pattern(i as u64, 11));
                    core::arch::x86_64::_mm_sfence();
                    aa += u32::from(a.add(i).read() == pattern(i as u64, 11));
                    let seen = b.add(i).read();
                    ab += u32::from(seen == pattern(i as u64, 11));
                    if seen != pattern(i as u64, 11) && first_bad.is_empty() {
                        first_bad = format!(
                            "word {i}: wrote {:#x} via VA1, VA2 reads {seen:#x}",
                            pattern(i as u64, 11)
                        );
                    }
                    b.add(i).write(pattern(i as u64, 12));
                    core::arch::x86_64::_mm_sfence();
                    bb += u32::from(b.add(i).read() == pattern(i as u64, 12));
                    ba += u32::from(a.add(i).read() == pattern(i as u64, 12));
                }
            }
            notes.push(format!("{label}: {}", alias_map(a, b, words)));
            notes.push(format!(
                "{label}: of {total} sampled words, VA1 self {aa}, VA2 self {bb}, VA1->VA2 {ab}, VA2->VA1 {ba}; {first_bad}"
            ));
            let (ab, ba) = (ab == total, ba == total);
            // The GPU through the buffer address sees what both wrote.
            let addr = g.address(buffer);
            eprintln!(
                "G3 debug {label}: addr {addr:#x} size {size:#x} req {:#x} ty {ty}",
                req.size
            );
            let _ = g.run_transform(addr, addr + size / 2, (size / 16) as u32);
            let mut gpu = true;
            for i in (0..words / 2).step_by(997) {
                // SAFETY: inside the maps (the destination half).
                let got = unsafe { b.add(words / 2 + i).read() };
                let want = super::g1_placed::transformed(unsafe { a.add(i).read() });
                gpu &= got == want;
            }
            notes.push(format!(
                "{label}: VA1 (placed) {first:p} VA2 (fd) {second:p}: write via VA1 -> read VA2 {ab}, \
                 write VA2 -> read VA1 {ba}, GPU transform seen on VA2 {gpu}; \
                 VA2 write {:.2} GB/s, read {:.0} MB/s [{}]",
                host::write_gbps(second, size as usize),
                host::read_mbps(second, (size as usize).min(8 << 20)),
                host::maps_line(second as u64).unwrap_or_default().trim()
            ));
            coherent = ab && ba && gpu;
            let _ = g.unmap(memory, false);
        } else {
            notes.push(format!(
                "{label}: no placed VA1 for this type (host visible: {host_visible})"
            ));
        }
        // SAFETY: mapped above.
        unsafe { libc::munmap(second.cast(), size as usize) };
    }
    // SAFETY: closing our fd, destroying our objects; the GPU is idle.
    unsafe {
        libc::close(fd);
        g.device.destroy_buffer(buffer, None);
        g.device.free_memory(memory, None);
    }
    (notes.join("; "), coherent)
}

/// Which VA1 chunk does each 64 KiB chunk of VA2 show? VA1 is filled with a
/// word-index pattern, so the first word of a VA2 chunk names where it comes
/// from. Returns the run-length summary: `va2 chunks -> va1 chunk`.
fn alias_map(a: *mut u64, b: *mut u64, words: usize) -> String {
    const CHUNK: usize = 64 << 10;
    let per = CHUNK / 8;
    // SAFETY: both map `words` u64 words; this is a full write of VA1.
    unsafe { std::ptr::write_bytes(a.cast::<u8>(), 0, words * 8) };
    for chunk in 0..words / per {
        let i = (chunk * per) as u64;
        // SAFETY: inside the mapping.
        unsafe { a.add(chunk * per).write(pattern(i, 99)) };
    }
    // SAFETY: drain write-combining buffers before reading through VA2.
    unsafe { core::arch::x86_64::_mm_sfence() };
    // The inverse of `pattern`'s odd multiplier modulo 2^64.
    let k: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut inv: u64 = 1;
    for _ in 0..6 {
        inv = inv.wrapping_mul(2_u64.wrapping_sub(k.wrapping_mul(inv)));
    }
    let mut runs: Vec<(usize, i64, usize)> = Vec::new(); // (start chunk, shift, len)
    for chunk in 0..words / per {
        // SAFETY: inside the mapping.
        let v = unsafe { b.add(chunk * per).read() };
        let source = v.wrapping_sub(99).wrapping_mul(inv); // word index it was written at
        let shift = if source % per as u64 == 0 && source < words as u64 {
            (source as i64 / per as i64) - chunk as i64
        } else {
            i64::MIN // not a chunk head of VA1 (zero or other)
        };
        match runs.last_mut() {
            Some((start, s, len)) if *s == shift && *start + *len == chunk => *len += 1,
            _ => runs.push((chunk, shift, 1)),
        }
    }
    let text: Vec<String> = runs
        .iter()
        .take(12)
        .map(|(start, shift, len)| {
            if *shift == i64::MIN {
                format!("VA2 chunks {start}..+{len} = not VA1 data")
            } else {
                format!(
                    "VA2 chunks {start}..+{len} = VA1 chunk {}",
                    *start as i64 + shift
                )
            }
        })
        .collect();
    format!(
        "alias map (64 KiB chunks, {} runs): {}",
        runs.len(),
        text.join(", ")
    )
}

// Ignored even with VICTORY_GATES: its transform dispatch on the dma-buf alias
// MMU-faulted the GPU (Xid 13/31), and the next run coincided with a lockup of
// the whole card that took the desktop session down. Fix the address it
// faults on with the dispatch removed before ever enabling it again.
#[test]
#[ignore = "MMU-faulted the RTX 4090; its rerun preceded a full GPU lockup (2026-12-04)"]
fn g3_dmabuf_alias_of_rebar_memory() {
    let exts = [
        vk::EXT_MAP_MEMORY_PLACED_NAME,
        vk::KHR_EXTERNAL_MEMORY_FD_NAME,
        vk::EXT_EXTERNAL_MEMORY_DMA_BUF_NAME,
    ];
    let Some(g) = Gate::open("G3", &exts) else {
        return;
    };
    let rebar = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    let dma = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    // The size sweep: is the mapping faithful for small (likely contiguous)
    // allocations and only wrong for fragmented big ones?
    let mut sweep = Vec::new();
    let mut ok = true;
    for kib in [64_u64, 256, 1024, 2048, 4096, 16384, 65536] {
        let (text, coherent) = try_export(
            &g,
            dma,
            &format!("dma-buf/ReBAR {kib}KiB"),
            rebar,
            kib << 10,
        );
        sweep.push(format!("{kib} KiB coherent={coherent}"));
        if kib == 65536 {
            sweep.push(text);
        }
        ok &= coherent;
    }
    let (opaque, ok_opaque) = try_export(
        &g,
        vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
        "opaque-fd/ReBAR",
        rebar,
        64 << 20,
    );
    let (vram, ok_vram) = try_export(
        &g,
        dma,
        "dma-buf/VRAM-only",
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        64 << 20,
    );
    say(
        "G3",
        if ok { "PASS" } else { "FAIL" },
        &format!(
            "sweep: {} || {opaque} (coherent: {ok_opaque}) || {vram} (coherent: {ok_vram})",
            sweep.join("; ")
        ),
    );
}
