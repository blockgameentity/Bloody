//! G11: scattered pages of one device-local allocation (a VRAM chunk) read contiguously through a
//! sparse buffer, and a rebind moves what a page shows (`VICTORY_VRAM_SPARSE`).
//!
//! Question: if the title's pages 0..3 of a view sit at chunk pages 3, 0, 2 (and page 3 is not
//! bound), does one sparse `VkBuffer` bound page-for-page show them back to back to a shader that
//! only knows `base + offset`, with the unbound page reading 0, and does a later `vkQueueBindSparse`
//! over the same pages (a remap) change the answer? Memory is plain `DEVICE_LOCAL` memory of a type
//! in the sparse buffer's `memoryTypeBits` (the case `plan::type_ok` allows).
//!
//! Run (opt-in, one GPU job, only through `scripts/gpu`):
//! `scripts/gpu env VICTORY_GATES=G11 cargo nextest run -p victory-vulkan g11_ --no-capture`
//! and read the `GATE G11 ...` line.

use ash::vk;

use super::{Gate, say};

fn bind(resource: u64, size: u64, memory: vk::DeviceMemory, at: u64) -> vk::SparseMemoryBind {
    vk::SparseMemoryBind::default().resource_offset(resource).size(size).memory(memory).memory_offset(at)
}

/// The dword page `k` of the chunk is filled with.
fn fill(k: u64) -> u32 {
    0xA0A0_0000 + k as u32
}

fn both(d: u32) -> u64 {
    u64::from(d) << 32 | u64::from(d)
}

/// The u64 at `base + probe` for every probe, read by the G7 probe shader.
fn read(g: &Gate, base: u64, probes: &[u64]) -> Vec<u64> {
    let n = probes.len();
    let arrays = (n * 8) as u64;
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let (io, io_mem) = g.buffer_with_memory(
        3 * arrays,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        want,
    );
    // SAFETY: host-visible memory mapped whole, freed below.
    let p = unsafe { g.device.map_memory(io_mem, 0, 3 * arrays, vk::MemoryMapFlags::empty()) }.expect("map").cast::<u64>();
    for (i, a) in probes.iter().enumerate() {
        // SAFETY: inside the mapping.
        unsafe {
            p.add(i).write(*a);
            p.add(n + i).write(u64::MAX);
        }
    }
    let io_addr = g.address(io);
    g.run_probe(base, io_addr, io_addr + arrays, n as u32, 0);
    // SAFETY: written by the GPU and waited.
    let out = (0..n).map(|i| unsafe { p.add(n + i).read() }).collect();
    // SAFETY: the probe finished.
    unsafe {
        g.device.unmap_memory(io_mem);
        g.device.destroy_buffer(io, None);
        g.device.free_memory(io_mem, None);
    }
    out
}

#[test]
fn g11_scattered_vram_pages_read_contiguously_through_a_sparse_buffer() {
    if !super::opted_in("G11") {
        return;
    }
    let Some(g) = Gate::open("G11", &[]) else { return };
    let l = g.sparse_limits();
    if !(l.binding && l.residency_buffer && l.sparse_queue) {
        say("G11", "SKIP", "no sparse binding on this adapter");
        return;
    }
    let (buffer, page, bits) = g.sparse_buffer(8 << 20).expect("sparse buffer");
    let base = g.address(buffer);
    let chunk = g.plain_memory(4 * page, bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).expect("chunk memory");
    // Identity first: window page k = chunk page k, filled through the window with fill(k).
    let identity: Vec<_> = (0..4).map(|k| bind(k * page, page, chunk, k * page)).collect();
    g.bind_sparse(buffer, &identity).expect("identity bind");
    g.submit_wait(|cb| {
        for k in 0..4 {
            // SAFETY: the pages are bound.
            unsafe { g.device.cmd_fill_buffer(cb, buffer, k * page, page, fill(k)) };
        }
    })
    .expect("fill");
    // The title's map: view page 0 -> chunk page 3, 1 -> 0, 2 -> 2, 3 unbound.
    g.bind_sparse(buffer, &[bind(3 * page, page, vk::DeviceMemory::null(), 0)]).expect("unbind page 3");
    let scatter = [bind(0, page, chunk, 3 * page), bind(page, page, chunk, 0), bind(2 * page, page, chunk, 2 * page)];
    g.bind_sparse(buffer, &scatter).expect("scatter bind");
    let mut bad = Vec::new();
    // The first and last u64 of each view page (the seams), and the unbound page.
    let probes: Vec<u64> = vec![0, page - 8, page, 2 * page - 8, 2 * page, 3 * page - 8, 3 * page, 4 * page - 8];
    let want = |at: u64| match at / page {
        0 => both(fill(3)),
        1 => both(fill(0)),
        2 => both(fill(2)),
        _ => 0,
    };
    for (a, v) in probes.iter().zip(read(&g, base, &probes)) {
        if v != want(*a) {
            bad.push(format!("scatter@{a:#x}: read {v:#x}, want {:#x}", want(*a)));
        }
    }
    // A remap: view page 1 now shows chunk page 1 (a rebind over the same window page).
    g.bind_sparse(buffer, &[bind(page, page, chunk, page)]).expect("rebind");
    for v in read(&g, base, &[page, 2 * page - 8]) {
        if v != both(fill(1)) {
            bad.push(format!("after the rebind page 1 reads {v:#x}"));
        }
    }
    // SAFETY: the GPU is idle (every step waited).
    unsafe {
        g.device.destroy_buffer(buffer, None);
        g.device.free_memory(chunk, None);
    }
    if bad.is_empty() {
        say("G11", "PASS", &format!("[page {page} B, sparse types {bits:#x}: view pages (3,0,2,unbound) of a chunk read back to back, the unbound page 0, a rebind moves a page]"));
    } else {
        say("G11", "FAIL", &format!("[{}]", bad.join("; ")));
        panic!("G11: {bad:?}");
    }
}
