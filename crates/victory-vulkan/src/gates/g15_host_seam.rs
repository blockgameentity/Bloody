//! G15: can a sparse buffer bind a *host-imported* 64 KiB page next to VRAM tiles so a view with a
//! CPU-written seam page is one device-contiguous range (`VICTORY_VRAM_TILES_HOSTBIND`)?
//!
//! Window layout (64 KiB pages): `[tile, HOST, tile, tile, HOST]` = a view that starts and ends in pages
//! the CPU keeps writing. The host pages are a *second* mapping of a memfd the "title" (a first mapping)
//! writes. Checks, byte-exact, 128 rounds: (1) the GPU reads the CPU's fresh words in the host pages with
//! no rebind or flush, across the tile/host seams; (2) the GPU's stores into the host pages are visible
//! through the CPU mapping at once; (3) tile pages keep their own data; (4) unbinding a host page reads
//! 0, and a tile bound over it and then the host page again leaves the memfd untouched (no stale copy
//! can exist). It prints the sparse buffer's `memoryTypeBits`, the import's, and whether a type that
//! the buffer lists exists (`conforming`: a bind by the book) or the bind relies on the driver accepting
//! a type outside the list (G7: 595 does). Then a byte-scatter kernel over a 6 MiB range times
//! all-VRAM / all-host / VRAM-with-two-host-seam-pages (the GatherCopy case).
//!
//! Run (opt-in, one GPU job, only through `scripts/gpu`):
//! `scripts/gpu env VICTORY_GATES=G15 cargo nextest run -p victory-vulkan g15_ --no-capture`
//! `VICTORY_G15_CONFORMING_ONLY=1` skips instead of binding past `memoryTypeBits`;
//! `VICTORY_G15_PERF=0` skips the timing part.

use ash::vk;

use super::host;
use super::{Gate, glsl, say};

const PAGE: u64 = 65_536;
const DW: u64 = PAGE / 4;
const COPY: &str = "#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 256) in;
layout(buffer_reference, std430, buffer_reference_align = 4) buffer W { uint v[]; };
layout(push_constant) uniform P { uint64_t base; uint64_t out_; uint pages; uint mode; } pc;
void main() {
    W src = W(pc.base); W dst = W(pc.out_);
    if (pc.mode == 0u) {
        for (uint i = gl_LocalInvocationID.x; i < pc.pages * 16384u; i += 256u) dst.v[i] = src.v[i];
    } else if (gl_LocalInvocationID.x < pc.pages) {
        uint at = gl_LocalInvocationID.x * 16384u + 17u;
        src.v[at] = src.v[at] + 1u;
    }
}
";
const SCATTER: &str = "#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 256) in;
layout(buffer_reference, std430, buffer_reference_align = 4) buffer W { uint v[]; };
layout(push_constant) uniform P { uint64_t base; uint words; uint reps; } pc;
uint hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
void main() {
    W w = W(pc.base);
    for (uint r = 0u; r < pc.reps; r++) {
        uint i = hash(gl_GlobalInvocationID.x * pc.reps + r) % pc.words;
        w.v[i] = w.v[i] + 1u;
    }
}
";

fn bind(at: u64, size: u64, memory: vk::DeviceMemory, mem_off: u64) -> vk::SparseMemoryBind {
    vk::SparseMemoryBind::default().resource_offset(at).size(size).memory(memory).memory_offset(mem_off)
}

struct Imported {
    memory: vk::DeviceMemory,
    ty: u32,
    conforming: bool,
}

fn import(g: &Gate, at: *mut u8, size: u64, sparse_bits: u32) -> Result<Imported, String> {
    let host = ash::ext::external_memory_host::Device::load(&g.instance, &g.device);
    let mut props = vk::MemoryHostPointerPropertiesEXT::default();
    // SAFETY: `at` is a live mapping.
    let code = unsafe {
        (host.fp().get_memory_host_pointer_properties_ext)(g.device.handle(), vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT, at.cast(), &mut props)
    };
    if code != vk::Result::SUCCESS {
        return Err(format!("host pointer properties: {code:?}"));
    }
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let (ty, conforming) = match g.memory_type(props.memory_type_bits & sparse_bits, want) {
        Some(t) => (t, true),
        None => (g.memory_type(props.memory_type_bits, want).ok_or("no host-coherent type")?, false),
    };
    if !conforming && std::env::var_os("VICTORY_G15_CONFORMING_ONLY").is_some() {
        return Err("CONFORMING_ONLY: the sparse buffer lists no host type".into());
    }
    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut imp = vk::ImportMemoryHostPointerInfoEXT {
        handle_type: vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
        p_host_pointer: at.cast(),
        p_next: std::ptr::from_mut(&mut flags).cast(),
        ..Default::default()
    };
    let mut alloc = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty);
    alloc.p_next = std::ptr::from_mut(&mut imp).cast();
    // SAFETY: locals alive for the call.
    let memory = unsafe { g.device.allocate_memory(&alloc, None) }.map_err(|e| format!("import: {e}"))?;
    Ok(Imported { memory, ty, conforming })
}

fn run(g: &Gate, pipe: (vk::Pipeline, vk::PipelineLayout), pc: &[u8], groups: u32) -> std::time::Duration {
    g.submit_wait(|cb| {
        // SAFETY: recording into a fresh command buffer.
        unsafe {
            g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.0);
            g.device.cmd_push_constants(cb, pipe.1, vk::ShaderStageFlags::COMPUTE, 0, pc);
            g.device.cmd_dispatch(cb, groups, 1, 1);
        }
    })
    .expect("submit")
}

fn pat(round: u64, page: u64, i: u64) -> u32 {
    (round as u32).wrapping_mul(0x9e37_79b1) ^ ((page as u32) << 20) ^ (i as u32).wrapping_mul(0x85eb_ca6b)
}

#[test]
fn g15_sparse_buffer_binds_host_imported_seam_pages_next_to_vram_tiles() {
    if !super::opted_in("G15") {
        return;
    }
    let Some(g) = Gate::open("G15", &[vk::EXT_EXTERNAL_MEMORY_HOST_NAME]) else { return };
    let l = g.sparse_limits();
    if !(l.binding && l.residency_buffer && l.sparse_queue && l.strict) {
        say("G15", "SKIP", "sparse binding or residencyNonResidentStrict unavailable");
        return;
    }
    let window = 1u64 << 30;
    let (sparse, page, bits) = g.sparse_buffer(window).expect("sparse window");
    assert_eq!(page, PAGE);
    let base = g.address(sparse);
    let (Some(copy_spv), Some(scatter_spv)) = (glsl(COPY, "comp"), glsl(SCATTER, "comp")) else {
        say("G15", "SKIP", "glslangValidator not on PATH");
        return;
    };

    // Layout: pages 0..5 of the window at `first`: tile, HOST, tile, tile, HOST.
    let first = 16 * PAGE;
    let pages = 5u64;
    let is_host = [false, true, false, false, true];
    let dev_mem = g.plain_memory(4 * PAGE, bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).expect("device-local tiles");
    // The memfd the "title" writes (mapping 1) and our import's mapping (mapping 2) of the same pages.
    let fd = host::memfd(2 * PAGE);
    let title = host::map_shared(fd, 2 * PAGE, None).map_err(host::errno_text).expect("title mapping");
    let ours = host::map_shared(fd, 2 * PAGE, None).map_err(host::errno_text).expect("import mapping");
    let imp = match import(&g, ours, 2 * PAGE, bits) {
        Ok(i) => i,
        Err(e) => {
            say("G15", "SKIP", &e);
            return;
        }
    };
    say(
        "G15",
        "INFO",
        &format!("sparse memoryTypeBits {bits:#x}; host import type {} conforming={}", imp.ty, imp.conforming),
    );
    let binds = [
        bind(first, PAGE, dev_mem, 0),
        bind(first + PAGE, PAGE, imp.memory, 0),
        bind(first + 2 * PAGE, 2 * PAGE, dev_mem, PAGE),
        bind(first + 4 * PAGE, PAGE, imp.memory, PAGE),
    ];
    g.bind_sparse(sparse, &binds).expect("bind tiles and host pages (a driver refusal of the host type is the finding)");

    let want_host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let (out_buf, out_mem) = g.buffer_with_memory(pages * PAGE, usage, want_host);
    // SAFETY: host-visible, mapped whole until the end.
    let out = unsafe { g.device.map_memory(out_mem, 0, pages * PAGE, vk::MemoryMapFlags::empty()) }.expect("map out").cast::<u32>();
    let pipe = g.compute(&copy_spv, 24, &[], None);
    let pc = |mode: u32| {
        let mut b = [0u8; 24];
        b[0..8].copy_from_slice(&(base + first).to_le_bytes());
        b[8..16].copy_from_slice(&g.address(out_buf).to_le_bytes());
        b[16..20].copy_from_slice(&(pages as u32).to_le_bytes());
        b[20..24].copy_from_slice(&mode.to_le_bytes());
        b
    };
    // Device pages are initialised through the GPU (a tile never has a CPU mapping): one dispatch of a
    // known pattern would need another shader, so they start at 0 and only the counter word moves.
    let mut bad = Vec::new();
    let mut counters = [0u32; 5];
    let rounds = 128u64;
    let title_words = title.cast::<u32>();
    for round in 0..rounds {
        // 1. the title writes both host pages (every dword), page 1 -> memfd page 0, page 4 -> memfd page 1.
        for (hp, p) in [(0u64, 1u64), (1, 4)] {
            for i in 0..DW {
                // SAFETY: inside the 2-page title mapping.
                unsafe { title_words.add((hp * DW + i) as usize).write_volatile(pat(round, p, i)) };
            }
        }
        run(&g, pipe, &pc(0), 1);
        // 2. the GPU's copy of the whole view saw them, across both seams.
        for p in 0..pages {
            for i in 0..DW {
                // SAFETY: inside `out`.
                let got = unsafe { out.add((p * DW + i) as usize).read_volatile() };
                let want = if is_host[p as usize] {
                    pat(round, p, i)
                } else if i == 17 {
                    counters[p as usize]
                } else {
                    0
                };
                if got != want && bad.len() < 8 {
                    bad.push(format!("round {round} page {p} dword {i}: GPU read {got:#x}, want {want:#x}"));
                }
            }
        }
        // 3. the GPU increments one word per page; the CPU sees the host pages' stores at once.
        run(&g, pipe, &pc(1), 1);
        for (hp, p) in [(0u64, 1u64), (1, 4)] {
            // SAFETY: inside the title mapping.
            let got = unsafe { title_words.add((hp * DW + 17) as usize).read_volatile() };
            let want = pat(round, p, 17).wrapping_add(1);
            if got != want && bad.len() < 8 {
                bad.push(format!("round {round} page {p}: CPU saw {got:#x} after the GPU store, want {want:#x}"));
            }
        }
        for (p, c) in counters.iter_mut().enumerate() {
            if !is_host[p] {
                *c += 1;
            }
        }
        if !bad.is_empty() {
            break;
        }
    }

    // 4. unbind page 1: reads 0. Bind a tile over it, write, rebind the host page: the memfd is untouched.
    g.bind_sparse(sparse, &[bind(first + PAGE, PAGE, vk::DeviceMemory::null(), 0)]).expect("unbind");
    run(&g, pipe, &pc(0), 1);
    // SAFETY: inside `out`.
    let unbound = unsafe { out.add(DW as usize + 5).read_volatile() };
    if unbound != 0 {
        bad.push(format!("an unbound page read {unbound:#x}"));
    }
    let kept = pat(rounds - 1, 1, 17).wrapping_add(1);
    g.bind_sparse(sparse, &[bind(first + PAGE, PAGE, dev_mem, 0)]).expect("tile over the seam page");
    run(&g, pipe, &pc(1), 1);
    g.bind_sparse(sparse, &[bind(first + PAGE, PAGE, imp.memory, 0)]).expect("host page again");
    // SAFETY: inside the title mapping.
    let after = unsafe { title_words.add(17).read_volatile() };
    if after != kept {
        bad.push(format!("the host page changed while a tile covered it: {after:#x}, want {kept:#x}"));
    }

    if bad.is_empty() && std::env::var("VICTORY_G15_PERF").as_deref() != Ok("0") {
        perf(&g, &scatter_spv, sparse, base, bits, dev_mem);
    }

    // SAFETY: GPU idle; unbind before the memory goes.
    unsafe {
        let all = [bind(first, 5 * PAGE, vk::DeviceMemory::null(), 0)];
        g.bind_sparse(sparse, &all).expect("unbind all");
        g.device.unmap_memory(out_mem);
        g.device.free_memory(out_mem, None);
        g.device.destroy_buffer(out_buf, None);
        g.device.destroy_pipeline(pipe.0, None);
        g.device.destroy_pipeline_layout(pipe.1, None);
        g.device.free_memory(imp.memory, None);
        g.device.free_memory(dev_mem, None);
        g.device.destroy_buffer(sparse, None);
        libc::munmap(ours.cast(), (2 * PAGE) as usize);
        libc::munmap(title.cast(), (2 * PAGE) as usize);
        libc::close(fd);
    }
    if bad.is_empty() {
        say("G15", "PASS", &format!("[{rounds} rounds byte-exact both ways across tile/host seams, conforming={}]", imp.conforming));
    } else {
        say("G15", "FAIL", &format!("[{}]", bad.join("; ")));
        panic!("G15: {bad:?}");
    }
}

/// The GatherCopy shape: a 6 MiB range of random read-modify-writes, all VRAM / all host / VRAM with the
/// first and last page host-bound.
fn perf(g: &Gate, spv: &[u32], sparse: vk::Buffer, base: u64, bits: u32, _dev: vk::DeviceMemory) {
    let pages = 96u64; // 6 MiB
    let at = |v: u64| 512 * PAGE + v * 128 * PAGE; // each variant its own place in the window
    let Ok(dev) = g.plain_memory(pages * PAGE, bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) else { return };
    let fd = host::memfd(pages * PAGE);
    let map = host::map_shared(fd, pages * PAGE, None).expect("host range");
    let all_host = match import(g, map, pages * PAGE, bits) {
        Ok(i) => i,
        Err(e) => {
            say("G15", "SKIP", &format!("perf: {e}"));
            return;
        }
    };
    let seams = [(0u64, 1u64), (pages - 1, 1)];
    let seam_maps: Vec<_> = seams
        .iter()
        .map(|&(p, _)| {
            // SAFETY: a fresh shared mapping of page `p` of the memfd.
            let m = unsafe { libc::mmap(std::ptr::null_mut(), PAGE as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, (p * PAGE) as libc::off_t) };
            assert_ne!(m, libc::MAP_FAILED);
            m.cast::<u8>()
        })
        .collect();
    let seam_imps: Vec<_> = seam_maps.iter().map(|&m| import(g, m, PAGE, bits).expect("seam import")).collect();
    let variants: [(&str, Vec<vk::SparseMemoryBind>); 3] = [
        ("all VRAM", vec![bind(at(0), pages * PAGE, dev, 0)]),
        ("all host", vec![bind(at(1), pages * PAGE, all_host.memory, 0)]),
        (
            "VRAM + 2 host seam pages",
            vec![
                bind(at(2), PAGE, seam_imps[0].memory, 0),
                bind(at(2) + PAGE, (pages - 2) * PAGE, dev, PAGE),
                bind(at(2) + (pages - 1) * PAGE, PAGE, seam_imps[1].memory, 0),
            ],
        ),
    ];
    let pipe = g.compute(spv, 16, &[], None);
    for (i, (name, binds)) in variants.iter().enumerate() {
        g.bind_sparse(sparse, binds).expect("bind variant");
        let mut pc = [0u8; 16];
        pc[0..8].copy_from_slice(&(base + at(i as u64)).to_le_bytes());
        pc[8..12].copy_from_slice(&((pages * PAGE / 4) as u32).to_le_bytes());
        pc[12..16].copy_from_slice(&64u32.to_le_bytes());
        run(g, pipe, &pc, 256);
        let mut t: Vec<_> = (0..15).map(|_| run(g, pipe, &pc, 256)).collect();
        t.sort();
        say("G15", "PERF", &format!("{name}: {:.3} ms median (6 MiB, 65,536 threads x 64 random RMW)", t[7].as_secs_f64() * 1e3));
    }
    // SAFETY: GPU idle.
    unsafe {
        let all = [bind(at(0), 3 * 128 * PAGE, vk::DeviceMemory::null(), 0)];
        g.bind_sparse(sparse, &all).expect("unbind perf");
        g.device.destroy_pipeline(pipe.0, None);
        g.device.destroy_pipeline_layout(pipe.1, None);
        for i in seam_imps {
            g.device.free_memory(i.memory, None);
        }
        g.device.free_memory(all_host.memory, None);
        g.device.free_memory(dev, None);
        libc::close(fd);
    }
}
