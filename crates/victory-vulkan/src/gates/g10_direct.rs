//! G10: the sparse window as the *only* address space a shader can reach
//! (`VICTORY_SPARSE_DIRECT`, `docs/design/sparsewin.md`).
//!
//! G7 proved that bound pages read data and unbound pages read 0 in a 512 GiB
//! sparse buffer. Direct mode additionally folds every address into the buffer
//! (`K + ((a - K) & (2^39 - 1))`) and adds a `u32` offset afterwards, so this
//! gate asks what G7 did not:
//!
//! 1. does a `2^39 + PAD` buffer (PAD = 4 GiB + 1 MiB, never bound) place and
//!    bind (its first and its **last** window page), and what base/alignment
//!    does the driver give it;
//! 2. do wild addresses (0, a stack word, garbage, `K - 8`, past the end,
//!    `u64::MAX`) folded and offset by 0 / 4 GiB - 8 read 0 on unbound pages and
//!    the pattern on bound ones, with no fault;
//! 3. can the base be pinned (`bufferDeviceAddressCaptureReplay`, an opaque
//!    capture address from `VICTORY_G10_BASES`, hex, comma separated): which
//!    candidates the driver accepts and where the buffer lands.
//!
//! Every access the gate makes lies inside the buffer it made. Opt-in
//! (`VICTORY_GATES=G10`), only through `scripts/gpu`, only with >= 14 GB free.
//! `VICTORY_G10_STAGE=query|place` stops early (`place` makes no shader access).

use ash::vk;

use super::{Gate, glsl, say};

const WINDOW: u64 = 1 << 39;
const PAD: u64 = (4 << 30) + (1 << 20);

/// `out[i] = *(fold(addrs[i]) + off)`, then a store of `0xAB00 + i` at
/// `fold(addrs[i]) + off + 8` (dropped on unbound pages, a plain write on bound).
const FOLD: &str = "#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 64) in;
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Words { uint64_t v[]; };
layout(push_constant) uniform P { uint64_t k; Words addrs; Words out_; uint count; uint off; } pc;
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= pc.count) return;
  uint64_t a = pc.addrs.v[i];
  uint64_t f = pc.k + ((a - pc.k) & 0x7FFFFFFFFFul);
  Words r = Words(f + uint64_t(pc.off));
  pc.out_.v[i] = r.v[0];
  Words w = Words(f + uint64_t(pc.off) + 8ul);
  w.v[0] = 0xAB00ul + uint64_t(i);
}
";

fn fold(a: u64, k: u64) -> u64 {
    k.wrapping_add(a.wrapping_sub(k) & (WINDOW - 1))
}

impl Gate {
    fn g10_buffer(&self, size: u64, opaque: Option<u64>) -> Result<(vk::Buffer, u64, u32), vk::Result> {
        let mut capture = vk::BufferOpaqueCaptureAddressCreateInfo::default()
            .opaque_capture_address(opaque.unwrap_or(0));
        let mut flags = vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY;
        if opaque.is_some() {
            flags |= vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
        }
        let mut info = vk::BufferCreateInfo::default().size(size).flags(flags).usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_DST,
        );
        if opaque.is_some() {
            info.p_next = std::ptr::from_mut(&mut capture).cast();
        }
        // SAFETY: a valid create info on a live device with sparse features on.
        let buffer = unsafe { self.device.create_buffer(&info, None) }?;
        // SAFETY: as above.
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        Ok((buffer, req.alignment, req.memory_type_bits))
    }
}

fn bind(resource: u64, size: u64, memory: vk::DeviceMemory, at: u64) -> vk::SparseMemoryBind {
    vk::SparseMemoryBind::default().resource_offset(resource).size(size).memory(memory).memory_offset(at)
}

#[test]
fn g10_the_window_folds_every_address_into_itself() {
    let Some(g) = Gate::open("G10", &[]) else { return };
    let l = g.sparse_limits();
    let mut notes = vec![format!(
        "binding={} residencyBuffer={} strict={} sparseAddressSpace={} GiB maxBuffer={} GiB",
        l.binding, l.residency_buffer, l.strict, l.address_space >> 30, l.max_buffer >> 30
    )];
    if !(l.binding && l.residency_buffer && l.strict && l.sparse_queue) || l.address_space < WINDOW + PAD {
        say("G10", "FAIL", &format!("[{}] no window of 2^39 + pad", notes[0]));
        panic!("G10: {notes:?}");
    }
    if std::env::var("VICTORY_G10_STAGE").is_ok_and(|s| s == "query") {
        say("G10", "SKIP", &format!("[{}] (query only)", notes[0]));
        return;
    }
    // (3) first: which opaque bases does the driver take? Each buffer is made,
    // its address read and the buffer destroyed at once; nothing is bound.
    let bases = std::env::var("VICTORY_G10_BASES")
        .unwrap_or_else(|_| "0x1000000000,0x8000000000,0x10000000000,0x80000000000".into());
    for c in bases.split(',').filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()) {
        match g.g10_buffer(WINDOW + PAD, Some(c)) {
            Ok((b, ..)) => {
                let got = g.address(b);
                notes.push(format!("opaque {c:#x}: accepted, buffer at {got:#x}{}", if got == c { " (EXACT)" } else { "" }));
                // SAFETY: nothing is bound or in flight.
                unsafe { g.device.destroy_buffer(b, None) };
            }
            Err(e) => notes.push(format!("opaque {c:#x}: refused ({e})")),
        }
    }
    // (1) the plain window with its pad.
    let (buffer, page, bits) = match g.g10_buffer(WINDOW + PAD, None) {
        Ok(v) => v,
        Err(e) => {
            say("G10", "FAIL", &format!("[{}] 2^39+pad buffer: {e}", notes.join(" | ")));
            panic!("G10: {e}");
        }
    };
    let k = g.address(buffer);
    notes.push(format!("window base {k:#x} (align to 2^39: {}, to 2^30: {}), page {page}", k % WINDOW == 0, k % (1 << 30) == 0));
    let mem = g.plain_memory(2 * page, bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).expect("device memory");
    let last = WINDOW - page;
    let binds = [bind(0, page, mem, 0), bind(last, page, mem, page)];
    match g.bind_sparse(buffer, &binds) {
        Ok(t) => notes.push(format!("bind of the first and the last window page ok in {t:?}")),
        Err(e) => {
            say("G10", "FAIL", &format!("[{}] bind: {e}", notes.join(" | ")));
            panic!("G10: bind {e}");
        }
    }
    if std::env::var("VICTORY_G10_STAGE").is_ok_and(|s| s == "place") {
        say("G10", "SKIP", &format!("[{}] (placed and bound, no shader access)", notes.join(" | ")));
        return;
    }
    g.submit_wait(|cb| {
        // SAFETY: both pages are bound.
        unsafe {
            g.device.cmd_fill_buffer(cb, buffer, 0, page, 0xD0D0_D0D0);
            g.device.cmd_fill_buffer(cb, buffer, last, page, 0xD0D0_D0D0);
        }
    })
    .expect("fill");
    // (2) wild addresses, 8-aligned.
    let wild: Vec<u64> = vec![
        0, 8, 0x1_0000, k.wrapping_sub(8), k, k + 8, k + last, k + last + page - 8, k + WINDOW - 8, k + WINDOW,
        k + WINDOW + 24, k + WINDOW + PAD, 0x7e8f_49e7_6000, 0xdead_0000_0000_1230, 0x1813_f800_0092_62f8,
        k + (WINDOW / 2), u64::MAX & !7, k + 3 * page,
    ];
    let n = wild.len();
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let bytes = (2 * n * 8) as u64;
    let (io, io_mem) = g.buffer_with_memory(
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        want,
    );
    // SAFETY: host-visible memory mapped whole, freed below.
    let p = unsafe { g.device.map_memory(io_mem, 0, bytes, vk::MemoryMapFlags::empty()) }.expect("map").cast::<u64>();
    let io_addr = g.address(io);
    let spv = glsl(FOLD, "comp").expect("glslangValidator on PATH");
    let (pipeline, layout) = g.compute(&spv, 40, &[], None);
    let mut bad = Vec::new();
    for off in [0u32, u32::MAX - 15] {
        for (i, a) in wild.iter().enumerate() {
            // SAFETY: inside the mapping.
            unsafe {
                p.add(i).write(*a);
                p.add(n + i).write(u64::MAX);
            }
        }
        let mut push = [0u8; 40];
        push[0..8].copy_from_slice(&k.to_le_bytes());
        push[8..16].copy_from_slice(&io_addr.to_le_bytes());
        push[16..24].copy_from_slice(&(io_addr + (n * 8) as u64).to_le_bytes());
        push[24..28].copy_from_slice(&(n as u32).to_le_bytes());
        push[28..32].copy_from_slice(&off.to_le_bytes());
        g.submit_wait(|cb| {
            // SAFETY: recording into this device's command buffer; every address the
            // shader forms is inside the sparse buffer by construction.
            unsafe {
                g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                g.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                g.device.cmd_dispatch(cb, (n as u32).div_ceil(64), 1, 1);
            }
        })
        .expect("the fold probe ran");
        for (i, a) in wild.iter().enumerate() {
            let rel = fold(*a, k) - k + u64::from(off);
            let in_bound = rel < page || (last..last + page).contains(&rel);
            let want = if in_bound { 0xD0D0_D0D0_D0D0_D0D0 } else { 0 };
            // SAFETY: GPU wrote it, waited.
            let got = unsafe { p.add(n + i).read() };
            if got != want {
                bad.push(format!("a={a:#x} off={off:#x}: read {got:#x}, want {want:#x}"));
            }
        }
    }
    // SAFETY: idle; nothing references these.
    unsafe {
        g.device.unmap_memory(io_mem);
        g.device.destroy_pipeline(pipeline, None);
        g.device.destroy_pipeline_layout(layout, None);
        g.device.destroy_buffer(io, None);
        g.device.free_memory(io_mem, None);
        g.device.destroy_buffer(buffer, None);
        g.device.free_memory(mem, None);
    }
    notes.push(format!("{} wild addresses x 2 offsets folded: {} wrong", n, bad.len()));
    let ok = bad.is_empty();
    notes.extend(bad);
    say("G10", if ok { "PASS" } else { "FAIL" }, &format!("[{}]", notes.join(" | ")));
    assert!(ok, "G10: {notes:?}");
}
