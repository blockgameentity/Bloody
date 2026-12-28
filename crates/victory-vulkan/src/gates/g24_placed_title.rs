//! G24: video memory (`DEVICE_LOCAL | HOST_VISIBLE`) as the title's own pages, mapped straight to
//! title addresses with `VK_EXT_map_memory_placed` (`docs/status/placed-title-2026-12-22.md`).
//! Many 64 KiB objects placed scattered, one heap-sized object, its CPU speeds and kernel paths,
//! GPU speed against unmapped video memory, and whether a sparse buffer takes this memory type.
//! No memory is mapped twice and nothing is exported (G3 faulted the card through a dma-buf alias).
//!
//! Run (one GPU job, only through `scripts/gpu`):
//! `scripts/gpu env VICTORY_GATES=G24 VICTORY_G24_BIG_MIB=2304 cargo nextest run --release -p victory-vulkan g24_ --no-capture`
//! `VICTORY_G24_OBJECTS` (default 2048, at most 8192) sets the small-object count.

use std::process::Command;
use std::time::Instant;

use ash::vk;

use super::g1_placed::check_transformed;
use super::g24_plan::{
    DST, OBJECT, PLAIN, PLAIN_DST, WINDOW, WINDOW_AT, WORDS, bar1_used, bar_covers, bounded, remapped, sample, slot, speed_words,
};
use super::g24_probes::{locked_ns, stream_read_mbps, syscalls};
use super::host::{self, Ram};
use super::{Gate, pattern, say};

fn env_bounded(name: &str, d: u64, lo: u64, hi: u64) -> u64 {
    bounded(std::env::var(name).ok().as_deref(), d, lo, hi)
}

/// BAR1 in use (MiB, whole card). `None` when `nvidia-smi` does not answer in 10 s.
fn bar1() -> Option<u64> {
    let out = Command::new("timeout").args(["10", "nvidia-smi", "-q", "-d", "MEMORY"]).output().ok()?;
    bar1_used(&String::from_utf8_lossy(&out.stdout))
}

fn vmas_in(at: u64, len: u64) -> usize {
    let text = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    text.lines()
        .filter(|l| {
            let range = l.split_whitespace().next().unwrap_or("");
            let start = range.split('-').next().and_then(|a| u64::from_str_radix(a, 16).ok());
            start.is_some_and(|a| a >= at && a < at + len)
        })
        .count()
}

const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
);
const REBAR: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw()
        | vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
);

/// Writes the pattern of `salt` into the source half, runs the transform there, checks the result.
fn round(g: &Gate, mapped: *mut u8, address: u64, salt: u64) -> Result<(), String> {
    let words = mapped.cast::<u64>();
    for i in 0..WORDS as usize {
        // SAFETY: inside the object's mapping.
        unsafe { words.add(i).write(pattern(i as u64, salt)) };
    }
    g.run_transform(address, address + DST, WORDS);
    // SAFETY: the destination half of the object's mapping.
    check_transformed(unsafe { mapped.add(DST as usize) }.cast(), WORDS as usize, salt)
}

/// Part A: `n` objects of 64 KiB, each placed at its own scattered title address.
fn many_objects(g: &Gate, n: u64) -> (String, Result<(), String>) {
    // SAFETY: a handle the instance listed.
    let limit = unsafe { g.instance.get_physical_device_properties(g.physical) }.limits.max_memory_allocation_count;
    let n = n.min(u64::from(limit).saturating_sub(64));
    let before = bar1();
    let start = Instant::now();
    let objects: Vec<_> = (0..n).map(|_| g.buffer_with_memory(OBJECT, USAGE, REBAR)).collect();
    let made = start.elapsed().as_secs_f64() * 1e6 / n as f64;
    // A placed map is as long as its allocation: one bigger than the slot would cover its neighbour.
    // SAFETY: a live buffer.
    let need = unsafe { g.device.get_buffer_memory_requirements(objects[0].0) }.size;
    assert_eq!(need, OBJECT, "a 64 KiB buffer needs more than its slot");
    let span = n * OBJECT;
    let base = host::reserve_below_2_40(span).expect("address space below 2^40");
    let at = |s: u64| unsafe { base.add((s * OBJECT) as usize) };
    let start = Instant::now();
    for (i, (_, memory)) in objects.iter().enumerate() {
        g.map_placed(*memory, at(slot(i as u64, n))).expect("placed map of one object");
    }
    let mapped = start.elapsed().as_secs_f64() * 1e6 / n as f64;
    let (vmas, after) = (vmas_in(base as u64, span), bar1());
    let mut ok = Ok(());
    for i in sample(n, 16) {
        let (buffer, _) = objects[i as usize];
        ok = ok.and(round(g, at(slot(i, n)), g.address(buffer), i + 1).map_err(|e| format!("object {i}: {e}")));
    }
    // Remap: what a title remap costs (unmap with the range kept, map elsewhere).
    let start = Instant::now();
    for (_, memory) in &objects {
        g.unmap(*memory, true).expect("unmap RESERVE");
    }
    let unmapped = start.elapsed().as_secs_f64() * 1e6 / n as f64;
    let start = Instant::now();
    for (i, (_, memory)) in objects.iter().enumerate() {
        g.map_placed(*memory, at(remapped(i as u64, n))).expect("remap");
    }
    let remap = start.elapsed().as_secs_f64() * 1e6 / n as f64;
    for i in sample(n, 16) {
        // SAFETY: the object's source half, written before the remap; the memory kept its bytes.
        let got = unsafe { at(remapped(i, n)).cast::<u64>().read() };
        if got != pattern(0, i + 1) {
            ok = ok.and(Err(format!("object {i} after remap: {got:#x}")));
        }
    }
    let text = format!(
        "{n} objects of 64 KiB (maxMemoryAllocationCount {limit}): alloc+bind {made:.1} us, placed map {mapped:.1} us, unmap {unmapped:.1} us, \
         remap {remap:.1} us each; {vmas} VMAs; BAR1 {before:?} -> {after:?} MiB for {} MiB",
        span >> 20
    );
    for (buffer, memory) in objects {
        // SAFETY: the GPU is idle (every transform waited).
        unsafe {
            let _ = g.unmap(memory, true);
            g.device.destroy_buffer(buffer, None);
            g.device.free_memory(memory, None);
        }
    }
    host::release(base, span);
    (text, ok)
}

/// Part B: one object the size of the title's write-combined heap.
fn one_heap(g: &Gate, size: u64) -> (String, Result<(), String>) {
    let before = bar1();
    let start = Instant::now();
    let (buffer, memory) = g.buffer_with_memory(size, USAGE, REBAR);
    let alloc_ms = start.elapsed().as_secs_f64() * 1e3;
    let base = host::reserve_below_2_40(size).expect("address space below 2^40");
    let start = Instant::now();
    let at = g.map_placed(memory, base).expect("placed map of the heap");
    let map_ms = start.elapsed().as_secs_f64() * 1e3;
    let after = bar1();
    let address = g.address(buffer);
    let mut ok = round(g, at, address, 3);
    // The far end of the range too.
    let end = size - OBJECT;
    // SAFETY: the last object-sized piece of the mapping.
    ok = ok.and(round(g, unsafe { at.add(end as usize) }, address + end, 4));

    const PIECE: usize = 64 << 20;
    let write = host::write_gbps(at, PIECE.min(size as usize));
    let fill = host::fill_gbps(at, PIECE.min(size as usize));
    let memcpy = host::read_mbps(at, 8 << 20);
    let words = host::read_u64_mbps(at.cast(), 1 << 14);
    let stream = stream_read_mbps(at, 8 << 20);
    let locked = locked_ns(at.cast(), 200);
    let ram = Ram::new(8 << 20);
    let ram_stream = stream_read_mbps(ram.ptr, ram.len);
    let ram_locked = locked_ns(ram.ptr.cast(), 200);
    let calls = syscalls(at, 4 << 20);

    // GPU speed: the same 16 MiB transform over the mapped object and over unmapped video memory.
    let words16 = speed_words(size);
    let half = size / 2;
    let timed = |src: u64, dst: u64| (0..5).map(|_| g.run_transform(src, dst, words16)).min().unwrap();
    let mapped_gpu = timed(address, address + half);
    let (plain, plain_memory) = g.buffer_with_memory(PLAIN, USAGE, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let p = g.address(plain);
    let plain_gpu = timed(p, p + PLAIN_DST);

    let text = format!(
        "one {} MiB object: alloc {alloc_ms:.1} ms, placed map {map_ms:.2} ms, BAR1 {before:?} -> {after:?} MiB; CPU write memcpy {write:.2} GB/s \
         memset {fill:.2} GB/s, read memcpy {memcpy:.0} MB/s u64 {words:.0} MB/s movntdqa {stream:.0} MB/s (RAM {ram_stream:.0}); \
         lock add {locked:.0} ns (RAM {ram_locked:.0}); GPU transform of {} MiB incl. submit: mapped {mapped_gpu:?}, unmapped VRAM {plain_gpu:?}; {calls}",
        size >> 20,
        (u64::from(words16) * 8) >> 20
    );
    // Part C: does a sparse buffer take this type, and does the window then read the same bytes?
    let sparse = sparse_window_of(g, buffer, memory, at);
    // SAFETY: the GPU is idle.
    unsafe {
        let _ = g.unmap(memory, false);
        g.device.destroy_buffer(plain, None);
        g.device.free_memory(plain_memory, None);
        g.device.destroy_buffer(buffer, None);
        g.device.free_memory(memory, None);
    }
    host::release(base, size);
    (format!("{text}; {}", sparse.0), ok.and(sparse.1))
}

fn sparse_window_of(g: &Gate, buffer: vk::Buffer, memory: vk::DeviceMemory, at: *mut u8) -> (String, Result<(), String>) {
    let limits = g.sparse_limits();
    if !(limits.binding && limits.residency_buffer && limits.sparse_queue) {
        return ("sparse binding unavailable".into(), Ok(()));
    }
    // SAFETY: a live buffer.
    let req = unsafe { g.device.get_buffer_memory_requirements(buffer) };
    let Some(ty) = g.rebar_type(req.memory_type_bits) else { return ("no ReBAR type".into(), Ok(())) };
    let Ok((window, page, bits)) = g.sparse_buffer(WINDOW) else { return ("no sparse buffer".into(), Ok(())) };
    let taken = bits & (1 << ty) != 0;
    let mut ok = Ok(());
    let text = format!("sparse buffer memory types {bits:#x}, ReBAR type {ty} {}", if taken { "accepted" } else { "refused" });
    if taken && page <= OBJECT {
            // The window at `WINDOW_AT` shows the heap's offset 0: one address is title address + constant.
        let bind = |mem, offset| vk::SparseMemoryBind::default().resource_offset(WINDOW_AT).size(OBJECT).memory(mem).memory_offset(offset);
        if g.bind_sparse(window, &[bind(memory, 0)]).is_ok() {
            let words = at.cast::<u64>();
            for i in 0..WORDS as usize {
                // SAFETY: inside the mapping.
                unsafe { words.add(i).write(pattern(i as u64, 9)) };
            }
            let w = g.address(window) + WINDOW_AT;
            g.run_transform(w, w + DST, WORDS);
            // SAFETY: the destination half of the same object, read through the CPU mapping.
            ok = check_transformed(unsafe { at.add(DST as usize) }.cast(), WORDS as usize, 9).map_err(|e| format!("window: {e}"));
            let _ = g.bind_sparse(window, &[bind(vk::DeviceMemory::null(), 0)]);
        } else {
            ok = Err("sparse bind of ReBAR memory failed".into());
        }
    }
    // SAFETY: unbound and idle.
    unsafe { g.device.destroy_buffer(window, None) };
    (text, ok)
}

/// Size of the largest heap with a `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` type.
fn rebar_heap(g: &Gate) -> Option<u64> {
    let ty = g.rebar_type(u32::MAX)?;
    Some(g.mem.memory_heaps[g.mem.memory_types[ty as usize].heap_index as usize].size)
}

#[test]
fn g24_video_memory_as_title_pages() {
    let Some(g) = Gate::open("G24", &[vk::EXT_MAP_MEMORY_PLACED_NAME]) else {
        return;
    };
    let mut placed = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default();
    let mut query = vk::PhysicalDeviceFeatures2 {
        p_next: std::ptr::from_mut(&mut placed).cast(),
        ..Default::default()
    };
    // SAFETY: locals outlive the call.
    unsafe { g.instance.get_physical_device_features2(g.physical, &mut query) };
    if placed.memory_map_placed != vk::TRUE || placed.memory_unmap_reserve != vk::TRUE {
        say("G24", "SKIP", "memoryMapPlaced or memoryUnmapReserve is false");
        return;
    }
    let big = env_bounded("VICTORY_G24_BIG_MIB", 1024, 64, 2560) << 20;
    let Some(heap) = rebar_heap(&g).filter(|&h| bar_covers(h, big)) else {
        say("G24", "SKIP", "no DEVICE_LOCAL | HOST_VISIBLE heap large enough (no resizable BAR): title memory stays in host memory");
        return;
    };
    say("G24", "INFO", &format!("BAR heap {} MiB, heap object {} MiB", heap >> 20, big >> 20));
    let objects = env_bounded("VICTORY_G24_OBJECTS", 2048, 16, 8192);
    let (a, a_ok) = many_objects(&g, objects);
    say("G24", "INFO", &a);
    let (b, b_ok) = one_heap(&g, big);
    say("G24", "INFO", &b);
    let ok = a_ok.and(b_ok);
    say("G24", if ok.is_ok() { "PASS" } else { "FAIL" }, &format!("{ok:?}"));
    ok.unwrap();
}
