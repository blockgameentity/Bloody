//! G2: `VK_MEMORY_UNMAP_RESERVE_BIT_EXT` keeps the address range reserved
//! after an unmap, so another allocation can be placed there, and no other
//! thread can take the range in between.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ash::vk;

use super::g1_placed::check_transformed;
use super::host;
use super::{Gate, pattern, say};

const SIZE: u64 = 16 << 20;

#[test]
fn g2_unmap_reserve_keeps_the_range() {
    let Some(g) = Gate::open("G2", &[vk::EXT_MAP_MEMORY_PLACED_NAME]) else {
        return;
    };
    let mut features = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default();
    let mut query = vk::PhysicalDeviceFeatures2 {
        p_next: std::ptr::from_mut(&mut features).cast(),
        ..Default::default()
    };
    // SAFETY: locals outlive the call.
    unsafe {
        g.instance
            .get_physical_device_features2(g.physical, &mut query)
    };
    if features.memory_map_placed != vk::TRUE || features.memory_unmap_reserve != vk::TRUE {
        say(
            "G2",
            "SKIP",
            "memoryMapPlaced or memoryUnmapReserve is false",
        );
        return;
    }
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let want = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    let (buf_a, mem_a) = g.buffer_with_memory(SIZE, usage, want);
    let (buf_b, mem_b) = g.buffer_with_memory(SIZE, usage, want);
    let reserved = host::reserve_below_2_40(SIZE).expect("a free range below 2^40");
    let at = reserved as u64;
    let mut notes = Vec::new();

    // Steady state: A at the VA, a pattern in it; unmap with RESERVE.
    let a = g.map_placed(mem_a, reserved).expect("map A placed");
    for i in 0..(SIZE as usize / 8) {
        // SAFETY: inside the mapping.
        unsafe { a.cast::<u64>().add(i).write(pattern(i as u64, 1)) };
    }
    notes.push(format!(
        "mapped: [{}]",
        host::maps_line(at).unwrap_or_default().trim()
    ));
    g.unmap(mem_a, true).expect("unmap with RESERVE");
    let after = host::maps_line(at).unwrap_or_else(|| "(no mapping)".to_owned());
    let claim = host::try_claim(at, 4096);
    notes.push(format!(
        "after unmap+RESERVE: [{}], claim {claim:?}",
        after.trim()
    ));
    let held = matches!(claim, Err(e) if e == libc::EEXIST);

    // B at the same VA; its own pattern, not A's.
    let b = g.map_placed(mem_b, reserved);
    let placed_again = matches!(b, Ok(p) if p == reserved);
    let mut data_ok = false;
    if let Ok(b) = b {
        for i in 0..(SIZE as usize / 8) {
            // SAFETY: inside the mapping.
            unsafe { b.cast::<u64>().add(i).write(pattern(i as u64, 2)) };
        }
        let gpu = g.address(buf_b);
        let gpu_dst = gpu + (SIZE / 2);
        let _ = g.run_transform(gpu, gpu_dst, (SIZE / 16) as u32);
        let dst = unsafe { b.add(SIZE as usize / 2) }.cast::<u64>();
        data_ok = check_transformed(dst, SIZE as usize / 16, 2).is_ok();
    }
    notes.push(format!(
        "B placed at the reserved VA again: {placed_again}, GPU transform correct: {data_ok}"
    ));

    // The window: while the main thread cycles A and B over the VA with
    // RESERVE, a second thread tries to claim the VA with MAP_FIXED_NOREPLACE.
    let _ = g.unmap(mem_b, true);
    let stop = AtomicBool::new(false);
    let windows = AtomicU64::new(0);
    let attempts = AtomicU64::new(0);
    let mut cycle_errors = 0_u32;
    let cycles = 300;
    std::thread::scope(|s| {
        s.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                attempts.fetch_add(1, Ordering::Relaxed);
                if host::try_claim(at, 4096).is_ok() {
                    windows.fetch_add(1, Ordering::Relaxed);
                }
            }
        });
        for i in 0..cycles {
            let mem = if i % 2 == 0 { mem_a } else { mem_b };
            if g.map_placed(mem, reserved).is_err() {
                cycle_errors += 1;
                continue;
            }
            if g.unmap(mem, true).is_err() {
                cycle_errors += 1;
            }
        }
        stop.store(true, Ordering::Relaxed);
    });
    let windows = windows.load(Ordering::Relaxed);
    notes.push(format!(
        "{cycles} map/unmap(RESERVE) cycles with a racing MAP_FIXED_NOREPLACE thread ({} attempts): \
         {windows} claims got the VA, {cycle_errors} cycle errors",
        attempts.load(Ordering::Relaxed)
    ));

    // Without RESERVE the VA must be released: the contrast that proves the bit matters.
    let _ = g.map_placed(mem_a, reserved);
    g.unmap(mem_a, false).expect("plain unmap");
    let plain = host::try_claim(at, 4096);
    notes.push(format!(
        "after a plain unmap, claim {plain:?} (Ok = the range was released)"
    ));

    let ok = held && placed_again && data_ok && cycle_errors == 0;
    say(
        "G2",
        if ok { "PASS" } else { "FAIL" },
        &format!("{}; VA window claims: {windows}", notes.join("; ")),
    );
    // SAFETY: both memories are unmapped and the GPU is idle.
    unsafe {
        g.device.destroy_buffer(buf_a, None);
        g.device.destroy_buffer(buf_b, None);
        g.device.free_memory(mem_a, None);
        g.device.free_memory(mem_b, None);
    }
    host::release(reserved, SIZE);
    assert!(ok, "G2: {notes:?}");
}
