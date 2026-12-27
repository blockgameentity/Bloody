//! `list.rs`'s tests: the reuse rules, the barrier groups and the state
//! counters, each against the functions they name.

use super::*;
use crate::object::slot;

/// The title calls 0x230 with the range in xmm1 and xmm2 (`+0x33390`); older lists have it at 0x220.
#[test]
fn depth_bounds_stand_at_the_title_s_slot_and_are_counted() {
    let _serial = crate::test_serial::lock();
    let read = |name: &str| crate::pipeline::depth_census::counts().into_iter().find(|(n, _)| n == name).unwrap().1;
    for (newer, offset) in [(false, 0x220), (true, 0x230)] {
        // SAFETY: the slot holds a method of this signature.
        let method: extern "win64" fn(This, f32, f32) = unsafe { std::mem::transmute(list_table(newer)[offset / 8]) };
        let before = [read("depth_census.bounds_calls"), read("depth_census.bounds_calls_narrow")];
        method(std::ptr::null(), 0.0, 1.0);
        method(std::ptr::null(), 0.25, 1.0);
        assert_eq!(read("depth_census.bounds_calls") - before[0], 2);
        assert_eq!(read("depth_census.bounds_calls_narrow") - before[1], 1);
    }
}

/// The title's state flush (`+0x32638`) calls 0x3f0; older lists have it at 0x3e0.
#[test]
fn the_shading_rate_stands_at_the_title_s_slot() {
    for (newer, offset) in [(false, 0x3e0), (true, 0x3f0)] {
        assert_eq!(list_table(newer)[offset / 8], crate::pipeline::ignored_census::shading_rate as *const ());
    }
}

#[test]
fn enhanced_barrier_sync_and_access_translate_to_scoped_vk_masks() {
    let _serial = crate::test_serial::lock();
    use victory_vulkan::command::{Barrier, enhanced_memory_barrier};
    // Exact `d3d12.h` bits:
    const SYNC_COMPUTE: u32 = 0x80;
    const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
    const SYNC_ALL_SHADING: u32 = 0x1000;
    const ACC_UAV: u32 = 0x10;
    const ACC_INDIRECT: u32 = 0x200;
    // Vulkan bit constants (avoids direct `ash` dep in victory-gpu):
    const VK_STAGE_DRAW_INDIRECT: u64 = 0x2;
    const VK_STAGE_COMPUTE_SHADER: u64 = 0x800;
    const VK_ACC_INDIRECT_READ: u64 = 0x1;
    const VK_ACC_SHADER_READ: u64 = 0x20;
    const VK_ACC_SHADER_WRITE: u64 = 0x40;
    const VK_ACC_MEMORY_READ: u64 = 0x8000;
    const VK_ACC_MEMORY_WRITE: u64 = 0x10000;

    // Compute UAV -> ExecuteIndirect (meshlet culling -> dispatch_indirect / draw_mesh_indirect)
    let Some(Barrier::MemoryScoped {
        src_stage,
        dst_stage,
        src_access,
        dst_access,
    }) = enhanced_memory_barrier(&[[SYNC_COMPUTE, SYNC_EXECUTE_INDIRECT, ACC_UAV, ACC_INDIRECT]])
    else {
        panic!("expected MemoryScoped for compute UAV -> ExecuteIndirect");
    };
    assert_eq!(src_stage.as_raw(), VK_STAGE_COMPUTE_SHADER);
    assert_eq!(dst_stage.as_raw(), VK_STAGE_DRAW_INDIRECT);
    assert_eq!(src_access.as_raw(), VK_ACC_SHADER_WRITE);
    assert_eq!(dst_access.as_raw(), VK_ACC_INDIRECT_READ);

    // ALL_SHADING (0x1000) must include COMPUTE_SHADER (and DRAW_INDIRECT on dst)
    let Some(Barrier::MemoryScoped {
        src_stage,
        dst_stage,
        src_access,
        dst_access,
    }) = enhanced_memory_barrier(&[[SYNC_ALL_SHADING, SYNC_ALL_SHADING, ACC_UAV, ACC_UAV]])
    else {
        panic!("expected MemoryScoped for ALL_SHADING UAV -> UAV");
    };
    assert_ne!(src_stage.as_raw() & VK_STAGE_COMPUTE_SHADER, 0);
    assert_ne!(dst_stage.as_raw() & VK_STAGE_COMPUTE_SHADER, 0);
    assert_ne!(dst_stage.as_raw() & VK_STAGE_DRAW_INDIRECT, 0);
    assert_eq!(src_access.as_raw(), VK_ACC_SHADER_WRITE);
    assert_eq!(
        dst_access.as_raw(),
        VK_ACC_SHADER_READ | VK_ACC_SHADER_WRITE | VK_ACC_INDIRECT_READ
    );

    // ALL -> ALL falls back safely to Barrier::Memory
    assert!(matches!(
        enhanced_memory_barrier(&[[0x1, 0x1, 0, 0]]),
        Some(Barrier::Memory { .. })
    ));
    // Pure layout/no-sync barrier produces None
    assert!(enhanced_memory_barrier(&[[0, 0, 0x8000_0000, 0x8000_0000]]).is_none());

    // COMMON (access == 0) with narrowed COMPUTE_SHADER uses stage-agnostic
    // MEMORY_WRITE / MEMORY_READ|MEMORY_WRITE (+ DRAW_INDIRECT guard).
    let Some(Barrier::MemoryScoped {
        src_stage,
        dst_stage,
        src_access,
        dst_access,
    }) = enhanced_memory_barrier(&[[SYNC_COMPUTE, SYNC_COMPUTE, 0, 0]])
    else {
        panic!("expected MemoryScoped for compute->compute COMMON barrier");
    };
    assert_eq!(src_stage.as_raw(), VK_STAGE_COMPUTE_SHADER);
    assert_eq!(dst_stage.as_raw(), VK_STAGE_COMPUTE_SHADER | VK_STAGE_DRAW_INDIRECT);
    assert_eq!(src_access.as_raw(), VK_ACC_MEMORY_WRITE);
    assert_eq!(
        dst_access.as_raw(),
        VK_ACC_MEMORY_READ | VK_ACC_MEMORY_WRITE | VK_ACC_INDIRECT_READ
    );
}


    /// What barrier groups say of unordered access, from the access before
    /// and after of each barrier; groups not understood count as ending one.
    #[test]
    fn barrier_groups_are_read_for_unordered_access() {
        let _serial = crate::test_serial::lock();
        const UNORDERED: u32 = 0x10;
        // Global barriers: sync before, sync after, access before, access after.
        let global = |access: [[u32; 2]; 2]| access.map(|[before, after]| [0u32, 0, before, after]);
        let writes = |kind: u32, barriers: &[[u32; 4]]| {
            let group = Group { kind, count: barriers.len() as u32, barriers: barriers.as_ptr().cast() };
            // SAFETY: one group of that many barriers, alive for the call.
            unsafe { group_writes(std::ptr::from_ref(&group).cast(), 1) }
        };
        assert_eq!(writes(0, &global([[1, 2], [UNORDERED, 2]])), GroupWrites::Ended);
        assert_eq!(writes(0, &global([[1, UNORDERED], [2, 4]])), GroupWrites::Begun);
        assert_eq!(writes(0, &global([[1, 2], [4, 8]])), GroupWrites::Other);
        // A kind unknown, and no groups given.
        assert_eq!(writes(3, &global([[1, 2], [4, 8]])), GroupWrites::Ended);
        // SAFETY: nothing is read.
        assert_eq!(unsafe { group_writes(std::ptr::null(), 2) }, GroupWrites::Ended);
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let _serial = crate::test_serial::lock();
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "win64" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().is_empty());
        let release = |o: This| slot::<extern "win64" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let _serial = crate::test_serial::lock();
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "win64" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    /// Enhanced barriers (`barrier_groups`) and Xbox pipeline syncs (`sync`)
    /// must record a full Vulkan memory barrier (`ALL_WRITES -> ALL_READS | ALL_WRITES`,
    /// covering `INDIRECT_COMMAND_READ` and compute-to-compute RAW/WAW hazards)
    /// into the list's stream, not just on Windows.
    #[test]
    fn enhanced_barriers_and_pipeline_syncs_record_memory_barriers() {
        let _serial = crate::test_serial::lock();
        use victory_vulkan::command::{ALL_READS, ALL_WRITES, Barrier as VkBarrier};
        use victory_vulkan::stream::Command;

        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let is_full_mem_barrier = |cmd: &Command| {
            matches!(
                cmd,
                Command::Barrier(bs)
                    if bs.len() == 1
                        && matches!(
                            bs[0],
                            VkBarrier::Memory { src_access, dst_access }
                                if src_access == ALL_WRITES && dst_access == (ALL_READS | ALL_WRITES)
                        )
            )
        };

        // Zero-count enhanced barrier records nothing.
        barrier_groups(list, 0, null.cast());
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).vulkan }.lock().stream().commands().is_empty());

        // Non-zero enhanced barrier records a full memory barrier.
        barrier_groups(list, 1, null.cast());
        {
            // SAFETY: the list is ours.
            let guard = unsafe { &(*list.cast::<List>()).vulkan }.lock();
            let cmds = guard.stream().commands();
            assert_eq!(cmds.len(), 1);
            assert!(
                is_full_mem_barrier(&cmds[0]),
                "barrier_groups must record ALL_WRITES -> ALL_READS | ALL_WRITES"
            );
        }

        // Adjacent pipeline sync coalesces into the same memory barrier.
        sync(list, 0, 0, 0, 0);
        {
            // SAFETY: the list is ours.
            let guard = unsafe { &(*list.cast::<List>()).vulkan }.lock();
            assert_eq!(guard.stream().commands().len(), 1);
        }

        // After a non-barrier command, sync records a fresh memory barrier.
        record(list, Command::Dispatch { x: 1, y: 1, z: 1 });
        sync(list, 0, 0, 0, 0);
        {
            // SAFETY: the list is ours.
            let guard = unsafe { &(*list.cast::<List>()).vulkan }.lock();
            let cmds = guard.stream().commands();
            assert_eq!(cmds.len(), 3);
            assert!(
                is_full_mem_barrier(&cmds[2]),
                "sync must record ALL_WRITES -> ALL_READS | ALL_WRITES"
            );
        }

        let release = |o: This| slot::<extern "win64" fn(This) -> u32>(o, 0x10)(o);
        for object in [list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    #[test]
    fn multi_dispatch_indirect_records_same_command_stream_in_order() {
        let _serial = crate::test_serial::lock();
        use victory_vulkan::stream::Command;
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list_old = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list_old), S_OK);
        let mut list_new = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list_new), S_OK);
        let buf = 0x1234u64;
        let base_off = 0x80u64;
        let backing = vec![0u64; 16];
        let addr = backing.as_ptr() as u64;
        let stride = 16u32;
        let max = 6u32;
        for sets in [None, Some(Command::Dispatch { x: 9, y: 8, z: 7 })] {
            // Legacy per-iteration locking sequence.
            if let Some(s) = sets.clone() {
                record(list_old, s);
            }
            for i in 0..max {
                let off = u64::from(i) * u64::from(stride);
                let hint = crate::dispatch_hint::hint(list_old as usize, Some(addr + off));
                if let Some(mut list) = vulkan(list_old) {
                    let stream = list.stream_mut();
                    if let Some(h) = hint {
                        stream.push(h);
                    }
                    stream.push(Command::DispatchIndirect {
                        buffer: victory_vulkan::stream::handles::buffer(buf),
                        offset: base_off + off,
                    });
                }
            }
            // Hoisted single-lock production helper.
            record_call::push_dispatch_indirect_run(list_new, sets, buf, base_off, addr, stride, max);
            // SAFETY: both lists are ours.
            let shape = |list_ptr: This| -> Vec<(u8, u64, u64, u64)> {
                unsafe { &(*list_ptr.cast::<List>()).vulkan }
                    .lock()
                    .stream()
                    .commands()
                    .iter()
                    .map(|c| match c {
                        Command::Dispatch { x, y, z } => (1, u64::from(*x), u64::from(*y), u64::from(*z)),
                        Command::DispatchIndirect { buffer, offset } => {
                            (2, victory_vulkan::stream::handles::buffer_raw(*buffer), *offset, 0)
                        }
                        Command::DispatchHint(_) => (3, 0, 0, 0),
                        _ => (255, 0, 0, 0),
                    })
                    .collect()
            };
            assert_eq!(shape(list_old), shape(list_new));
        }
        // Verify root_argument + dispatch still records the expected trailing Dispatch command.
        state::root(list_new, true, 0, addr, false, false);
        record_call::dispatch(list_new, 2, 3, 4);
        let has_dispatch = unsafe { &(*list_new.cast::<List>()).vulkan }
            .lock()
            .stream()
            .commands()
            .last()
            .is_some_and(|c| matches!(c, Command::Dispatch { x: 2, y: 3, z: 4 }));
        assert!(has_dispatch);
        let release = |o: This| slot::<extern "win64" fn(This) -> u32>(o, 0x10)(o);
        for object in [list_old, list_new, allocator] {
            assert_eq!(release(object), 0);
        }
        drop(backing);
    }

    #[test]
    #[ignore = "bench: cargo nextest run --release -p victory-gpu ei_multi_dispatch_bench --run-ignored all --no-capture"]
    fn ei_multi_dispatch_bench() {
        let _serial = crate::test_serial::lock();
        use victory_vulkan::stream::Command;
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
        let buf = 0x1234u64;
        let base_off = 0x80u64;
        let addr = 0x5000_0000u64;
        let stride = 16u32;
        const ITERS: usize = 50_000;
        for max in [4u32, 16u32] {
            for round in 0..4u32 {
                let order = if round % 2 == 0 { [false, true] } else { [true, false] };
                for hoisted in order {
                    let t0 = std::time::Instant::now();
                    for _ in 0..ITERS {
                        // SAFETY: `list` is ours.
                        unsafe { &(*list.cast::<List>()).vulkan }.lock().stream_mut().clear();
                        let sets = Some(Command::Dispatch { x: 1, y: 1, z: 1 });
                        if hoisted {
                            record_call::push_dispatch_indirect_run(list, sets, buf, base_off, addr, stride, max);
                        } else {
                            if let Some(s) = sets {
                                record(list, s);
                            }
                            for i in 0..max {
                                let off = u64::from(i) * u64::from(stride);
                                let hint = crate::dispatch_hint::hint(list as usize, Some(addr + off));
                                if let Some(mut l) = vulkan(list) {
                                    let stream = l.stream_mut();
                                    if let Some(h) = hint {
                                        stream.push(h);
                                    }
                                    stream.push(Command::DispatchIndirect {
                                        buffer: victory_vulkan::stream::handles::buffer(buf),
                                        offset: base_off + off,
                                    });
                                }
                            }
                        }
                    }
                    let ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;
                    println!("ei_multi_dispatch max={max} round={round} hoisted={hoisted}: {ns:.1} ns/call");
                }
            }
        }
        let release = |o: This| slot::<extern "win64" fn(This) -> u32>(o, 0x10)(o);
        for object in [list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    #[test]
    #[ignore = "bench: cargo nextest run --release -p victory-gpu root_argument_bench --run-ignored all --no-capture"]
    fn root_argument_bench() {
        let _serial = crate::test_serial::lock();
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
        const ITERS: usize = 200_000;
        // With `VICTORY_CRIT_PATH=<file>` in its environment: what the recorder adds, by both of its clocks.
        use victory_core::{ab::live, critpath};
        let recorder = critpath::on();
        critpath::now_ns();
        std::thread::sleep(std::time::Duration::from_millis(30));
        for round in 0..8u32 {
            let tsc = round % 2;
            live::set(live::Live::CritTsc, Some(tsc as u8));
            critpath::now_ns();
            std::thread::sleep(std::time::Duration::from_millis(30));
            let t0 = std::time::Instant::now();
            for i in 0..ITERS as u64 {
                state::root(list, true, (i % 8) as u32, 0x5000_0000 + (i % 16) * 0x100, false, false);
            }
            let ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;
            println!("root_argument round={round} recorder={recorder} VICTORY_CRIT_TSC={tsc}: {ns:.1} ns/call");
        }
        live::set(live::Live::CritTsc, None);
        let release = |o: This| slot::<extern "win64" fn(This) -> u32>(o, 0x10)(o);
        for object in [list, allocator] {
            assert_eq!(release(object), 0);
        }
    }


#[cfg(target_arch = "x86_64")]
#[path = "../dxr_record/scene_test.rs"]
mod scene_test;
