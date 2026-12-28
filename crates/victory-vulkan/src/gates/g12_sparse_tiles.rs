//! G12: 8 MiB `DEVICE_LOCAL` (`!HOST_VISIBLE`, 0 BAR1) tile slab + semaphore-chained
//! non-blocking `vkQueueBindSparse` + dual-VA alias coherence + zero-seam cross-tile reads.
//!
//! Run (opt-in, one GPU job, only through `scripts/gpu`):
//! `scripts/gpu env VICTORY_GATES=G12 cargo nextest run -p victory-vulkan g12_ --no-capture`

use ash::vk;

use crate::sparse_window::slabs::{SLAB_SIZE, TILE_SIZE, TILES_PER_SLAB, pick_strict_device_local};

use super::{Gate, glsl, say};

const SHADER: &str = "#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 1) in;
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Words32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Out64 { uint64_t v[]; };
layout(push_constant) uniform P {
    uint64_t base;
    uint64_t seam_off;
    uint64_t alias_a;
    uint64_t alias_b;
    uint64_t unbound_off;
    Out64 out_;
} pc;
void main() {
    // Cross-seam reads spanning last dword of tile A and first dword of tile B.
    Words32 s0 = Words32(pc.base + pc.seam_off - 4ul);
    Words32 s1 = Words32(pc.base + pc.seam_off);
    pc.out_.v[0] = uint64_t(s0.v[0]);
    pc.out_.v[1] = uint64_t(s1.v[0]);
    // Write through alias A, barrier, read back through alias B (hardware alias coherence).
    Words32 wa = Words32(pc.base + pc.alias_a + 64ul);
    Words32 rb = Words32(pc.base + pc.alias_b + 64ul);
    wa.v[0] = 0xCAFEBEEFu;
    memoryBarrierBuffer();
    pc.out_.v[2] = uint64_t(rb.v[0]);
    // Unbound page must strictly return 0.
    Words32 ub = Words32(pc.base + pc.unbound_off + 16ul);
    pc.out_.v[3] = uint64_t(ub.v[0]);
}
";

fn bind_one(resource: u64, size: u64, memory: vk::DeviceMemory, at: u64) -> vk::SparseMemoryBind {
    vk::SparseMemoryBind::default()
        .resource_offset(resource)
        .size(size)
        .memory(memory)
        .memory_offset(at)
}

#[test]
fn g12_strict_device_local_tile_slab_alias_coherence_and_semaphore_chain() {
    if !super::opted_in("G12") {
        return;
    }
    let Some(g) = Gate::open("G12", &[]) else { return };
    let l = g.sparse_limits();
    let feats = unsafe { g.instance.get_physical_device_features(g.physical) };
    if !(l.binding && l.residency_buffer && l.sparse_queue && l.strict) {
        say("G12", "SKIP", "sparse binding or residencyNonResidentStrict unavailable");
        return;
    }
    let aliased = feats.sparse_residency_aliased == vk::TRUE;
    let window_size = (512_u64 << 30).min(l.max_buffer).min(l.address_space);
    let (sparse_buf, page, bits) = g.sparse_buffer(window_size).expect("create clamped 512 GiB sparse window");
    assert_eq!(page, TILE_SIZE, "expected 64 KiB sparse page size");
    let base = g.address(sparse_buf);

    let types = &g.mem.memory_types[..g.mem.memory_type_count as usize];
    let slab_ty = pick_strict_device_local(types, bits)
        .expect("strict DEVICE_LOCAL (!HOST_VISIBLE, 0 BAR1) memory type");

    let slab_info = vk::BufferCreateInfo::default()
        .size(SLAB_SIZE)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
    // SAFETY: live device; destroyed before exit.
    let (slab_buf, slab_mem) = unsafe {
        let b = g.device.create_buffer(&slab_info, None).expect("slab buffer");
        let req = g.device.get_buffer_memory_requirements(b);
        assert_ne!(req.memory_type_bits & (1 << slab_ty), 0);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size.max(SLAB_SIZE))
            .memory_type_index(slab_ty);
        let m = g.device.allocate_memory(&alloc, None).expect("8 MiB slab alloc");
        g.device.bind_buffer_memory(b, m, 0).expect("slab bind");
        (b, m)
    };

    let want_host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let (stg, stg_mem) = g.buffer_with_memory(
        2 * TILE_SIZE,
        vk::BufferUsageFlags::TRANSFER_SRC,
        want_host,
    );
    // SAFETY: host-visible staging mapped whole, unmapped below.
    let stg_ptr = unsafe {
        g.device.map_memory(stg_mem, 0, 2 * TILE_SIZE, vk::MemoryMapFlags::empty())
    }
    .expect("map staging")
    .cast::<u32>();
    let dwords_per_tile = (TILE_SIZE / 4) as usize;
    for i in 0..dwords_per_tile {
        // SAFETY: within staging slot 0 / slot 1.
        unsafe {
            stg_ptr.add(i).write(0xA100_0000 + i as u32);
            stg_ptr.add(dwords_per_tile + i).write(0xB200_0000 + i as u32);
        }
    }

    // Upload staging -> slab tiles 0 and (TILES_PER_SLAB - 1) on device.
    let tile_a_mem_off = 0_u64;
    let tile_b_mem_off = (TILES_PER_SLAB as u64 - 1) * TILE_SIZE;
    g.submit_wait(|cb| {
        // SAFETY: valid buffers and ranges.
        unsafe {
            g.device.cmd_copy_buffer(
                cb,
                stg,
                slab_buf,
                &[
                    vk::BufferCopy { src_offset: 0, dst_offset: tile_a_mem_off, size: TILE_SIZE },
                    vk::BufferCopy {
                        src_offset: TILE_SIZE,
                        dst_offset: tile_b_mem_off,
                        size: TILE_SIZE,
                    },
                ],
            );
        }
    })
    .expect("upload slab tiles");

    // Non-blocking vkQueueBindSparse signaling a timeline semaphore (0 CPU fence stall).
    let tl_type = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let sem_info = vk::SemaphoreCreateInfo {
        p_next: std::ptr::from_ref(&tl_type).cast(),
        ..Default::default()
    };
    // SAFETY: live device.
    let bind_sem = unsafe { g.device.create_semaphore(&sem_info, None) }.expect("timeline sem");

    let va_a = 16 * TILE_SIZE;
    let va_b = 17 * TILE_SIZE; // immediately adjacent -> zero-seam cross-tile boundary at va_b
    let va_alias = ((window_size / 2) / TILE_SIZE) * TILE_SIZE;
    let va_unbound = 18 * TILE_SIZE;
    let mut binds = vec![
        bind_one(va_a, TILE_SIZE, slab_mem, tile_a_mem_off),
        bind_one(va_b, TILE_SIZE, slab_mem, tile_b_mem_off),
    ];
    if aliased {
        binds.push(bind_one(va_alias, TILE_SIZE, slab_mem, tile_a_mem_off));
    }
    let buf_binds = [vk::SparseBufferMemoryBindInfo::default()
        .buffer(sparse_buf)
        .binds(&binds)];
    let sig_vals = [1_u64];
    let sig_sems = [bind_sem];
    let bind_tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&sig_vals);
    let mut bind_info = vk::BindSparseInfo::default()
        .buffer_binds(&buf_binds)
        .signal_semaphores(&sig_sems);
    bind_info.p_next = std::ptr::from_ref(&bind_tl).cast();
    // SAFETY: async queue_bind_sparse with VkFence::null(), ordered solely via `bind_sem = 1`.
    unsafe { g.device.queue_bind_sparse(g.queue, &[bind_info], vk::Fence::null()) }
        .expect("async vkQueueBindSparse");

    // Output buffer + compute dispatch waiting on `bind_sem = 1` in `vkQueueSubmit`.
    let (out_buf, out_mem) = g.buffer_with_memory(
        32,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        want_host,
    );
    let out_addr = g.address(out_buf);
    let Some(spv) = glsl(SHADER, "comp") else {
        say("G12", "SKIP", "glslangValidator not on PATH");
        return;
    };
    let (pipeline, layout) = g.compute(&spv, 48, &[], None);
    let mut pc = [0_u8; 48];
    pc[0..8].copy_from_slice(&base.to_le_bytes());
    pc[8..16].copy_from_slice(&va_b.to_le_bytes());
    pc[16..24].copy_from_slice(&va_a.to_le_bytes());
    pc[24..32].copy_from_slice(&(if aliased { va_alias } else { va_a }).to_le_bytes());
    pc[32..40].copy_from_slice(&va_unbound.to_le_bytes());
    pc[40..48].copy_from_slice(&out_addr.to_le_bytes());

    // SAFETY: semaphore-chained queue submit + fence wait on final compute results.
    unsafe {
        let pool = g
            .device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None)
            .expect("pool");
        let cb = g
            .device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .expect("cb")[0];
        g.device
            .begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .expect("begin");
        g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        g.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
        g.device.cmd_dispatch(cb, 1, 1, 1);
        g.device.end_command_buffer(cb).expect("end");

        let wait_stages = [vk::PipelineStageFlags::COMPUTE_SHADER];
        let wait_vals = [1_u64];
        let submit_tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_vals);
        let cbs = [cb];
        let mut submit = vk::SubmitInfo::default()
            .wait_semaphores(&sig_sems)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&cbs);
        submit.p_next = std::ptr::from_ref(&submit_tl).cast();
        let fence = g.device.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
        g.device.queue_submit(g.queue, &[submit], fence).expect("semaphore-chained submit");
        g.device.wait_for_fences(&[fence], true, 20_000_000_000).expect("wait");
        g.device.destroy_fence(fence, None);
        g.device.destroy_command_pool(pool, None);
    }

    // SAFETY: compute shader finished and waited.
    let res: [u64; 4] = unsafe {
        let ptr = g
            .device
            .map_memory(out_mem, 0, 32, vk::MemoryMapFlags::empty())
            .expect("map out")
            .cast::<u64>();
        let arr = [ptr.read(), ptr.add(1).read(), ptr.add(2).read(), ptr.add(3).read()];
        g.device.unmap_memory(out_mem);
        arr
    };

    let want_seam_left = u64::from(0xA100_0000 + (dwords_per_tile as u32 - 1));
    let want_seam_right = 0xB200_0000_u64;
    let mut bad = Vec::new();
    if res[0] != want_seam_left || res[1] != want_seam_right {
        bad.push(format!(
            "cross-seam mismatch: got ({:#x}, {:#x}), want ({want_seam_left:#x}, {want_seam_right:#x})",
            res[0], res[1]
        ));
    }
    if res[2] != 0xCAFE_BEEF {
        bad.push(format!("alias coherence mismatch: got {:#x}, want 0xcafebeef", res[2]));
    }
    if res[3] != 0 {
        bad.push(format!("unbound tile read {:#x}, want 0", res[3]));
    }

    // Teardown in strict order: unbind -> free slab -> destroy buffers/pipeline.
    let unbinds: Vec<_> = binds
        .iter()
        .map(|b| bind_one(b.resource_offset, b.size, vk::DeviceMemory::null(), 0))
        .collect();
    g.bind_sparse(sparse_buf, &unbinds).expect("unbind teardown");
    // SAFETY: GPU idle and sparse buffer unbound.
    unsafe {
        g.device.destroy_pipeline(pipeline, None);
        g.device.destroy_pipeline_layout(layout, None);
        g.device.destroy_semaphore(bind_sem, None);
        g.device.destroy_buffer(out_buf, None);
        g.device.free_memory(out_mem, None);
        g.device.unmap_memory(stg_mem);
        g.device.destroy_buffer(stg, None);
        g.device.free_memory(stg_mem, None);
        g.device.destroy_buffer(slab_buf, None);
        g.device.free_memory(slab_mem, None);
        g.device.destroy_buffer(sparse_buf, None);
    }

    if bad.is_empty() {
        say(
            "G12",
            "PASS",
            &format!(
                "[window={} GiB, slab={} MiB type={slab_ty} (0 BAR1), aliased={aliased}, seam/alias/unbound/timeline-chain ok]",
                window_size >> 30,
                SLAB_SIZE >> 20
            ),
        );
    } else {
        say("G12", "FAIL", &format!("[{}]", bad.join("; ")));
        panic!("G12: {bad:?}");
    }
}
