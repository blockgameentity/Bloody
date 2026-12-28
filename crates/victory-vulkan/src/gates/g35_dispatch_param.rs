//! G35: price the ways to pass per-dispatch data to a small compute dispatch, with and without a barrier.
//!
//! `b6e5a094` (`CS_ComputeImposterTransform`) emits ~225–350 back-to-back `1x1x1` direct dispatches with zero
//! console barriers; with `VICTORY_BREADCRUMBS=0` (default since w358) the live renderer puts only
//! `vkCmdSetDescriptorBufferOffsetsEXT` (Set 0) between consecutive dispatches (`VK_EXT_descriptor_buffer`,
//! `mode=Split2`). This gate measures GPU time per dispatch and CPU recording time per dispatch for:
//!
//! - `same`: baseline, one push before the loop (pure launch floor);
//! - `dynamic_offset`: `vkCmdBindDescriptorSets` with a changing `STORAGE_BUFFER_DYNAMIC` offset;
//! - `desc_buf_offset`: `vkCmdSetDescriptorBufferOffsetsEXT` (the live renderer's current path);
//! - `push_constants`: `vkCmdPushConstants` (8 bytes: slot index + pad);
//! - `push_descriptor`: `vkCmdPushDescriptorSet` (Vulkan 1.4 core, per-dispatch buffer offset);
//! - `device_address`: `vkCmdPushConstants` (16 bytes: per-dispatch BDA + output BDA).
//!
//! Every mode reads one `uint` from its own aligned slot in the same device-local `params` buffer and writes
//! to `out[gl_LocalInvocationIndex]`, so the shader work is identical and the parameter read cannot be folded.
//! Each mode is measured twice: back-to-back (no barrier) and with a `COMPUTE -> COMPUTE` memory barrier.
//!
//! `scripts/gpu env VICTORY_GATES=G35 cargo nextest run -p victory-vulkan g35_ --no-capture`

use ash::vk;

use super::{Gate, glsl, say};

const N: u64 = 2048;
const RUNS: usize = 7;

fn kernel_ssbo() -> &'static str {
    "#version 460\n\
     layout(local_size_x = 64) in;\n\
     layout(set = 0, binding = 0, std430) readonly buffer P { uint v[]; } p;\n\
     layout(set = 0, binding = 1, std430) buffer Out { uint w[]; } o;\n\
     void main() { o.w[gl_LocalInvocationIndex] = p.v[0] + gl_LocalInvocationIndex; }\n"
}

fn kernel_push_const(stride_words: u64) -> String {
    format!(
        "#version 460\n\
         layout(local_size_x = 64) in;\n\
         layout(set = 0, binding = 0, std430) readonly buffer P {{ uint v[]; }} p;\n\
         layout(set = 0, binding = 1, std430) buffer Out {{ uint w[]; }} o;\n\
         layout(push_constant) uniform C {{ uint idx; uint pad; }} c;\n\
         void main() {{ o.w[gl_LocalInvocationIndex] = p.v[c.idx * {stride_words}u] + gl_LocalInvocationIndex; }}\n"
    )
}

fn kernel_bda() -> &'static str {
    "#version 460\n\
     #extension GL_EXT_buffer_reference : require\n\
     #extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n\
     layout(local_size_x = 64) in;\n\
     layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer P { uint v; };\n\
     layout(buffer_reference, std430, buffer_reference_align = 4) buffer Out { uint w[]; };\n\
     layout(push_constant) uniform C { P p; Out o; } c;\n\
     void main() { c.o.w[gl_LocalInvocationIndex] = c.p.v + gl_LocalInvocationIndex; }\n"
}

fn align_up(v: u64, align: u64) -> u64 {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

fn timed(g: &Gate, pool: vk::QueryPool, period_ns: f64, record: &dyn Fn(vk::CommandBuffer)) -> (f64, f64) {
    let mut gpu = Vec::with_capacity(RUNS);
    let mut cpu = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let mut rec_ns = 0.0;
        g.submit_wait(|cb| {
            // SAFETY: recording into the live command buffer `submit_wait` gives us; `pool` has 2 queries.
            unsafe {
                g.device.cmd_reset_query_pool(cb, pool, 0, 2);
                g.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
                let t = std::time::Instant::now();
                record(cb);
                rec_ns = t.elapsed().as_nanos() as f64;
                g.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1);
            }
        })
        .expect("the timed submission");
        let mut t = [0u64; 2];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        // SAFETY: both queries were written by the finished submission above.
        unsafe { g.device.get_query_pool_results(pool, 0, &mut t, flags) }.expect("timestamps");
        gpu.push(t[1].saturating_sub(t[0]) as f64 * period_ns);
        cpu.push(rec_ns);
    }
    gpu.remove(0);
    cpu.remove(0);
    gpu.sort_by(f64::total_cmp);
    cpu.sort_by(f64::total_cmp);
    (gpu[gpu.len() / 2], cpu[cpu.len() / 2])
}

#[test]
fn g35_dispatch_param() {
    let Some(g) = Gate::open("G35", &[vk::EXT_DESCRIPTOR_BUFFER_NAME]) else { return };
    let mut db_props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceProperties2 {
        p_next: std::ptr::from_mut(&mut db_props).cast(),
        ..Default::default()
    };
    // SAFETY: `props2` and `db_props` are locals for this query.
    unsafe { g.instance.get_physical_device_properties2(g.physical, &mut props2) };
    let limits = props2.properties.limits;
    let period = f64::from(limits.timestamp_period);
    let ssbo_align = limits.min_storage_buffer_offset_alignment.max(4);
    let db_align = db_props.descriptor_buffer_offset_alignment.max(4);
    let desc_size = db_props.storage_buffer_descriptor_size as u64;
    let stride = align_up(64, ssbo_align);
    let stride_words = stride / 4;

    let (Some(spv_ssbo), Some(spv_pc), Some(spv_bda)) = (
        glsl(kernel_ssbo(), "comp"),
        glsl(&kernel_push_const(stride_words), "comp"),
        glsl(kernel_bda(), "comp"),
    ) else {
        return say("G35", "SKIP", "no glslangValidator");
    };

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        | vk::BufferUsageFlags::TRANSFER_DST;
    let (params, params_mem) = g.buffer_with_memory(N * stride, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let (out, out_mem) = g.buffer_with_memory(256, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let params_addr = g.address(params);
    let out_addr = g.address(out);
    g.submit_wait(|cb| {
        // SAFETY: fresh device-local buffers sized above.
        unsafe {
            g.device.cmd_fill_buffer(cb, params, 0, N * stride, 7);
            g.device.cmd_fill_buffer(cb, out, 0, 256, 0);
        }
    })
    .expect("fill");

    let q_info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2);
    // SAFETY: created and destroyed in this test on a live device.
    let pool = unsafe { g.device.create_query_pool(&q_info, None) }.expect("query pool");

    // 1. Dynamic-offset descriptor set layout + pool + set.
    let dyn_bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let dyn_dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&dyn_bindings);
    // SAFETY: valid create info on a live device.
    let dyn_dsl = unsafe { g.device.create_descriptor_set_layout(&dyn_dsl_info, None) }.expect("dyn dsl");
    let pool_sizes = [
        vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC).descriptor_count(1),
        vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1),
    ];
    let dp_info = vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes);
    // SAFETY: valid create info on a live device.
    let dp = unsafe { g.device.create_descriptor_pool(&dp_info, None) }.expect("dp");
    let dyn_set = unsafe {
        g.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dp).set_layouts(&[dyn_dsl]))
    }
    .expect("dyn set")[0];
    let dyn_p_info = [vk::DescriptorBufferInfo::default().buffer(params).offset(0).range(stride)];
    let dyn_o_info = [vk::DescriptorBufferInfo::default().buffer(out).offset(0).range(256)];
    let dyn_writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(dyn_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)
            .buffer_info(&dyn_p_info),
        vk::WriteDescriptorSet::default()
            .dst_set(dyn_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&dyn_o_info),
    ];
    // SAFETY: `dyn_set` is alive and both buffers outlive the write.
    unsafe { g.device.update_descriptor_sets(&dyn_writes, &[]) };

    // 2. Push-descriptor set layout (core Vulkan 1.4).
    let static_bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let push_dsl_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR)
        .bindings(&static_bindings);
    // SAFETY: `pushDescriptor` is enabled by `Gate::make_device` when offered (Vulkan 1.4).
    let push_dsl = unsafe { g.device.create_descriptor_set_layout(&push_dsl_info, None) }.expect("push dsl");

    // 3. Static descriptor set for push-constant mode.
    let pc_dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&static_bindings);
    // SAFETY: valid create info on a live device.
    let pc_dsl = unsafe { g.device.create_descriptor_set_layout(&pc_dsl_info, None) }.expect("pc dsl");
    let pc_pool_sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(2)];
    let pc_dp = unsafe {
        g.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pc_pool_sizes), None)
    }
    .expect("pc dp");
    let pc_set = unsafe {
        g.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pc_dp).set_layouts(&[pc_dsl]))
    }
    .expect("pc set")[0];
    let pc_p_info = [vk::DescriptorBufferInfo::default().buffer(params).offset(0).range(N * stride)];
    let pc_writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(pc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&pc_p_info),
        vk::WriteDescriptorSet::default()
            .dst_set(pc_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&dyn_o_info),
    ];
    // SAFETY: `pc_set` is alive and both buffers outlive the write.
    unsafe { g.device.update_descriptor_sets(&pc_writes, &[]) };

    // 4. `VK_EXT_descriptor_buffer` set layout + buffer (one slot per dispatch, matching live Set 0 updates).
    let db_api = ash::ext::descriptor_buffer::Device::load(&g.instance, &g.device);
    let db_dsl_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .bindings(&static_bindings);
    // SAFETY: `VK_EXT_descriptor_buffer` is enabled on this gate device.
    let db_dsl = unsafe { g.device.create_descriptor_set_layout(&db_dsl_info, None) }.expect("db dsl");
    let (db_set_size, db_off0, db_off1) = unsafe {
        (
            db_api.get_descriptor_set_layout_size(db_dsl),
            db_api.get_descriptor_set_layout_binding_offset(db_dsl, 0),
            db_api.get_descriptor_set_layout_binding_offset(db_dsl, 1),
        )
    };
    let db_stride = align_up(db_set_size, db_align);
    let db_usage = vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let db_mem_want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let (db_buf, db_mem) = g.buffer_with_memory(N * db_stride, db_usage, db_mem_want);
    let db_addr = g.address(db_buf);
    // SAFETY: write N valid descriptors (binding 0 = params+i*stride, binding 1 = out) into the mapped descriptor buffer.
    unsafe {
        let base = g.device.map_memory(db_mem, 0, N * db_stride, vk::MemoryMapFlags::empty()).expect("map db").cast::<u8>();
        let out_ai = vk::DescriptorAddressInfoEXT::default().address(out_addr).range(256);
        let mut out_gi = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_BUFFER);
        out_gi.data.p_storage_buffer = &out_ai;
        let mut out_bytes = vec![0u8; desc_size as usize];
        db_api.get_descriptor(&out_gi, &mut out_bytes);
        let mut p_bytes = vec![0u8; desc_size as usize];
        for i in 0..N {
            let p_ai = vk::DescriptorAddressInfoEXT::default().address(params_addr + i * stride).range(stride);
            let mut p_gi = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_BUFFER);
            p_gi.data.p_storage_buffer = &p_ai;
            db_api.get_descriptor(&p_gi, &mut p_bytes);
            let slot = base.add((i * db_stride) as usize);
            std::ptr::copy_nonoverlapping(p_bytes.as_ptr(), slot.add(db_off0 as usize), desc_size as usize);
            std::ptr::copy_nonoverlapping(out_bytes.as_ptr(), slot.add(db_off1 as usize), desc_size as usize);
        }
        g.device.unmap_memory(db_mem);
    }

    let (pipe_dyn, layout_dyn) = g.compute(&spv_ssbo, 0, &[dyn_dsl], None);
    let (pipe_push, layout_push) = g.compute(&spv_ssbo, 0, &[push_dsl], None);
    let (pipe_pc, layout_pc) = g.compute(&spv_pc, 8, &[pc_dsl], None);
    let (pipe_db, layout_db) = g.compute(&spv_ssbo, 0, &[db_dsl], Some(vk::PipelineCreateFlags2::DESCRIPTOR_BUFFER_EXT));
    let (pipe_bda, layout_bda) = g.compute(&spv_bda, 16, &[], None);

    let (empty_gpu, _) = timed(&g, pool, period, &|_| {});
    let bar_mem = [vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
    let bar = |cb: vk::CommandBuffer, on: bool| {
        if on {
            // SAFETY: plain compute-to-compute memory barrier outside a render pass.
            unsafe {
                g.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &bar_mem,
                    &[],
                    &[],
                );
            }
        }
    };
    let report = |name: &str, with_bar: bool, (gpu_ns, cpu_ns): (f64, f64)| {
        let gpu_us = (gpu_ns - empty_gpu) / N as f64 / 1000.0;
        let cpu_ns_d = cpu_ns / N as f64;
        let tag = if with_bar { "barrier" } else { "back2bk" };
        say("G35", "INFO", &format!("{name:<16} {tag}  gpu {gpu_us:.3} us/disp   cpu {cpu_ns_d:.0} ns/disp"));
    };

    for with_bar in [false, true] {
        report("same", with_bar, timed(&g, pool, period, &|cb| unsafe {
            g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe_bda);
            let mut push = [0u8; 16];
            push[..8].copy_from_slice(&params_addr.to_le_bytes());
            push[8..].copy_from_slice(&out_addr.to_le_bytes());
            g.device.cmd_push_constants(cb, layout_bda, vk::ShaderStageFlags::COMPUTE, 0, &push);
            for _ in 0..N {
                g.device.cmd_dispatch(cb, 1, 1, 1);
                bar(cb, with_bar);
            }
        }));
        report("dynamic_offset", with_bar, timed(&g, pool, period, &|cb| unsafe {
            g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe_dyn);
            for i in 0..N {
                let off = [(i * stride) as u32];
                g.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout_dyn, 0, &[dyn_set], &off);
                g.device.cmd_dispatch(cb, 1, 1, 1);
                bar(cb, with_bar);
            }
        }));
        report("desc_buf_offset", with_bar, timed(&g, pool, period, &|cb| unsafe {
            g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe_db);
            let bind_info = [vk::DescriptorBufferBindingInfoEXT::default().address(db_addr).usage(db_usage)];
            db_api.cmd_bind_descriptor_buffers(cb, &bind_info);
            for i in 0..N {
                db_api.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::COMPUTE, layout_db, 0, &[0], &[i * db_stride]);
                g.device.cmd_dispatch(cb, 1, 1, 1);
                bar(cb, with_bar);
            }
        }));
        report("push_constants", with_bar, timed(&g, pool, period, &|cb| unsafe {
            g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe_pc);
            g.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout_pc, 0, &[pc_set], &[]);
            for i in 0..N {
                let mut push = [0u8; 8];
                push[..4].copy_from_slice(&(i as u32).to_le_bytes());
                g.device.cmd_push_constants(cb, layout_pc, vk::ShaderStageFlags::COMPUTE, 0, &push);
                g.device.cmd_dispatch(cb, 1, 1, 1);
                bar(cb, with_bar);
            }
        }));
        report("push_descriptor", with_bar, timed(&g, pool, period, &|cb| unsafe {
            g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe_push);
            let o_info = [vk::DescriptorBufferInfo::default().buffer(out).offset(0).range(256)];
            let init_write = [vk::WriteDescriptorSet::default()
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&o_info)];
            g.device.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, layout_push, 0, &init_write);
            for i in 0..N {
                let p_info = [vk::DescriptorBufferInfo::default().buffer(params).offset(i * stride).range(stride)];
                let write = [vk::WriteDescriptorSet::default()
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&p_info)];
                g.device.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, layout_push, 0, &write);
                g.device.cmd_dispatch(cb, 1, 1, 1);
                bar(cb, with_bar);
            }
        }));
        report("device_address", with_bar, timed(&g, pool, period, &|cb| unsafe {
            g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe_bda);
            for i in 0..N {
                let mut push = [0u8; 16];
                push[..8].copy_from_slice(&(params_addr + i * stride).to_le_bytes());
                push[8..].copy_from_slice(&out_addr.to_le_bytes());
                g.device.cmd_push_constants(cb, layout_bda, vk::ShaderStageFlags::COMPUTE, 0, &push);
                g.device.cmd_dispatch(cb, 1, 1, 1);
                bar(cb, with_bar);
            }
        }));
    }

    // SAFETY: every submission using these objects has been waited for.
    unsafe {
        for (p, l) in [
            (pipe_dyn, layout_dyn),
            (pipe_push, layout_push),
            (pipe_pc, layout_pc),
            (pipe_db, layout_db),
            (pipe_bda, layout_bda),
        ] {
            g.device.destroy_pipeline(p, None);
            g.device.destroy_pipeline_layout(l, None);
        }
        g.device.destroy_descriptor_pool(dp, None);
        g.device.destroy_descriptor_pool(pc_dp, None);
        for d in [dyn_dsl, push_dsl, pc_dsl, db_dsl] {
            g.device.destroy_descriptor_set_layout(d, None);
        }
        g.device.destroy_query_pool(pool, None);
        for (b, m) in [(params, params_mem), (out, out_mem), (db_buf, db_mem)] {
            g.device.destroy_buffer(b, None);
            g.device.free_memory(m, None);
        }
    }
    say("G35", "PASS", &format!("N={N} stride={stride} db_stride={db_stride} empty={:.1} us", empty_gpu / 1000.0));
}

/// The gate's GLSL kernels compile cleanly without a device.
#[test]
fn g35_kernels_compile() {
    for src in [kernel_ssbo().to_owned(), kernel_push_const(16), kernel_bda().to_owned()] {
        if let Some(words) = glsl(&src, "comp") {
            assert_eq!(words[0], 0x0723_0203);
        }
    }
}
