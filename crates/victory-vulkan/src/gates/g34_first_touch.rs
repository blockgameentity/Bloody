//! G34: what the first read of a small dispatch's root table and constants costs, in system and in video memory.
//!
//! A title's dispatch gets a new table and new constants, side by side in system memory. G21 and G29 dispatched the same ones
//! again and again, so after the first their lines were cached. Here every dispatch of the `new` rows reads lines no
//! dispatch read before, and `same` reads one block over and over. Before each timed run a 256 MiB fill pushes what the
//! CPU's writes left in the GPU's cache out of it.
//!
//! - `table`: one record, then a store at the address it names; `table+const`: the record names constants, read next.
//!
//! `(new system - new video)` is what `VICTORY_TABLE_MIRROR=issue` can take off a dispatch.
//!
//! `scripts/gpu env VICTORY_GATES=G34 cargo nextest run -p victory-vulkan g34_ --no-capture`

use std::cell::Cell;

use ash::vk;

use super::{Gate, glsl, say};

/// Dispatches a run, runs a row (the first is thrown away), bytes a dispatch's block takes.
const N: u64 = 512;
const RUNS: u64 = 12;
const BLOCK: u64 = 256;
const FLUSH: u64 = 256 << 20;

fn kernel(constants: bool) -> String {
    let read = if constants { "uvec4 k = Row(r.at).v; s = k.x + k.y;" } else { "s = r.size;" };
    format!(
        "#version 460\n#extension GL_EXT_buffer_reference : require\n#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n\
         layout(local_size_x = 64) in;\n\
         layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Row {{ uvec4 v; }};\n\
         layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Record {{ uint64_t at; uint size; uint pad; }};\n\
         layout(buffer_reference, std430, buffer_reference_align = 4) buffer Out {{ uint w[]; }};\n\
         layout(push_constant) uniform P {{ Record r; Out o; }} p;\n\
         void main() {{ Record r = p.r; uint s; {read} p.o.w[gl_LocalInvocationIndex] = s; }}\n"
    )
}

#[test]
fn g34_first_touch() {
    let Some(g) = Gate::open("G34", &[]) else { return };
    let (Some(table), Some(both)) = (glsl(&kernel(false), "comp"), glsl(&kernel(true), "comp")) else {
        return say("G34", "SKIP", "no glslangValidator");
    };
    // SAFETY: a plain properties query on the gate's adapter.
    let period = f64::from(unsafe { g.instance.get_physical_device_properties(g.physical) }.limits.timestamp_period);
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::TRANSFER_DST;
    let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let homes = [
        ("system", coherent | vk::MemoryPropertyFlags::HOST_CACHED),
        ("video", coherent | vk::MemoryPropertyFlags::DEVICE_LOCAL),
    ];
    let (flush, flush_mem) = g.buffer_with_memory(FLUSH, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let (out, out_mem) = g.buffer_with_memory(4096, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2);
    // SAFETY: a query pool made and destroyed here, on a live device.
    let pool = unsafe { g.device.create_query_pool(&info, None) }.expect("a timestamp pool");
    let all = vk::PipelineStageFlags::ALL_COMMANDS;
    let memory = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
    let mut fresh = [[0.0f64; 2]; 2];
    for (k, (name, words)) in [("table", &table), ("table+const", &both)].into_iter().enumerate() {
        let (pipe, layout) = g.compute(words, 16, &[], None);
        for (h, (home, want)) in homes.into_iter().enumerate() {
            let bytes = N * RUNS * BLOCK;
            let (blocks, blocks_mem) = g.buffer_with_memory(bytes, usage, want);
            let base = g.address(blocks);
            // SAFETY: a fresh host-visible allocation of `bytes` bytes; each block is written inside it.
            unsafe {
                let at = g.device.map_memory(blocks_mem, 0, bytes, vk::MemoryMapFlags::empty()).expect("map").cast::<u8>();
                for i in 0..N * RUNS {
                    let block = at.add((i * BLOCK) as usize);
                    block.cast::<[u64; 2]>().write([base + i * BLOCK + 128, 32]);
                    block.add(128).cast::<[u32; 4]>().write([i as u32, 1, 2, 3]);
                }
                g.device.unmap_memory(blocks_mem);
            }
            let mut us = [0.0f64; 2];
            for (row, new) in [(0, true), (1, false)] {
                let run = Cell::new(0u64);
                let mut took = Vec::new();
                for _ in 0..RUNS {
                    g.submit_wait(|cb| {
                        // SAFETY: a live command buffer; every address pushed is a block or the output buffer above.
                        unsafe {
                            let d = &g.device;
                            let sync = || d.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &memory, &[], &[]);
                            d.cmd_reset_query_pool(cb, pool, 0, 2);
                            d.cmd_fill_buffer(cb, flush, 0, FLUSH, run.get() as u32);
                            sync();
                            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                            d.cmd_write_timestamp(cb, all, pool, 0);
                            for i in 0..N {
                                let block = if new { run.get() * N + i } else { 0 };
                                let mut push = [0u8; 16];
                                push[..8].copy_from_slice(&(base + block * BLOCK).to_le_bytes());
                                push[8..].copy_from_slice(&g.address(out).to_le_bytes());
                                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                                d.cmd_dispatch(cb, 1, 1, 1);
                                sync();
                            }
                            d.cmd_write_timestamp(cb, all, pool, 1);
                        }
                    })
                    .expect("the timed submission");
                    run.set(run.get() + 1);
                    let mut t = [0u64; 2];
                    // SAFETY: both queries were written by the finished submission above.
                    unsafe { g.device.get_query_pool_results(pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.expect("timestamps");
                    took.push(t[1].saturating_sub(t[0]) as f64 * period / 1000.0 / N as f64);
                }
                took.remove(0);
                took.sort_by(f64::total_cmp);
                us[row] = took[took.len() / 2];
            }
            fresh[k][h] = us[0];
            say("G34", "INFO", &format!("{name:<12} {home:<6}  new {:.2} us   same {:.2} us   first touch {:+.2} us", us[0], us[1], us[0] - us[1]));
            // SAFETY: every submission using them was waited for.
            unsafe {
                g.device.destroy_buffer(blocks, None);
                g.device.free_memory(blocks_mem, None);
            }
        }
        // SAFETY: as above.
        unsafe {
            g.device.destroy_pipeline(pipe, None);
            g.device.destroy_pipeline_layout(layout, None);
        }
    }
    // SAFETY: as above.
    unsafe {
        g.device.destroy_query_pool(pool, None);
        for (buffer, mem) in [(flush, flush_mem), (out, out_mem)] {
            g.device.destroy_buffer(buffer, None);
            g.device.free_memory(mem, None);
        }
    }
    let saved = |k: usize| fresh[k][0] - fresh[k][1];
    say("G34", "PASS", &format!("video memory takes {:.2} us off a new table, {:.2} us off a new table with constants", saved(0), saved(1)));
}

/// The kernels compile and are valid without a device.
#[test]
fn g34_kernels_compile() {
    for constants in [false, true] {
        if let Some(words) = glsl(&kernel(constants), "comp") {
            assert_eq!(words[0], 0x0723_0203);
        }
    }
}
