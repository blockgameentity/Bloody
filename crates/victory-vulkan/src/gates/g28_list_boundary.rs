//! G28: what a **command buffer boundary** and a **submission boundary** cost the GPU.
//!
//! w299: the GPU idles 9 us between two command buffers of one submission, 130 times a frame (every title list has its
//! own), and 18 us between submissions that were queued long before. Both figures come from runs with a mark at each
//! list's ends. Here the same 96 small dispatches, each followed by a compute barrier, are sent as
//!
//! - `1 cb`: one command buffer; `96 cbs`: a command buffer each, one submission; `96 submits`: a submission each;
//! - `marks`: the same with an `ALL_COMMANDS` timestamp at the ends of each part, as `VICTORY_GPU_TIMESTAMPS=submit` puts.
//! - `clear`: marks, and each part first clears a pool of 8,192 queries on the GPU, as every command buffer of a run did until 2026-12-25.
//!
//! The time is from a mark in a first command buffer to one in a last.
//!
//! `scripts/gpu env VICTORY_GATES=G28 cargo nextest run -p victory-vulkan g28_ --no-capture`

use ash::vk;

use super::{Gate, glsl, say};

const PARTS: usize = 96;
const KERNEL: &str = "#version 460\n#extension GL_EXT_buffer_reference : require\nlayout(local_size_x = 64) in;\n\
    layout(buffer_reference, std430) buffer Words { uint w[]; };\nlayout(push_constant) uniform P { Words p; };\n\
    void main() { p.w[gl_GlobalInvocationID.x] += 1u; }\n";

#[derive(Clone, Copy, PartialEq)]
enum Split {
    One,
    Buffers,
    Submits,
}

#[derive(Clone, Copy, PartialEq)]
enum Marks {
    No,
    Ends,
    Clear,
}

#[test]
fn g28_list_boundary() {
    let Some(g) = Gate::open("G28", &[]) else { return };
    let Some(words) = glsl(KERNEL, "comp") else { return say("G28", "SKIP", "no glslangValidator") };
    let (pipe, layout) = g.compute(&words, 8, &[], None);
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let (buffer, memory) = g.buffer_with_memory(1 << 20, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let push = g.address(buffer).to_ne_bytes();
    let d = &g.device;
    // SAFETY: a plain properties query on the gate's adapter.
    let period = f64::from(unsafe { g.instance.get_physical_device_properties(g.physical) }.limits.timestamp_period);
    let queries = 2 * PARTS as u32 + 2;
    let all = vk::PipelineStageFlags::ALL_COMMANDS;
    let run = |split: Split, marks: Marks, groups: u32| -> f64 {
        // SAFETY: every object is made, used and destroyed here, after the fence says the GPU is done with it.
        unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None).expect("pool");
            let count = if split == Split::One { 3 } else { PARTS + 2 };
            let alloc = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(count as u32);
            let cbs = d.allocate_command_buffers(&alloc).expect("command buffers");
            let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(queries);
            let marks_pool = d.create_query_pool(&info, None).expect("queries");
            let big = d.create_query_pool(&info.query_count(8192), None).expect("queries");
            for &cb in &cbs {
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
            }
            d.cmd_reset_query_pool(cbs[0], marks_pool, 0, queries);
            d.cmd_write_timestamp(cbs[0], all, marks_pool, queries - 2);
            for part in 0..PARTS {
                let cb = if split == Split::One { cbs[1] } else { cbs[1 + part] };
                if marks == Marks::Clear {
                    d.cmd_reset_query_pool(cb, big, 0, 8192);
                }
                if marks != Marks::No {
                    d.cmd_write_timestamp(cb, all, marks_pool, 2 * part as u32);
                }
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(cb, groups, 1, 1);
                let s = vk::PipelineStageFlags::COMPUTE_SHADER;
                let access = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
                let b = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(access)];
                d.cmd_pipeline_barrier(cb, s, s, vk::DependencyFlags::empty(), &b, &[], &[]);
                if marks != Marks::No {
                    d.cmd_write_timestamp(cb, all, marks_pool, 2 * part as u32 + 1);
                }
            }
            d.cmd_write_timestamp(cbs[count - 1], all, marks_pool, queries - 1);
            for &cb in &cbs {
                d.end_command_buffer(cb).expect("end");
            }
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
            let one = |cb: usize| vk::SubmitInfo::default().command_buffers(&cbs[cb..=cb]);
            if split == Split::Submits {
                // One call with a batch each: the queue is never empty between them.
                let batches: Vec<_> = (0..count).map(one).collect();
                d.queue_submit(g.queue, &batches, fence).expect("submit");
            } else {
                d.queue_submit(g.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).expect("submit");
            }
            d.wait_for_fences(&[fence], true, 5_000_000_000).expect("the GPU finished");
            let mut t = [0u64; 2];
            d.get_query_pool_results(marks_pool, queries - 2, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).expect("times");
            d.destroy_fence(fence, None);
            d.destroy_query_pool(marks_pool, None);
            d.destroy_query_pool(big, None);
            d.destroy_command_pool(pool, None);
            t[1].saturating_sub(t[0]) as f64 * period / 1000.0
        }
    };
    let median = |split, marks, groups| {
        let mut us: Vec<f64> = (0..9).map(|_| run(split, marks, groups)).collect();
        us.sort_by(f64::total_cmp);
        us[4]
    };
    for groups in [1u32, 256, 4096] {
        let base = median(Split::One, Marks::No, groups);
        for (name, split, marks) in [
            ("1 cb", Split::One, Marks::No),
            ("1 cb, marks", Split::One, Marks::Ends),
            ("96 cbs", Split::Buffers, Marks::No),
            ("96 cbs, marks", Split::Buffers, Marks::Ends),
            ("96 cbs, clear", Split::Buffers, Marks::Clear),
            ("96 submits", Split::Submits, Marks::No),
            ("96 submits, marks", Split::Submits, Marks::Ends),
        ] {
            let us = median(split, marks, groups);
            say("G28", "INFO", &format!("{groups:>5} groups  {name:<18} {us:8.1} us  ({:+.2} us a part)", (us - base) / PARTS as f64));
        }
    }
    // SAFETY: every submission using them was waited for.
    unsafe {
        d.destroy_buffer(buffer, None);
        d.free_memory(memory, None);
        d.destroy_pipeline(pipe, None);
        d.destroy_pipeline_layout(layout, None);
    }
    say("G28", "PASS", "prices above");
}
