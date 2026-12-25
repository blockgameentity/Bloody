//! G25, the barriers: what one `vkCmdPipelineBarrier` between two empty dispatches costs, by its scopes.
//!
//! The frame records about 1,100 of them (`docs/status/barriers-2026-12-25.md`). An empty kernel leaves nothing to wait
//! for, so the price is the drain, the cache work and the launch after it. `barrier` alone is without the dispatches.
//!
//! `scripts/gpu env VICTORY_GATES=G25 cargo nextest run -p victory-vulkan g25_ --no-capture`

use ash::vk::{self, AccessFlags as A, PipelineStageFlags as S};

use super::g13_dispatch_cost::timed;
use super::{Gate, glsl, say};

const N: u32 = 2048;

#[test]
fn g25_barrier_prices() {
    let Some(g) = Gate::open("G25", &[]) else { return };
    let Some(empty) = glsl("#version 450\nlayout(local_size_x = 64) in;\nvoid main() { }\n", "comp") else {
        return say("G25", "SKIP", "no glslangValidator");
    };
    // SAFETY: a plain properties query on the gate's adapter.
    let period = f64::from(unsafe { g.instance.get_physical_device_properties(g.physical) }.limits.timestamp_period);
    let (pipe, layout) = g.compute(&empty, 0, &[], None);
    let (rw, w) = (A::SHADER_READ | A::SHADER_WRITE, A::SHADER_WRITE);
    let c = S::COMPUTE_SHADER;
    let cases: &[(&str, S, A, S, A)] = &[
        ("compute -> compute, execution only", c, A::empty(), c, A::empty()),
        ("compute write -> compute read", c, w, c, A::SHADER_READ),
        ("compute write -> compute read|write", c, w, c, rw),
        ("compute write -> compute r|w + uniform", c, w, c, rw | A::UNIFORM_READ),
        ("compute read|write -> compute read|write", c, rw, c, rw),
        ("compute write -> indirect", c, w, S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ),
        ("compute write -> compute r|w + indirect", c, w, c | S::DRAW_INDIRECT, rw | A::INDIRECT_COMMAND_READ),
        ("compute, exec -> compute + indirect stage", c, w, c | S::DRAW_INDIRECT, rw),
        ("compute write -> fragment read", c, w, S::FRAGMENT_SHADER, A::SHADER_READ),
        ("compute write -> all graphics read", c, w, S::ALL_GRAPHICS, A::SHADER_READ),
        ("compute write -> vertex input", c, w, S::VERTEX_INPUT, A::INDEX_READ | A::VERTEX_ATTRIBUTE_READ),
        ("all graphics write -> compute r|w", S::ALL_GRAPHICS, w | A::COLOR_ATTACHMENT_WRITE, c, rw),
        ("compute write -> transfer", c, w, S::TRANSFER, A::TRANSFER_READ),
        ("compute write -> host", c, w, S::HOST, A::HOST_READ),
        ("all -> all memory", S::ALL_COMMANDS, A::MEMORY_WRITE, S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE),
    ];
    let none = timed(&g, period, &|_| {});
    let run = |dispatch: bool, case: Option<&(&str, S, A, S, A)>| {
        let ns = timed(&g, period, &|cb| {
            // SAFETY: a pipeline made above that touches no memory; plain memory barriers outside a render pass.
            unsafe {
                g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                for _ in 0..N {
                    if dispatch {
                        g.device.cmd_dispatch(cb, 1, 1, 1);
                    }
                    if let Some(&(_, from, src, to, dst)) = case {
                        let b = [vk::MemoryBarrier::default().src_access_mask(src).dst_access_mask(dst)];
                        g.device.cmd_pipeline_barrier(cb, from, to, vk::DependencyFlags::empty(), &b, &[], &[]);
                    }
                }
            }
        });
        (ns - none) / f64::from(N) / 1000.0
    };
    say("G25", "INFO", &format!("{:<44} {:.3} us", "dispatch alone", run(true, None)));
    for case in cases {
        say("G25", "INFO", &format!("{:<44} with a dispatch {:.3} us, barrier alone {:.3} us", case.0, run(true, Some(case)), run(false, Some(case))));
    }
    // SAFETY: every submission using them was waited for.
    unsafe {
        g.device.destroy_pipeline(pipe, None);
        g.device.destroy_pipeline_layout(layout, None);
    }
    say("G25", "PASS", &format!("N={N} barriers a case: measured"));
}

/// Does a timestamp written after a dispatch wait for it? `mark` is the time from before the dispatch to the mark after
/// it, `drain` from there to a mark behind a compute barrier. A `drain` as long as the kernel = the mark came early, and
/// whatever is recorded next is charged with this kernel's time.
#[test]
fn g25_mark_waits() {
    let Some(g) = Gate::open("G25", &[]) else { return };
    // The kernel must not be folded away: it stores through an address.
    let store = "#version 450\n#extension GL_EXT_buffer_reference : require\nlayout(local_size_x = 64) in;\n\
        layout(buffer_reference, std430) buffer B { uint v[]; };\nlayout(push_constant) uniform P { B b; } p;\n\
        void main() { uint x = gl_GlobalInvocationID.x | 1; for (uint i = 0; i < 20000; ++i) x = x * 1664525u + (x >> 7);\n\
        p.b.v[gl_GlobalInvocationID.x] = x; }\n";
    let Some(store) = glsl(store, "comp") else { return say("G25", "SKIP", "no glslangValidator") };
    let (pipe, layout) = g.compute(&store, 8, &[], None);
    let (buffer, memory) = g.buffer_with_memory(
        1 << 20,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    );
    let at = g.address(buffer);
    // SAFETY: a plain properties query on the gate's adapter.
    let period = f64::from(unsafe { g.instance.get_physical_device_properties(g.physical) }.limits.timestamp_period);
    let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(3);
    // SAFETY: a query pool made and destroyed here, on a live device.
    let pool = unsafe { g.device.create_query_pool(&info, None) }.expect("a timestamp pool");
    for (name, stage) in [("ALL_COMMANDS", S::ALL_COMMANDS), ("BOTTOM_OF_PIPE", S::BOTTOM_OF_PIPE), ("COMPUTE_SHADER", S::COMPUTE_SHADER)] {
        let mut t = [0u64; 3];
        for _ in 0..3 {
            g.submit_wait(|cb| {
                let b = [vk::MemoryBarrier::default().src_access_mask(A::SHADER_WRITE).dst_access_mask(A::SHADER_READ)];
                // SAFETY: recording into a live command buffer; the kernel writes inside the 1 MiB buffer above.
                unsafe {
                    g.device.cmd_reset_query_pool(cb, pool, 0, 3);
                    g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                    g.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &at.to_le_bytes());
                    g.device.cmd_write_timestamp(cb, stage, pool, 0);
                    g.device.cmd_dispatch(cb, 1024, 1, 1);
                    g.device.cmd_write_timestamp(cb, stage, pool, 1);
                    g.device.cmd_pipeline_barrier(cb, S::COMPUTE_SHADER, S::COMPUTE_SHADER, vk::DependencyFlags::empty(), &b, &[], &[]);
                    g.device.cmd_write_timestamp(cb, stage, pool, 2);
                }
            })
            .expect("the timed submission");
            // SAFETY: the queries were written by the finished submission above.
            unsafe { g.device.get_query_pool_results(pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }
                .expect("timestamps");
        }
        let us = |a: u64, b: u64| b.saturating_sub(a) as f64 * period / 1000.0;
        say("G25", "INFO", &format!("{name:<16} mark {:.1} us, drain {:.1} us", us(t[0], t[1]), us(t[1], t[2])));
    }
    // SAFETY: every submission using them was waited for.
    unsafe {
        g.device.destroy_query_pool(pool, None);
        g.device.destroy_buffer(buffer, None);
        g.device.free_memory(memory, None);
        g.device.destroy_pipeline(pipe, None);
        g.device.destroy_pipeline_layout(layout, None);
    }
    say("G25", "PASS", "measured");
}
