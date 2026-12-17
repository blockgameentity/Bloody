//! G13: measure launch and recording costs for several compute command streams.
//!
//! The title's world frame issues ~4,500 draws and ~3,600 dispatches (`c17`, frame 8,115), most of
//! them small and many separated by barriers. However fast each shader is made, the command
//! processor still has to launch every one of them, and a barrier makes the next launch wait for
//! the previous grid to drain. GPU timestamps bracket N dispatches of a one-workgroup
//! (64-thread) kernel that writes nothing. This does not measure graphics draws.
//!
//! - `shared push`: one push for the entire batch;
//! - `back-to-back`: a fresh push for each dispatch without a barrier;
//! - `indirect`: back-to-back `vkCmdDispatchIndirect` (the title's culling/mesh chains are indirect);
//! - `barrier`: a compute->compute memory barrier between every pair (the title's usual shape);
//! - `rebind`: a barrier plus a pipeline bind between every pair (a different program each time).
//!
//! `scripts/gpu env VICTORY_GATES=G13 cargo nextest run -p victory-vulkan g13_ --no-capture`
//! (verdict: the `GATE G13 ...` line; PASS = measured, the numbers are the result).

use ash::vk;

use super::{Gate, glsl, say};

const N: u32 = 4096;

/// A kernel that does a little arithmetic and writes nothing (so no memory traffic is timed).
const KERNEL: &str = "#version 450\nlayout(local_size_x = 64) in;\n\
    layout(push_constant) uniform P { uint salt; } p;\n\
    void main() { uint x = gl_LocalInvocationIndex ^ p.salt; for (int i = 0; i < 4; i++) x = x * 1664525u + 1013904223u; \
    if (x == 0xdeadbeefu && p.salt == 7u) { barrier(); } }\n";

/// GPU nanoseconds for `record` between two timestamps (the median of 5 submissions).
pub(super) fn timed(g: &Gate, period_ns: f64, record: &dyn Fn(vk::CommandBuffer)) -> f64 {
    let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2);
    // SAFETY: a query pool made and destroyed here, on a live device.
    let pool = unsafe { g.device.create_query_pool(&info, None) }.expect("a timestamp pool");
    let mut runs = Vec::new();
    for _ in 0..5 {
        g.submit_wait(|cb| {
            // SAFETY: recording into the live command buffer `submit_wait` gives us.
            unsafe {
                g.device.cmd_reset_query_pool(cb, pool, 0, 2);
                g.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
                record(cb);
                g.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1);
            }
        })
        .expect("the timed submission");
        let mut t = [0u64; 2];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        // SAFETY: both queries were written by the finished submission above.
        unsafe { g.device.get_query_pool_results(pool, 0, &mut t, flags) }.expect("timestamps");
        runs.push(t[1].saturating_sub(t[0]) as f64 * period_ns);
    }
    // SAFETY: the pool is idle (every submission was waited for).
    unsafe { g.device.destroy_query_pool(pool, None) };
    runs.sort_by(f64::total_cmp);
    runs[2]
}

#[test]
fn g13_dispatch_cost() {
    let Some(g) = Gate::open("G13", &[]) else { return };
    let Some(words) = glsl(KERNEL, "comp") else {
        return say("G13", "SKIP", "no glslangValidator");
    };
    // SAFETY: a plain properties query on the gate's adapter.
    let props = unsafe { g.instance.get_physical_device_properties(g.physical) };
    let period = f64::from(props.limits.timestamp_period);
    let (a, layout) = g.compute(&words, 4, &[], None);
    let (b, layout_b) = g.compute(&words, 4, &[], None);
    // Indirect arguments (1,1,1) in host-visible memory, as the title's indirect commands read them.
    let (args, args_mem) = g.buffer_with_memory(
        16,
        vk::BufferUsageFlags::INDIRECT_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    );
    // SAFETY: a fresh host-visible allocation of at least 16 bytes, unmapped after the write.
    unsafe {
        let p = g.device.map_memory(args_mem, 0, 16, vk::MemoryMapFlags::empty()).expect("map");
        p.cast::<u32>().copy_from_nonoverlapping([1u32, 1, 1, 0].as_ptr(), 4);
        g.device.unmap_memory(args_mem);
    }
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
    let push = |cb: vk::CommandBuffer, i: u32| {
        // SAFETY: the layout has a 4-byte compute push range.
        unsafe { g.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &i.to_ne_bytes()) };
    };
    let bar = |cb: vk::CommandBuffer| {
        // SAFETY: a plain memory barrier in a live command buffer outside a render pass.
        unsafe {
            g.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
    };
    let bind = |cb: vk::CommandBuffer, p: vk::Pipeline| {
        // SAFETY: a compute pipeline made above, alive until the end of the test.
        unsafe { g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p) };
    };
    let go = |cb: vk::CommandBuffer| {
        // SAFETY: a bound compute pipeline with its push constants set.
        unsafe { g.device.cmd_dispatch(cb, 1, 1, 1) };
    };
    let go_indirect = |cb: vk::CommandBuffer| {
        // SAFETY: `args` holds a valid (1,1,1) dispatch.
        unsafe { g.device.cmd_dispatch_indirect(cb, args, 0) };
    };
    // CPU time of recording alone (the driver's share of a frame however thin the emulator is):
    // N x (bind + push + dispatch + barrier) into one command buffer, best of 5.
    let record_ns = {
        let mut best = f64::MAX;
        for _ in 0..5 {
            g.submit_wait(|cb| {
                let t = std::time::Instant::now();
                for i in 0..N {
                    bind(cb, if i % 2 == 0 { a } else { b });
                    push(cb, i);
                    go(cb);
                    bar(cb);
                }
                best = best.min(t.elapsed().as_nanos() as f64);
            })
            .expect("the recording submission");
        }
        best / f64::from(N)
    };
    // Isolate the per-dispatch cost of changing push constants.
    let record_direct = |shared: bool| {
        let mut best = f64::MAX;
        for _ in 0..5 {
            g.submit_wait(|cb| {
                let t = std::time::Instant::now();
                bind(cb, a);
                for i in 0..N {
                    if !shared || i == 0 {
                        push(cb, i);
                    }
                    go(cb);
                }
                best = best.min(t.elapsed().as_nanos() as f64);
            })
            .expect("the recording submission");
        }
        best / f64::from(N)
    };
    let record_min_ns = record_direct(false);
    let record_shared_ns = record_direct(true);
    let empty = timed(&g, period, &|_| {});
    let shared = timed(&g, period, &|cb| {
        bind(cb, a);
        push(cb, 0);
        for _ in 0..N {
            go(cb);
        }
    });
    let back = timed(&g, period, &|cb| {
        bind(cb, a);
        for i in 0..N {
            push(cb, i);
            go(cb);
        }
    });
    let indirect = timed(&g, period, &|cb| {
        bind(cb, a);
        for i in 0..N {
            push(cb, i);
            go_indirect(cb);
        }
    });
    let barred = timed(&g, period, &|cb| {
        bind(cb, a);
        for i in 0..N {
            push(cb, i);
            go(cb);
            bar(cb);
        }
    });
    let rebound = timed(&g, period, &|cb| {
        for i in 0..N {
            bind(cb, if i % 2 == 0 { a } else { b });
            push(cb, i);
            go(cb);
            bar(cb);
        }
    });
    // SAFETY: every submission using them was waited for.
    unsafe {
        g.device.destroy_pipeline(a, None);
        g.device.destroy_pipeline(b, None);
        g.device.destroy_pipeline_layout(layout, None);
        g.device.destroy_pipeline_layout(layout_b, None);
        g.device.destroy_buffer(args, None);
        g.device.free_memory(args_mem, None);
    }
    let per = |ns: f64| (ns - empty) / f64::from(N) / 1000.0;
    let name: Vec<u8> = props.device_name.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    say(
        "G13",
        "PASS",
        &format!(
            "{} N={N}: per dispatch back-to-back {:.3} us, indirect back-to-back {:.3} us, \
             with a barrier {:.3} us, barrier+rebind {:.3} us (empty submission {:.1} us); CPU recording push+dispatch {:.0} ns, bind+push+dispatch+barrier {:.0} ns per dispatch; shared push GPU {:.3} us, CPU {:.0} ns",
            String::from_utf8_lossy(&name),
            per(back),
            per(indirect),
            per(barred),
            per(rebound),
            empty / 1000.0,
            record_min_ns,
            record_ns,
            per(shared),
            record_shared_ns,
        ),
    );
}
