//! G16: what a barrier shape costs between dependent tiny dispatches, and what a timestamp mark costs.
//!
//! The recorded stream spends ~1,900 barriers a frame (`barrier_census`, `report.txt` `barriers`),
//! two thirds of them around the indirect-args clamp batches. GPU timestamps charge an interval to the
//! bound pipeline, so a drain hides inside some kernel's time. This times N dependent one-workgroup
//! dispatches (nothing is written, so only the sync is measured):
//!
//! - `none`: back-to-back, no barrier (the floor);
//! - `compute`: `COMPUTE -> COMPUTE` (what a scoped title barrier or `VICTORY_CLAMP_PRE=scoped` records);
//! - `all->compute`: `ALL_COMMANDS -> COMPUTE` memory write (the default clamp pre-drain);
//! - `all->all`: `ALL_COMMANDS -> ALL_COMMANDS` (a title legacy ResourceBarrier);
//! - `clamp link`: pre drain + clamp dispatch + `COMPUTE -> DRAW_INDIRECT` + indirect dispatch, the
//!   default shape of one clamped indirect dispatch, against the same link with a `COMPUTE -> COMPUTE` pre;
//! - `ts all` / `ts top` / `ts bottom`: a timestamp before every dispatch at `ALL_COMMANDS`
//!   (`VICTORY_GPU_TIMESTAMP_STAGE` unset), `TOP_OF_PIPE` and `BOTTOM_OF_PIPE`.
//!
//! `scripts/gpu env VICTORY_GATES=G16 cargo nextest run -p victory-vulkan g16_ --no-capture`
//! (verdict: the `GATE G16 ...` line; PASS = measured, the per-link microseconds are the result).

use ash::vk;

use super::g13_dispatch_cost::timed;
use super::{Gate, glsl, say};

const N: u32 = 2048;

const KERNEL: &str = "#version 450\nlayout(local_size_x = 64) in;\n\
    layout(push_constant) uniform P { uint salt; } p;\n\
    void main() { uint x = gl_LocalInvocationIndex ^ p.salt; for (int i = 0; i < 4; i++) x = x * 1664525u + 1013904223u; \
    if (x == 0xdeadbeefu && p.salt == 7u) { barrier(); } }\n";

#[test]
fn g16_barrier_shapes() {
    let Some(g) = Gate::open("G16", &[]) else { return };
    let Some(words) = glsl(KERNEL, "comp") else {
        return say("G16", "SKIP", "no glslangValidator");
    };
    // SAFETY: a plain properties query on the gate's adapter.
    let props = unsafe { g.instance.get_physical_device_properties(g.physical) };
    let period = f64::from(props.limits.timestamp_period);
    let (pipe, layout) = g.compute(&words, 4, &[], None);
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
    let mem = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
    let bar = |cb: vk::CommandBuffer, src: vk::PipelineStageFlags, dst: vk::PipelineStageFlags| {
        // SAFETY: a plain memory barrier in a live command buffer outside a render pass.
        unsafe {
            g.device.cmd_pipeline_barrier(cb, src, dst, vk::DependencyFlags::empty(), &[mem], &[], &[]);
        }
    };
    let go = |cb: vk::CommandBuffer, i: u32| {
        // SAFETY: a bound compute pipeline whose layout has a 4-byte compute push range.
        unsafe {
            g.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &i.to_ne_bytes());
            g.device.cmd_dispatch(cb, 1, 1, 1);
        }
    };
    let go_indirect = |cb: vk::CommandBuffer| {
        // SAFETY: `args` holds a valid (1,1,1) dispatch.
        unsafe { g.device.cmd_dispatch_indirect(cb, args, 0) };
    };
    let bind = |cb: vk::CommandBuffer| {
        // SAFETY: a compute pipeline made above, alive until the end of the test.
        unsafe { g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe) };
    };
    // A pool for the timestamp-mark runs: one slot per mark, reset inside the timed region.
    let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(N);
    // SAFETY: a query pool made and destroyed here, on a live device.
    let pool = unsafe { g.device.create_query_pool(&info, None) }.expect("a timestamp pool");
    let cs = vk::PipelineStageFlags::COMPUTE_SHADER;
    let all = vk::PipelineStageFlags::ALL_COMMANDS;
    let ind = vk::PipelineStageFlags::DRAW_INDIRECT;
    let chain = |between: &dyn Fn(vk::CommandBuffer)| {
        timed(&g, period, &|cb| {
            bind(cb);
            for i in 0..N {
                go(cb, i);
                between(cb);
            }
        })
    };
    let empty = timed(&g, period, &|_| {});
    let none = chain(&|_| {});
    let compute = chain(&|cb| bar(cb, cs, cs));
    let all_cs = chain(&|cb| bar(cb, all, cs));
    let all_all = chain(&|cb| bar(cb, all, all));
    let link = |pre_src: vk::PipelineStageFlags| {
        timed(&g, period, &|cb| {
            bind(cb);
            for i in 0..N {
                bar(cb, pre_src, cs);
                go(cb, i);
                bar(cb, cs, ind);
                go_indirect(cb);
            }
        })
    };
    let link_all = link(all);
    let link_cs = link(cs);
    let marks = |stage: vk::PipelineStageFlags| {
        timed(&g, period, &|cb| {
            bind(cb);
            // SAFETY: the pool has N slots; each is reset once, then written once.
            unsafe { g.device.cmd_reset_query_pool(cb, pool, 0, N) };
            for i in 0..N {
                // SAFETY: slot `i` of the pool, written once after its reset.
                unsafe { g.device.cmd_write_timestamp(cb, stage, pool, i) };
                go(cb, i);
            }
        })
    };
    let ts_all = marks(all);
    let ts_top = marks(vk::PipelineStageFlags::TOP_OF_PIPE);
    let ts_bottom = marks(vk::PipelineStageFlags::BOTTOM_OF_PIPE);
    // SAFETY: every submission using them was waited for.
    unsafe {
        g.device.destroy_query_pool(pool, None);
        g.device.destroy_pipeline(pipe, None);
        g.device.destroy_pipeline_layout(layout, None);
        g.device.destroy_buffer(args, None);
        g.device.free_memory(args_mem, None);
    }
    let per = |ns: f64| (ns - empty) / f64::from(N) / 1000.0;
    let name: Vec<u8> = props.device_name.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    say(
        "G16",
        "PASS",
        &format!(
            "{} N={N} us per dispatch: none {:.3}, compute->compute {:.3}, all->compute {:.3}, all->all {:.3}; \
             per clamp link (2 dispatches, 2 barriers): all-pre {:.3}, compute-pre {:.3} (drain saved per link {:.3}); \
             timestamp mark before each dispatch: ALL_COMMANDS {:.3}, TOP {:.3}, BOTTOM {:.3}",
            String::from_utf8_lossy(&name),
            per(none),
            per(compute),
            per(all_cs),
            per(all_all),
            per(link_all),
            per(link_cs),
            per(link_all) - per(link_cs),
            per(ts_all),
            per(ts_top),
            per(ts_bottom),
        ),
    );
}
