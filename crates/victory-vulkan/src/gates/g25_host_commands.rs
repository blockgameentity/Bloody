//! G25: what system memory costs the parts of a frame no other gate timed: the **arguments** of indirect commands
//! (the command processor reads them one command at a time) and small **shader writes**.
//!
//! In w276 83 % of the views that stayed in system memory shared a 64 KiB page with indirect arguments
//! (`vram_tiles_args`), a frame records about 3,500 indirect commands, and G21 had shown that shader *reads* of
//! system memory cost these kernels next to nothing. Every case runs with its buffer in cached system memory and in
//! video memory (`DEVICE_LOCAL | HOST_VISIBLE`), `N` commands or `GROUPS` workgroups between two timestamps:
//!
//! - `dispatch same / spread`: `vkCmdDispatchIndirect` of an empty kernel, one argument record for all or one each
//!   (256 bytes apart); `+barrier` puts a compute -> compute + indirect barrier between every pair;
//! - `dispatch zero`: arguments (0,0,0);
//! - `store`: every lane stores one dword of its own; `add`: an atomic add of its own dword; `add one`: all lanes add
//!   to one dword.
//!
//! `scripts/gpu env VICTORY_GATES=G25 cargo nextest run -p victory-vulkan g25_ --no-capture`

use ash::vk;

use super::g13_dispatch_cost::timed;
use super::{Gate, glsl, say};

const N: u32 = 2048;
const STRIDE: u64 = 256;
/// Workgroups of 64 lanes, one dword a lane: 64 KiB.
const GROUPS: u32 = 256;

const EMPTY: &str = "#version 450\nlayout(local_size_x = 64) in;\nvoid main() { }\n";

fn writer(body: &str) -> String {
    format!(
        "#version 460\n#extension GL_EXT_buffer_reference : require\n#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n\
         layout(local_size_x = 64) in;\n\
         layout(buffer_reference, std430, buffer_reference_align = 4) buffer Words {{ uint w[]; }};\n\
         layout(push_constant) uniform P {{ Words words; }} p;\n\
         void main() {{ uint i = gl_GlobalInvocationID.x; {body} }}\n"
    )
}

#[test]
fn g25_host_commands() {
    let Some(g) = Gate::open("G25", &[]) else { return };
    let bodies = [("store", "p.words.w[i] = i;"), ("add", "atomicAdd(p.words.w[i], i);"), ("add one", "atomicAdd(p.words.w[0], 1u);")];
    let Some(empty) = glsl(EMPTY, "comp") else { return say("G25", "SKIP", "no glslangValidator") };
    // SAFETY: a plain properties query on the gate's adapter.
    let period = f64::from(unsafe { g.instance.get_physical_device_properties(g.physical) }.limits.timestamp_period);
    let (nothing, nothing_layout) = g.compute(&empty, 0, &[], None);
    let writers: Vec<_> = bodies
        .iter()
        .map(|(name, body)| (*name, g.compute(&glsl(&writer(body), "comp").expect("the writer compiles"), 8, &[], None)))
        .collect();
    let places = [
        ("system", vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED),
        ("video", vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT),
    ];
    let barrier = [vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::INDIRECT_COMMAND_READ)];
    let bar = |cb: vk::CommandBuffer| {
        let to = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::DRAW_INDIRECT;
        // SAFETY: a plain memory barrier in a live command buffer outside a render pass.
        unsafe { g.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, to, vk::DependencyFlags::empty(), &barrier, &[], &[]) };
    };
    let none = timed(&g, period, &|_| {});
    let mut table: Vec<(String, Vec<f64>)> = Vec::new();
    let mut row = |name: &str, us: f64| match table.iter_mut().find(|r| r.0 == name) {
        Some(r) => r.1.push(us),
        None => table.push((name.into(), vec![us])),
    };
    for (_, want) in places {
        let usage = vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let size = (u64::from(N) + 1) * STRIDE;
        let (buffer, memory) = g.buffer_with_memory(size, usage, want);
        // SAFETY: a fresh host-visible allocation of `size` bytes, unmapped after the writes: record `i` is (1,1,1), the last one (0,0,0).
        unsafe {
            let p = g.device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()).expect("map").cast::<u8>();
            p.write_bytes(0, size as usize);
            for i in 0..u64::from(N) {
                p.add((i * STRIDE) as usize).cast::<u32>().copy_from_nonoverlapping([1u32, 1, 1].as_ptr(), 3);
            }
            g.device.unmap_memory(memory);
        }
        let run = |at: &dyn Fn(u64) -> u64, barred: bool| {
            let ns = timed(&g, period, &|cb| {
                // SAFETY: a pipeline made above; every offset names one of the records written above.
                unsafe { g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, nothing) };
                for i in 0..u64::from(N) {
                    // SAFETY: as above.
                    unsafe { g.device.cmd_dispatch_indirect(cb, buffer, at(i) * STRIDE) };
                    if barred {
                        bar(cb);
                    }
                }
            });
            (ns - none) / f64::from(N) / 1000.0
        };
        row("dispatch same", run(&|_| 0, false));
        row("dispatch spread", run(&|i| i, false));
        row("dispatch zero", run(&|_| u64::from(N), false));
        row("dispatch same +barrier", run(&|_| 0, true));
        row("dispatch spread +barrier", run(&|i| i, true));
        row("dispatch zero +barrier", run(&|_| u64::from(N), true));
        for (name, (pipe, layout)) in &writers {
            let address = g.address(buffer);
            let ns = timed(&g, period, &|cb| {
                // SAFETY: the kernel writes GROUPS * 64 dwords from `address`, inside the buffer (512 KiB).
                unsafe {
                    g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, *pipe);
                    g.device.cmd_push_constants(cb, *layout, vk::ShaderStageFlags::COMPUTE, 0, &address.to_ne_bytes());
                    g.device.cmd_dispatch(cb, GROUPS, 1, 1);
                }
                bar(cb);
            });
            row(&format!("{name}, 64 KiB"), (ns - none) / 1000.0);
        }
        // SAFETY: every submission using them was waited for.
        unsafe {
            g.device.destroy_buffer(buffer, None);
            g.device.free_memory(memory, None);
        }
    }
    for (name, us) in &table {
        say("G25", "INFO", &format!("{name:<26} {} {:8.3} us   {} {:8.3} us", places[0].0, us[0], places[1].0, us[1]));
    }
    // SAFETY: as above.
    unsafe {
        for (pipe, layout) in writers.iter().map(|w| w.1).chain([(nothing, nothing_layout)]) {
            g.device.destroy_pipeline(pipe, None);
            g.device.destroy_pipeline_layout(layout, None);
        }
    }
    say("G25", "PASS", &format!("N={N} commands, {GROUPS} groups: measured"));
}
