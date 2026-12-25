//! G27: what a **shared counter** in system memory costs a kernel at the sizes the title uses.
//!
//! w276: the kernels that got slower between w47 and w220 and stayed so (`CS_Primary_RegisterAllocationRequests` 21 -> 640 us,
//! `CS_MaterialTilesInitial` 191 -> 590, `CS_UpdateDecalArgs` 8 -> 97) end each workgroup with one `buffer_atomic_add` on a
//! counter of 4..88 bytes that stays in system memory because its 64 KiB page also holds indirect arguments. G25 timed 256
//! groups only. Here one lane of each of 2,560 / 14,400 / 57,600 groups of 64 adds, in system and in video memory:
//!
//! - `none`: no memory access (what launching the groups costs);
//! - `add`: result unused; `add ret`: the result picks a slot of a video-memory buffer (an append);
//! - `add 8`: eight counters 4 bytes apart; `add 8 lines`: eight counters 256 bytes apart;
//! - `load`: the counter is only read.
//!
//! `scripts/gpu env VICTORY_GATES=G27 cargo nextest run -p victory-vulkan g27_ --no-capture`

use ash::vk;

use super::g13_dispatch_cost::timed;
use super::{Gate, glsl, say};

const GROUPS: [u32; 3] = [2_560, 14_400, 57_600];
/// Both buffers: the counters use the first 2 KiB, the appends one dword a group.
const SIZE: u64 = 57_600 * 4 + 4096;

fn kernel(body: &str) -> String {
    format!(
        "#version 460\n#extension GL_EXT_buffer_reference : require\n#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n\
         layout(local_size_x = 64) in;\n\
         layout(buffer_reference, std430, buffer_reference_align = 4) buffer Words {{ uint w[]; }};\n\
         layout(push_constant) uniform P {{ Words counters; Words list; }} p;\n\
         void main() {{ uint g = gl_WorkGroupID.x; if (gl_LocalInvocationIndex != 0u) return; {body} }}\n"
    )
}

#[test]
fn g27_counter_prices() {
    let Some(g) = Gate::open("G27", &[]) else { return };
    let bodies = [
        ("none", "if (g == 0xffffffffu) p.list.w[0] = 1u;"),
        ("add", "atomicAdd(p.counters.w[0], 1u);"),
        ("add ret", "uint s = atomicAdd(p.counters.w[0], 1u); p.list.w[s % 57600u] = g;"),
        ("add 8", "atomicAdd(p.counters.w[g & 7u], 1u);"),
        ("add 8 lines", "atomicAdd(p.counters.w[(g & 7u) * 64u], 1u);"),
        ("load", "if (p.counters.w[g & 7u] == 0xffffffffu) p.list.w[0] = g;"),
    ];
    let Some(first) = glsl(&kernel(bodies[0].1), "comp") else { return say("G27", "SKIP", "no glslangValidator") };
    // SAFETY: a plain properties query on the gate's adapter.
    let period = f64::from(unsafe { g.instance.get_physical_device_properties(g.physical) }.limits.timestamp_period);
    let mut kernels = vec![(bodies[0].0, g.compute(&first, 16, &[], None))];
    kernels.extend(bodies[1..].iter().map(|(name, body)| (*name, g.compute(&glsl(&kernel(body), "comp").expect("the kernel compiles"), 16, &[], None))));
    let system = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED;
    let video = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let zeroed = |want| {
        let (buffer, memory) = g.buffer_with_memory(SIZE, usage, want);
        // SAFETY: a fresh host-visible allocation of `SIZE` bytes; it stays mapped until it is freed.
        let at = unsafe {
            let at = g.device.map_memory(memory, 0, SIZE, vk::MemoryMapFlags::empty()).expect("map").cast::<u32>();
            at.cast::<u8>().write_bytes(0, SIZE as usize);
            at
        };
        (buffer, memory, at)
    };
    let (host, card, list) = (zeroed(system), zeroed(video), zeroed(video));
    let barrier = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
    let none = timed(&g, period, &|_| {});
    let mut wrong = 0;
    for (name, (pipe, layout)) in &kernels {
        for groups in GROUPS {
            let mut us = [0.0f64; 2];
            for (slot, counters) in [&host, &card].into_iter().enumerate() {
                let mut push = [0u8; 16];
                push[..8].copy_from_slice(&g.address(counters.0).to_ne_bytes());
                push[8..].copy_from_slice(&g.address(list.0).to_ne_bytes());
                let sum = || (0..512usize).map(|i| unsafe { counters.2.add(i).read_volatile() }).fold(0u32, u32::wrapping_add);
                let before = sum();
                let runs = std::cell::Cell::new(0u32);
                let ns = timed(&g, period, &|cb| {
                    runs.set(runs.get() + 1);
                    // SAFETY: a live command buffer; the kernel touches the first 2 KiB of the counters and 57,600 dwords of the list.
                    unsafe {
                        g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, *pipe);
                        g.device.cmd_push_constants(cb, *layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                        g.device.cmd_dispatch(cb, groups, 1, 1);
                        let s = vk::PipelineStageFlags::COMPUTE_SHADER;
                        g.device.cmd_pipeline_barrier(cb, s, s, vk::DependencyFlags::empty(), &barrier, &[], &[]);
                    }
                });
                us[slot] = (ns - none) / 1000.0;
                // Every add must have landed: a whole number of dispatches' worth, at least one.
                let landed = sum().wrapping_sub(before);
                if name.starts_with("add") && (landed == 0 || landed % groups != 0) {
                    wrong += 1;
                    say("G27", "INFO", &format!("{name} {groups}: {landed} adds landed in {} recordings", runs.get()));
                }
            }
            say("G27", "INFO", &format!("{name:<12} {groups:>6} groups   system {:8.1} us   video {:8.1} us   ({:.1} ns a group more)", us[0], us[1], (us[0] - us[1]) * 1000.0 / f64::from(groups)));
        }
    }
    // SAFETY: every submission using them was waited for.
    unsafe {
        for (buffer, memory, _) in [host, card, list] {
            g.device.destroy_buffer(buffer, None);
            g.device.free_memory(memory, None);
        }
        for (_, (pipe, layout)) in kernels {
            g.device.destroy_pipeline(pipe, None);
            g.device.destroy_pipeline_layout(layout, None);
        }
    }
    say("G27", if wrong == 0 { "PASS" } else { "FAIL" }, &format!("{wrong} cases with adds missing"));
}
