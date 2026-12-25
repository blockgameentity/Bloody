//! G29: what it costs a kernel that its **constants** are in system memory.
//!
//! w304: nearly every full-screen compute kernel of a frame reads the same few buffers of 3 to 8 KiB (`0x734c42eb00+3072`,
//! `0x734da93000+4100`, ...) from system memory: the CPU writes them every frame, so their pages never become VRAM tiles.
//! Here the same kernels read a 6 KiB buffer, then a 2 MiB one, in system and in video memory:
//!
//! - `flat 8`: eight loads that do not depend on each other; `chain 4`, `chain 16`: each load's result is the next's index;
//! - `loop 64`: 64 dependent loads with 8 multiply-adds between them, as a light loop has;
//! - `spread`: four dependent loads spread over the 2 MiB buffer, other ones in each lane, as instance reads are.
//!
//! `scripts/gpu env VICTORY_GATES=G29 cargo nextest run -p victory-vulkan g29_ --no-capture`

use ash::vk;

use super::g13_dispatch_cost::timed;
use super::{Gate, glsl, say};

const GROUPS: [u32; 5] = [1, 64, 2_560, 14_400, 57_600];
const SMALL: u32 = 6144 / 4;
const LARGE: u32 = (2 << 20) / 4;
const OUT: u64 = 57_600 * 4;

fn kernel(body: &str) -> String {
    format!(
        "#version 460\n#extension GL_EXT_buffer_reference : require\n#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n\
         layout(local_size_x = 64) in;\n\
         layout(buffer_reference, std430, buffer_reference_align = 4) buffer Words {{ uint w[]; }};\n\
         layout(push_constant) uniform P {{ Words c; Words list; }} p;\n\
         void main() {{ uint g = gl_WorkGroupID.x; uint t = gl_GlobalInvocationID.x; uint i = g % {SMALL}u; uint s = 0u; float f = float(t);\n{body}\n\
         if (s == 0xffffffffu || f == 0.5) p.list.w[g] = s; }}\n"
    )
}

/// `w[i]` is an index into the same `len` words: a chain never leaves them.
fn next(i: u32, len: u32) -> u32 {
    (i.wrapping_mul(2_654_435_761) >> 7) % len
}

#[test]
fn g29_constant_home() {
    let Some(g) = Gate::open("G29", &[]) else { return };
    let chain = |n: u32| format!("for (uint k = 0u; k < {n}u; k++) i = p.c.w[i]; s = i;");
    let bodies = [
        ("none", String::new(), SMALL),
        ("flat 8", "for (uint k = 0u; k < 8u; k++) s += p.c.w[(k * 97u + 5u)];".to_owned(), SMALL),
        ("chain 4", chain(4), SMALL),
        ("chain 16", chain(16), SMALL),
        ("loop 64", "for (uint k = 0u; k < 64u; k++) { i = p.c.w[i]; for (uint m = 0u; m < 8u; m++) f = fma(f, 1.0001, float(i)); } s = i;".to_owned(), SMALL),
        ("spread", format!("i = (t * 40503u) % {LARGE}u; for (uint k = 0u; k < 4u; k++) i = p.c.w[i]; s = i;"), LARGE),
    ];
    if glsl(&kernel(""), "comp").is_none() {
        return say("G29", "SKIP", "no glslangValidator");
    }
    // SAFETY: a plain properties query on the gate's adapter.
    let period = f64::from(unsafe { g.instance.get_physical_device_properties(g.physical) }.limits.timestamp_period);
    let system = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED;
    let video = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let filled = |want, len: u32| {
        let size = u64::from(len) * 4;
        let (buffer, memory) = g.buffer_with_memory(size.max(OUT), usage, want);
        // SAFETY: a fresh host-visible allocation of at least `size` bytes, unmapped when it is freed.
        unsafe {
            let at = g.device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()).expect("map").cast::<u32>();
            for i in 0..len {
                at.add(i as usize).write(next(i, len));
            }
        }
        (buffer, memory)
    };
    let list = filled(video, 1);
    let barrier = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
    let none = timed(&g, period, &|_| {});
    for (name, body, len) in &bodies {
        let (pipe, layout) = g.compute(&glsl(&kernel(body), "comp").expect("the kernel compiles"), 16, &[], None);
        let homes = [filled(system, *len), filled(video, *len)];
        for groups in GROUPS {
            let us = [0, 1].map(|h: usize| {
                let mut push = [0u8; 16];
                push[..8].copy_from_slice(&g.address(homes[h].0).to_ne_bytes());
                push[8..].copy_from_slice(&g.address(list.0).to_ne_bytes());
                let ns = timed(&g, period, &|cb| {
                    // SAFETY: a live command buffer; every index the kernel forms is inside its buffers.
                    unsafe {
                        g.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                        g.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                        g.device.cmd_dispatch(cb, groups, 1, 1);
                        let s = vk::PipelineStageFlags::COMPUTE_SHADER;
                        g.device.cmd_pipeline_barrier(cb, s, s, vk::DependencyFlags::empty(), &barrier, &[], &[]);
                    }
                });
                (ns - none) / 1000.0
            });
            say("G29", "INFO", &format!("{name:<9} {groups:>6} groups   system {:8.1} us   video {:8.1} us   ({:+.1} us)", us[0], us[1], us[0] - us[1]));
        }
        // SAFETY: every submission using them was waited for.
        unsafe {
            for (buffer, memory) in homes {
                g.device.destroy_buffer(buffer, None);
                g.device.free_memory(memory, None);
            }
            g.device.destroy_pipeline(pipe, None);
            g.device.destroy_pipeline_layout(layout, None);
        }
    }
    // SAFETY: as above.
    unsafe {
        g.device.destroy_buffer(list.0, None);
        g.device.free_memory(list.1, None);
    }
    say("G29", "PASS", "prices above");
}
