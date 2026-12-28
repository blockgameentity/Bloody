//! G1: a placed map of memory type 4 (ReBAR) at an address we reserved below
//! 2^40; CPU writes read by the GPU through a device address, GPU writes read
//! by the CPU; and the speeds of both CPU directions.

use ash::vk;

use super::host::{self, Ram};
use super::{Gate, glsl, pattern, say};

/// The transform both directions use: `dst[i] = src[i] * 3 + 1` over u64 words
/// at two device addresses.
pub(super) const TRANSFORM: &str = "#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 256) in;
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Words { uint64_t v[]; };
layout(push_constant) uniform P { Words src; Words dst; uint count; } pc;
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i < pc.count) pc.dst.v[i] = pc.src.v[i] * 3ul + 1ul;
}
";

/// The word the transform makes of `x`.
pub(super) fn transformed(x: u64) -> u64 {
    x.wrapping_mul(3).wrapping_add(1)
}

impl Gate {
    /// `vkMapMemory2` with `VkMemoryMapPlacedInfoEXT` over the whole of `memory`.
    pub fn map_placed(&self, memory: vk::DeviceMemory, at: *mut u8) -> Result<*mut u8, vk::Result> {
        let placed = vk::MemoryMapPlacedInfoEXT {
            p_placed_address: at.cast(),
            ..Default::default()
        };
        let mut info = vk::MemoryMapInfo::default()
            .flags(vk::MemoryMapFlags::PLACED_EXT)
            .memory(memory)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        info.p_next = std::ptr::from_ref(&placed).cast();
        // SAFETY: the memory is host visible and unmapped; the placed node is a
        // local that outlives the call; `at` is a reservation the caller owns.
        unsafe { self.device.map_memory2(&info) }.map(|p| p.cast())
    }

    /// `vkUnmapMemory2`, with `RESERVE_EXT` when `reserve`.
    pub fn unmap(&self, memory: vk::DeviceMemory, reserve: bool) -> Result<(), vk::Result> {
        let flags = if reserve {
            vk::MemoryUnmapFlags::RESERVE_EXT
        } else {
            vk::MemoryUnmapFlags::empty()
        };
        let info = vk::MemoryUnmapInfo::default().flags(flags).memory(memory);
        // SAFETY: the memory is mapped.
        unsafe { self.device.unmap_memory2(&info) }
    }

    /// Runs the transform over `words` u64 words from device address `src` to
    /// `dst`; the time the GPU took, with the submit and wait.
    pub fn run_transform(&self, src: u64, dst: u64, words: u32) -> std::time::Duration {
        let spv = glsl(TRANSFORM, "comp").expect("glslangValidator on PATH");
        let (pipeline, layout) = self.compute(&spv, 24, &[], None);
        let mut push = [0_u8; 24];
        push[0..8].copy_from_slice(&src.to_le_bytes());
        push[8..16].copy_from_slice(&dst.to_le_bytes());
        push[16..20].copy_from_slice(&words.to_le_bytes());
        let took = self
            .submit_wait(|cb| {
                // SAFETY: recording into a command buffer of this device.
                unsafe {
                    self.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                    self.device.cmd_push_constants(
                        cb,
                        layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &push,
                    );
                    self.device.cmd_dispatch(cb, words.div_ceil(256), 1, 1);
                }
            })
            .expect("the transform ran");
        // SAFETY: the submission finished.
        unsafe {
            self.device.destroy_pipeline(pipeline, None);
            self.device.destroy_pipeline_layout(layout, None);
        }
        took
    }
}

/// Checks `count` words at `dst` against the transform of `salt`'s pattern.
pub(super) fn check_transformed(dst: *const u64, count: usize, salt: u64) -> Result<(), String> {
    for i in 0..count {
        // SAFETY: the caller owns `count` readable words at `dst`.
        let got = unsafe { dst.add(i).read() };
        let want = transformed(pattern(i as u64, salt));
        if got != want {
            return Err(format!("word {i}: got {got:#x}, want {want:#x}"));
        }
    }
    Ok(())
}

#[test]
fn g1_placed_map_of_rebar_memory() {
    const SIZE: u64 = 256 << 20;
    const WORDS: usize = 2 << 20; // 16 MiB of u64
    const SRC: u64 = 0;
    const DST: u64 = 128 << 20;
    let Some(g) = Gate::open("G1", &[vk::EXT_MAP_MEMORY_PLACED_NAME]) else {
        return;
    };
    let mut features = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default();
    let mut query = vk::PhysicalDeviceFeatures2 {
        p_next: std::ptr::from_mut(&mut features).cast(),
        ..Default::default()
    };
    // SAFETY: locals outlive the call.
    unsafe {
        g.instance
            .get_physical_device_features2(g.physical, &mut query)
    };
    if features.memory_map_placed != vk::TRUE {
        say("G1", "SKIP", "memoryMapPlaced is false");
        return;
    }
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let want = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    let (buffer, memory) = g.buffer_with_memory(SIZE, usage, want);
    let base = g.address(buffer);
    let reserved = host::reserve_below_2_40(SIZE).expect("a free 256 MiB below 2^40");
    let mapped = g.map_placed(memory, reserved).expect("vkMapMemory2 placed");
    assert_eq!(
        mapped, reserved,
        "the driver mapped elsewhere than the placed address"
    );
    let line = host::maps_line(mapped as u64).unwrap_or_default();

    // CPU -> GPU: a pattern into the source region, the GPU transforms it into
    // the destination region, the CPU reads the result.
    let src = unsafe { mapped.add(SRC as usize) }.cast::<u64>();
    for i in 0..WORDS {
        // SAFETY: inside the 256 MiB mapping.
        unsafe { src.add(i).write(pattern(i as u64, 7)) };
    }
    let gpu = g.run_transform(base + SRC, base + DST, WORDS as u32);
    let dst = unsafe { mapped.add(DST as usize) }.cast::<u64>();
    let cpu_to_gpu = check_transformed(dst, WORDS, 7);

    // GPU -> CPU, the other way round: the GPU writes the source region from
    // the destination (another pass), the CPU sees the new words.
    let gpu2 = g.run_transform(base + DST, base + SRC, WORDS as u32);
    let again = (0..WORDS).try_for_each(|i| {
        // SAFETY: inside the mapping.
        let got = unsafe { src.add(i).read() };
        let want = transformed(transformed(pattern(i as u64, 7)));
        (got == want)
            .then_some(())
            .ok_or(format!("pass 2 word {i}: {got:#x} != {want:#x}"))
    });

    // Speeds: BAR writes and reads, then ordinary RAM for the comparison.
    let w_memcpy = host::write_gbps(mapped, SIZE as usize);
    let w_memset = host::fill_gbps(mapped, SIZE as usize);
    let r_memcpy = host::read_mbps(mapped, 8 << 20);
    let r_words = host::read_u64_mbps(mapped.cast(), 1 << 17); // 1 MiB of volatile 8-byte loads
    let ram = Ram::new(SIZE as usize);
    let rw_memcpy = host::write_gbps(ram.ptr, ram.len);
    let rw_memset = host::fill_gbps(ram.ptr, ram.len);
    let rr_memcpy = host::read_mbps(ram.ptr, 8 << 20);
    let rr_words = host::read_u64_mbps(ram.ptr.cast(), 1 << 17);

    let ok = cpu_to_gpu.is_ok() && again.is_ok();
    say(
        "G1",
        if ok { "PASS" } else { "FAIL" },
        &format!(
            "placed at {mapped:p} (<2^40: {}) [{}] gpu transform 16 MiB {:?} / {:?}; CPU->GPU {:?}, GPU->CPU {:?}; \
             BAR write memcpy {w_memcpy:.2} GB/s memset {w_memset:.2} GB/s, BAR read memcpy {r_memcpy:.0} MB/s \
             u64-loop {r_words:.0} MB/s; RAM write memcpy {rw_memcpy:.2} GB/s memset {rw_memset:.2} GB/s, \
             RAM read memcpy {rr_memcpy:.0} MB/s u64-loop {rr_words:.0} MB/s",
            (mapped as u64) < host::LIMIT_2_40,
            line.trim(),
            gpu,
            gpu2,
            cpu_to_gpu,
            again
        ),
    );
    // SAFETY: the buffer and memory were made here; the GPU is idle.
    unsafe {
        let _ = g.unmap(memory, false);
        g.device.destroy_buffer(buffer, None);
        g.device.free_memory(memory, None);
    }
    host::release(reserved, SIZE);
    assert!(ok, "G1: {cpu_to_gpu:?} {again:?}");
}
