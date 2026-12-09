//! G8: the indirect group-count clamp shader on the real card.
//!
//! Runs `indirect_clamp::shader::SPIRV` over the edge records of the CPU
//! tests (written into ReBAR memory the way the stream's ring is), reads the
//! result back and compares every record with `clamp_record`, checks the
//! statistics words the shader adds with atomics in host-visible memory,
//! then feeds the clamped records to `vkCmdDispatchIndirect` of a counting
//! shader: a record of `3 4 5` must run exactly 60 groups and an over-limit
//! record (zeroed, never clamped) must run none. Only filtered records are
//! ever dispatched; an unfiltered garbage record is the very thing this
//! protects the card from.
//!
//! `VICTORY_GATES=G8 scripts/gpu env VICTORY_GATES=G8 cargo nextest run -p victory-vulkan g8_ --no-capture`
//! (verdict: the `GATE G8 ...` line).

use ash::vk;

use super::{Gate, glsl, say};
use crate::indirect_clamp::shader::{PUSH_BYTES, SPIRV};
use crate::indirect_clamp::tests::{DISPATCH, MESH, edge_records};
use crate::indirect_clamp::{Limits, Verdict, clamp_record, is_absurd};

const COUNTER: &str = r#"#version 450
#extension GL_EXT_buffer_reference : require
layout(local_size_x = 1) in;
layout(buffer_reference, std430) buffer W { uint w[]; };
layout(push_constant) uniform P { W counter; } p;
void main() { atomicAdd(p.counter.w[0], 1u); }
"#;

fn push(src: u64, dst: u64, stats: u64, n: u32, l: &Limits) -> Vec<u8> {
    crate::indirect_clamp::gpu::push_bytes(src, dst, 0, 0, stats, n, l).to_vec()
}

#[test]
fn g8_clamp_shader_on_the_card() {
    let Some(g) = Gate::open("G8", &[]) else {
        return;
    };
    let Some(counter_spv) = glsl(COUNTER, "comp") else {
        say("G8", "SKIP", "no glslangValidator");
        return;
    };
    let mut records = edge_records();
    let probe = records.len();
    records.push([3, 4, 5]);
    let n = records.len() as u32;
    let bytes = u64::from(n) * 12;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let (src, src_mem) = g.buffer_with_memory(bytes, usage, host);
    let (dst, dst_mem) = g.buffer_with_memory(bytes, usage, host);
    let (stats, stats_mem) = g.buffer_with_memory(128, usage, host);
    let (count, count_mem) = g.buffer_with_memory(64, usage, host);
    let map = |m: vk::DeviceMemory, len: u64| {
        // SAFETY: host-visible memory made above, mapped once for the gate.
        unsafe { g.device.map_memory(m, 0, len, vk::MemoryMapFlags::empty()) }
            .expect("map")
            .cast::<u32>()
    };
    let (sp, dp, tp, cp) = (map(src_mem, bytes), map(dst_mem, bytes), map(stats_mem, 128), map(count_mem, 64));
    // SAFETY: the mappings cover the buffers; nothing else uses them yet.
    unsafe {
        for (i, r) in records.iter().enumerate() {
            for (k, w) in r.iter().enumerate() {
                sp.add(i * 3 + k).write(*w);
                dp.add(i * 3 + k).write(0xAAAA_AAAA);
            }
        }
        for k in 0..32 {
            tp.add(k).write(0);
            cp.add(k).write(0);
        }
    }
    let (clamp, clamp_layout) = g.compute(SPIRV, PUSH_BYTES, &[], None);
    let (counter, counter_layout) = g.compute(&counter_spv, 8, &[], None);
    let (src_a, dst_a, stats_a, count_a) = (g.address(src), g.address(dst), g.address(stats), g.address(count));
    let take = g.submit_wait(|cb| {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let dev = &g.device;
        let barrier = |s: S, d: S, sa: A, da: A| {
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(s)
                .dst_stage_mask(d)
                .src_access_mask(sa)
                .dst_access_mask(da)];
            let dep = vk::DependencyInfo::default().memory_barriers(&b);
            // SAFETY: recording; the barrier struct outlives the call.
            unsafe { dev.cmd_pipeline_barrier2(cb, &dep) };
        };
        let p = push(src_a, dst_a, stats_a, n, &MESH);
        // SAFETY: recording; pipelines and layouts match the push blocks.
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, clamp);
            dev.cmd_push_constants(cb, clamp_layout, vk::ShaderStageFlags::COMPUTE, 0, &p);
            dev.cmd_dispatch(cb, n.div_ceil(64), 1, 1);
        }
        barrier(S::COMPUTE_SHADER, S::DRAW_INDIRECT, A::SHADER_STORAGE_WRITE, A::INDIRECT_COMMAND_READ);
        // SAFETY: as above; the indirect record at `probe` was clamped by the pass.
        unsafe {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, counter);
            dev.cmd_push_constants(cb, counter_layout, vk::ShaderStageFlags::COMPUTE, 0, &count_a.to_le_bytes());
            dev.cmd_dispatch_indirect(cb, dst, probe as u64 * 12);
            // Record 3 is `[65536, 1, 1]`: over the limit, so zeroed, so no groups.
            dev.cmd_dispatch_indirect(cb, dst, 3 * 12);
        }
    });
    let took = match take {
        Ok(t) => t,
        Err(e) => {
            say("G8", "FAIL", &format!("submit: {e}"));
            panic!("G8 submit failed: {e}");
        }
    };
    let mut bad = Vec::new();
    let (mut absurd, mut zeroed) = (0u32, 0u32);
    let mut first = None;
    for (i, rec) in records.iter().enumerate() {
        // SAFETY: the submission completed; coherent host memory.
        let got: [u32; 3] = std::array::from_fn(|k| unsafe { dp.add(i * 3 + k).read() });
        let (want, verdict) = clamp_record(*rec, &MESH);
        if verdict == Verdict::Zeroed {
            zeroed += 1;
            absurd += u32::from(is_absurd(*rec));
            first.get_or_insert([rec[0], rec[1], rec[2], i as u32]);
        }
        if got != want {
            bad.push((*rec, got, want));
        }
    }
    // SAFETY: as above.
    let (s0, s1, s3, groups) = unsafe { (tp.read(), tp.add(1).read(), tp.add(3).read(), cp.read()) };
    let sample0: [u32; 4] = std::array::from_fn(|k| unsafe { tp.add(4 + k).read() });
    let wrong = bad.len();
    let ok = bad.is_empty()
        && s0 == absurd
        && s1 == zeroed
        && s3 == zeroed
        && Some(sample0) == first
        && groups == 60;
    let _ = DISPATCH;
    say(
        "G8",
        if ok { "PASS" } else { "FAIL" },
        &format!(
            "{n} records in {took:?}: {wrong} wrong, absurd {s0} (want {absurd}), zeroed {s1} (want {zeroed}), samples {s3}, first {sample0:x?}, indirect groups run {groups} (want 60) {bad:?}"
        ),
    );
    assert!(ok, "G8 failed: {bad:?} stats ({s0},{s1},{s3}) groups {groups}");
}
