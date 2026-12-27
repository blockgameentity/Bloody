//! G38: may a range move from host memory (H) into video memory (V) by a copy that is only *ordered* on the graphics queue,
//! with no wait for the GPU to run dry? Three submissions go out back to back: job A writes H, the copy H -> V stands
//! between two barriers, job B reads and writes V. Every job fetches the address it writes from a 64-byte cell in host memory
//! when it *runs*, as a title's shader fetches a record of the resource heap.
//!
//! - `order`: the cells of A name H for good. Wrong words must be 0: the queue order and the barriers carry A's writes into
//!   the copy and the copy into B. This is the part of the design Vulkan promises.
//! - `restamp`: as soon as the copy is issued the CPU writes V into A's cells, as publishing a shadow writes the live heap
//!   records (`list/stamp_cas.rs`). A group of A that fetches its cell after that writes V *before* the copy, and the copy puts
//!   the old bytes of H over it: `lost` counts such writes. One is enough to refute the design. None proves nothing.
//!
//! Also printed: the time of the copy on the GPU beside one CPU `memcpy` of the same bytes. Both addresses a cell can hold are
//! valid for the whole run, so no access can fault, and every loop is bounded.
//!
//! `scripts/gpu env VICTORY_GATES=G38 cargo nextest run -p victory-vulkan g38_ordered_copy --no-capture`

use std::time::Instant;

use ash::vk;

use super::{Gate, g6_import, glsl, host, say};

const BYTES: u64 = 32 << 20;
const WORDS: u32 = (BYTES / 4) as u32;
const LOCAL: u32 = 256;
const GROUPS: u32 = WORDS / LOCAL;
const CELL: u64 = 64;
const SEED: u32 = 0x5EED_0000;
/// What H holds before A ran: a word that still reads so behind the copy was lost.
const OLD: u32 = 0x0BAD_0BAD;
/// Turns of the loop before a group of A fetches its cell (some tens of ms for all groups on an RTX 4090, by arithmetic).
const SPIN: u32 = 20_000;

/// `zero` is 0; the compiler does not know it, so it can fetch no cell before the loop is done.
const JOB: &str = "#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 256) in;
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Words { uint w[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Cell { Words at; };
layout(push_constant) uniform P { uint64_t cells; uint spin; uint zero; uint seed; uint again; } p;
void main() {
  uint i = gl_GlobalInvocationID.x, x = i;
  for (uint n = 0u; n < p.spin; n++) { x = x * 1664525u + 1013904223u; x ^= x >> 13; }
  Words t = Cell(p.cells + uint64_t(gl_WorkGroupID.x) * 64ul + uint64_t(x & p.zero)).at;
  t.w[i] = p.again != 0u ? t.w[i] * 3u + 1u : p.seed ^ i;
}
";

/// What A leaves in word `i`, and what B makes of a word.
fn written(i: u32) -> u32 {
    SEED ^ i
}
fn again(word: u32) -> u32 {
    word.wrapping_mul(3).wrapping_add(1)
}

/// `(lost, other)`: words that hold B's result over the *old* bytes (A's write never got there), and words that are wrong otherwise.
fn judge(words: &[u32]) -> (usize, usize) {
    let (mut lost, mut other) = (0, 0);
    for (i, &w) in words.iter().enumerate() {
        if w == again(OLD) {
            lost += 1;
        } else if w != again(written(i as u32)) {
            other += 1;
        }
    }
    (lost, other)
}

fn push(cells: u64, spin: u32, b: bool) -> [u8; 24] {
    let mut out = [0u8; 24];
    out[..8].copy_from_slice(&cells.to_le_bytes());
    for (k, v) in [spin, 0, SEED, u32::from(b)].into_iter().enumerate() {
        out[8 + k * 4..12 + k * 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

/// Points every cell from `at` on at `target`.
fn stamp(at: *mut u8, target: u64) {
    for group in 0..u64::from(GROUPS) {
        // SAFETY: the caller's mapping holds `GROUPS` cells of `CELL` bytes from `at` on, 8-aligned; the GPU may read them meanwhile.
        unsafe { at.add((group * CELL) as usize).cast::<u64>().write_volatile(target) };
    }
}

struct Round {
    lost: usize,
    other: usize,
    /// A was still running when everything was issued (and, for `restamp`, when its last cell was rewritten).
    in_flight: bool,
    copy_ms: f64,
}

#[test]
fn g38_ordered_copy() {
    let Some(g) = Gate::open("G38", &[vk::EXT_EXTERNAL_MEMORY_HOST_NAME]) else { return };
    let Some(spv) = glsl(JOB, "comp") else { return say("G38", "SKIP", "no glslangValidator") };
    let align = g6_import::limits(&g).0.max(4096);
    let raw = host::map_shared(host::memfd(BYTES + align), BYTES + align, None).expect("the host range");
    // SAFETY: `align` spare bytes were mapped, so the aligned start and `BYTES` after it lie inside.
    let h_ptr = unsafe { raw.add((raw as usize).next_multiple_of(align as usize) - raw as usize) };
    let h = g.import_host(h_ptr, BYTES).expect("import");
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST;
    let system = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED;
    let (v, v_mem) = g.buffer_with_memory(BYTES, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let (back, back_mem) = g.buffer_with_memory(BYTES, usage, system);
    let half = u64::from(GROUPS) * CELL;
    let (cells, cells_mem) = g.buffer_with_memory(2 * half, usage, system);
    let map = |m| {
        // SAFETY: a fresh host-visible allocation, mapped once and unmapped by its free.
        unsafe { g.device.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.expect("map").cast::<u8>()
    };
    let (back_ptr, cells_ptr) = (map(back_mem), map(cells_mem));
    let (pipe, layout) = g.compute(&spv, 24, &[], None);
    let (v_at, cells_at) = (g.address(v), g.address(cells));
    // SAFETY: the second half of the cells' buffer.
    stamp(unsafe { cells_ptr.add(half as usize) }, v_at);

    let round = |restamp: bool| {
        // SAFETY: the GPU is idle between rounds; `h_ptr` is `BYTES` writable bytes.
        unsafe { std::slice::from_raw_parts_mut(h_ptr.cast::<u32>(), WORDS as usize) }.fill(OLD);
        stamp(cells_ptr, h.address);
        issue(&g, (pipe, layout), cells_at, half, (h.buffer, v, back), || {
            if restamp {
                stamp(cells_ptr, v_at);
            }
        })
        .map(|(in_flight, copy_ms)| {
            // SAFETY: the submission that filled `back` was waited for.
            let (lost, other) = judge(unsafe { std::slice::from_raw_parts(back_ptr.cast::<u32>(), WORDS as usize) });
            Round { lost, other, in_flight, copy_ms }
        })
        .expect("the three submissions")
    };
    let line = |name: &str, r: &Round| {
        let (lost, other, run) = (r.lost, r.other, if r.in_flight { "running" } else { "DONE (tests nothing)" });
        say("G38", "INFO", &format!("{name:<8} lost {lost} of {WORDS}, otherwise wrong {other}; A was {run}; copy {:.2} ms", r.copy_ms));
    };
    let order: Vec<Round> = (0..4).map(|_| round(false)).collect();
    order.iter().for_each(|r| line("order", r));
    let restamp: Vec<Round> = (0..4).map(|_| round(true)).collect();
    restamp.iter().for_each(|r| line("restamp", r));
    let began = Instant::now();
    // SAFETY: two live ranges of `BYTES` bytes, the GPU idle.
    unsafe { std::ptr::copy_nonoverlapping(h_ptr, back_ptr, BYTES as usize) };
    let cpu_ms = began.elapsed().as_secs_f64() * 1e3;

    // SAFETY: every submission was waited for.
    unsafe {
        g.device.destroy_pipeline(pipe, None);
        g.device.destroy_pipeline_layout(layout, None);
        for (buffer, mem) in [(v, v_mem), (back, back_mem), (cells, cells_mem)] {
            g.device.destroy_buffer(buffer, None);
            g.device.free_memory(mem, None);
        }
    }
    g.drop_import(&h);
    let held = order.iter().all(|r| r.lost + r.other == 0);
    let tested = order.iter().any(|r| r.in_flight);
    let lost: usize = restamp.iter().map(|r| r.lost).sum();
    let verdict = if !held { "FAIL" } else if tested { "PASS" } else { "INCONCLUSIVE" };
    let design = if lost > 0 { "REFUTED without a drain: a restamped record loses writes" } else { "no loss seen, which proves nothing" };
    let copy_ms = order.iter().map(|r| r.copy_ms).fold(f64::MAX, f64::min);
    say("G38", verdict, &format!("queue order carries the bytes: {held}; restamp lost {lost} words: {design}; 32 MiB: GPU copy {copy_ms:.2} ms, one memcpy {cpu_ms:.2} ms"));
    assert!(held, "a copy ordered on one queue lost or changed bytes");
}

/// Issues A, the copy and B with no wait between them, runs `after_issue`, then waits. Answers whether A was still running
/// behind `after_issue`, and the copy's time.
fn issue(
    g: &Gate,
    (pipe, layout): (vk::Pipeline, vk::PipelineLayout),
    cells: u64,
    half: u64,
    (h, v, back): (vk::Buffer, vk::Buffer, vk::Buffer),
    after_issue: impl FnOnce(),
) -> Result<(bool, f64), vk::Result> {
    let d = &g.device;
    let all = vk::PipelineStageFlags::ALL_COMMANDS;
    let barrier = [vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
    let whole = [vk::BufferCopy::default().size(BYTES)];
    // SAFETY: objects made and destroyed here on a live device; the pushed addresses are the caller's cells, each naming H or V,
    // both `BYTES` long and alive until the wait below returned.
    unsafe {
        let period = f64::from(g.instance.get_physical_device_properties(g.physical).limits.timestamp_period);
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None)?;
        let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(3);
        let cbs = d.allocate_command_buffers(&info)?;
        let queries = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None)?;
        let sync = |cb, to| d.cmd_pipeline_barrier(cb, all, all | to, vk::DependencyFlags::empty(), &barrier, &[], &[]);
        let job = |cb, words: [u8; 24]| {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &words);
            d.cmd_dispatch(cb, GROUPS, 1, 1);
        };
        let none = vk::PipelineStageFlags::empty();
        for (k, &cb) in cbs.iter().enumerate() {
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            match k {
                0 => job(cb, push(cells, SPIN, false)),
                1 => {
                    d.cmd_reset_query_pool(cb, queries, 0, 2);
                    sync(cb, none);
                    d.cmd_write_timestamp(cb, all, queries, 0);
                    d.cmd_copy_buffer(cb, h, v, &whole);
                    d.cmd_write_timestamp(cb, all, queries, 1);
                    sync(cb, none);
                }
                _ => {
                    job(cb, push(cells + half, 0, true));
                    sync(cb, none);
                    d.cmd_copy_buffer(cb, v, back, &whole);
                    let read = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
                    d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &read, &[], &[]);
                }
            }
            d.end_command_buffer(cb)?;
        }
        let fences = [d.create_fence(&vk::FenceCreateInfo::default(), None)?, d.create_fence(&vk::FenceCreateInfo::default(), None)?];
        for (cb, fence) in cbs.iter().zip([fences[0], vk::Fence::null(), fences[1]]) {
            d.queue_submit(g.queue, &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(cb))], fence)?;
        }
        after_issue();
        let in_flight = !d.get_fence_status(fences[0])?;
        d.wait_for_fences(&fences, true, 20_000_000_000)?;
        let mut t = [0u64; 2];
        d.get_query_pool_results(queries, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
        fences.iter().for_each(|&f| d.destroy_fence(f, None));
        d.destroy_query_pool(queries, None);
        d.destroy_command_pool(pool, None);
        Ok((in_flight, t[1].saturating_sub(t[0]) as f64 * period / 1e6))
    }
}

#[test]
fn g38_cpu_a_lost_write_is_told_from_a_wrong_one() {
    let mut words: Vec<u32> = (0..1024).map(|i| again(written(i))).collect();
    assert_eq!(judge(&words), (0, 0));
    words[7] = again(OLD);
    words[9] = written(9);
    assert_eq!(judge(&words), (1, 1));
    // No word of A looks like a lost one, or a loss would be miscounted.
    assert!((0..WORDS).all(|i| written(i) != OLD));
}

#[test]
fn g38_cpu_every_group_stays_inside_the_ranges() {
    assert!(GROUPS <= 65_535 && u64::from(GROUPS * LOCAL) * 4 == BYTES);
    assert!(JOB.contains(&format!("local_size_x = {LOCAL}")) && JOB.contains(&format!("* {CELL}ul")));
    let p = push(0x1122_3344_5566_7788, SPIN, true);
    assert_eq!(p[..8], 0x1122_3344_5566_7788u64.to_le_bytes());
    assert_eq!((p[8..12].to_vec(), p[12..16].to_vec(), p[20]), (SPIN.to_le_bytes().to_vec(), vec![0; 4], 1));
}

#[test]
fn g38_cpu_shader_validates() {
    let Some(words) = glsl(JOB, "comp") else { return };
    let path = std::env::temp_dir().join(format!("victory-g38-{}.spv", std::process::id()));
    std::fs::write(&path, words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    if let Ok(out) = std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.4"]).arg(&path).output() {
        assert!(out.status.success(), "spirv-val: {}", String::from_utf8_lossy(&out.stderr));
    }
    let _ = std::fs::remove_file(path);
}
