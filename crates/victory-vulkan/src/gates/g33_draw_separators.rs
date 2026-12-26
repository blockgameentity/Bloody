//! G33: which commands between two draws make the second wait for the first?
//!
//! A frame's depth-only mesh draws take ~28 us each and most overlap; the first one behind a pass open pays
//! its whole latency (the switch it is about: `stream_opt/pass_merge.rs`). Here [`N`] draws of one small triangle
//! each chase a chain of dependent loads, so a draw is latency and next to no work. They run back to back, then
//! with one separator between every two. `us/draw` near the lone draw's time = the separator drains.
//!
//! Every case pushes constants before every draw (as the recorder does), so that price is in all of them.
//! The descriptor buffer's offsets are not covered.
//!
//! `scripts/gpu env VICTORY_GATES=G33 cargo nextest run -p victory-vulkan g33_ --no-capture` (a few seconds)

use ash::vk::{self, AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};

use super::g13_dispatch_cost::timed;
use super::g33_fixture::{ATTACHMENT, CLOSED, DEPTH, Rig, SIZE, WRITE};
use super::{Gate, say};

const N: u32 = 64;
const ROUNDS: usize = 5;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Between {
    Nothing,
    Timestamp,
    OtherPipeline,
    MeshAndVertex,
    Viewport,
    ClearRect,
    Indirect,
    IndirectCount,
    /// End and begin the pass, with these barriers in one call between.
    Pass(Sync),
    /// The same, each draw into the other of two images, or of two slices of one.
    OtherImage(Sync),
    OtherSlice(Sync),
    /// End, a one-group dispatch with barriers around it, begin, an indirect draw; `true`: the pass's images are
    /// closed and opened too.
    Clamp(bool),
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Sync {
    None,
    /// The title's depth write -> depth test.
    Memory,
    /// Attachment -> attachment of the image, as the recorder folds a close and an open.
    Image,
    Both,
    /// Attachment -> `GENERAL` for every reader, `GENERAL` -> attachment for the next.
    Layouts,
    /// Compute write -> compute read: no graphics stage at all.
    Compute,
    /// Compute write -> mesh shader read.
    ComputeToMesh,
    All,
}

const CASES: &[(&str, Between)] = &[
    ("back to back", Between::Nothing),
    ("a timestamp at ALL_COMMANDS", Between::Timestamp),
    ("another mesh pipeline", Between::OtherPipeline),
    ("mesh <-> vertex pipeline", Between::MeshAndVertex),
    ("viewport and scissor", Between::Viewport),
    ("a clear of a depth rect in the pass", Between::ClearRect),
    ("nothing, draws are indirect", Between::Indirect),
    ("nothing, draws are indirect with a count", Between::IndirectCount),
    ("end + begin, no barrier", Between::Pass(Sync::None)),
    ("end + depth->depth memory + begin", Between::Pass(Sync::Memory)),
    ("end + image attachment->attachment + begin", Between::Pass(Sync::Image)),
    ("end + both + begin (the recorder today)", Between::Pass(Sync::Both)),
    ("end + compute->compute memory + begin", Between::Pass(Sync::Compute)),
    ("end + compute->mesh memory + begin", Between::Pass(Sync::ComputeToMesh)),
    ("end + all->all memory + begin", Between::Pass(Sync::All)),
    ("other slice, no barrier", Between::OtherSlice(Sync::None)),
    ("other slice, image attachment->attachment", Between::OtherSlice(Sync::Image)),
    ("other image, no barrier", Between::OtherImage(Sync::None)),
    ("other image, closed and opened (today)", Between::OtherImage(Sync::Layouts)),
    ("clamp dispatch", Between::Clamp(false)),
    ("clamp dispatch, image closed and opened", Between::Clamp(true)),
];

fn memory(src: S, src_access: A, dst: S, dst_access: A) -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(src)
        .src_access_mask(src_access)
        .dst_stage_mask(dst)
        .dst_access_mask(dst_access)
}

/// The barriers between a pass on image `from` and one on image `to`.
fn sync(rig: &Rig<'_>, cb: vk::CommandBuffer, how: Sync, from: usize, to: usize) {
    let (depth, compute) = (memory(DEPTH, WRITE, DEPTH, ATTACHMENT), S::COMPUTE_SHADER);
    let same = rig.image(from, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, DEPTH, ATTACHMENT);
    let rw = A::MEMORY_READ | A::MEMORY_WRITE;
    match how {
        Sync::None => {}
        Sync::Memory => rig.barrier(cb, &[depth], &[]),
        Sync::Image => rig.barrier(cb, &[], &[same]),
        Sync::Both => rig.barrier(cb, &[depth], &[same]),
        Sync::Layouts => rig.barrier(cb, &[], &[rig.close(from), rig.open(to)]),
        Sync::Compute => rig.barrier(cb, &[memory(compute, A::SHADER_WRITE, compute, A::SHADER_READ)], &[]),
        Sync::ComputeToMesh => {
            rig.barrier(cb, &[memory(compute, A::SHADER_WRITE, S::MESH_SHADER_EXT, A::SHADER_READ)], &[]);
        }
        Sync::All => rig.barrier(cb, &[memory(S::ALL_COMMANDS, A::MEMORY_WRITE, S::ALL_COMMANDS, rw)], &[]),
    }
}

/// `count` draws with `between` in front of each but the first.
fn record(rig: &Rig<'_>, cb: vk::CommandBuffer, between: Between, count: u32) {
    let d = &rig.g.device;
    let graphics = vk::PipelineBindPoint::GRAPHICS;
    let layouts = matches!(between, Between::OtherImage(Sync::Layouts));
    if layouts {
        // The second image starts closed, as every image between two passes.
        rig.barrier(cb, &[], &[rig.close(1)]);
    }
    rig.begin(cb, 0, 0);
    // SAFETY: live handles of this device; every command is inside or outside the pass as Vulkan asks, and the
    // draws read the chain buffer and the argument buffers of the rig only.
    unsafe {
        d.cmd_bind_pipeline(cb, graphics, rig.mesh[0]);
        rig.window(cb, 0);
        for i in 0..count {
            let odd = (i % 2) as usize;
            if i > 0 {
                match between {
                    Between::Nothing | Between::Indirect | Between::IndirectCount => {}
                    Between::Timestamp => d.cmd_write_timestamp2(cb, S::ALL_COMMANDS, rig.marks, i),
                    Between::OtherPipeline => d.cmd_bind_pipeline(cb, graphics, rig.mesh[odd]),
                    Between::MeshAndVertex => {
                        d.cmd_bind_pipeline(cb, graphics, if odd == 1 { rig.vertex } else { rig.mesh[0] });
                    }
                    Between::Viewport => rig.window(cb, i),
                    Between::ClearRect => rig.clear_rect(cb),
                    Between::Pass(how) => {
                        d.cmd_end_rendering(cb);
                        sync(rig, cb, how, 0, 0);
                        rig.begin(cb, 0, 0);
                    }
                    Between::OtherImage(how) => {
                        d.cmd_end_rendering(cb);
                        sync(rig, cb, how, 1 - odd, odd);
                        rig.begin(cb, odd, 0);
                    }
                    Between::OtherSlice(how) => {
                        d.cmd_end_rendering(cb);
                        sync(rig, cb, how, 0, 0);
                        rig.begin(cb, 0, odd);
                    }
                    Between::Clamp(images) => {
                        d.cmd_end_rendering(cb);
                        let compute = S::COMPUTE_SHADER;
                        let pre = memory(compute, A::SHADER_WRITE, compute, A::SHADER_READ | A::SHADER_WRITE);
                        let post = memory(compute, A::SHADER_WRITE, S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ);
                        let (close, open) = ([rig.close(0)], [rig.open(0)]);
                        rig.barrier(cb, &[pre], if images { &close } else { &[] });
                        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, rig.empty);
                        d.cmd_dispatch(cb, 1, 1, 1);
                        rig.barrier(cb, &[post], if images { &open } else { &[] });
                        rig.begin(cb, 0, 0);
                    }
                }
            }
            rig.push(cb, i);
            match between {
                Between::MeshAndVertex if odd == 1 => d.cmd_draw(cb, 3, 1, 0, 0),
                Between::Indirect | Between::Clamp(_) => rig.ext.cmd_draw_mesh_tasks_indirect(cb, rig.args, 0, 1, 12),
                Between::IndirectCount => {
                    rig.ext.cmd_draw_mesh_tasks_indirect_count(cb, rig.args, 0, rig.args, 12, 1, 12);
                }
                _ => rig.ext.cmd_draw_mesh_tasks(cb, 1, 1, 1),
            }
        }
        d.cmd_end_rendering(cb);
    }
    if layouts {
        // Leave both images as attachments for the next case.
        let last = ((count - 1) % 2) as usize;
        rig.barrier(cb, &[], &[rig.open(1 - last)]);
    }
}

/// What a case says, from its time a draw and a lone draw's.
fn verdict(us: f64, alone: f64, overlapped: f64) -> &'static str {
    match (us - overlapped) / (alone - overlapped).max(1e-9) {
        x if x < 0.25 => "overlaps",
        x if x < 0.75 => "partly",
        _ => "DRAINS",
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
fn g33_draw_separators() {
    let Some(g) = Gate::open("G33", &[vk::EXT_MESH_SHADER_NAME]) else { return };
    let Some(rig) = Rig::new(&g, N) else { return say("G33", "SKIP", "no glslangValidator") };
    // SAFETY: a plain properties query on the gate's adapter.
    let limits = unsafe { g.instance.get_physical_device_properties(g.physical) }.limits;
    let period = f64::from(limits.timestamp_period);
    let us = |between, count: u32| {
        let ns = timed(&g, period, &|cb| {
            if between == Between::Timestamp {
                // SAFETY: outside a pass, on the rig's idle pool of N queries.
                unsafe { g.device.cmd_reset_query_pool(cb, rig.marks, 0, N) };
            }
            record(&rig, cb, between, count);
        });
        ns / 1000.0
    };
    // Not counted: the first use of each pipeline and the clocks coming up.
    CASES.iter().for_each(|c| _ = us(c.1, N));
    let mut lone = Vec::new();
    let mut times = vec![Vec::new(); CASES.len()];
    for round in 0..ROUNDS {
        lone.push(us(Between::Nothing, 1));
        for k in 0..CASES.len() {
            // Another start and the other direction each round, so no case keeps its neighbour.
            let k = if round % 2 == 0 { k } else { CASES.len() - 1 - k };
            let at = (k + round * 4) % CASES.len();
            times[at].push(us(CASES[at].1, N) / f64::from(N));
        }
    }
    let alone = median(&mut lone);
    let overlapped = median(&mut times[0]);
    say("G33", "INFO", &format!("one draw alone {alone:.1} us; {N} draws a case, median of {ROUNDS} rounds [least..most]"));
    for (case, t) in CASES.iter().zip(&mut times) {
        let mid = median(t);
        let (least, most) = (t[0], t[t.len() - 1]);
        let word = verdict(mid, alone, overlapped);
        say("G33", "INFO", &format!("{:<44} {mid:7.2} us/draw [{least:.2}..{most:.2}]  {word}", case.0));
    }
    rig.destroy();
    if alone < 5.0 * overlapped {
        return say("G33", "FAIL", "even back to back the draws do not overlap: the verdicts above say nothing");
    }
    say("G33", "PASS", &format!("measured on a {SIZE}x{SIZE} D32 target"));
}

#[test]
fn g33_cpu_shaders_compile_and_verdicts() {
    assert_eq!(verdict(1.0, 30.0, 1.0), "overlaps");
    assert_eq!(verdict(15.0, 30.0, 1.0), "partly");
    assert_eq!(verdict(31.0, 30.0, 1.0), "DRAINS");
    assert!(CLOSED.contains(S::ALL_GRAPHICS | S::COMPUTE_SHADER));
    let Some(all) = super::g33_fixture::shaders() else { return };
    assert!(all.iter().all(|words| words[0] == 0x0723_0203));
}
