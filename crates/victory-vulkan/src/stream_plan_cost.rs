//! What the layout pre-pass ([`Stream::plan_layouts`]) costs per command (`stream_ahead`'s break-even). Run by hand:
//! `cargo nextest run -p victory-vulkan --lib stream_plan_cost --run-ignored all --no-capture`.

use std::time::Instant;

use ash::vk::{self, Handle};

use crate::command::Barrier;
use crate::indirect_clamp::precise::{DispatchHint, WriteSet};
use crate::stream::{Command, Stream};
use crate::title_barrier::tests_live::{SHADING, UAV, barrier};

fn bind(point: vk::PipelineBindPoint, p: u64) -> Command {
    Command::BindPipeline { point, pipeline: vk::Pipeline::from_raw(p), layout: vk::PipelineLayout::from_raw(1) }
}

fn image(raw: u64) -> Command {
    let (from, to) = (vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL);
    let (src, dst) = (vk::PipelineStageFlags2::ALL_COMMANDS, vk::PipelineStageFlags2::ALL_COMMANDS);
    let (src_access, dst_access) = (vk::AccessFlags2::MEMORY_WRITE, vk::AccessFlags2::MEMORY_READ);
    let aspect = vk::ImageAspectFlags::COLOR;
    Command::Barrier(vec![Barrier::Image { image: vk::Image::from_raw(raw), aspect, from, to, src, dst, src_access, dst_access }])
}

/// The dispatch list of w314's log: 24 dispatches, a third indirect, a barrier every other one.
fn compute(n: u64) -> Stream {
    let mut c = Vec::new();
    for i in 0..n {
        c.push(bind(vk::PipelineBindPoint::COMPUTE, 5 + i % 9));
        c.push(Command::DispatchHint(DispatchHint {
            writes: WriteSet::Known(vec![(0x10_0000 * (i + 1), 0x1000)].into()),
            args: (i % 3 == 0).then_some((0x9000_0000 + i * 64, 12)),
            args_in_uav: true,
            access: None,
        }));
        c.push(if i % 3 == 0 {
            Command::DispatchIndirect { buffer: vk::Buffer::from_raw(9), offset: i * 64 }
        } else {
            Command::Dispatch { x: 8, y: 8, z: 1 }
        });
        if i % 2 == 0 {
            c.push(Command::Barrier(vec![barrier(SHADING, UAV, SHADING, UAV)]));
        }
    }
    Stream::from_commands(c)
}

/// Its draw list: passes of 60 draws, 5 of 6 indirect, a bind every other draw.
fn draws(passes: u64) -> Stream {
    let mut c = Vec::new();
    for p in 0..passes {
        c.push(image(100 + p));
        let view = vk::ImageView::from_raw(1000 + p);
        c.push(Command::BeginTarget {
            color: (0..4).map(|k| (vk::Image::from_raw(100 + p * 4 + k), view, vk::Format::R8G8B8A8_UNORM)).collect(),
            depth: Some((vk::Image::from_raw(50), view, vk::Format::D32_SFLOAT)),
            extent: vk::Extent2D { width: 3840, height: 2160 },
            clear: [0.0; 4],
        });
        for d in 0..60u64 {
            if d % 2 == 0 {
                c.push(bind(vk::PipelineBindPoint::GRAPHICS, 40 + d));
                c.push(Command::SetStencilReference(d as u32));
            }
            c.push(if d % 6 == 0 {
                Command::DrawMeshTasks { x: 3, y: 1, z: 1 }
            } else {
                Command::DrawMeshTasksIndirect { buffer: vk::Buffer::from_raw(7), offset: d * 64, count: 1 }
            });
        }
        c.push(Command::EndRendering);
    }
    Stream::from_commands(c)
}

#[test]
#[ignore = "a timing, by hand"]
fn the_plan_of_a_submission_per_command() {
    let shapes = [
        ("barrier only", vec![Stream::from_commands(vec![Command::Barrier(vec![barrier(SHADING, UAV, SHADING, UAV)])])]),
        ("16 dispatches", vec![compute(16)]),
        ("1 pass", vec![draws(1)]),
        ("12 lists", (0..12).map(|i| if i % 2 == 0 { compute(32) } else { draws(2) }).collect()),
    ];
    for (name, streams) in shapes {
        let commands: usize = streams.iter().map(Stream::len).sum();
        let mut best = f64::MAX;
        for _ in 0..200 {
            let at = Instant::now();
            for _ in 0..50 {
                std::hint::black_box(Stream::plan_layouts(std::hint::black_box(&streams)));
            }
            best = best.min(at.elapsed().as_nanos() as f64 / 50.0);
        }
        println!("PLAN {name}: {commands} commands, {:.2} us, {:.1} ns a command", best / 1000.0, best / commands as f64);
    }
}
