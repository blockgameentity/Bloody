//! Lists of the shapes a load records (command counts per kind from the submission lines of a run's log).

use ash::vk::{self, Handle};

use crate::command::Barrier;
use crate::indirect_clamp::precise::{DispatchHint, WriteSet};
use crate::stream::Command;
use crate::title_barrier::tests_live::{SHADING, UAV, barrier};

pub(crate) struct Shape {
    pub name: &'static str,
    pub make: fn() -> Vec<Command>,
}

pub(crate) fn shapes() -> Vec<Shape> {
    vec![
        Shape { name: "barrier only", make: || vec![Command::Barrier(vec![barrier(SHADING, UAV, SHADING, UAV)])] },
        Shape { name: "8 dispatches", make: || compute(8, 1) },
        Shape { name: "356 dispatches", make: || compute(356, 8) },
        Shape { name: "16 passes", make: || draws(16) },
        Shape { name: "mixed barriers", make: || mixed_barriers(64) },
    ]
}

fn mixed_barriers(n: u64) -> Vec<Command> {
    let point = vk::PipelineBindPoint::COMPUTE;
    let mut c = Vec::new();
    for i in 0..n {
        c.push(bind(point, COMPUTE + (i % 4) * 0x40));
        c.push(sets(point, 512 * i as u32));
        c.push(Command::Dispatch { x: 4, y: 4, z: 1 });
        c.push(Command::Barrier(vec![
            barrier(SHADING, UAV, SHADING, UAV),
            Barrier::Image {
                image: vk::Image::from_raw(500 + i % 4),
                aspect: vk::ImageAspectFlags::COLOR,
                from: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                to: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                src: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                dst: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
            },
        ]));
    }
    c
}

const MESH: u64 = 0x7f00_0040;
const COMPUTE: u64 = 0x7e00_0050;
const KINDS: u64 = 64;

/// What a run has registered by the time the world is drawn: its mesh pipelines.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn register() {
    for i in 0..2000 {
        crate::pipeline::register_mesh_pipeline(vk::Pipeline::from_raw(MESH + i * 0x40));
    }
}

fn bind(point: vk::PipelineBindPoint, p: u64) -> Command {
    Command::BindPipeline { point, pipeline: vk::Pipeline::from_raw(p), layout: vk::PipelineLayout::from_raw(1) }
}

fn sets(point: vk::PipelineBindPoint, offset: u32) -> Command {
    let sets = [11, 12, 13].map(vk::DescriptorSet::from_raw).to_vec();
    Command::BindDescriptorSets { point, layout: vk::PipelineLayout::from_raw(1), first_set: 0, sets, dynamic_offsets: vec![offset] }
}

fn image(raw: u64) -> Barrier {
    let (from, to) = (vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL);
    let (src, dst) = (vk::PipelineStageFlags2::ALL_COMMANDS, vk::PipelineStageFlags2::ALL_COMMANDS);
    let (src_access, dst_access) = (vk::AccessFlags2::MEMORY_WRITE, vk::AccessFlags2::MEMORY_READ);
    let aspect = vk::ImageAspectFlags::COLOR;
    Barrier::Image { image: vk::Image::from_raw(raw), aspect, from, to, src, dst, src_access, dst_access }
}

/// `n` dispatches, one of eight indirect, a pipeline every fourth, a barrier behind every `apart`.
fn compute(n: u64, apart: u64) -> Vec<Command> {
    let point = vk::PipelineBindPoint::COMPUTE;
    let mut c = Vec::new();
    for i in 0..n {
        if i % 4 == 0 {
            c.push(bind(point, COMPUTE + (i / 4 % KINDS) * 0x40));
        }
        c.push(sets(point, 512 * i as u32));
        c.push(Command::DispatchHint(DispatchHint {
            writes: WriteSet::Known(vec![(0x10_0000 * (i + 1), 0x1000)].into()),
            args: (i % 8 == 7).then_some((0x9000_0000 + i * 64, 12)),
            args_in_uav: true,
            access: None,
        }));
        c.push(if i % 8 == 7 {
            Command::DispatchIndirect { buffer: vk::Buffer::from_raw(9), offset: i * 64 }
        } else {
            Command::Dispatch { x: 8, y: 8, z: 1 }
        });
        if i % apart == apart - 1 {
            c.push(Command::Barrier(vec![barrier(SHADING, UAV, SHADING, UAV), image(300 + i % 5)]));
        }
    }
    c
}

/// `passes` of 65 indirect mesh draws: two root updates a draw, a pipeline for two of three.
fn draws(passes: u64) -> Vec<Command> {
    let point = vk::PipelineBindPoint::GRAPHICS;
    let mut c = Vec::new();
    for p in 0..passes {
        c.push(Command::Barrier(vec![image(100 + p)]));
        let view = vk::ImageView::from_raw(1000 + p);
        c.push(Command::BeginTarget {
            color: (0..4).map(|k| (vk::Image::from_raw(100 + p * 4 + k), view, vk::Format::R8G8B8A8_UNORM)).collect(),
            depth: Some((vk::Image::from_raw(50), view, vk::Format::D32_SFLOAT)),
            extent: vk::Extent2D { width: 3840, height: 2160 },
            clear: [0.0; 4],
        });
        for d in 0..65u64 {
            if d % 3 != 0 {
                c.push(bind(point, MESH + ((p * 65 + d) % (4 * KINDS)) * 0x40));
            }
            for k in 0..2 {
                c.push(sets(point, 512 * (p * 130 + d * 2 + k) as u32));
            }
            c.push(Command::DrawMeshTasksIndirect { buffer: vk::Buffer::from_raw(7), offset: d * 64, count: 1 });
        }
        c.push(Command::EndRendering);
    }
    c
}
