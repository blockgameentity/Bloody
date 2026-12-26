//! What the walks over a submission's commands cost, with [`Stream::index`] and without. Run by hand, in release:
//! `cargo nextest run --release -p victory-gpu --lib walk_cost --run-ignored all --no-capture`.

use std::time::Instant;

use ash::vk;
use victory_vulkan::dynamic::DynamicState;
use victory_vulkan::stream::{Command, Stream, handles};

const SUBMISSIONS: u64 = 40;
const ROUNDS: usize = 61;

fn bind(point: vk::PipelineBindPoint, raw: u64) -> [Command; 2] {
    let layout = handles::no_layout();
    let sets = Command::BindDescriptorSets { point, layout, first_set: 0, sets: vec![vk::DescriptorSet::null()], dynamic_offsets: vec![512] };
    [Command::BindPipeline { point, pipeline: handles::pipeline(raw), layout }, sets]
}

/// The streams of one frame, a submission each, after the compositions in w379's log: 40 submissions of 4 lists, ~19k commands.
pub(crate) fn frame() -> Vec<Vec<Stream>> {
    let list = |s: u64, l: u64| {
        let mut out = Stream::new();
        for i in 0..if l == 0 { 80 } else { 40 } {
            if s % 2 == 0 {
                out.extend(bind(handles::compute(), 1 + (s + i) % 60));
                out.push(if i % 8 == 0 { Command::DispatchIndirect { buffer: handles::buffer(1 + s), offset: i * 16 } } else { Command::Dispatch { x: 1, y: 1, z: 1 } });
                continue;
            }
            if i % 20 == 0 {
                out.push(Command::EndRendering);
                out.push(Command::BeginTarget {
                    color: vec![(handles::image(900 + i), handles::image_view(1), vk::Format::R8G8B8A8_UNORM); 4],
                    depth: Some((handles::image(800), handles::image_view(2), vk::Format::D32_SFLOAT_S8_UINT)),
                    extent: handles::extent(2560, 1440),
                    clear: [0.0; 4],
                });
                out.extend((0..10).map(|k| Command::Dynamic(DynamicState::StencilTest(k % 2 == 0))));
            }
            out.extend(bind(handles::graphics(), 100 + (s + i) % 90));
            out.push(if i % 6 == 0 {
                Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 }
            } else {
                Command::DrawMeshTasksIndirect { buffer: handles::buffer(1 + s), offset: i * 16, count: 1 }
            });
        }
        out
    };
    (0..SUBMISSIONS).map(|s| (0..4).map(|l| list(s, l)).collect()).collect()
}

/// `streams` as lists that know no places.
pub(crate) fn unindexed(frame: &[Vec<Stream>]) -> Vec<Vec<Stream>> {
    let plain = |s: &Stream| Stream::from_commands(s.commands().to_vec());
    frame.iter().map(|streams| streams.iter().map(plain).collect()).collect()
}

/// Prints the median time of `run`, once a frame with the caches cold.
pub(crate) fn time(name: &str, mut run: impl FnMut()) {
    let cold = vec![1u64; 48 << 17];
    let mut took: Vec<_> = (0..ROUNDS)
        .map(|_| {
            std::hint::black_box(cold.iter().sum::<u64>());
            let began = Instant::now();
            run();
            began.elapsed()
        })
        .collect();
    took.sort_unstable();
    println!("{name:<34} {:>8.1} us a frame", took[ROUNDS / 2].as_secs_f64() * 1e6);
}

#[test]
#[ignore = "a bench"]
fn recording_walk_cost() {
    let frame = frame();
    let commands: usize = frame.iter().flatten().map(Stream::len).sum();
    println!("{commands} commands");
    let again = |known: bool| {
        for s in frame.iter().flatten() {
            let mut out = if known { Stream::new() } else { Stream::from_commands(Vec::new()) };
            s.commands().iter().for_each(|c| out.push(c.clone()));
            std::hint::black_box(&out);
        }
    };
    for _ in 0..2 {
        time("push, no index", || again(false));
        time("push, index", || again(true));
    }
}
