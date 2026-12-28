//! With the switch on, what the driver gets is what it gets with it off: sequences of submissions of random
//! lists recorded both ways on a device that writes every call down (`device::mock`).

use ash::vk::{self, AccessFlags2 as A, Handle, PipelineStageFlags2 as S};

use super::*;
use crate::command::{Barrier, Ring};
use crate::device::mock;
use crate::stream::Command;
use crate::target_layout::{self, TargetWriter, commit_layouts, state_of};
use crate::title_barrier::tests_live::{Rng, random};

const IMAGES: std::ops::Range<u64> = 100..106;
const LISTS: usize = 4;

/// Something that is not a submission, between two of them.
#[derive(Clone, Copy, Debug)]
enum Event {
    None,
    /// An upload or a detile.
    Moved(u64, vk::ImageLayout, TargetWriter),
    /// The image is gone and another has its handle.
    Gone(u64),
    Widened(u64, u32),
}

fn event(rng: &mut Rng, rare: u64) -> Event {
    let image = IMAGES.start + rng.below(IMAGES.end - IMAGES.start);
    match rng.below(3 * rare) {
        0 => {
            let to = rng.pick(&[vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL]);
            Event::Moved(image, to, rng.pick(&[TargetWriter::TRANSFER, TargetWriter::COMPUTE, TargetWriter::NONE]))
        }
        1 => Event::Gone(image),
        2 => Event::Widened(image, 2 + rng.below(3) as u32),
        _ => Event::None,
    }
}

fn happen(e: Event) {
    match e {
        Event::None => {}
        Event::Moved(i, to, by) => target_layout::set_writer(vk::Image::from_raw(i), to, by),
        Event::Gone(i) => target_layout::forget(vk::Image::from_raw(i)),
        Event::Widened(i, mips) => target_layout::widen_barriers(vk::Image::from_raw(i), mips, 1),
    }
}

/// A random list whose passes, transitions and clears are on [`IMAGES`].
fn list(rng: &mut Rng, lists: u64) -> Stream {
    let mut out = Vec::new();
    let mut image = || vk::Image::from_raw(IMAGES.start + rng.below(IMAGES.end - IMAGES.start));
    let (a, b, c) = (image(), image(), image());
    let kind = rng.below(4);
    let commands = random(rng, lists).commands;
    if kind != 0 {
        let to = rng.pick(&[vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL]);
        out.push(Command::Barrier(vec![Barrier::Image {
            image: a,
            aspect: vk::ImageAspectFlags::COLOR,
            from: vk::ImageLayout::GENERAL,
            to,
            src: S::ALL_COMMANDS,
            dst: S::FRAGMENT_SHADER | S::COMPUTE_SHADER,
            src_access: A::MEMORY_WRITE,
            dst_access: A::SHADER_READ,
        }]));
    }
    if kind == 1 {
        out.push(Command::ClearTarget {
            image: b,
            format: vk::Format::R8G8B8A8_UNORM,
            value: crate::stream::ClearValue::Color([0.25; 4]),
            area: None,
        });
    }
    for mut command in commands {
        if let Command::BeginTarget { color, .. } = &mut command
            && rng.below(2) == 0
        {
            color[0].0 = c;
        }
        out.push(command);
    }
    Stream::from_commands(out)
}

type Log = Vec<Vec<String>>;

fn logs(ring: &Ring, n: usize) -> Log {
    (0..n).map(|i| mock::recorded(ring.raw(i))).collect()
}

/// `Recorder::execute_streams_with_waits` without the switch.
fn record_now(ring: &mut Ring, streams: &[Stream], steps: bool) {
    if !steps {
        for (i, s) in streams.iter().enumerate() {
            ring.record(i, |c| s.record_with(c, None)).unwrap();
        }
        return;
    }
    let mut tasks: Vec<_> = Stream::plan_layouts(streams).into_iter().map(Some).collect();
    let ends = Mutex::new(vec![LayoutMap::default(); streams.len()]);
    ring.record_zipped_at(0, &mut tasks, |i, seed, c| {
        let (done, end) = with_local_layouts(seed.take().unwrap(), || streams[i].record_with(c, None));
        ends.lock()[i] = end;
        done
    })
    .unwrap();
    commit_layouts(&ends.into_inner());
}

fn layouts() -> Vec<(vk::ImageLayout, TargetWriter)> {
    IMAGES.map(|i| state_of(vk::Image::from_raw(i))).collect()
}

struct Case {
    streams: Vec<Stream>,
    steps: bool,
    event: Event,
}

fn sequence(rng: &mut Rng, n: usize, rare: u64) -> Vec<Case> {
    (0..n)
        .map(|_| {
            let lists = 1 + rng.below(LISTS as u64);
            let streams: Vec<Stream> = (0..lists).map(|_| list(rng, lists)).collect();
            Case { steps: lists > 1 && rng.below(2) == 0, streams, event: event(rng, rare) }
        })
        .collect()
}

/// One submission after the other: what each one's command buffers hold, and the layouts after it.
fn off(ring: &mut Ring, cases: &[Case]) -> Vec<(Log, Vec<(vk::ImageLayout, TargetWriter)>)> {
    target_layout::reset();
    let mut out = Vec::new();
    for case in cases {
        happen(case.event);
        record_now(ring, &case.streams, case.steps);
        out.push((logs(ring, case.streams.len()), layouts()));
    }
    out
}

type OnResult = (Vec<(Log, Vec<(vk::ImageLayout, TargetWriter)>)>, [u64; 2]);

/// The same with `depth` submissions in the window. Also how many recordings were used and thrown away.
fn on(ring: &mut Ring, cases: &[Case], depth: usize) -> OnResult {
    target_layout::reset();
    let device = ring.shared_device();
    let (mut chain, mut stale) = (Chain::default(), false);
    let mut window = std::collections::VecDeque::new();
    let (mut out, mut count) = (Vec::new(), [0; 2]);
    let mut planned = 0;
    for (k, case) in cases.iter().enumerate() {
        if window.is_empty() {
            (stale, planned) = (false, k);
            chain.restart();
        }
        while !stale && planned < cases.len().min(k + depth) {
            let next = &cases[planned];
            let ahead = Ahead::start(next.streams.clone(), next.steps, false, &mut chain, &device);
            window.push_back(ahead.unwrap_or_else(|_| panic!("no command buffer")));
            planned += 1;
        }
        // Uploads and new images come at any time: here, after the recordings that did not see them.
        happen(case.event);
        let (streams, ready) = window.pop_front().unwrap().finish();
        assert_eq!(streams.len(), case.streams.len());
        match ready.unwrap().commit() {
            Ok(lists) => {
                count[0] += 1;
                for (i, mut spare) in lists.into_iter().enumerate() {
                    ring.swap(i, &mut spare);
                    spare.keep();
                }
            }
            Err(_) => {
                count[1] += 1;
                stale = true;
                record_now(ring, &streams, case.steps);
            }
        }
        out.push((logs(ring, streams.len()), layouts()));
    }
    (out, count)
}

fn same(seed: u64, runs: u64, rare: u64) -> [u64; 2] {
    let mut ring = Ring::new(mock::device(), LISTS as u32).unwrap();
    let mut rng = Rng(seed);
    let mut total = [0; 2];
    for run in 0..runs {
        let cases = sequence(&mut rng, 12, rare);
        let depth = 2 + (run % 5) as usize;
        let want = off(&mut ring, &cases);
        let (got, count) = on(&mut ring, &cases, depth);
        for (k, (want, got)) in want.iter().zip(&got).enumerate() {
            for (i, (want, got)) in want.0.iter().zip(&got.0).enumerate() {
                let at = want.iter().zip(got).position(|(a, b)| a != b).unwrap_or(want.len().min(got.len()));
                assert!(want == got, "run {run} submission {k} list {i} call {at}:\n off {:?}\n on  {:?}", want.get(at), got.get(at));
            }
            assert_eq!(want.1, got.1, "run {run}: layouts after submission {k}");
        }
        total = [total[0] + count[0], total[1] + count[1]];
    }
    total
}

#[test]
fn random_submissions_are_recorded_the_same_ahead() {
    let _guard = crate::command::attach_general::test_guard();
    let [used, thrown] = same(0x5eed_0249, 60, u64::MAX / 3);
    println!("AHEAD quiet: used {used}, thrown away {thrown}");
    assert!(used > thrown * 4, "used {used}, thrown away {thrown}");
}

#[test]
fn and_the_same_while_images_move_go_and_grow_between_them() {
    let _guard = crate::command::attach_general::test_guard();
    let [used, thrown] = same(0x0249_5eed, 60, 3);
    println!("AHEAD busy: used {used}, thrown away {thrown}");
    assert!(used > 0 && thrown > 0, "used {used}, thrown away {thrown}");
}

/// The logs are worth comparing: they hold work, barriers and passes.
#[test]
fn the_logs_hold_what_was_recorded() {
    let _guard = crate::command::attach_general::test_guard();
    let mut ring = Ring::new(mock::device(), LISTS as u32).unwrap();
    let cases = sequence(&mut Rng(7), 30, 3);
    let all: Vec<String> = off(&mut ring, &cases).into_iter().flat_map(|(l, _)| l).flatten().collect();
    for name in ["vkCmdPipelineBarrier2", "vkCmdBeginRendering", "vkCmdEndRendering", "vkCmdDispatch ", "vkCmdDispatchIndirect", "vkCmdDraw", "vkCmdCopyBuffer", "vkEndCommandBuffer"] {
        assert!(all.iter().any(|l| l.starts_with(name)), "no {name}");
    }
}

#[test]
fn a_submission_that_is_never_issued_is_waited_for_and_gives_its_buffers_back() {
    let _guard = crate::command::attach_general::test_guard();
    let device = Arc::new(mock::device());
    let streams = sequence(&mut Rng(9), 1, 3).pop().unwrap().streams;
    let n = streams.len();
    let mut chain = Chain::default();
    let Ok(ahead) = Ahead::start(streams, false, false, &mut chain, &device) else { panic!("no command buffer") };
    let cells = Arc::clone(&ahead.cells);
    drop(ahead);
    assert!(cells.iter().all(|c| matches!(*c.state.lock(), State::Gone)));
    assert_eq!(SPARES.lock().iter().filter(|s| Arc::ptr_eq(&s.device, &device)).count(), n);
}
