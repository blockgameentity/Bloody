//! `VICTORY_PASS_SKIP_EMPTY` and `VICTORY_ATTACHMENTS_GENERAL` against the plain recorder, on the calls the
//! driver gets (`device::mock`): the same draws with the same state into the same attachments, each image
//! cleared and drawn in the same order, every layout the one the image is in; and how much less is recorded.

use std::collections::BTreeMap;

use ash::vk::{self, Handle};

use super::*;
use crate::command::{Barrier, Ring, attach_general};
use crate::device::mock;
use crate::dynamic::DynamicState;
use crate::stream::{ClearValue, Stream};
use crate::target_layout::{self, commit_layouts, with_local_layouts};
use crate::title_barrier::tests_live::{Rng, random};

/// The first of the two targets of `random`.
const ATTACHMENT: u64 = 100;
const VIEWS: u64 = 0x9_0000;
const DEPTH: u64 = 0x77;
const LISTS: usize = 3;

fn begin(color: u64, depth: bool, side: u32) -> Command {
    let at = |raw: u64| (vk::Image::from_raw(raw), vk::ImageView::from_raw(raw + VIEWS));
    let ((image, view), (depth_image, depth_view)) = (at(color), at(DEPTH));
    Command::BeginTarget {
        color: vec![(image, view, vk::Format::R8G8B8A8_UNORM)],
        depth: depth.then_some((depth_image, depth_view, vk::Format::D32_SFLOAT)),
        extent: vk::Extent2D { width: side, height: side },
        clear: [0.0; 4],
    }
}

fn draw(id: u32) -> Command {
    Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: id }
}

fn clear(color: u64, v: f32) -> Command {
    Command::ClearTarget {
        image: vk::Image::from_raw(color),
        format: vk::Format::R8G8B8A8_UNORM,
        value: ClearValue::Color([v; 4]),
        area: None,
    }
}

fn bind(point: vk::PipelineBindPoint, raw: u64) -> Command {
    Command::BindPipeline { point, pipeline: vk::Pipeline::from_raw(raw), layout: vk::PipelineLayout::from_raw(1) }
}

/// `commands` with named views, a depth target and sizes for its passes, and state and clears among them.
fn dressed(rng: &mut Rng, commands: Vec<Command>) -> Vec<Command> {
    let mut out = Vec::new();
    for (at, c) in commands.into_iter().enumerate() {
        let conditional = matches!(c, Command::BeginConditional { .. } | Command::EndConditional);
        out.push(match c {
            Command::BeginTarget { color, .. } => begin(color[0].0.as_raw(), rng.below(3) == 0, 4 << rng.below(2)),
            Command::Draw { .. } => draw(at as u32),
            c => c,
        });
        let side = 1.0 + rng.below(9) as f32;
        match rng.below(16) {
            0 => out.push(Command::SetViewport(vec![vk::Viewport { width: side, height: side, ..Default::default() }])),
            1 => out.push(Command::SetScissor(vec![vk::Rect2D { extent: vk::Extent2D { width: side as u32, height: 1 }, ..Default::default() }])),
            2 => out.push(Command::SetStencilReference(rng.below(200) as u32)),
            3 => out.push(bind(vk::PipelineBindPoint::GRAPHICS, rng.pick(&[0, 8, 9]))),
            4 => out.push(Command::Dynamic(DynamicState::DepthCompare(vk::CompareOp::GREATER))),
            5 if !conditional => out.push(clear(ATTACHMENT + rng.below(2), side)),
            _ => {}
        }
    }
    out
}

/// The calls of each list, planned and recorded as a submission is.
fn calls(ring: &mut Ring, streams: &[Stream]) -> Vec<Vec<String>> {
    target_layout::reset();
    let seeds = Stream::plan_layouts(streams);
    let mut ends = Vec::new();
    let logs = streams
        .iter()
        .zip(seeds)
        .enumerate()
        .map(|(i, (stream, seed))| {
            let mut buffer = vk::CommandBuffer::null();
            ring.record(i, |c| {
                buffer = c.raw();
                let (done, end) = with_local_layouts(seed, || stream.record_with(c, None));
                ends.push(end);
                done
            })
            .unwrap();
            mock::recorded(buffer)
        })
        .collect();
    commit_layouts(&ends);
    logs
}

fn field<'a>(line: &'a str, name: &str) -> &'a str {
    let rest = &line[line.find(name).unwrap_or_else(|| panic!("no {name} in {line}")) + name.len()..];
    &rest[..rest.find([',', ' ', ')']).unwrap_or(rest.len())]
}

fn raw(text: &str) -> u64 {
    u64::from_str_radix(text.trim_start_matches("0x"), 16).unwrap_or_else(|_| panic!("no handle: {text}"))
}

/// What calls do, whatever passes and barriers they are cut into.
#[derive(Default, PartialEq, Debug)]
struct Done {
    /// Draws, dispatches and copies in order; a draw with its attachments and state.
    work: Vec<String>,
    /// What each image was cleared to and drawn by.
    images: BTreeMap<u64, Vec<String>>,
}

impl Done {
    /// A clear of all of `image` to the first list of words in `text`, whichever way it is made (a load
    /// op, inside a pass or outside). One right behind another leaves only its own value.
    fn clear(&mut self, image: u64, text: &str) {
        let words = text[text.find('[').unwrap()..].split(']').next().unwrap();
        let history = self.images.entry(image).or_default();
        if history.last().is_some_and(|l| l.starts_with("cleared")) {
            history.pop();
        }
        history.push(format!("cleared {words}"));
    }
}

#[derive(Default, Debug, Clone, Copy)]
struct Cost {
    passes: usize,
    transitions: usize,
    /// Transitions of images that hold something: all but those from `UNDEFINED`.
    moves: usize,
    same_layout: usize,
    entries: usize,
    barriers: usize,
}

impl std::ops::AddAssign for Cost {
    fn add_assign(&mut self, o: Cost) {
        self.passes += o.passes;
        self.transitions += o.transitions;
        self.moves += o.moves;
        self.same_layout += o.same_layout;
        self.entries += o.entries;
        self.barriers += o.barriers;
    }
}

/// Replays the calls; panics on a layout that is not the image's own.
fn replay(lists: &[Vec<String>]) -> (Done, Cost) {
    let (mut done, mut cost) = (Done::default(), Cost::default());
    let mut layouts: BTreeMap<u64, String> = BTreeMap::new();
    let (mut open, mut area, mut state) = (Vec::<u64>::new(), String::new(), BTreeMap::<String, String>::new());
    for line in lists.iter().flat_map(|l| std::iter::once("start").chain(l.iter().map(String::as_str))) {
            let name = line.split(' ').next().unwrap();
            match name {
                "start" => (open, area, state) = Default::default(),
                "vkCmdPipelineBarrier2" => {
                    assert!(open.is_empty(), "a barrier in a pass");
                    cost.barriers += 1;
                    cost.entries += line.matches("s_type:").count();
                    for one in line.split("ImageMemoryBarrier2 {").skip(1) {
                        let (from, to) = (field(one, "old_layout: "), field(one, "new_layout: "));
                        let now = layouts.entry(raw(field(one, " image: "))).or_insert_with(|| "UNDEFINED".to_owned());
                        assert!(from == "UNDEFINED" || from == now, "{from} but it is in {now}: {one}");
                        *now = to.to_owned();
                        if from == to { cost.same_layout += 1 } else { cost.transitions += 1 }
                        cost.moves += usize::from(from != to && from != "UNDEFINED");
                    }
                }
                "vkCmdBeginRendering" => {
                    cost.passes += 1;
                    area = field(line, "width: ").to_owned();
                    for one in line.split("Some((").skip(1) {
                        let parts: Vec<&str> = one.split(", ").collect();
                        let image = raw(parts[0]) - VIEWS;
                        assert_eq!(layouts.get(&image).map(String::as_str), Some(parts[1]), "{line}");
                        assert_eq!(parts[4], "STORE", "{line}");
                        match parts[3] {
                            "LOAD" => {}
                            "CLEAR" => done.clear(image, &parts[5..].join(", ")),
                            op => panic!("{op}: {line}"),
                        }
                        open.push(image);
                    }
                }
                "vkCmdEndRendering" => open.clear(),
                "vkCmdSetViewport" | "vkCmdSetScissor" | "vkCmdSetStencilReference" | "vkCmdSetDepthCompareOp" => {
                    state.insert(name.to_owned(), line.to_owned());
                }
                "vkCmdBindPipeline" => {
                    let point = field(line, "BindPipeline ");
                    state.insert(point.to_owned(), line.to_owned());
                }
                _ if name.starts_with("vkCmdDraw") => {
                    // In force for a draw: everything but the compute pipeline.
                    let with: Vec<&str> = state.iter().filter(|(k, _)| *k != "COMPUTE").map(|(_, v)| v.as_str()).collect();
                    done.work.push(format!("{line} into {open:?} of {area} with {with:?}"));
                    for image in open.iter() {
                        done.images.entry(*image).or_default().push(line.to_owned());
                    }
                }
                "vkCmdDispatch" | "vkCmdDispatchIndirect" => done.work.push(format!("{line} {:?}", state.get("COMPUTE"))),
                "vkCmdClearAttachments" => {
                    done.clear(open[0], &line[line.find("0, [").unwrap() + 3..]);
                }
                "vkCmdClearColorImage" => {
                    done.clear(raw(field(line, "ClearColorImage ")), line);
                }
                "vkCmdCopyBuffer" | "vkCmdBeginConditionalRenderingEXT" | "vkCmdEndConditionalRenderingEXT" => done.work.push(line.to_owned()),
                _ => {}
            }
    }
    (done, cost)
}

/// Records `streams` as `(skip empty passes, attachments in GENERAL)` says.
fn run(ring: &mut Ring, streams: &[Stream], (skip, general): (bool, bool)) -> (Done, Cost) {
    force(skip);
    attach_general::force(general);
    replay(&calls(ring, streams))
}

const ARMS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

#[test]
fn random_submissions_do_the_same_with_less() {
    let _guard = attach_general::test_guard();
    let mut ring = Ring::new(mock::device(), LISTS as u32).unwrap();
    let mut rng = Rng(0x0200_ba44_5eed);
    let mut total = [Cost::default(); 4];
    for n in 0..3000 {
        let lists = 1 + rng.below(LISTS as u64);
        let streams: Vec<Stream> = (0..lists)
            .map(|_| {
                let commands = random(&mut rng, lists).commands;
                Stream::from_commands(dressed(&mut rng, commands))
            })
            .collect();
        let (want, plain) = run(&mut ring, &streams, ARMS[0]);
        total[0] += plain;
        for (arm, total) in ARMS.iter().zip(&mut total).skip(1) {
            let (got, cost) = run(&mut ring, &streams, *arm);
            assert_eq!(want, got, "submission {n}, {arm:?}");
            assert!(cost.passes <= plain.passes && cost.entries <= plain.entries, "{n} {arm:?}: {plain:?} {cost:?}");
            assert!(cost.transitions <= plain.transitions, "{n} {arm:?}: {plain:?} {cost:?}");
            assert!(arm.0 || cost.passes == plain.passes);
            assert!(!arm.1 || cost.moves == 0, "{n} {arm:?}: {cost:?}");
            *total += cost;
        }
    }
    for (arm, cost) in ARMS.iter().zip(&total) {
        println!("random   {arm:?}: {cost:?}");
    }
    assert!(total[1].passes * 100 < total[0].passes * 95);
    assert!(total[0].moves > 10_000);
}

/// Targets bound for state only, a pass cut by a dispatch, a pass read by compute: shapes the title records.
fn shaped() -> Vec<Command> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let written = |dst_stage, dst_access| {
        Command::Barrier(vec![Barrier::MemoryScoped {
            src_stage: S::COLOR_ATTACHMENT_OUTPUT,
            dst_stage,
            src_access: A::COLOR_ATTACHMENT_WRITE,
            dst_access,
        }])
    };
    let dispatch = || Command::Dispatch { x: 1, y: 1, z: 1 };
    let mut c = vec![bind(vk::PipelineBindPoint::COMPUTE, 5), bind(vk::PipelineBindPoint::GRAPHICS, 8)];
    for frame in 0..10u32 {
        let id = frame * 10;
        c.extend([begin(1, true, 8), draw(id), draw(id + 1), Command::EndRendering]);
        // Bound again, but compute reads it first and other targets follow.
        c.extend([begin(1, true, 8), written(S::COMPUTE_SHADER, A::SHADER_READ), dispatch(), Command::EndRendering]);
        c.extend([begin(2, false, 4), draw(id + 2), written(S::COMPUTE_SHADER, A::SHADER_READ), dispatch(), draw(id + 3), Command::EndRendering]);
        // A bind between two others, nothing in it.
        c.extend([begin(1, true, 8), Command::SetStencilReference(frame), Command::EndRendering]);
        c.extend([begin(3, false, 4), draw(id + 4), Command::EndRendering]);
    }
    c
}

#[test]
fn passes_of_the_titles_shapes() {
    let _guard = attach_general::test_guard();
    let mut ring = Ring::new(mock::device(), LISTS as u32).unwrap();
    let streams = [Stream::from_commands(shaped())];
    let runs = ARMS.map(|arm| run(&mut ring, &streams, arm));
    for (arm, (done, cost)) in ARMS.iter().zip(&runs) {
        println!("shaped   {arm:?}: {cost:?}");
        assert_eq!(done, &runs[0].0);
    }
    let passes = runs.each_ref().map(|r| r.1.passes);
    // Of six opens a frame (one a reopen behind the dispatch) two hold nothing.
    assert_eq!(passes, [60, 40, 60, 40]);
    assert_eq!(runs[3].1.transitions, 4, "each image once, from UNDEFINED");
}

#[test]
fn only_a_pass_with_nothing_inside_is_empty() {
    let all = |_: &Command, _: usize| true;
    let is = |inside: Vec<Command>| {
        let mut c = vec![begin(1, false, 4)];
        c.extend(inside);
        c.extend([Command::EndRendering, draw(0)]);
        empty(&c, 0, all)
    };
    let dispatch = || Command::Dispatch { x: 1, y: 1, z: 1 };
    assert!(is(vec![]));
    assert!(is(vec![dispatch(), Command::SetStencilReference(1), Command::Barrier(vec![])]));
    assert!(!is(vec![dispatch(), draw(1)]));
    assert!(!is(vec![clear(1, 0.0)]), "a clear may be the pass's load op");
    assert!(!is(vec![clear(2, 0.0)]));
    assert!(is(vec![bind(vk::PipelineBindPoint::COMPUTE, 5)]));
    assert!(!is(vec![bind(vk::PipelineBindPoint::GRAPHICS, 0)]));
    assert!(!is(vec![Command::BeginConditional { buffer: vk::Buffer::null(), offset: 0, inverted: false }]));
    assert!(empty(&[begin(1, false, 4)], 0, all), "the list ends");
    assert!(empty(&[begin(1, false, 4), begin(2, false, 4), draw(1)], 0, all));
    // A draw that is not replayed does not count.
    assert!(empty(&[begin(1, false, 4), draw(1)], 0, |c, _| !matches!(c, Command::Draw { .. })));
}

#[test]
fn a_target_without_contents_is_still_cleared() {
    use vk::ImageLayout as L;
    let _guard = attach_general::test_guard();
    let b = begin(1, true, 4);
    assert!(filled(&b, |_| L::GENERAL));
    assert!(!filled(&b, |i| if i.as_raw() == DEPTH { L::UNDEFINED } else { L::GENERAL }));
    assert!(!filled(&Command::EndRendering, |_| L::GENERAL));
    let mut ring = Ring::new(mock::device(), 1).unwrap();
    let streams = [Stream::from_commands(vec![begin(1, false, 4), Command::EndRendering, begin(1, false, 4), Command::EndRendering])];
    let (done, cost) = run(&mut ring, &streams, (true, false));
    assert_eq!((cost.passes, done.images[&1].len()), (1, 1));
}
