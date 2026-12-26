//! The stencil copies left out of submissions like the title's (w301, `frame-jobs.txt`), and those that must stay.

use super::*;

const RUN: Command = Command::Dispatch { x: 160, y: 90, z: 1 };
const DRAW: Command = Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
const INITIAL: u64 = 1;
const MASKS: u64 = 2;
const TWIN: u64 = 0x10;
const DEPTH: u64 = 0x20;

fn label(raw: u64) -> Option<String> {
    match raw {
        INITIAL => Some("compute:9c6a0916b376a83f(tiled_lighting:CS_MaterialTilesInitial)".into()),
        MASKS => Some("compute:8a807bf7cf216f60(tiled_lighting:CS_GenerateMaterialMasks)".into()),
        _ => None,
    }
}

fn bind(raw: u64) -> Command {
    Command::BindPipeline { point: handles::compute(), pipeline: handles::pipeline(raw), layout: handles::no_layout() }
}

fn copy_of(mode: DepthCopyMode) -> DepthCopy {
    DepthCopy {
        src_image: handles::image(TWIN),
        src_view: handles::image_view(1),
        src_format: ash::vk::Format::R8_UINT,
        dst_image: handles::image(DEPTH),
        dst_view: handles::image_view(2),
        dst_format: ash::vk::Format::D24_UNORM_S8_UINT,
        src_offset: (0, 0),
        dst_offset: (0, 0),
        extent: (2560, 1440),
        mode,
    }
}

fn starts() -> Command {
    mark(copy_of(DepthCopyMode::Stencil8), false)
}

/// Both planes' copies, as the end of a window records them (the depth twin is another image).
fn ends() -> [Command; 2] {
    let depth = DepthCopy { src_image: handles::image(0x11), ..copy_of(DepthCopyMode::Steps16) };
    [Command::CopyDepthFromImage(depth), Command::CopyDepthFromImage(copy_of(DepthCopyMode::Stencil8))]
}

/// The pipeline is bound before the barrier that begins the window, as the title does.
fn window(program: u64) -> Vec<Command> {
    let mut list = vec![bind(program), starts(), RUN];
    list.extend(ends());
    list
}

fn pass(depth: u64) -> Command {
    Command::BeginTarget {
        color: Vec::new(),
        depth: Some((handles::image(depth), handles::image_view(2), ash::vk::Format::D24_UNORM_S8_UINT)),
        extent: handles::extent(2560, 1440),
        clear: [0.0; 4],
    }
}

fn clear(stencil: Option<u8>) -> Command {
    Command::ClearTarget {
        image: handles::image(DEPTH),
        format: ash::vk::Format::D24_UNORM_S8_UINT,
        value: ClearValue::DepthStencil { depth: Some(0.0), stencil },
        area: None,
    }
}

fn fresh() -> State {
    State { pairs: Vec::new() }
}

/// One entry a stencil copy of `lists`, submitted in that order: why it stays, `None` = left out.
fn submit(state: &mut State, lists: &[&[Command]]) -> Vec<Option<Why>> {
    let mut out = Vec::new();
    for list in lists {
        state.walk(list, false, label, |why| out.push(why));
    }
    out
}

/// The second copy's fate with `between` in a list of its own between the two windows.
fn second_after(between: &[Command]) -> Option<Why> {
    let got = submit(&mut fresh(), &[&window(MASKS), between, &window(INITIAL)]);
    assert_eq!(got.len(), 2);
    got[1]
}

#[test]
fn the_titles_sequence_copies_the_stencil_once_a_frame() {
    let mut state = fresh();
    let (masks, initial) = (window(MASKS), window(INITIAL));
    // Other dispatches run between the windows, in one list or in several.
    let other = [bind(7), RUN, RUN];
    let lit = [pass(DEPTH), DRAW, Command::EndRendering];
    assert_eq!(submit(&mut state, &[&masks, &other, &initial, &lit]), [Some(Why::First), None]);
    assert_eq!(submit(&mut state, &[&masks, &other, &initial, &lit]), [Some(Why::Pass), None], "the next frame");
    let one: Vec<Command> = masks.into_iter().chain(other).chain(initial).collect();
    assert_eq!(submit(&mut state, &[&one]), [Some(Why::Pass), None]);
    assert_eq!(submit(&mut state, &[&window(MASKS)]), [Some(Why::Program)], "a twin written again is copied again");
}

#[test]
fn only_the_marks_and_the_second_stencil_copy_are_taken_out() {
    let list: Vec<Command> = window(MASKS).into_iter().chain(window(INITIAL)).collect();
    let gone = fresh().walk(&list, false, label, |_| {});
    assert_eq!(gone, [1, 6, 9], "mark, mark, stencil copy");
    let left = without(Stream::from_commands(list), &gone);
    assert_eq!(left.len(), 7);
    let modes: Vec<DepthCopyMode> = left
        .commands()
        .iter()
        .filter_map(|c| match c {
            Command::CopyDepthFromImage(d) => Some(d.mode),
            _ => None,
        })
        .collect();
    assert_eq!(modes, [DepthCopyMode::Steps16, DepthCopyMode::Stencil8, DepthCopyMode::Steps16]);
}

#[test]
fn a_writer_of_the_stencil_between_the_windows_keeps_the_copy() {
    assert_eq!(second_after(&[]), None);
    assert_eq!(second_after(&[pass(DEPTH), DRAW, Command::EndRendering]), Some(Why::Pass));
    assert_eq!(second_after(&[pass(0x99), DRAW, Command::EndRendering]), None, "another depth image");
    assert_eq!(second_after(&[clear(Some(0))]), Some(Why::Clear));
    assert_eq!(second_after(&[clear(None)]), None, "a clear of depth alone");
    for image in [TWIN, DEPTH] {
        let to = Command::CopyImage { from: handles::image(5), to: handles::image(image), extent: handles::extent(8, 8) };
        assert_eq!(second_after(&[to]), Some(Why::Copy));
    }
}

#[test]
fn lists_are_judged_in_the_order_they_are_submitted() {
    let (masks, initial) = (window(MASKS), window(INITIAL));
    assert_eq!(submit(&mut fresh(), &[&initial, &masks]), [Some(Why::First), Some(Why::Program)]);
    // A stencil draw recorded after the windows but submitted between them.
    let draws = [pass(DEPTH), DRAW, Command::EndRendering];
    assert_eq!(submit(&mut fresh(), &[&masks, &draws, &initial])[1], Some(Why::Pass));
    // One window over two lists, in order and with its end submitted first.
    let (head, tail) = initial.split_at(3);
    assert_eq!(submit(&mut fresh(), &[&masks, head, tail])[1], None);
    let mut state = fresh();
    assert_eq!(submit(&mut state, &[&masks, tail, head])[1], Some(Why::NoBegin));
}

#[test]
fn an_unknown_writer_inside_the_window_keeps_the_copy() {
    let inside = |c: Vec<Command>| {
        let mut list = vec![bind(INITIAL), starts(), RUN];
        list.extend(c);
        list.extend(ends());
        submit(&mut fresh(), &[&window(MASKS), &list])[1]
    };
    assert_eq!(inside(vec![]), None);
    assert_eq!(inside(vec![bind(MASKS), RUN]), Some(Why::Program));
    assert_eq!(inside(vec![bind(9), RUN]), Some(Why::Program), "no name");
    assert_eq!(inside(vec![DRAW]), Some(Why::Command));
    // The bind of an earlier list does not reach this command buffer.
    let mut unbound = vec![starts(), RUN];
    unbound.extend(ends());
    assert_eq!(submit(&mut fresh(), &[&window(MASKS), &[bind(INITIAL)], &unbound])[1], Some(Why::Program));
}

#[test]
fn a_window_that_never_ended_is_not_forgotten() {
    let unended = [bind(MASKS), starts(), RUN];
    assert_eq!(submit(&mut fresh(), &[&window(MASKS), &unended, &window(INITIAL)])[1], Some(Why::Program));
    // Shaders could write before the barrier, and nothing said since when.
    let late = mark(copy_of(DepthCopyMode::Stencil8), true);
    let mut list = vec![bind(INITIAL), late, RUN];
    list.extend(ends());
    assert_eq!(submit(&mut fresh(), &[&window(MASKS), &list])[1], Some(Why::NoBegin));
}

#[test]
fn draws_after_a_copy_inside_their_pass_count() {
    let mut list = vec![pass(DEPTH), DRAW];
    list.extend(window(MASKS));
    list.push(DRAW);
    assert_eq!(submit(&mut fresh(), &[&list, &window(INITIAL)])[1], Some(Why::Pass));
}

#[test]
fn an_unread_barrier_keeps_every_copy() {
    let mut state = fresh();
    submit(&mut state, &[&window(MASKS)]);
    let mut out = Vec::new();
    state.walk(&window(INITIAL), true, label, |why| out.push(why));
    assert_eq!(out, [Some(Why::Unread)]);
}

#[test]
fn every_reason_has_its_name() {
    assert_eq!(REASONS[Why::First as usize], "first");
    assert_eq!(REASONS[Why::Unread as usize], "unread_barrier");
}
