//! Which side of a stencil pair is newest across lists and submissions, and the copies that follow from it.

use victory_vulkan::dynamic::DynamicState;

use super::*;

const RUN: Command = Command::Dispatch { x: 160, y: 90, z: 1 };
const DRAW: Command = Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
const END: Command = Command::EndRendering;
const TEST_OFF: Command = Command::Dynamic(DynamicState::StencilTest(false));
const TEST_ON: Command = Command::Dynamic(DynamicState::StencilTest(true));
const NO_WRITES: Command = Command::Dynamic(DynamicState::StencilWriteMask(0));
const TWIN: u64 = 0x10;
const PLANE: u64 = 0x20;
const D24S8: vk::Format = vk::Format::D24_UNORM_S8_UINT;

fn copy_of(mode: DepthCopyMode, twin: u64) -> DepthCopy {
    DepthCopy {
        src_image: handles::image(twin),
        src_view: handles::image_view(1),
        src_format: vk::Format::R8_UINT,
        dst_image: handles::image(PLANE),
        dst_view: handles::image_view(2),
        dst_format: D24S8,
        src_offset: (0, 0),
        dst_offset: (0, 0),
        extent: (2560, 1440),
        mode,
    }
}

/// The recorder's copy at the end of a UAV window.
fn uav_end() -> Command {
    Command::CopyDepthFromImage(copy_of(DepthCopyMode::Stencil8, TWIN))
}

fn pass(depth: u64) -> Command {
    Command::BeginTarget {
        color: Vec::new(),
        depth: Some((handles::image(depth), handles::image_view(2), D24S8)),
        extent: handles::extent(2560, 1440),
        clear: [0.0; 4],
    }
}

fn clear(stencil: Option<u8>) -> Command {
    Command::ClearTarget {
        image: handles::image(PLANE),
        format: D24S8,
        value: ClearValue::DepthStencil { depth: Some(0.0), stencil },
        area: None,
    }
}

/// The edits as text: place, what is done, and the images of a copy.
fn words(edits: &[(usize, Edit)]) -> Vec<String> {
    let word = |(at, edit): &(usize, Edit)| match edit {
        Edit::Remove => format!("{at} remove"),
        Edit::Insert(Command::CopyDepthFromImage(c)) => format!("{at} copy {:?} {:?}", c.src_image, c.dst_image),
        Edit::Insert(Command::ClearColorImage { image, .. }) => format!("{at} clear {image:?}"),
        Edit::Insert(Command::Barrier(b)) => format!("{at} barrier {b:?}"),
        Edit::Insert(c) => format!("{at} {}", c.name()),
    };
    edits.iter().map(word).collect()
}

fn left(state: &State) -> Vec<(Side, bool)> {
    state.pairs.iter().map(|p| (p.newest, p.cleared)).collect()
}

/// A pair whose sides are equal.
fn settled() -> State {
    let mut state = State::new();
    state.made(&copy_of(DepthCopyMode::Stencil8, TWIN));
    state.pairs[0].newest = Side::Same;
    state.pairs[0].cleared = true;
    state
}

fn walk(state: &mut State, list: &[Command]) -> (Vec<(usize, Edit)>, Vec<Did>) {
    let mut other = state.clone();
    let mut did = Vec::new();
    let edits = state.walk(list, None, |d| did.push(d));
    assert!(edits.is_sorted_by_key(|(at, _)| *at));
    // The same by the index.
    let mut did_too = Vec::new();
    let edits_too = other.walk(list, Some(Index::of(list).images()), |d| did_too.push(d));
    assert_eq!((words(&edits_too), &did_too), (words(&edits), &did));
    assert_eq!(left(&other), left(state));
    (edits, did)
}

/// The indices before which the plane is filled from the twin, and the twin from the plane.
fn copies(edits: &[(usize, Edit)]) -> (Vec<usize>, Vec<usize>) {
    let to = |image: u64| {
        let copies = edits.iter().filter(|(_, e)| {
            matches!(e, Edit::Insert(Command::CopyDepthFromImage(c)) if c.dst_image == handles::image(image))
        });
        copies.map(|(at, _)| *at).collect()
    };
    (to(PLANE), to(TWIN))
}

/// The copies `list` gets when the twin is newest at its start.
fn after_uav(list: &[Command]) -> (Vec<usize>, Vec<usize>) {
    let mut state = settled();
    walk(&mut state, &[RUN, uav_end()]);
    copies(&walk(&mut state, list).0)
}

#[test]
fn the_titles_frame_copies_nothing() {
    let mut state = settled();
    let lit = [TEST_OFF, pass(PLANE), DRAW, END];
    for _ in 0..3 {
        for _ in 0..2 {
            let (edits, did) = walk(&mut state, &[RUN, uav_end(), RUN]);
            assert_eq!(did, [Did::LeftOut]);
            assert_eq!(copies(&edits), (vec![], vec![]));
            let left = edited(vec![RUN, uav_end(), RUN], edits);
            assert!(matches!(left[..], [Command::Dispatch { .. }, Command::Barrier(_), Command::Dispatch { .. }]));
        }
        assert!(walk(&mut state, &lit).0.is_empty());
        assert!(state.pairs[0].newest == Side::Twin);
    }
}

#[test]
fn a_draw_that_may_test_the_stencil_gets_the_plane_first() {
    assert_eq!(after_uav(&[TEST_ON, NO_WRITES, pass(PLANE), DRAW, DRAW, END]), (vec![3], vec![]));
    assert_eq!(after_uav(&[NO_WRITES, pass(PLANE), DRAW, END]), (vec![2], vec![]), "never set in this list");
    assert_eq!(after_uav(&[TEST_ON, NO_WRITES, pass(0x99), DRAW, END]), (vec![], vec![]), "another image");
    assert_eq!(after_uav(&[TEST_ON, NO_WRITES, pass(PLANE), END]), (vec![], vec![]), "no draw");
}

#[test]
fn a_draw_that_may_write_the_stencil_is_copied_back_after_its_pass() {
    assert_eq!(after_uav(&[TEST_ON, pass(PLANE), DRAW, DRAW, END, RUN]), (vec![2], vec![5]));
    assert_eq!(after_uav(&[TEST_ON, pass(PLANE), DRAW, END]), (vec![2], vec![4]), "at the end of the list");
    let keep = |faces| {
        Command::Dynamic(DynamicState::StencilOp {
            faces,
            fail: vk::StencilOp::KEEP,
            pass: vk::StencilOp::KEEP,
            depth_fail: vk::StencilOp::KEEP,
            compare: vk::CompareOp::EQUAL,
        })
    };
    let both = keep(vk::StencilFaceFlags::FRONT_AND_BACK);
    assert_eq!(after_uav(&[TEST_ON, both, pass(PLANE), DRAW, END, RUN]), (vec![3], vec![]));
    let front = keep(vk::StencilFaceFlags::FRONT);
    assert_eq!(after_uav(&[TEST_ON, front, pass(PLANE), DRAW, END, RUN]), (vec![3], vec![5]), "the back may write");
}

#[test]
fn a_clear_makes_the_plane_newest() {
    assert_eq!(after_uav(&[clear(Some(0)), RUN]), (vec![], vec![1]), "all of it: the twin's bytes are not needed");
    assert_eq!(after_uav(&[clear(None), RUN]), (vec![], vec![]), "depth only");
    // The clear of an open pass is not cut off from its draws.
    assert_eq!(after_uav(&[TEST_OFF, pass(PLANE), clear(Some(0)), DRAW, END, RUN]), (vec![], vec![5]));
}

#[test]
fn copies_of_the_images_count() {
    let image = |from: u64, to: u64| Command::CopyImage {
        from: handles::image(from),
        to: handles::image(to),
        extent: handles::extent(2560, 1440),
    };
    assert_eq!(after_uav(&[image(PLANE, 0x99)]), (vec![0], vec![]));
    assert_eq!(after_uav(&[image(0x99, PLANE), RUN]), (vec![0], vec![1]));
    let depth = Command::CopyDepthFromImage(copy_of(DepthCopyMode::Steps16, 0x11));
    assert_eq!(after_uav(&[depth, RUN]), (vec![], vec![]), "the depth plane alone");
}

#[test]
fn a_named_plane_and_shared_planes_keep_their_copies() {
    let mut state = settled();
    walk(&mut state, &[uav_end()]);
    state.plane_views.push(handles::image(PLANE));
    let (edits, did) = walk(&mut state, &[RUN, uav_end()]);
    assert_eq!(did, [Did::ForPlaneView, Did::KeptPlaneView]);
    assert_eq!(copies(&edits), (vec![0], vec![]));
    assert!(!edits.iter().any(|(_, e)| matches!(e, Edit::Remove)));

    let mut state = settled();
    state.made(&copy_of(DepthCopyMode::Stencil8, 0x12));
    state.pairs[1].newest = Side::Same;
    state.pairs[1].cleared = true;
    let (edits, did) = walk(&mut state, &[uav_end(), RUN]);
    assert_eq!(did, [Did::KeptShared, Did::Back], "the other twin follows the plane");
    assert!(!edits.iter().any(|(_, e)| matches!(e, Edit::Remove)));
}

#[test]
fn a_new_twin_starts_with_the_planes_stencil_and_a_dead_one_is_forgotten() {
    let mut state = settled();
    state.made(&copy_of(DepthCopyMode::Stencil8, TWIN));
    assert_eq!(state.pairs.len(), 1);
    let (edits, did) = walk(&mut state, &[RUN]);
    assert_eq!((copies(&edits), did), ((vec![], vec![0]), vec![Did::Cleared, Did::Back]));
    // A plane never written has nothing to copy: the bytes under the copy are the clear's, not the memory's.
    let [(0, Edit::Insert(Command::ClearColorImage { image, color, .. })), (0, Edit::Insert(Command::Barrier(_))), (0, Edit::Insert(Command::CopyDepthFromImage(back)))] =
        &edits[..]
    else {
        panic!("not a clear, its barrier and the copy")
    };
    assert_eq!((*image, *color), (handles::image(TWIN), [0.0; 4]));
    assert_eq!((back.src_format, back.dst_format, back.mode), (D24S8, vk::Format::R8_UINT, DepthCopyMode::Stencil8));
    state.pairs.clear();
    assert!(walk(&mut state, &[uav_end(), RUN]).0.is_empty(), "an unknown twin's copy stays");
}

#[test]
fn edits_land_before_their_command() {
    let old = vec![RUN, DRAW, END];
    let edits = vec![(0, Edit::Insert(TEST_ON)), (1, Edit::Remove), (1, Edit::Insert(TEST_OFF)), (3, Edit::Insert(RUN))];
    let new = edited(old, edits);
    assert!(matches!(
        new[..],
        [
            Command::Dynamic(DynamicState::StencilTest(true)),
            Command::Dispatch { .. },
            Command::Dynamic(DynamicState::StencilTest(false)),
            Command::EndRendering,
            Command::Dispatch { .. }
        ]
    ));
}

#[test]
fn only_a_plain_mask_with_uavs_is_served() {
    let plain = ViewShape::PLAIN;
    assert!(eligible(D24S8, 1, 1, 0x8030_0006, plain), "the lighting mask");
    assert!(!eligible(D24S8, 1, 1, 0x8030_0002, plain), "no unordered access");
    assert!(!eligible(D24S8, 2, 1, 4, plain));
    assert!(!eligible(D24S8, 1, 6, 4, plain));
    assert!(!eligible(vk::Format::D32_SFLOAT_S8_UINT, 1, 1, 4, plain), "the scene depth");
}

#[test]
fn every_decision_has_its_name() {
    assert_eq!(NAMES[Did::LeftOut as usize], "left_out");
    assert_eq!(NAMES[Did::KeptShared as usize], "kept.shared");
    assert_eq!(NAMES[Did::ForPlaneView as usize], "demand.plane_view");
    assert_eq!(NAMES[Did::Back as usize], "back");
    assert_eq!(NAMES[Did::Cleared as usize], "twin_cleared");
    assert_eq!(NAMES[Did::Refused as usize], "refused");
    assert_eq!(Did::Refused as usize + 1, NAMES.len());
}

/// One submission: what is owed from earlier ones, then its lists.
fn submit(state: &mut State, refused: &[(u64, u64)], list: &[Command]) -> Vec<Did> {
    let refused: Vec<_> = refused.iter().map(|&(from, to)| (handles::image(from), handles::image(to))).collect();
    let mut did = Vec::new();
    state.begin(&refused, |d| did.push(d));
    did.extend(walk(state, list).1);
    did
}

#[test]
fn a_twin_is_cleared_once() {
    let mut state = State::new();
    state.made(&copy_of(DepthCopyMode::Stencil8, TWIN));
    assert_eq!(submit(&mut state, &[], &[RUN]), [Did::Cleared, Did::Back]);
    assert_eq!(submit(&mut state, &[], &[RUN]), []);
}

#[test]
fn a_failed_submission_leaves_every_pair_as_it_was_before() {
    // The first back copy never ran: the twin still holds nothing and must not count as the truth.
    let mut state = State::new();
    state.made(&copy_of(DepthCopyMode::Stencil8, TWIN));
    submit(&mut state, &[], &[RUN]);
    state.failed();
    assert!(state.pairs[0].newest == Side::Plane && !state.pairs[0].cleared);
    assert_eq!(submit(&mut state, &[], &[RUN]), [Did::Cleared, Did::Back]);

    // A UAV write that ran, then a demand copy that did not.
    submit(&mut state, &[], &[uav_end()]);
    let test = [TEST_ON, NO_WRITES, pass(PLANE), DRAW, END];
    assert_eq!(submit(&mut state, &[], &test), [Did::ForDraw]);
    state.failed();
    assert_eq!(submit(&mut state, &[], &test), [Did::ForDraw]);

    // A UAV write that did not run leaves the plane as good as the twin.
    submit(&mut state, &[], &[uav_end()]);
    state.failed();
    assert_eq!(submit(&mut state, &[], &test), []);

    // A twin made between the submission and its failure keeps its own state.
    submit(&mut state, &[], &[uav_end()]);
    state.made(&copy_of(DepthCopyMode::Stencil8, TWIN));
    state.failed();
    assert!(state.pairs[0].newest == Side::Plane && !state.pairs[0].cleared);
}

#[test]
fn a_refused_copy_is_owed_again() {
    let test = [TEST_ON, NO_WRITES, pass(PLANE), DRAW, END];
    let mut state = settled();
    submit(&mut state, &[], &[uav_end()]);
    assert_eq!(submit(&mut state, &[], &test), [Did::ForDraw]);
    assert_eq!(submit(&mut state, &[(TWIN, PLANE)], &test), [Did::Refused, Did::ForDraw]);
    assert_eq!(submit(&mut state, &[], &test), []);

    assert_eq!(submit(&mut state, &[], &[clear(Some(0)), RUN]), [Did::Back]);
    assert_eq!(submit(&mut state, &[(PLANE, TWIN)], &[RUN]), [Did::Refused, Did::Back]);

    // The twin was written since: the lost copy back is of no use any more.
    submit(&mut state, &[], &[clear(Some(0)), RUN, uav_end()]);
    assert_eq!(submit(&mut state, &[(PLANE, TWIN)], &[RUN]), []);
    assert_eq!(submit(&mut state, &[(0x77, 0x78)], &[RUN]), [], "images of no pair");
}

#[test]
fn a_dead_plane_is_named_no_more() {
    let mut state = settled();
    state.plane_views.push(handles::image(PLANE));
    state.plane_views.push(handles::image(0x99));
    state.plane_gone(handles::image(PLANE));
    assert_eq!(state.plane_views, [handles::image(0x99)]);
    assert_eq!(submit(&mut state, &[], &[uav_end()]), [Did::LeftOut], "the handle's next image is served");
}

#[path = "twin_stencil_walk_tests.rs"]
mod walks;
