use super::*;

const COMPARES: [vk::CompareOp; 8] = [
    vk::CompareOp::NEVER,
    vk::CompareOp::LESS,
    vk::CompareOp::EQUAL,
    vk::CompareOp::LESS_OR_EQUAL,
    vk::CompareOp::GREATER,
    vk::CompareOp::NOT_EQUAL,
    vk::CompareOp::GREATER_OR_EQUAL,
    vk::CompareOp::ALWAYS,
];
const OPS: [vk::StencilOp; 8] = [
    vk::StencilOp::KEEP,
    vk::StencilOp::ZERO,
    vk::StencilOp::REPLACE,
    vk::StencilOp::INCREMENT_AND_CLAMP,
    vk::StencilOp::DECREMENT_AND_CLAMP,
    vk::StencilOp::INVERT,
    vk::StencilOp::INCREMENT_AND_WRAP,
    vk::StencilOp::DECREMENT_AND_WRAP,
];
const KEEP: Face =
    Face { fail: vk::StencilOp::KEEP, pass: vk::StencilOp::KEEP, depth_fail: vk::StencilOp::KEEP, compare: vk::CompareOp::ALWAYS };
const REFERENCE: u8 = 2;

fn compare(op: vk::CompareOp, new: u8, old: u8) -> bool {
    match op {
        vk::CompareOp::NEVER => false,
        vk::CompareOp::LESS => new < old,
        vk::CompareOp::EQUAL => new == old,
        vk::CompareOp::LESS_OR_EQUAL => new <= old,
        vk::CompareOp::GREATER => new > old,
        vk::CompareOp::NOT_EQUAL => new != old,
        vk::CompareOp::GREATER_OR_EQUAL => new >= old,
        _ => true,
    }
}

fn stencil_op(op: vk::StencilOp, s: u8) -> u8 {
    match op {
        vk::StencilOp::ZERO => 0,
        vk::StencilOp::REPLACE => REFERENCE,
        vk::StencilOp::INCREMENT_AND_CLAMP => s.saturating_add(1),
        vk::StencilOp::DECREMENT_AND_CLAMP => s.saturating_sub(1),
        vk::StencilOp::INVERT => !s,
        vk::StencilOp::INCREMENT_AND_WRAP => s.wrapping_add(1),
        vk::StencilOp::DECREMENT_AND_WRAP => s.wrapping_sub(1),
        _ => s,
    }
}

/// One draw at one sample: its fragments `(depth, front face)` in order.
fn draw(state: &State, (mut d, mut s): (u8, u8), fragments: &[(u8, bool)]) -> (u8, u8) {
    let (test, write, stencil) = (state.test.unwrap(), state.write.unwrap(), state.stencil.unwrap());
    let mask = state.write_mask.unwrap() as u8;
    for &(z, front) in fragments {
        let face = if front { state.front } else { state.back }.unwrap();
        let op = if stencil && !compare(face.compare, REFERENCE, s) {
            face.fail
        } else if test && !compare(state.compare.unwrap(), z, d) {
            face.depth_fail
        } else {
            if test && write {
                d = z;
            }
            face.pass
        };
        if stencil {
            s = s & !mask | stencil_op(op, s) & mask;
        }
    }
    (d, s)
}

/// Every list of up to three fragments at three depths, all of one face or of alternating faces.
fn lists() -> Vec<Vec<(u8, bool)>> {
    let mut out = vec![vec![]];
    for faces in [[true; 3], [false; 3], [true, false, true]] {
        for n in 1..=3usize {
            for code in 0..3u32.pow(n as u32) {
                out.push((0..n).map(|i| ((code / 3u32.pow(i as u32) % 3) as u8, faces[i])).collect());
            }
        }
    }
    out
}

/// Whether a second draw (so any number of them) leaves every sample as the first did.
fn holds(state: &State, lists: &[Vec<(u8, bool)>]) -> bool {
    lists.iter().all(|f| {
        (0..3u8).all(|d| {
            [0u8, 1, REFERENCE, 0xff].iter().all(|&s| {
                let once = draw(state, (d, s), f);
                draw(state, once, f) == once
            })
        })
    })
}

fn state(test: bool, write: bool, op: vk::CompareOp, front: Face, back: Face, mask: u32) -> State {
    State {
        test: Some(test),
        write: Some(write),
        compare: Some(op),
        bounds: false,
        stencil: Some(true),
        front: Some(front),
        back: Some(back),
        write_mask: Some(mask),
    }
}

fn faces() -> Vec<Face> {
    let mut out = Vec::new();
    for compare in COMPARES {
        for fail in OPS {
            for pass in OPS {
                for depth_fail in OPS {
                    out.push(Face { fail, pass, depth_fail, compare });
                }
            }
        }
    }
    out
}

#[test]
fn every_accepted_state_draws_the_same_picture_again() {
    let lists = lists();
    let mut accepted = 0;
    for (test, write) in [(false, false), (true, false), (true, true)] {
        for op in COMPARES {
            for face in faces() {
                let s = state(test, write, op, face, face, 0xff);
                if s.repeats().is_ok() {
                    accepted += 1;
                    assert!(holds(&s, &lists), "{s:?}");
                }
            }
            // No stencil bit is written: any ops, and faces that differ.
            for pass in OPS {
                let odd = Face { fail: pass, pass, depth_fail: pass, compare: vk::CompareOp::EQUAL };
                let s = state(test, write, op, KEEP, odd, 0);
                assert!(s.repeats().is_ok());
                assert!(holds(&s, &lists), "{s:?}");
                let off = State { stencil: Some(false), write_mask: Some(0xff), ..s };
                assert!(off.repeats().is_ok());
                assert!(holds(&off, &lists), "{off:?}");
            }
            // Kept stencil read by faces with different compares.
            for compare in COMPARES {
                let s = state(test, write, op, KEEP, Face { compare, ..KEEP }, 0xff);
                assert!(s.repeats().is_ok());
                assert!(holds(&s, &lists), "{s:?}");
            }
        }
    }
    // Per depth state: 8 compares that keep, and 8 fail ops (never run) x 2 pass ops x 2 depth-fail ops.
    assert_eq!(accepted, 3 * 8 * (8 + 32));
}

#[test]
fn the_refused_stencil_writes_do_change_the_picture() {
    let lists = lists();
    let less = |face, back| state(true, true, vk::CompareOp::LESS, face, back, 0xff);
    // Under `LESS` the repeat of these would fail the depth test and change nothing: equal depths must pass.
    for pass in &OPS[3..] {
        let face = Face { pass: *pass, ..KEEP };
        let s = state(true, true, vk::CompareOp::LESS_OR_EQUAL, face, face, 0xff);
        assert!(s.repeats().is_err());
        assert!(!holds(&s, &lists), "{pass:?}");
    }
    for (pass, depth_fail) in [(vk::StencilOp::KEEP, vk::StencilOp::REPLACE), (vk::StencilOp::REPLACE, vk::StencilOp::ZERO)] {
        let face = Face { pass, depth_fail, ..KEEP };
        assert!(less(face, face).repeats().is_err());
        assert!(!holds(&less(face, face), &lists));
    }
    let set = Face { pass: vk::StencilOp::REPLACE, ..KEEP };
    assert!(less(set, KEEP).repeats().is_err(), "faces that differ");
}

#[test]
fn state_the_stream_did_not_set_and_depth_bounds_are_refused() {
    let mut s = State::default();
    assert!(s.repeats().is_err());
    for d in crate::dynamic::depth_stencil_states(None, true, vk::CompareOp::LESS_OR_EQUAL) {
        assert!(s.repeats().is_err());
        s.note(&d);
        if matches!(d, DynamicState::StencilTest(false)) {
            break;
        }
    }
    assert_eq!(s.repeats(), Ok(false));
    s.note(&DynamicState::DepthCompare(vk::CompareOp::LESS));
    assert_eq!(s.repeats(), Ok(true), "the repeat fails where the first passed");
    s.note(&DynamicState::DepthWrite(false));
    assert_eq!(s.repeats(), Ok(false));
    s.note(&DynamicState::DepthBoundsTest(true));
    assert!(s.repeats().is_err());
}

fn probe() -> Probe {
    let mut p = Probe { on: true, state: State::default(), pipeline: vk::Pipeline::null(), queries: 0, conditional: false };
    for d in crate::dynamic::depth_stencil_states(None, true, vk::CompareOp::GREATER_OR_EQUAL) {
        p.note(&Command::Dynamic(d));
    }
    p
}

fn depth_pass() -> OpenPass {
    OpenPass {
        depth: Some((vk::Image::null(), vk::Format::D32_SFLOAT)),
        depth_view: Some(vk::ImageView::null()),
        ..OpenPass::default()
    }
}

#[test]
fn only_mesh_draws_of_depth_only_passes_outside_queries_are_probed() {
    let mesh = Command::DrawMeshTasks { x: 1, y: 1, z: 1 };
    let mut p = probe();
    assert_eq!(p.accepts(&mesh, &depth_pass()), Ok(false));
    let vertex = Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 };
    assert!(p.accepts(&vertex, &depth_pass()).is_err());
    assert!(p.accepts(&mesh, &OpenPass::default()).is_err(), "no depth");
    let mut colour = depth_pass();
    colour.color.push((vk::Image::null(), vk::Format::R8G8B8A8_UNORM));
    assert!(p.accepts(&mesh, &colour).is_err());

    let pool = vk::QueryPool::null();
    p.note(&Command::BeginQuery { pool, index: 0, precise: false });
    assert!(p.accepts(&mesh, &depth_pass()).is_err());
    p.note(&Command::EndQuery { pool, index: 0 });
    assert!(p.accepts(&mesh, &depth_pass()).is_ok());
    p.note(&Command::BeginConditional { buffer: vk::Buffer::null(), offset: 0, inverted: false });
    assert!(p.accepts(&mesh, &depth_pass()).is_err());
}

#[test]
fn a_handle_that_comes_back_for_a_program_that_writes_is_forgotten() {
    let known = |raw: u64| SEEN.lock().as_ref().is_some_and(|m| m.contains_key(&raw));
    let raw = 0x7f12_0000_1230;
    let p = vk::Pipeline::from_raw(raw);
    program(p, true);
    assert!(known(raw));
    program(p, false);
    assert!(!known(raw));
}

#[test]
fn a_draws_label_splits_into_part_and_pipeline() {
    let p = 0x7f12_3456_789a_u64;
    let names = ["draw cold", "draw warm", "draw twice", "draw mesh", "draw empty", "draw after"];
    for ((part, _), name) in STEPS.iter().zip(names) {
        assert_eq!(super::super::split(p | DRAW | part), (Some(name), p));
        assert_eq!(super::super::split(p | DRAW | FEWER | part), (Some(name), p));
        assert_eq!(crate::mark_kinds::name(p | DRAW | part), None);
    }
    assert_eq!(super::super::split(crate::mark_kinds::BARRIER).0, None, "part 5 alone is a mark kind");
}
