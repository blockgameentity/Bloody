//! A kept bind must be the pipeline `graphics_key` names: a wrong hit draws with the wrong one.

use super::super::super::{dual_source, quad_mask, test_shader_with_hash, topology};
use super::super::{TestReady, key_with_vertex};
use super::*;

/// `ONE + dst * SRC1_COLOR` (`dual_source_tests`).
const TRANSMISSION: u32 = 1 | 15 << 8 | 1 << 16 | 17 << 24 | 1 << 29 | 1 << 30;

fn shaders(stages: &[(&'static str, &str)]) -> Shaders {
    stages.iter().map(|&(stage, hash)| test_shader_with_hash(stage, hash)).collect::<Vec<_>>().into()
}

fn vs_ps() -> Shaders {
    shaders(&[("vertex", "5e1f000000000001"), ("pixel", "5e1f000000000002")])
}

fn base() -> State {
    State {
        formats: Some(Arc::new((vec![97, 37], Some(126)))),
        depth_stencil: Some([0b10, 0, 0]),
        topology: Some(topology::DEFAULT),
        int_inputs: 0b1,
        elements: vec![(42, 0, 0), (2, 16, 0)].into(),
        ..State::default()
    }
}

/// The key the old path asks `MADE` for, worked out without this module (as `slot_state` does).
fn old_key(draw: &State, shaders: &Shaders) -> u128 {
    let formats = draw.formats.as_ref().unwrap();
    let depth = formats.1.filter(|_| crate::pipeline::dynamic::uses_depth(draw));
    key_with_vertex(shaders, &formats.0, depth, draw.topology_class(), draw)
}

#[test]
fn every_input_of_the_key_alone_is_another_entry() {
    let _serial = crate::test_serial::lock();
    let (list, draw) = (vs_ps(), base());
    let shape = shape_of(&draw, &list).expect("a plain bind");
    let key = shape.key(&list);
    assert_eq!(key, old_key(&draw, &list));
    let keys = Keys::default();
    keys.keep(&list, shape, key, Made::default());
    assert_eq!(keys.find(&list, &shape).map(|e| e.key), Some(key));

    let formats = |color: &[i32], depth| Some(Arc::new((color.to_vec(), depth)));
    let mut varied = vec![
        ("a colour format", State { formats: formats(&[97, 44], Some(126)), ..base() }),
        ("the order of the targets", State { formats: formats(&[37, 97], Some(126)), ..base() }),
        ("a target fewer", State { formats: formats(&[97], Some(126)), ..base() }),
        ("an unused target more", State { formats: formats(&[97, 37, 0], Some(126)), ..base() }),
        ("the depth format", State { formats: formats(&[97, 37], Some(130)), ..base() }),
        ("no depth target", State { formats: formats(&[97, 37], None), ..base() }),
        ("depth and stencil tests off", State { depth_stencil: Some([0; 3]), ..base() }),
        ("the topology class", State { topology: Some(topology::RECTANGLES), ..base() }),
        ("which inputs are integers", State { int_inputs: 0b10, ..base() }),
        ("the element count", State { elements: vec![(42, 0, 0)].into(), ..base() }),
    ];
    if dual_source::supported() {
        varied.push(("dual source", State { blend: Some(TRANSMISSION), ..base() }));
    }
    for (what, draw) in &varied {
        let shape = shape_of(draw, &list).expect(what);
        assert_eq!(shape.key(&list), old_key(draw, &list), "{what}: the key of the old path");
        assert_ne!(shape.key(&list), key, "{what}: the key changes");
        assert!(keys.find(&list, &shape).is_none(), "{what}: a wrong hit");
    }

    for (what, stages) in [
        ("the pixel program", [("vertex", "5e1f000000000001"), ("pixel", "5e1f000000000003")]),
        ("the vertex program", [("vertex", "5e1f000000000004"), ("pixel", "5e1f000000000002")]),
        ("a stage", [("mesh", "5e1f000000000001"), ("pixel", "5e1f000000000002")]),
    ] {
        let other = shaders(&stages);
        assert_ne!(shape.key(&other), key, "{what}: the key changes");
        assert!(keys.find(&other, &shape).is_none(), "{what}: a wrong hit");
    }
}

#[test]
fn state_outside_the_key_is_the_same_entry() {
    let _serial = crate::test_serial::lock();
    let (list, draw) = (vs_ps(), base());
    let shape = shape_of(&draw, &list);
    for (what, draw) in [
        ("write masks", State { writes: vec![1, 2].into(), ..base() }),
        ("blend_rest", State { blend_rest: vec![0xe501_0504].into(), ..base() }),
        ("stride", State { stride: Some(24), ..base() }),
        ("raster", State { raster: Some(0x20_1a42), ..base() }),
        ("depth bias", State { depth_bias: Some([1, 2, 3]), ..base() }),
        ("depth clip", State { depth_clip: Some(false), ..base() }),
        ("the depth function", State { depth_stencil: Some([0b111_0110, 0, 0]), ..base() }),
    ] {
        assert_eq!(shape_of(&draw, &list), shape, "{what}");
        assert_eq!(old_key(&draw, &list), old_key(&base(), &list), "{what}: nor in the old key");
    }
}

#[test]
fn a_bind_of_other_shaders_or_of_nothing_takes_the_old_path() {
    let _serial = crate::test_serial::lock();
    let list = vs_ps();
    assert!(shape_of(&State { formats: None, ..base() }, &list).is_none(), "no pass yet");
    assert!(shape_of(&State { quad_bits: Some(0b0101), ..base() }, &list).is_none(), "a masked twin");
    assert!(shape_of(&base(), &Shaders::default()).is_none(), "no shaders");
    let nine = State { formats: Some(Arc::new((vec![37; TARGETS + 1], None))), ..base() };
    assert!(shape_of(&nine, &list).is_none(), "more targets than an entry holds");
    // The twin really is another pipeline.
    let shape = shape_of(&base(), &list).unwrap();
    let twin: Shaders = vec![list[0].clone(), quad_mask::twin_of(&list[1], 0b0101)].into();
    assert_ne!(shape.key(&twin), shape.key(&list));

    let vignette = shaders(&[("vertex", "5e1f000000000001"), ("pixel", "f3ac2a75307788f5")]);
    let was = crate::pipeline::pc_graphics::vignette_enabled();
    crate::pipeline::pc_graphics::set_vignette_enabled(false);
    let (off, swapped) = (shape_of(&base(), &vignette), crate::pipeline::pc_graphics::effective_shaders_opt(&vignette));
    crate::pipeline::pc_graphics::set_vignette_enabled(was);
    assert_eq!(off.is_none(), swapped.is_some(), "a vignette twin");
}

#[test]
fn a_pending_pipeline_is_not_kept() {
    let _serial = crate::test_serial::lock();
    // Answers every bind while its slot stays empty, as a prelinked pipeline may.
    let _ready = TestReady::new();
    let (list, draw, keys) = (vs_ps(), base(), Keys::default());
    assert!(bind_kept(&draw, &list, &keys).is_some());
    assert!(existing_slot_for(old_key(&draw, &list)).is_some_and(|slot| !slot.is_ready()));
    assert!(keys.0.iter().all(|place| place.get().is_none()));
    // An entry whose pipeline was evicted answers nothing itself: the old path does.
    let shape = shape_of(&draw, &list).unwrap();
    keys.keep(&list, shape, shape.key(&list), Made::default());
    let before = HITS.get();
    assert!(bind_kept(&draw, &list, &keys).is_some());
    assert_eq!(HITS.get(), before);
}

#[test]
fn a_full_pipeline_keeps_what_it_has() {
    let _serial = crate::test_serial::lock();
    let (list, keys) = (vs_ps(), Keys::default());
    let shapes: Vec<Shape> = (0..PASSES as i32 + 1)
        .map(|n| {
            let draw = State { formats: Some(Arc::new((vec![30 + n], None))), ..base() };
            shape_of(&draw, &list).unwrap()
        })
        .collect();
    for (n, shape) in shapes.iter().enumerate() {
        assert_eq!(keys.is_full(), n == PASSES);
        keys.keep(&list, *shape, shape.key(&list), Made::default());
    }
    for (n, shape) in shapes.iter().enumerate() {
        assert_eq!(keys.find(&list, shape).map(|e| e.key), (n < PASSES).then(|| shape.key(&list)));
    }
}

/// `cargo nextest run -p victory-gpu --release bench_kept_keys --run-ignored only --no-capture`: naming the slot of a
/// bind, by the key's digest and by the kept entries, over a run's ~1.7k keys in a scattered order.
#[test]
#[ignore]
fn bench_kept_keys() {
    let _serial = crate::test_serial::lock();
    let draws: Vec<State> = [Some(126), None].map(|d| State { formats: Some(Arc::new((vec![97, 37, 37, 97], d))), ..base() }).into();
    let pipelines: Vec<(Shaders, Keys)> = (0..850u64)
        .map(|n| {
            let hash = |stage: u64| format!("{:016x}", (n * 2 + stage + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let list = shaders(&[("mesh", &hash(0)), ("pixel", &hash(1))]);
            let keys = Keys::default();
            for draw in &draws {
                let shape = shape_of(draw, &list).unwrap();
                let key = shape.key(&list);
                keys.keep(&list, shape, key, super::super::slot_for(key));
            }
            (list, keys)
        })
        .collect();
    let order: Vec<(usize, usize)> = (0..200_000usize).map(|i| (i.wrapping_mul(2_654_435_761) >> 7).wrapping_rem(1700)).map(|i| (i / 2, i % 2)).collect();
    let time = |op: &dyn Fn(&State, &(Shaders, Keys)) -> bool| {
        let t0 = std::time::Instant::now();
        assert!(order.iter().all(|&(p, d)| op(&draws[d], &pipelines[p])));
        t0.elapsed().as_nanos() as f64 / order.len() as f64
    };
    let mut best = [f64::MAX; 2];
    for _ in 0..10 {
        best[0] = best[0].min(time(&|draw, (list, _)| {
            let shape = shape_of(draw, list).unwrap();
            existing_slot_for(shape.key(list)).is_some()
        }));
        best[1] = best[1].min(time(&|draw, (list, keys)| shape_of(draw, list).and_then(|shape| keys.find(list, &shape)).is_some()));
    }
    println!("slot of a bind: by digest {:.0} ns, kept {:.0} ns", best[0], best[1]);
}
