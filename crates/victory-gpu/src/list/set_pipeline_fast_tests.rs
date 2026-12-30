//! Parity tests and pinned-core microbenchmark for `set_pipeline_fast` (`VICTORY_RECORD_FAST_V3=1`).

use super::*;
use crate::pipeline::{test_shader_with_hash, topology};
use ash::vk;

fn make_shaders(vs: &str, ps: &str) -> Shaders {
    vec![test_shader_with_hash("vertex", vs), test_shader_with_hash("pixel", ps)].into()
}

fn base_state() -> State {
    State {
        formats: Some(Arc::new((vec![97, 37], Some(126)))),
        depth_stencil: Some([0b10, 0, 0]),
        topology: Some(topology::DEFAULT),
        int_inputs: 0b1,
        elements: vec![(42, 0, 0), (2, 16, 0)].into(),
        ..State::default()
    }
}

fn bind_cmd(raw: u64) -> Command {
    Command::BindPipeline {
        point: vk::PipelineBindPoint::GRAPHICS,
        pipeline: <vk::Pipeline as vk::Handle>::from_raw(raw),
        layout: vk::PipelineLayout::null(),
    }
}

fn pipeline_raw(cmd: Option<Command>) -> Option<u64> {
    match cmd {
        Some(Command::BindPipeline { pipeline, .. }) => Some(vk::Handle::as_raw(pipeline)),
        _ => None,
    }
}

struct Guard;
impl Drop for Guard {
    fn drop(&mut self) {
        clear_for_test();
        super::super::roots::fast_v3::force_for_test(None);
    }
}

#[test]
fn memo_misses_when_off_and_hits_only_on_exact_shape_and_ttl() {
    let _serial = crate::test_serial::lock();
    let _guard = Guard;
    clear_for_test();
    let shaders = make_shaders("aa00000000000001", "bb00000000000002");
    let draw = base_state();
    let cmd = bind_cmd(0x1234);

    // Off by default.
    super::super::roots::fast_v3::force_for_test(Some(false));
    remember_at(&draw, &shaders, false, &cmd, 100);
    assert!(try_bind_at(&draw, &shaders, false, 100, 64).is_none());

    // On: caches and hits inside TTL.
    super::super::roots::fast_v3::force_for_test(Some(true));
    remember_at(&draw, &shaders, false, &cmd, 100);
    assert_eq!(pipeline_raw(try_bind_at(&draw, &shaders, false, 100, 64)), Some(0x1234));
    assert_eq!(pipeline_raw(try_bind_at(&draw, &shaders, false, 163, 64)), Some(0x1234));
    // Expires at TTL boundary and rejects backwards frame.
    assert!(try_bind_at(&draw, &shaders, false, 164, 64).is_none());
    assert!(try_bind_at(&draw, &shaders, false, 99, 64).is_none());

    // Dynamic state outside the key still hits.
    let dynamic_diff = State {
        stride: Some(32),
        writes: vec![0x3, 0xf].into(),
        raster: Some(0x20_1a42),
        ..base_state()
    };
    let same_fmts = State { formats: draw.formats.clone(), ..dynamic_diff };
    assert_eq!(pipeline_raw(try_bind_at(&same_fmts, &shaders, false, 101, 64)), Some(0x1234));

    // Every key-affecting field misses.
    let other_shaders = make_shaders("aa00000000000003", "bb00000000000002");
    assert!(try_bind_at(&draw, &other_shaders, false, 101, 64).is_none());
    assert!(try_bind_at(&draw, &shaders, true, 101, 64).is_none());
    let varied = [
        State { formats: Some(Arc::new((vec![97, 44], Some(126)))), ..base_state() },
        State { formats: Some(Arc::new((vec![97, 37], Some(130)))), ..base_state() },
        State { formats: Some(Arc::new((vec![97, 37], None))), ..base_state() },
        State { formats: draw.formats.clone(), depth_stencil: Some([0; 3]), ..base_state() },
        State { formats: draw.formats.clone(), topology: Some(topology::RECTANGLES), ..base_state() },
        State { formats: draw.formats.clone(), int_inputs: 0b10, ..base_state() },
        State { formats: draw.formats.clone(), elements: vec![(42, 0, 0)].into(), ..base_state() },
        State { formats: draw.formats.clone(), quad_bits: Some(0b0101), ..base_state() },
        State { formats: None, ..base_state() },
    ];
    for v in &varied {
        assert!(try_bind_at(v, &shaders, false, 101, 64).is_none());
    }
}

#[test]
fn two_way_set_associativity_survives_hash_collision() {
    let _serial = crate::test_serial::lock();
    let _guard = Guard;
    clear_for_test();
    super::super::roots::fast_v3::force_for_test(Some(true));
    let fmts = Arc::new((vec![97, 37], Some(126)));
    let topo = topology::DEFAULT;
    let first_shaders = make_shaders("aa00000000000010", "bb00000000000010");
    let target_idx = slot_of(
        Arc::as_ptr(&first_shaders).cast::<()>() as usize,
        Arc::as_ptr(&fmts).cast::<()>() as usize,
        State { topology: Some(topo), ..State::default() }.topology_class(),
    );
    let mut second_shaders = None;
    let mut kept_probes = Vec::new();
    for i in 1..10_000u64 {
        let s = make_shaders(&format!("aa0000000001{i:04x}"), &format!("bb0000000001{i:04x}"));
        let idx = slot_of(
            Arc::as_ptr(&s).cast::<()>() as usize,
            Arc::as_ptr(&fmts).cast::<()>() as usize,
            State { topology: Some(topo), ..State::default() }.topology_class(),
        );
        if idx == target_idx {
            second_shaders = Some(s);
            break;
        }
        kept_probes.push(s);
    }
    let second_shaders = second_shaders.expect("find colliding set index");
    let draw = State { formats: Some(fmts), ..base_state() };
    remember_at(&draw, &first_shaders, false, &bind_cmd(0x1111), 10);
    remember_at(&draw, &second_shaders, false, &bind_cmd(0x2222), 10);

    let c0 = counters_for_test();
    assert_eq!(pipeline_raw(try_bind_at(&draw, &first_shaders, false, 11, 64)), Some(0x1111));
    assert_eq!(pipeline_raw(try_bind_at(&draw, &second_shaders, false, 11, 64)), Some(0x2222));
    assert_eq!(pipeline_raw(try_bind_at(&draw, &first_shaders, false, 11, 64)), Some(0x1111));
    let c1 = counters_for_test();
    assert_eq!(c1.0 - c0.0, 3, "both colliding pipelines must hit in 2-way set");
    assert_eq!(c1.1 - c0.1, 0, "no conflict miss");
    assert_eq!(c1.2 - c0.2, 3, "all hits use raw blend/depth fast path");
    assert!(c1.3 - c0.3 >= 1, "way 1 must be exercised");

    // In-place TTL refresh of first_shaders must not evict second_shaders.
    remember_at(&draw, &first_shaders, false, &bind_cmd(0x3333), 50);
    assert_eq!(pipeline_raw(try_bind_at(&draw, &first_shaders, false, 51, 64)), Some(0x3333));
    assert_eq!(pipeline_raw(try_bind_at(&draw, &second_shaders, false, 51, 64)), Some(0x2222));
}

#[test]
fn raw_blend_depth_fast_hit_and_lazy_fallback() {
    let _serial = crate::test_serial::lock();
    let _guard = Guard;
    clear_for_test();
    super::super::roots::fast_v3::force_for_test(Some(true));
    let shaders = make_shaders("ee00000000000001", "ff00000000000002");
    let draw = State { blend: Some(0), depth_stencil: Some([0b10, 0, 0]), ..base_state() };
    remember_at(&draw, &shaders, false, &bind_cmd(0x5555), 10);

    // Exact raw blend & depth_stencil takes the zero-decode fast path.
    let c0 = counters_for_test();
    assert_eq!(pipeline_raw(try_bind_at(&draw, &shaders, false, 11, 64)), Some(0x5555));
    let c1 = counters_for_test();
    assert_eq!((c1.0 - c0.0, c1.2 - c0.2), (1, 1));

    // Different non-dual blend (still no SRC1_*) hits via lazy decode without incrementing raw_hit.
    let other_blend = State { formats: draw.formats.clone(), blend: None, ..draw.clone() };
    let c2 = counters_for_test();
    assert_eq!(pipeline_raw(try_bind_at(&other_blend, &shaders, false, 11, 64)), Some(0x5555));
    let c3 = counters_for_test();
    assert_eq!((c3.0 - c2.0, c3.2 - c2.2), (1, 0));
}

#[test]
fn memo_refuses_non_bind_pipeline_commands() {
    let _serial = crate::test_serial::lock();
    let _guard = Guard;
    clear_for_test();
    super::super::roots::fast_v3::force_for_test(Some(true));
    let shaders = make_shaders("cc00000000000001", "dd00000000000002");
    let draw = base_state();
    remember_at(&draw, &shaders, false, &Command::Barrier(Vec::new()), 10);
    assert!(try_bind_at(&draw, &shaders, false, 10, 64).is_none());
    remember_at(&draw, &shaders, false, &Command::unbind(victory_vulkan::stream::handles::graphics()), 10);
    assert!(try_bind_at(&draw, &shaders, false, 10, 64).is_none());
}

#[test]
#[ignore = "timing: compares bind_command (xxh3+MADE) vs set_pipeline_fast memo on pinned core"]
fn bench_set_pipeline_key_vs_fast_v3() {
    use std::time::Instant;
    let _serial = crate::test_serial::lock();
    let _guard = Guard;
    let _ready = crate::pipeline::vulkan::TestReady::new();
    let fmts = Arc::new((vec![97, 37, 28], Some(126)));
    let pairs: Vec<(Shaders, State)> = (0..64u64)
        .map(|i| {
            let s = make_shaders(&format!("100000000000{i:04x}"), &format!("200000000000{i:04x}"));
            let d = State {
                formats: Some(Arc::clone(&fmts)),
                depth_stencil: Some([0b10, 0, 0]),
                topology: Some(topology::DEFAULT),
                int_inputs: 0,
                elements: vec![(42, 0, 0)].into(),
                ..State::default()
            };
            (s, d)
        })
        .collect();
    let iters = 200_000usize;

    // Baseline: `bind_command` (runs `graphics_key` xxh3_128 + MADE lookup every call).
    super::super::roots::fast_v3::force_for_test(Some(false));
    for (s, d) in &pairs {
        let _ = crate::pipeline::vulkan::bind_command(d, s);
    }
    let t0 = Instant::now();
    let mut hits_off = 0u64;
    for i in 0..iters {
        let (s, d) = &pairs[i & 63];
        if crate::pipeline::vulkan::bind_command(d, s).is_some() {
            hits_off += 1;
        }
    }
    let off_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

    // Fast V3: TLS memo hit.
    clear_for_test();
    super::super::roots::fast_v3::force_for_test(Some(true));
    for (i, (s, d)) in pairs.iter().enumerate() {
        remember_at(d, s, false, &bind_cmd(0x4000 + i as u64), 1);
    }
    let t1 = Instant::now();
    let mut hits_on = 0u64;
    for i in 0..iters {
        let (s, d) = &pairs[i & 63];
        if try_bind_at(d, s, false, 2, 64).is_some() {
            hits_on += 1;
        }
    }
    let on_ns = t1.elapsed().as_nanos() as f64 / iters as f64;
    assert_eq!(hits_off, iters as u64);
    assert_eq!(hits_on, iters as u64);
    eprintln!(
        "BENCH set_pipeline.key (64 pipelines, {iters} iters): baseline={off_ns:.1} ns/call  fast_v3={on_ns:.1} ns/call  speedup={:.2}x",
        off_ns / on_ns.max(0.1)
    );

    // 256-pipeline stress (2-way associativity + raw blend/depth fast path).
    let pairs256: Vec<(Shaders, State)> = (0..256u64)
        .map(|i| {
            let s = make_shaders(&format!("300000000000{i:04x}"), &format!("400000000000{i:04x}"));
            let d = State {
                formats: Some(Arc::clone(&fmts)),
                blend: Some(0),
                depth_stencil: Some([0b10, 0, 0]),
                topology: Some(topology::DEFAULT),
                int_inputs: 0,
                elements: vec![(42, 0, 0)].into(),
                ..State::default()
            };
            (s, d)
        })
        .collect();
    clear_for_test();
    for (i, (s, d)) in pairs256.iter().enumerate() {
        remember_at(d, s, false, &bind_cmd(0x8000 + i as u64), 1);
    }
    let c0 = counters_for_test();
    let t2 = Instant::now();
    let mut hits256 = 0u64;
    for i in 0..iters {
        let (s, d) = &pairs256[i & 255];
        if try_bind_at(d, s, false, 2, 64).is_some() {
            hits256 += 1;
        }
    }
    let ns256 = t2.elapsed().as_nanos() as f64 / iters as f64;
    let c1 = counters_for_test();
    eprintln!(
        "BENCH set_pipeline.key (256 pipelines, {iters} iters): fast_v3={ns256:.1} ns/call  hit={}/{} ({:.1}%)  raw_hit={}  way1_hit={}",
        hits256,
        iters,
        100.0 * hits256 as f64 / iters as f64,
        c1.2 - c0.2,
        c1.3 - c0.3,
    );
}
