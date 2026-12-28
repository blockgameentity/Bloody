//! Random hook sequences record the same streams and leave the same draw state with the
//! bind-hook switches on as with them off.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use crate::list::state;
use crate::object::This;
use victory_vulkan::stream::Command;

fn force(to: u8) {
    crate::mesh_fallback::MEMO.force.store(to, Relaxed);
    crate::pipeline::draw_state::SHARDED.force.store(to, Relaxed);
}

#[repr(C)]
struct View {
    address: u64,
    size: u32,
    stride: u32,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self, below: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % below
    }
}

/// What a recorded command says, as far as these hooks vary it (`Command` has no `Debug`).
fn said(command: &Command) -> String {
    match command {
        Command::Dynamic(state) => format!("{state:?}"),
        Command::Dispatch { x, y, z, .. } => format!("dispatch {x} {y} {z}"),
        other => other.name().to_owned(),
    }
}

/// Runs `steps` random hooks over four lists and says what each list recorded and holds.
fn record(seed: u64, steps: usize, pipelines: &[usize]) -> Vec<String> {
    record_noting(seed, steps, pipelines, 17, false)
}

/// [`record`], with the held state said every `every` steps; with `refuse`, a bind in four finds no pipeline
/// (the caller holds no `TestReady`).
fn record_noting(seed: u64, steps: usize, pipelines: &[usize], every: usize, refuse: bool) -> Vec<String> {
    let lists: Vec<*mut crate::list::List> =
        (0..4).map(|_| Box::into_raw(crate::list::boxed(0, std::ptr::null(), false))).collect();
    let mut rng = Rng(seed);
    let mut out = Vec::new();
    for step in 0..steps {
        let at = rng.next(lists.len() as u64) as usize;
        let this: This = lists[at].cast_const().cast();
        match rng.next(14) {
            0..=2 => {
                let _ready = (refuse && rng.next(4) != 0).then(crate::pipeline::vulkan::TestReady::new);
                crate::list::set_pipeline(this, pipelines[rng.next(pipelines.len() as u64) as usize] as This);
            }
            3 => state::topology(this, [1, 3, 4, 5, 17][rng.next(5) as usize]),
            4 => {
                let factor = [rng.next(2) as f32; 4];
                let factor = if rng.next(3) == 0 { std::ptr::null() } else { &raw const factor };
                state::blend_factor(this, factor);
            }
            5 => crate::pipeline::draw_state::edit(this, |d| {
                let color = [vec![97], vec![37, 97], vec![13]][rng.next(3) as usize].clone();
                d.formats = Some(Arc::new((color, (rng.next(2) == 0).then_some(126))));
            }),
            6 => {
                let view = View { address: 0, size: 256, stride: [0, 16, 24, 32][rng.next(4) as usize] };
                crate::list::views::vertex_buffers(this, 0, 1, (&raw const view).cast());
            }
            7 => state::graphics_constants(this, 0, 2, [1u32, 2].as_ptr(), 0),
            8 => state::dispatch(this, 1, 2, 3),
            9 => state::dispatch_mesh(this, 1, 1, 1),
            10 => state::root_cbv(this, 1, 0),
            // The state words only a pipeline sets, changed under the bound one, then what a
            // change of state sends.
            11 | 12 => {
                crate::pipeline::draw_state::edit(this, |d| {
                    d.blend = [None, Some(0xe5010504), Some(0x80000000)][rng.next(3) as usize];
                    let writes: [Arc<[u8]>; 3] = [Arc::from([]), Arc::from([0xfu8; 8]), Arc::from([7u8, 8])];
                    d.writes = writes[rng.next(3) as usize].clone();
                    d.depth_stencil = [None, Some([0x2f1, 0, 0x01ffff00]), Some([0, 0, 0])][rng.next(3) as usize];
                    d.raster = [None, Some(0x20_1a40), Some(0x20_1a42)][rng.next(3) as usize];
                    d.depth_bias = [None, Some([1.0f32, 0.0, 1.0].map(f32::to_bits))][rng.next(2) as usize];
                    d.depth_clip = [None, Some(false), Some(true)][rng.next(3) as usize];
                    d.depth_bounds = [None, Some([0.25f32.to_bits(), 0.75f32.to_bits()])][rng.next(2) as usize];
                });
                let sent = crate::pipeline::dynamic::delta(this);
                if let Some(mut l) = crate::list::vulkan(this) {
                    l.stream_mut().extend(sent);
                }
            }
            _ => {
                if rng.next(6) == 0 {
                    crate::pipeline::draw_state::reset(this);
                } else {
                    crate::pipeline::draw_state::note_pass_open(this);
                }
            }
        }
        if step % every == 0 {
            let draw = crate::pipeline::draw_state::snapshot(this);
            out.push(format!(
                "{step} {at} {:?} {:?} {:?} {:?} {:?} {} {:?} {:?} {:#x} {:?} {:?}",
                draw.topology,
                draw.stride,
                draw.formats,
                draw.blend_factor,
                draw.sent,
                draw.opens.len(),
                draw.state_gen,
                draw.sent_gen,
                draw.dirty_mask,
                draw.bind_topology,
                draw.bind.as_ref().map(|(command, shaders)| (said(command), shaders.as_ptr())),
            ));
        }
    }
    for (at, list) in lists.into_iter().enumerate() {
        let this: This = list.cast_const().cast();
        if let Some(l) = crate::list::vulkan(this) {
            out.push(format!("list {at}: {}", l.stream().commands().iter().map(said).collect::<Vec<_>>().join("; ")));
        }
        out.push(format!("nulls {at}: {}", crate::pipeline::draw_state::take_null_binds(this).len()));
        crate::pipeline::draw_state::reset(this);
        // SAFETY: made by `Box::into_raw` above and used by this thread only.
        drop(unsafe { Box::from_raw(list) });
    }
    out
}

#[test]
fn random_hook_sequences_record_the_same_with_the_cuts_on_and_off() {
    let _serial = crate::test_serial::lock();
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let _ready = crate::pipeline::vulkan::TestReady::new();
    let mut pipelines: Vec<usize> = Vec::new();
    for seed in [0x91u8, 0x92] {
        pipelines.push(crate::pipeline::tests_graphics_pipeline(&["vertex", "pixel"], seed) as usize);
        pipelines.push(crate::pipeline::tests_graphics_pipeline(&["mesh", "pixel"], seed + 8) as usize);
        pipelines.push(crate::pipeline::tests_compute_pipeline(&[seed; 64]) as usize);
    }
    // A vertex shader with inputs, so a stride makes a vertex input.
    for seed in [0x93u8, 0x94] {
        let p = crate::pipeline::tests_graphics_pipeline(&["vertex", "pixel"], seed);
        for shader in crate::pipeline::shaders_of(p).iter().filter(|s| s.stage == "vertex") {
            shader.set_inputs(&[(0, 3), (1, 4)]);
        }
        pipelines.push(p as usize);
    }
    for seed in 1..=8u64 {
        force(2);
        let old = record(seed * 0x9e37_79b9, 600, &pipelines);
        force(1);
        let new = record(seed * 0x9e37_79b9, 600, &pipelines);
        force(0);
        assert_eq!(old.len(), new.len(), "seed {seed}");
        for (a, b) in old.iter().zip(&new) {
            assert_eq!(a, b, "seed {seed}");
        }
        assert!(old.iter().any(|line| line.contains("VertexInput")), "seed {seed}: no vertex input was recorded");
    }
}

/// `VICTORY_BIND_ONE_LOCK`: the same commands in the same order, and the same bind, `sent` block and dirty mask
/// after every step, as filing the bind and working out its delta under a lock each.
#[test]
fn one_lock_records_the_commands_of_three() {
    let _serial = crate::test_serial::lock();
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let one_lock = &crate::pipeline::draw_state::BIND_ONE_LOCK.force;
    let mut pipelines: Vec<usize> = Vec::new();
    for seed in [0xb1u8, 0xb2, 0xb3] {
        let p = crate::pipeline::tests_graphics_pipeline(&["vertex", "pixel"], seed);
        for shader in crate::pipeline::shaders_of(p).iter().filter(|s| s.stage == "vertex") {
            shader.set_inputs(&[(0, 3), (1, 4)]);
        }
        pipelines.push(p as usize);
    }
    pipelines.push(crate::pipeline::tests_graphics_pipeline(&["mesh", "pixel"], 0xb8) as usize);
    let (mut refused, mut deltas) = (0, 0);
    for seed in 1..=6u64 {
        one_lock.store(2, Relaxed);
        let three = record_noting(seed * 0x51f1_5eed, 600, &pipelines, 1, true);
        one_lock.store(1, Relaxed);
        let one = record_noting(seed * 0x51f1_5eed, 600, &pipelines, 1, true);
        one_lock.store(0, Relaxed);
        assert_eq!(three.len(), one.len(), "seed {seed}");
        for (a, b) in three.iter().zip(&one) {
            assert_eq!(a, b, "seed {seed}");
        }
        refused += three.iter().filter(|l| l.starts_with("nulls") && !l.ends_with(": 0")).count();
        deltas += three.iter().filter(|l| l.starts_with("list") && l.contains("VertexInput")).count();
    }
    assert!(refused > 0, "no bind was refused");
    assert!(deltas > 0, "no bind sent a delta");
}

/// With the recorder on, each hook writes the family that names it, and the long ones their parts
/// (`victory_core::critpath::event`). One process per test (nextest), so the recorder can be switched on
/// through the environment before its first use.
#[test]
fn each_recording_hook_and_each_part_writes_its_own_family() {
    use victory_core::critpath::{self, event, file};
    let _serial = crate::test_serial::lock();
    let path = std::env::temp_dir().join(format!("hook-families-{}.bin", std::process::id()));
    // SAFETY: before anything in this test process reads the variable; no other test runs in it.
    unsafe { std::env::set_var("VICTORY_CRIT_PATH", &path) };
    assert!(critpath::on());
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let _ready = crate::pipeline::vulkan::TestReady::new();
    let graphics = crate::pipeline::tests_graphics_pipeline(&["vertex", "pixel"], 0xa1);
    let compute = crate::pipeline::tests_compute_pipeline(&[0xa2; 64]);
    let list = Box::into_raw(crate::list::boxed(0, std::ptr::null(), false));
    let this: This = list.cast_const().cast();
    crate::pipeline::draw_state::edit(this, |d| d.formats = Some(Arc::new((vec![97], None))));
    crate::list::set_pipeline(this, graphics);
    crate::list::set_pipeline(this, compute);
    state::dispatch(this, 1, 1, 1);
    state::topology(this, 4);
    let view = View { address: 0, size: 256, stride: 16 };
    crate::list::views::vertex_buffers(this, 0, 1, (&raw const view).cast());
    crate::list::views::index_buffer(this, std::ptr::null());
    state::graphics_constants(this, 0, 1, [1u32].as_ptr(), 0);
    state::root_cbv(this, 1, 0);
    crate::list::reset(this, this, std::ptr::null());
    critpath::list_closed();
    critpath::flush();
    let trace = file::parse(&std::fs::read(&path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    let wrote: std::collections::HashSet<String> = trace
        .threads
        .iter()
        .flat_map(|t| &t.events)
        .filter(|e| e.kind() == Some(event::Kind::Span))
        .map(|e| trace.family_name(e.b as u16))
        .collect();
    let want = [
        "set_pipeline",
        "set_pipeline.books",
        "set_pipeline.key",
        "set_pipeline.state",
        "set_pipeline.alloc",
        "set_pipeline.delta",
        "set_pipeline.roots",
        "dispatch",
        "dispatch.hooks",
        "dispatch.roots",
        "dispatch.hint",
        "other.topology",
        "other.vertex_buffers",
        "other.index_buffer",
        "other.root_constants",
        "other.root_argument",
        "other.reset",
    ];
    for name in want {
        assert!(wrote.contains(&format!("list_record.{name}")), "no span of list_record.{name}: {wrote:?}");
    }
    assert!(!wrote.contains("list_record.other"), "a hook is still in the unnamed family: {wrote:?}");
    crate::pipeline::draw_state::reset(this);
    // SAFETY: made by `Box::into_raw` above and used by this thread only.
    drop(unsafe { Box::from_raw(list) });
}

/// The census through the hooks themselves: `Cache` asks once a dispatch, the list's binds and reset reach it.
#[test]
fn the_hooks_reach_the_reuse_census() {
    use crate::reuse_census::tests as census;
    let _serial = crate::test_serial::lock();
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let _ready = crate::pipeline::vulkan::TestReady::new();
    let compute = crate::pipeline::tests_compute_pipeline(&[0xc7; 64]);
    let graphics = crate::pipeline::tests_graphics_pipeline(&["vertex", "pixel"], 0xc8);
    let list = Box::into_raw(crate::list::boxed(0, std::ptr::null(), false));
    let this: This = list.cast_const().cast();
    let (_mem, base) = census::table(20, &[crate::resource::test_buffer(0x1000) as usize]);
    crate::list::roots::set_for(this, true, 0, base, true);
    census::force(1);
    census::arm_both();
    let walks = census::gained(|| (0..2).for_each(|_| crate::taint::test_walk(this as usize)));
    let binds = |between: &dyn Fn()| {
        census::arm_both();
        census::gained(|| {
            crate::list::set_pipeline(this, compute);
            between();
            crate::list::set_pipeline(this, compute);
        })
    };
    let again = binds(&|| {});
    let graphics_between = binds(&|| crate::list::set_pipeline(this, graphics));
    let reset_between = binds(&|| {
        let _ = crate::list::reset(this, this, std::ptr::null());
    });
    census::force(0);
    crate::list::roots::clear_list(this);
    crate::pipeline::draw_state::reset(this);
    // SAFETY: made by `Box::into_raw` above and used by this thread only.
    drop(unsafe { Box::from_raw(list) });
    assert_eq!(walks, [1, 1, 1, 0, 0, 0, 0]);
    assert_eq!(again, [0, 0, 0, 0, 1, 1, 0]);
    assert_eq!(graphics_between, [0, 0, 0, 0, 1, 0, 0]);
    assert_eq!(reset_between, [0, 0, 0, 0, 1, 0, 0]);
}

#[test]
fn secondary_vertex_buffer_slot_does_not_overwrite_binding_zero_stride() {
    let _serial = crate::test_serial::lock();
    let v24 = crate::list::views::VertexView { address: 0x1000, size: 256, stride: 24 };
    let v16 = crate::list::views::VertexView { address: 0x2000, size: 256, stride: 16 };
    assert_eq!(crate::list::views::binding_zero_stride(0, &[v24]), 24);
    assert_eq!(crate::list::views::binding_zero_stride(0, &[v24, v16]), 24);
    assert_eq!(crate::list::views::binding_zero_stride(1, &[v16]), 0);
    assert_eq!(crate::list::views::binding_zero_stride(2, &[v16, v24]), 0);
    assert_eq!(crate::list::views::binding_zero_stride(0, &[]), 0);
}
