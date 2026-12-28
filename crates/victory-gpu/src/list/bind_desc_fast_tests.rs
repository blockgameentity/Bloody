//! Correctness tests and `--release` microbenchmark for `VICTORY_BIND_DESC_FAST=1`.
//!
//! Run tests:
//!   CARGO_BUILD_JOBS=2 scripts/shell cargo nextest run -j 2 -p victory-gpu -E 'test(pipeline) | test(descriptor)'
//! Run benchmark:
//!   CARGO_BUILD_JOBS=2 scripts/shell cargo nextest run --release -j 2 -p victory-gpu --run-ignored only bench_pipeline_desc_fast --no-capture

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use crate::list::{state, vulkan};
use crate::object::This;
use crate::pipeline::{draw_state, dynamic, hook_switch::BIND_DESC_FAST, vulkan as pv};
use victory_vulkan::stream::Command;

struct RestoreFast(u8);
impl Drop for RestoreFast {
    fn drop(&mut self) {
        BIND_DESC_FAST.force.store(self.0, Relaxed);
    }
}

fn with_fast<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = BIND_DESC_FAST.force.swap(if on { 1 } else { 2 }, Relaxed);
    let _g = RestoreFast(prev);
    f()
}

fn said(command: &Command) -> String {
    match command {
        Command::Dynamic(s) => format!("{s:?}"),
        Command::Dispatch { x, y, z, .. } => format!("dispatch {x} {y} {z}"),
        other => other.name().to_owned(),
    }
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

fn record_seq(seed: u64, steps: usize, pipelines: &[usize]) -> Vec<String> {
    let lists: Vec<*mut crate::list::List> =
        (0..3).map(|_| Box::into_raw(crate::list::boxed(0, std::ptr::null(), false))).collect();
    let mut rng = Rng(seed);
    let mut out = Vec::new();
    for step in 0..steps {
        let at = rng.next(lists.len() as u64) as usize;
        let this: This = lists[at].cast_const().cast();
        match rng.next(14) {
            0..=3 => {
                crate::list::set_pipeline(this, pipelines[rng.next(pipelines.len() as u64) as usize] as This);
            }
            4 => state::topology(this, [1, 3, 4, 5, 17][rng.next(5) as usize]),
            5 => {
                let factor = [rng.next(2) as f32; 4];
                let factor = if rng.next(3) == 0 { std::ptr::null() } else { &raw const factor };
                state::blend_factor(this, factor);
            }
            6 => draw_state::edit(this, |d| {
                let color = [vec![97], vec![37, 97]][rng.next(2) as usize].clone();
                d.formats = Some(Arc::new((color, (rng.next(2) == 0).then_some(126))));
            }),
            7 => {
                #[repr(C)]
                struct View {
                    address: u64,
                    size: u32,
                    stride: u32,
                }
                let view = View { address: 0, size: 256, stride: [0, 16, 24, 32][rng.next(4) as usize] };
                crate::list::views::vertex_buffers(this, 0, 1, (&raw const view).cast());
            }
            8 | 9 => {
                draw_state::edit(this, |d| {
                    d.blend = [None, Some(0xe501_0504)][rng.next(2) as usize];
                    d.raster = [None, Some(0x20_1a40), Some(0x20_1a42)][rng.next(3) as usize];
                    d.depth_stencil = [None, Some([0x2f1, 0, 0x01ff_ff00])][rng.next(2) as usize];
                });
                let sent = dynamic::delta(this);
                if let Some(mut l) = vulkan(this) {
                    l.stream_mut().extend(sent);
                }
            }
            10 => state::dispatch(this, 1, 1, 1),
            _ => draw_state::note_pass_open(this),
        }
        if step % 15 == 0 {
            let draw = draw_state::snapshot(this);
            out.push(format!(
                "{step} {at} {:?} {:?} {:?} {:?} {:?}",
                draw.topology,
                draw.stride,
                draw.formats,
                draw.sent,
                draw.bind.as_ref().map(|(c, s)| (said(c), s.as_ptr())),
            ));
        }
    }
    for (at, list) in lists.into_iter().enumerate() {
        let this: This = list.cast_const().cast();
        if let Some(l) = vulkan(this) {
            out.push(format!(
                "list {at}: {}",
                l.stream().commands().iter().map(said).collect::<Vec<_>>().join("; ")
            ));
        }
        draw_state::reset(this);
        // SAFETY: created by `Box::into_raw` above and owned by this thread.
        drop(unsafe { Box::from_raw(list) });
    }
    out
}

#[test]
fn pipeline_bind_desc_fast_matches_off_on_random_sequences() {
    let _serial = crate::test_serial::lock();
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let _ready = pv::TestReady::new();
    let mut pipelines: Vec<usize> = Vec::new();
    for seed in [0x41u8, 0x42, 0x43] {
        let vp = crate::pipeline::tests_graphics_pipeline(&["vertex", "pixel"], seed);
        for s in crate::pipeline::shaders_of(vp).iter().filter(|s| s.stage == "vertex") {
            s.set_inputs(&[(0, 3), (1, 4)]);
        }
        pipelines.push(vp as usize);
        pipelines.push(crate::pipeline::tests_graphics_pipeline(&["mesh", "pixel"], seed + 16) as usize);
        pipelines.push(crate::pipeline::tests_compute_pipeline(&[seed; 64]) as usize);
    }
    for seed in 1..=6u64 {
        let old = with_fast(false, || record_seq(seed * 0x517c_c1b7, 400, &pipelines));
        let new = with_fast(true, || record_seq(seed * 0x517c_c1b7, 400, &pipelines));
        assert_eq!(old.len(), new.len(), "seed {seed}");
        for (i, (a, b)) in old.iter().zip(&new).enumerate() {
            assert_eq!(a, b, "seed {seed} row {i}");
        }
    }
}

#[test]
fn pipeline_bind_desc_fast_skips_redundant_vertex_blend_depth_delta() {
    let _serial = crate::test_serial::lock();
    let _ready = pv::TestReady::new();
    let mesh_a = crate::pipeline::shaders_of(crate::pipeline::tests_graphics_pipeline(&["mesh", "pixel"], 0x61));
    let mesh_b = crate::pipeline::shaders_of(crate::pipeline::tests_graphics_pipeline(&["mesh", "pixel"], 0x62));
    let vp_a = crate::pipeline::shaders_of(crate::pipeline::tests_graphics_pipeline(&["vertex", "pixel"], 0x63));
    let cmd = Command::unbind(victory_vulkan::stream::handles::graphics());
    let list = Box::into_raw(crate::list::boxed(0, std::ptr::null(), false));
    let this: This = list.cast_const().cast();

    with_fast(true, || {
        draw_state::edit(this, |d| {
            d.formats = Some(Arc::new((vec![97], Some(126))));
            d.stride = Some(16);
            d.blend = None;
            d.topology = Some(crate::pipeline::topology::DEFAULT);
        });
        draw_state::set_bind_and_delta(this, cmd.clone(), &mesh_a, |_| {});
        assert_eq!(draw_state::snapshot(this).dirty_mask, 0);

        // mesh -> mesh with identical state: zero dirty bits and zero emitted dynamic commands.
        let mut emitted = 0usize;
        draw_state::set_bind_and_delta(this, cmd.clone(), &mesh_b, |_| emitted += 1);
        assert_eq!(emitted, 0, "mesh -> mesh with unchanged state must emit no delta");
        assert_eq!(draw_state::snapshot(this).dirty_mask, 0);

        // mesh -> vertex with stride=16 and blend=None: must emit vertex input AND blend enable/eq!
        let mut kinds = Vec::new();
        draw_state::set_bind_and_delta(this, cmd.clone(), &vp_a, |c| kinds.push(said(&c)));
        assert!(kinds.iter().any(|s| s.contains("ColorBlendEnable")), "16-byte alpha fallback must update: {kinds:?}");

        // vertex -> mesh with topology=RECTANGLES: must update cull/front (DIRTY_DEPTH).
        draw_state::edit(this, |d| {
            d.topology = Some(crate::pipeline::topology::RECTANGLES);
            d.raster = Some(0x20_1a42);
        });
        let _ = dynamic::delta(this);
        let mut rect_emitted = Vec::new();
        draw_state::set_bind_and_delta(this, cmd.clone(), &mesh_b, |c| rect_emitted.push(said(&c)));
        assert!(
            rect_emitted.iter().any(|s| s.contains("CullMode")),
            "rectangle culling must update on vertex -> mesh: {rect_emitted:?}"
        );
    });

    draw_state::reset(this);
    // SAFETY: created by `Box::into_raw` above and owned by this thread.
    drop(unsafe { Box::from_raw(list) });
}

#[test]
fn pipeline_bind_desc_fast_key_checked_matches_bind_command() {
    let _serial = crate::test_serial::lock();
    let _ready = pv::TestReady::new();
    let p = crate::pipeline::tests_graphics_pipeline(&["vertex", "pixel"], 0x71);
    let shaders = crate::pipeline::shaders_of(p);
    let draw = draw_state::State {
        formats: Some(Arc::new((vec![97, 37], Some(126)))),
        depth_stencil: Some([0b10, 0, 0]),
        topology: Some(crate::pipeline::topology::DEFAULT),
        int_inputs: 0,
        elements: vec![(42, 0, 0)].into(),
        ..draw_state::State::default()
    };
    let keys = pv::kept::Keys::default();
    let off = with_fast(false, || pv::kept::bind_checked(&draw, &shaders, &keys, false));
    let on = with_fast(true, || pv::kept::bind_checked(&draw, &shaders, &keys, false));
    assert_eq!(off.as_ref().map(said), on.as_ref().map(said));
    assert_eq!(with_fast(true, || pv::kept::bind_checked(&draw, &shaders, &keys, true)).map(|c| said(&c)), None);
}

#[test]
fn pipeline_bind_desc_fast_descriptor_copy_and_wrote_identical() {
    let _serial = crate::test_serial::lock();
    #[repr(align(32))]
    struct Buf([u8; 4096]);
    let mut mem_off = Box::new(Buf([0u8; 4096]));
    let mut mem_on = Box::new(Buf([0u8; 4096]));
    let fill = |buf: &mut [u8]| {
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37).wrapping_add(13)) as u8;
        }
    };
    fill(&mut mem_off.0);
    fill(&mut mem_on.0);
    let base_off = mem_off.0.as_mut_ptr() as u64;
    let base_on = mem_on.0.as_mut_ptr() as u64;

    // Non-overlapping and overlapping (forward & backward) across 16, 32, 64, 96 byte copies.
    for (kind, count, dst_off, src_off) in [
        (1u32, 1u32, 160u64, 32u64),  // 16 B sampler
        (0, 1, 256, 64),              // 32 B view
        (0, 1, 80, 64),               // 32 B overlap forward
        (0, 1, 64, 80),               // 32 B overlap backward
        (0, 2, 512, 128),             // 64 B views
        (0, 2, 144, 128),             // 64 B overlap forward
        (0, 2, 128, 144),             // 64 B overlap backward
        (0, 3, 768, 192),             // 96 B views (fallback)
    ] {
        with_fast(false, || {
            crate::descriptor::copy_simple(std::ptr::null(), count, base_off + dst_off, base_off + src_off, kind);
        });
        with_fast(true, || {
            crate::descriptor::copy_simple(std::ptr::null(), count, base_on + dst_off, base_on + src_off, kind);
        });
        assert_eq!(mem_off.0, mem_on.0, "copy mismatch kind={kind} count={count} dst={dst_off} src={src_off}");
    }

    // Inline CBV/placed SRV writes match bit-for-bit across OFF/ON.
    let slot_off = base_off + 1024;
    let slot_on = base_on + 1024;
    let cbv = [0x6000_0000u32, 0, 256, 0];
    with_fast(false, || crate::descriptor::create_cbv(std::ptr::null(), &cbv, slot_off));
    with_fast(true, || crate::descriptor::create_cbv(std::ptr::null(), &cbv, slot_on));
    assert_eq!(
        unsafe { (slot_off as *const [u8; 32]).read_unaligned() },
        unsafe { (slot_on as *const [u8; 32]).read_unaligned() }
    );

    // Multi-thread sharded pending queue drains all writes across worker threads.
    let heap_start = 0x7000_0000u64;
    crate::list::heap_roots::bench_heap(heap_start, 4096, 4096);
    std::thread::scope(|s| {
        for t in 0..4u64 {
            s.spawn(move || {
                with_fast(true, || {
                    for page in 0..5u64 {
                        crate::list::heap_roots::wrote_kind(heap_start + (t * 5 + page) * 4096, 1, false);
                    }
                });
            });
        }
    });
    let drained = crate::list::heap_roots::test_drain_count();
    assert_eq!(drained, 20, "all 20 writes across thread shards must drain");
}

fn cpu_ns() -> u64 {
    let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: writes the provided `timespec`.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut now) };
    now.tv_sec as u64 * 1_000_000_000 + now.tv_nsec as u64
}

fn bench_both(name: &str, threads: usize, calls: usize, op: impl Fn(This, usize) + Sync) {
    let run = |on: bool| {
        let lists: Vec<usize> =
            (0..threads).map(|_| Box::into_raw(crate::list::boxed(0, std::ptr::null(), false)) as usize).collect();
        for &l in &lists {
            draw_state::edit(l as This, |d| {
                d.formats = Some(Arc::new((vec![97, 37], Some(126))));
                d.stride = Some(24);
                d.blend = Some(0xe501_0504);
                d.topology = Some(crate::pipeline::topology::DEFAULT);
            });
        }
        let barrier = std::sync::Barrier::new(threads);
        let sum: f64 = with_fast(on, || {
            std::thread::scope(|s| {
                let hs: Vec<_> = lists
                    .iter()
                    .map(|&l| {
                        let (b, op) = (&barrier, &op);
                        s.spawn(move || {
                            let this = l as This;
                            for i in 0..(calls / 10 + 1) {
                                op(this, i);
                            }
                            b.wait();
                            let t0 = cpu_ns();
                            for i in 0..calls {
                                op(this, i);
                                if i % 256 == 255
                                    && let Some(mut v) = vulkan(this)
                                {
                                    v.reset();
                                }
                            }
                            (cpu_ns() - t0) as f64 / calls as f64
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).sum()
            })
        });
        for l in lists {
            draw_state::reset(l as This);
            drop(unsafe { Box::from_raw(l as *mut crate::list::List) });
        }
        sum / threads as f64
    };
    let mut best = [f64::MAX; 2];
    for r in 0..6 {
        for side in [r % 2, 1 - r % 2] {
            best[side] = best[side].min(run(side == 1));
        }
    }
    let delta = best[0] - best[1];
    let pct = if best[0] > 0.0 { 100.0 * delta / best[0] } else { 0.0 };
    println!("{name:42} off {off:7.1} ns  on {on:7.1} ns  delta {delta:+7.1} ns ({pct:+.1}%)", off = best[0], on = best[1]);
}

#[test]
#[ignore = "timing: compares VICTORY_BIND_DESC_FAST off vs on in --release"]
fn bench_pipeline_desc_fast() {
    let _serial = crate::test_serial::lock();
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let _ready = pv::TestReady::new();

    let mesh: Vec<usize> = (0..64u8)
        .map(|s| crate::pipeline::tests_graphics_pipeline(&["mesh", "pixel"], s) as usize)
        .collect();
    let vs_ps: Vec<usize> = (0..64u8)
        .map(|s| {
            let p = crate::pipeline::tests_graphics_pipeline(&["vertex", "pixel"], s.wrapping_add(64));
            for sh in crate::pipeline::shaders_of(p).iter().filter(|sh| sh.stage == "vertex") {
                sh.set_inputs(&[(0, 3), (1, 4)]);
            }
            p as usize
        })
        .collect();
    let computes: Vec<usize> = (0..64u8)
        .map(|s| crate::pipeline::tests_compute_pipeline(&[s; 64]) as usize)
        .collect();

    let mesh_sh: Vec<draw_state::Shaders> = mesh.iter().map(|&p| crate::pipeline::shaders_of(p as This)).collect();
    let vs_sh: Vec<draw_state::Shaders> = vs_ps.iter().map(|&p| crate::pipeline::shaders_of(p as This)).collect();
    let same_vs_sh: Vec<draw_state::Shaders> = (0..16u8)
        .map(|s| {
            let mut sh = vs_sh[0].to_vec();
            sh[1] = crate::pipeline::test_shader_with_hash("pixel", &format!("aaaa0000000000{s:02x}"));
            sh.into()
        })
        .collect();
    let bind_cmd = Command::unbind(victory_vulkan::stream::handles::graphics());
    let draw_shape = draw_state::State {
        formats: Some(Arc::new((vec![97, 37], Some(126)))),
        depth_stencil: Some([0b10, 0, 0]),
        topology: Some(crate::pipeline::topology::DEFAULT),
        stride: Some(24),
        blend: Some(0xe501_0504),
        elements: vec![(42, 0, 0), (2, 16, 0)].into(),
        ..draw_state::State::default()
    };
    let placed_res = {
        let mut r = [0u32; 14];
        r[0] = 3;
        r[2] = 64;
        r[3] = 64;
        r
    };
    let placed_desc = {
        let mut d = [0u32; 16];
        d[0] = 71;
        d[1] = 4;
        d[2] = 0x1688; // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING (identity)
        d[10] = 0x5000_0000;
        d
    };
    let comp_hash: Arc<str> = Arc::from("1234567890abcdef");
    let comp_parts: crate::dispatch_hint::Bound = (
        crate::dispatch_hint::Info { class: crate::dispatch_hint::Class::Roots, root_uav: false },
        Arc::clone(&comp_hash),
        crate::dispatch_access::Prog { ok: true, root_uav: false, read_only: false, heap_reads: false, proof: None },
    );

    for threads in [1usize, 5] {
        bench_both(&format!("{threads}T set_pipeline mesh+pixel"), threads, 30_000, |this, i| {
            crate::list::set_pipeline(this, mesh[(i / 3) % mesh.len()] as This);
        });
        bench_both(&format!("{threads}T set_pipeline vs+pixel"), threads, 30_000, |this, i| {
            crate::list::set_pipeline(this, vs_ps[(i / 3) % vs_ps.len()] as This);
        });
        bench_both(&format!("{threads}T set_pipeline compute"), threads, 30_000, |this, i| {
            crate::list::set_pipeline(this, computes[(i / 3) % computes.len()] as This);
        });
        bench_both(&format!("{threads}T set_bind_and_delta mesh->mesh"), threads, 40_000, |this, i| {
            draw_state::set_bind_and_delta(this, bind_cmd.clone(), &mesh_sh[i % mesh_sh.len()], |_| {});
        });
        bench_both(&format!("{threads}T set_bind_and_delta same VS"), threads, 40_000, |this, i| {
            draw_state::set_bind_and_delta(this, bind_cmd.clone(), &same_vs_sh[i % same_vs_sh.len()], |_| {});
        });
        bench_both(&format!("{threads}T set_bind_and_delta diff VS"), threads, 40_000, |this, i| {
            draw_state::set_bind_and_delta(this, bind_cmd.clone(), &vs_sh[i % vs_sh.len()], |_| {});
        });
        bench_both(&format!("{threads}T kept shape_of_checked vs shape_of"), threads, 60_000, |_, i| {
            let s = &vs_sh[i % vs_sh.len()];
            let _ = std::hint::black_box(pv::kept::test_shape_check(&draw_shape, s, BIND_DESC_FAST.on()));
        });
        bench_both(&format!("{threads}T compute books (3 hooks)"), threads, 60_000, |this, _| {
            let list = this as usize;
            if BIND_DESC_FAST.on() {
                crate::target::note_compute_bound_arc(&comp_hash);
                crate::dispatch_hint::set_bound_fast(list, &comp_parts);
                crate::skin_alloc::set_pipeline_fast(list, &comp_hash, true, false);
            } else {
                crate::target::note_compute_bound(&comp_hash);
                crate::dispatch_hint::set_bound(list, &comp_parts);
                crate::skin_alloc::set_pipeline(list, &comp_hash, true);
            }
        });
        bench_both(&format!("{threads}T descriptor copy 16B (dyn len)"), threads, 60_000, |_, _| {
            let mut mem = [0u8; 96];
            let base = ((mem.as_mut_ptr() as u64) + 31) & !31;
            let n = std::hint::black_box(1u32);
            crate::descriptor::copy_simple(std::ptr::null(), n, base + 16, base, 1);
        });
        bench_both(&format!("{threads}T descriptor copy 32B (dyn len)"), threads, 60_000, |_, _| {
            let mut mem = [0u8; 128];
            let base = ((mem.as_mut_ptr() as u64) + 31) & !31;
            let n = std::hint::black_box(1u32);
            crate::descriptor::copy_simple(std::ptr::null(), n, base + 32, base, 0);
        });
        bench_both(&format!("{threads}T descriptor copy 64B (dyn len)"), threads, 60_000, |_, _| {
            let mut mem = [0u8; 256];
            let base = ((mem.as_mut_ptr() as u64) + 31) & !31;
            let n = std::hint::black_box(2u32);
            crate::descriptor::copy_simple(std::ptr::null(), n, base + 64, base, 0);
        });
        bench_both(&format!("{threads}T descriptor create_cbv"), threads, 60_000, |_, i| {
            let mut mem = [0u8; 96];
            let base = ((mem.as_mut_ptr() as u64) + 31) & !31;
            let desc = [0x6000_0000 + ((i as u32) & 0xfff) * 256, 0, 256, 0];
            crate::descriptor::create_cbv(std::ptr::null(), &desc, base);
        });
        bench_both(&format!("{threads}T descriptor create_placed_srv"), threads, 60_000, |_, i| {
            let mut mem = [0u8; 96];
            let base = ((mem.as_mut_ptr() as u64) + 31) & !31;
            let mut d = placed_desc;
            d[10] = 0x5000_0000 + ((i as u32) & 0x3f) * 0x10000;
            crate::descriptor::create_placed_srv(std::ptr::null(), &placed_res, &d, base);
        });
        // Persistent in-heap writes across distinct pages (exercises DIRTY_PENDING vs shards).
        let heap_base = 0x7000_0000u64;
        crate::list::heap_roots::bench_heap(heap_base, 1 << 16, 1 << 16);
        bench_both(&format!("{threads}T heap_roots::wrote persistent"), threads, 60_000, |this, i| {
            let page = ((this as usize as u64).wrapping_mul(13) + (i as u64)) & 63;
            crate::list::heap_roots::wrote_kind(heap_base + page * 4096, 1, false);
        });
        crate::list::heap_roots::bench_drain();
    }
}
