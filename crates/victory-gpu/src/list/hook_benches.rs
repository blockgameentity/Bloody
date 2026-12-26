//! Benchmarks for record hooks missing from `bind_hooks_bench` / `roots::bench`:
//! `render_targets`, `reset`, `execute_indirect` (incl. `flush_roots_cmd`), `barrier`,
//! `compute set_pipeline`, and per-call state hooks (`viewports`, `scissors`,
//! `stencil_ref`, `root_argument`, `count_draw`, `count_dispatch`).
//!
//! Run with:
//! `cargo nextest run -p victory-gpu --release --run-ignored only --no-capture bench_hook_`

use crate::list::{self, Barrier, List, state};
use crate::object::This;

const THREADS: usize = 5;

fn cpu_ns() -> u64 {
    let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: writes the single local timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut now) };
    now.tv_sec as u64 * 1_000_000_000 + now.tv_nsec as u64
}

fn run_mt(threads: usize, calls: usize, setup: impl Fn(This, usize) + Sync, op: impl Fn(This, usize) + Sync) -> f64 {
    let lists: Vec<usize> = (0..threads)
        .map(|_| Box::into_raw(list::boxed(0, std::ptr::null(), false)) as usize)
        .collect();
    for (ti, &l) in lists.iter().enumerate() {
        setup(l as This, ti);
    }
    let start = std::sync::Barrier::new(threads);
    let total: f64 = std::thread::scope(|scope| {
        let handles: Vec<_> = lists
            .iter()
            .enumerate()
            .map(|(ti, &l)| {
                let (start, op) = (&start, &op);
                scope.spawn(move || {
                    let this = l as This;
                    // Warm up.
                    for i in 0..(calls / 10).max(16) {
                        op(this, i);
                    }
                    start.wait();
                    let t0 = cpu_ns();
                    for i in 0..calls {
                        op(this, i);
                    }
                    let ns = (cpu_ns() - t0) as f64 / calls as f64;
                    let _ = ti;
                    ns
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    for l in lists {
        let this = l as This;
        list::roots::clear_list(this);
        crate::pipeline::draw_state::reset(this);
        // SAFETY: allocated by `Box::into_raw` above; no thread holds it.
        drop(unsafe { Box::from_raw(l as *mut List) });
    }
    total / threads as f64
}

fn report(name: &str, calls: usize, setup: impl Fn(This, usize) + Sync, op: impl Fn(This, usize) + Sync) {
    let t1 = run_mt(1, calls, &setup, &op);
    let t5 = run_mt(THREADS, calls, &setup, &op);
    println!("hook_bench {name:34} 1T: {t1:7.1} ns | 5T: {t5:7.1} ns");
}

#[test]
#[ignore = "timing: measures reset, render_targets, execute_indirect, flush, barriers, state hooks"]
fn bench_hook_all() {
    let _serial = crate::test_serial::lock();
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let _ready = crate::pipeline::vulkan::TestReady::new();

    // Backed memory for root/indirect addresses.
    list::heap_roots::test_published(0xd900_0000_0000);
    let mem = vec![0u64; (64 << 20) / 8];
    let base = (mem.as_ptr() as u64 + 0xffff) & !0xffff;
    crate::resource::hold_import(base, (64 << 20) - 0x10000, 21, 0xd800_0000_0000);

    // Dummy allocator for reset().
    let mut alloc: This = std::ptr::null();
    assert_eq!(list::create_allocator(std::ptr::null(), 0, &list::ALLOCATOR_IIDS[0], &mut alloc), crate::object::S_OK);
    let alloc_u = alloc as usize;

    // 1. reset (clean)
    report("reset (clean)", 50_000, |_, _| {}, |this, _| {
        list::reset(this, alloc_u as This, std::ptr::null());
    });

    // 2. reset (after setting roots, like a real list each frame)
    report("reset (with roots)", 20_000, |_, _| {}, |this, i| {
        state::root_cbv(this, 0, base + ((i as u64) & 0xf) * 256);
        state::root_cbv(this, 1, base + 0x1000 + ((i as u64) & 0xf) * 256);
        list::reset(this, alloc_u as This, std::ptr::null());
    });

    // 3. reset (with a value wait live on ANOTHER list)
    let other_list = Box::into_raw(list::boxed(0, std::ptr::null(), false)) as This;
    list::wait_for(other_list, 0, 7, 1, false);
    report("reset (other list has wait)", 50_000, |_, _| {}, |this, _| {
        list::reset(this, alloc_u as This, std::ptr::null());
    });
    list::reset(other_list, alloc_u as This, std::ptr::null());
    drop(unsafe { Box::from_raw(other_list.cast_mut().cast::<List>()) });

    // 4. execute_indirect flush (clean vs dirty compute/graphics)
    let setup_roots = |this: This, _: usize| {
        for slot in 0..4u32 {
            list::roots::set_for(this, true, slot, base + u64::from(slot) * 0x1000, false);
            list::roots::set_for(this, false, slot, base + u64::from(slot) * 0x1000, false);
        }
        list::roots::set_constants_for(this, true, 6, 0, &[1, 2, 3, 4]);
        list::roots::set_constants_for(this, false, 6, 0, &[1, 2, 3, 4]);
        let _ = state::flush_roots_cmd(this, true);
        let _ = state::flush_roots_cmd(this, false);
    };
    report("ei flush (compute, clean)", 100_000, setup_roots, |this, _| {
        std::hint::black_box(state::flush_roots_cmd(this, true));
    });
    report("ei flush (compute, dirty 1 cbv)", 50_000, setup_roots, |this, i| {
        list::roots::set_for(this, true, 4, base + 0x10_0000 + ((i as u64) % 512) * 256, false);
        std::hint::black_box(state::flush_roots_cmd(this, true));
    });
    report("ei flush (graphics, dirty 1 cbv)", 50_000, setup_roots, |this, i| {
        list::roots::set_for(this, false, 4, base + 0x20_0000 + ((i as u64) % 512) * 256, false);
        std::hint::black_box(state::flush_roots_cmd(this, false));
    });

    // 5. execute_indirect hook (kind 2 dispatch, using real signature + buffer)
    {
        let buf = crate::resource::test_buffer(1 << 16);
        let (buf_bytes, _) = crate::resource::buffer_bytes(buf).expect("test buffer has bytes");
        crate::resource::hold_import_at(buf_bytes as u64, 1 << 16, 41, 0xd100_0000_0000, 0);
        let sig = crate::signature::test_signature(12, 2);
        let compute = crate::pipeline::tests_compute_pipeline(&[0x55; 64]);
        let (buf_u, sig_u, compute_u) = (buf as usize, sig as usize, compute as usize);
        report("execute_indirect (dispatch, clean)", 40_000, |this, ti| {
            setup_roots(this, ti);
            list::set_pipeline(this, compute_u as This);
        }, |this, i| {
            list::execute_indirect(this, sig_u as This, 1, buf_u as This, 0, std::ptr::null(), 0);
            if i % 256 == 255 {
                if let Some(mut l) = list::vulkan(this) {
                    l.reset();
                }
            }
        });
        report("execute_indirect (dispatch, dirty)", 40_000, |this, ti| {
            setup_roots(this, ti);
            list::set_pipeline(this, compute_u as This);
        }, |this, i| {
            list::roots::set_for(this, true, 4, base + 0x30_0000 + ((i as u64) % 512) * 256, false);
            list::execute_indirect(this, sig_u as This, 1, buf_u as This, 0, std::ptr::null(), 0);
            if i % 256 == 255 {
                if let Some(mut l) = list::vulkan(this) {
                    l.reset();
                }
            }
        });
        crate::resource::retire_imports(buf_bytes as u64, buf_bytes as u64 + (1 << 16));
        let rel_sig = crate::object::slot::<extern "win64" fn(This) -> u32>(sig, 0x10);
        let _ = rel_sig(sig);
        let rel_buf = crate::object::slot::<extern "win64" fn(This) -> u32>(buf, 0x10);
        let _ = rel_buf(buf);
    }

    // 6. render_targets (null/no-device fast path + stream push path)
    report("render_targets (no device)", 100_000, |_, _| {}, |this, _| {
        state::targets(this, 0, std::ptr::null(), 0, std::ptr::null());
    });
    report("rt pass-open (formats+stream)", 50_000, |_, _| {}, |this, i| {
        let fmts = [97i32, 37, 13, 10];
        let depth = Some(126i32);
        crate::pipeline::draw_state::set_formats_and_open_pass(this, &fmts, depth);
        if let Some(mut l) = list::vulkan(this) {
            let s = l.stream_mut();
            s.push(victory_vulkan::stream::Command::EndRendering);
            s.push(victory_vulkan::stream::Command::BeginTarget {
                color: Vec::new(),
                depth: None,
                extent: victory_vulkan::stream::handles::extent(1920, 1080),
                clear: [0.0, 0.0, 0.0, 1.0],
            });
            if i % 64 == 63 {
                l.reset();
            }
        }
        state::pushed_pass();
    });

    // 7. barriers
    let legacy_uav = Barrier { kind: 2, flags: 0, first: std::ptr::null(), second: 0, last: 0 };
    let legacy_uav_u = std::ptr::from_ref(&legacy_uav) as usize;
    report("barrier (legacy UAV)", 50_000, |_, _| {}, |this, i| {
        list::barrier(this, 1, legacy_uav_u as *const Barrier);
        if i % 256 == 255 {
            if let Some(mut l) = list::vulkan(this) {
                l.reset();
            }
        }
    });
    let global_b: [[u32; 4]; 1] = [[0x80, 0x800, 0x10, 0x200]];
    let group = list::Group { kind: 0, count: 1, barriers: global_b.as_ptr().cast() };
    let group_u = std::ptr::from_ref(&group) as usize;
    report("barrier_groups (1 global)", 50_000, |_, _| {}, |this, i| {
        list::barrier_groups(this, 1, group_u as *const u8);
        if i % 256 == 255 {
            if let Some(mut l) = list::vulkan(this) {
                l.reset();
            }
        }
    });

    // 8. compute set_pipeline
    let computes: Vec<usize> = (0..64u8)
        .map(|s| crate::pipeline::tests_compute_pipeline(&[s; 64]) as usize)
        .collect();
    report("set_pipeline (compute)", 30_000, setup_roots, |this, i| {
        list::set_pipeline(this, computes[(i / 3) % computes.len()] as This);
        if i % 256 == 255 {
            if let Some(mut l) = list::vulkan(this) {
                l.reset();
            }
        }
    });

    // 9. state hooks
    let vp = [0.0f32, 0.0, 1920.0, 1080.0, 0.0, 1.0];
    report("viewports (same)", 100_000, |_, _| {}, |this, i| {
        state::viewports(this, 1, &vp);
        if i % 256 == 255 {
            if let Some(mut l) = list::vulkan(this) {
                l.reset();
            }
        }
    });
    let sc = [0i32, 0, 1920, 1080];
    report("scissors (same)", 100_000, |_, _| {}, |this, i| {
        state::scissors(this, 1, &sc);
        if i % 256 == 255 {
            if let Some(mut l) = list::vulkan(this) {
                l.reset();
            }
        }
    });
    report("stencil_ref (same)", 100_000, |_, _| {}, |this, i| {
        state::stencil_ref(this, 7);
        if i % 256 == 255 {
            if let Some(mut l) = list::vulkan(this) {
                l.reset();
            }
        }
    });
    report("root_cbv (same)", 100_000, setup_roots, |this, _| {
        state::root_cbv(this, 1, base + 0x1000);
    });
    report("root_cbv (moving)", 100_000, setup_roots, |this, i| {
        state::root_cbv(this, 4, base + 0x10_0000 + ((i as u64) % 512) * 256);
    });
    report("count_draw", 200_000, |_, _| {}, |_, _| {
        list::count_draw();
    });
    report("count_dispatch", 200_000, |_, _| {}, |_, _| {
        list::count_dispatch();
    });

    // 10. Piece breakdown of execute_indirect (dispatch) & set_pipeline (compute)
    {
        let buf = crate::resource::test_buffer(1 << 16);
        let (buf_bytes, _) = crate::resource::buffer_bytes(buf).expect("test buffer has bytes");
        crate::resource::hold_import_at(buf_bytes as u64, 1 << 16, 41, 0xd100_0000_0000, 0);
        let buf_u = buf as usize;
        let addr = buf_bytes as u64;
        let sig = crate::signature::test_signature(12, 2);
        let sig_u = sig as usize;
        let compute = crate::pipeline::tests_compute_pipeline(&[0x55; 64]);
        let compute_u = compute as usize;
        report("ei.piece sig+buf_bytes", 100_000, |_, _| {}, |_, _| {
            std::hint::black_box(crate::signature::layout(sig_u as This));
            std::hint::black_box(crate::resource::buffer_bytes(buf_u as This));
        });
        report("ei.piece ei_notes", 100_000, |_, _| {}, |_, _| {
            list::ei_notes::note(addr, 12, None);
        });
        report("ei.piece indirect_stats", 100_000, |_, _| {}, |_, _| {
            list::indirect_stats::note(2, addr, None);
        });
        report("ei.piece compute_hooks::run", 40_000, |this, ti| {
            setup_roots(this, ti);
            list::set_pipeline(this, compute_u as This);
        }, |this, _| {
            crate::compute_hooks::run(this as usize, false);
        });
        report("ei.piece taint::skip_indirect", 100_000, |this, ti| {
            setup_roots(this, ti);
            list::set_pipeline(this, compute_u as This);
        }, |this, _| {
            std::hint::black_box(crate::taint::skip_indirect(this as usize, 2, addr, 12, 1, None));
        });
        report("ei.piece device_span_for", 100_000, |_, _| {}, |_, _| {
            std::hint::black_box(crate::resource::device_span_for(addr, 12));
        });
        report("ei.piece dispatch_hint::hint", 100_000, |this, ti| {
            setup_roots(this, ti);
            list::set_pipeline(this, compute_u as This);
        }, |this, _| {
            std::hint::black_box(crate::dispatch_hint::hint(this as usize, Some(addr)));
        });
        report("ei.piece ei_phase begin+drop", 100_000, |_, _| {}, |_, _| {
            let _e = list::ei_phase::begin();
            list::ei_phase::mark(list::ei_phase::Phase::Sig);
            list::ei_phase::mark(list::ei_phase::Phase::Notes);
            list::ei_phase::mark(list::ei_phase::Phase::Stats);
            list::ei_phase::mark(list::ei_phase::Phase::ComputeHooks);
            list::ei_phase::mark(list::ei_phase::Phase::Skip);
            list::ei_phase::mark(list::ei_phase::Phase::Spans);
            list::ei_phase::mark(list::ei_phase::Phase::Flush);
            list::ei_phase::mark(list::ei_phase::Phase::Record);
        });
        let hash: std::sync::Arc<str> = std::sync::Arc::from("0123456789abcdef");
        report("cp.piece taint::set_pipeline", 40_000, |_, _| {}, |this, _| {
            crate::taint::set_pipeline_facts(this as usize, &hash, || false, crate::taint::Bound::Ready);
        });
        report("cp.piece target::note_compute", 100_000, |_, _| {}, |_, _| {
            crate::target::note_compute_bound(&hash);
        });
        report("cp.piece owed::set_live", 100_000, setup_roots, |this, _| {
            list::roots::owed::set_compute_state(this, false);
        });
        crate::resource::retire_imports(buf_bytes as u64, buf_bytes as u64 + (1 << 16));
        let rel_sig = crate::object::slot::<extern "win64" fn(This) -> u32>(sig, 0x10);
        let _ = rel_sig(sig);
        let rel_buf = crate::object::slot::<extern "win64" fn(This) -> u32>(buf, 0x10);
        let _ = rel_buf(buf);
    }
    list::heap_roots::test_published(0);
    crate::resource::retire_imports(base, base + (64 << 20));
    let release = crate::object::slot::<extern "win64" fn(This) -> u32>(alloc, 0x10);
    assert_eq!(release(alloc), 0);
    drop(mem);
}

/// ns a call of the enhanced barrier hook in the title's shape (w400: about four entries a call, half textures, half
/// buffers, no full drain) on five threads, with other memory walked between two calls. The system allocator stands in for mimalloc.
#[test]
#[ignore = "timing: the enhanced barrier hook, warm and with cold caches"]
fn bench_hook_barriers_live() {
    use std::arch::x86_64::_rdtsc;
    let _serial = crate::test_serial::lock();
    // SAFETY: reads the time stamp counter.
    let tsc = || unsafe { _rdtsc() };
    let (t, at) = (std::time::Instant::now(), tsc());
    std::thread::sleep(std::time::Duration::from_millis(50));
    let per_ns = (tsc() - at) as f64 / t.elapsed().as_nanos() as f64;
    const MIX: [[u32; 4]; 6] = [
        [0x80, 0x80, 0x10, 0x10],
        [0x80, 0x1000, 0x10, 0x80],
        [0x80, 0x800, 0x10, 0x200],
        [0x1000, 0x80, 0x80, 0x10],
        [0x40, 0x1000, 0x8, 0x80],
        [0, 0x80, 0x8000_0000, 0x80],
    ];
    for cold_kib in [0usize, 256, 3072] {
        let gate = std::sync::Barrier::new(THREADS);
        let took: Vec<f64> = std::thread::scope(|s| {
            let runs: Vec<_> = (0..THREADS)
                .map(|ti| {
                    let gate = &gate;
                    s.spawn(move || {
                        let this = Box::into_raw(list::boxed(0, std::ptr::null(), false)) as This;
                        let cold = vec![1u64; (cold_kib * 128).max(1)];
                        // 64 bytes a texture barrier (no resource named), 40 a buffer barrier.
                        let textures: Vec<[u32; 16]> = (0..3).map(|i| std::array::from_fn(|w| if w < 4 { MIX[(i + ti) % 6][w] } else { 0 })).collect();
                        let buffers: Vec<[u32; 10]> = (0..3).map(|i| std::array::from_fn(|w| if w < 4 { MIX[(i * 2 + ti) % 6][w] } else { 0 })).collect();
                        let calls = if cold_kib == 0 { 40_000 } else { 3_000 };
                        let mut took = Vec::with_capacity(calls);
                        gate.wait();
                        for i in 0..calls {
                            if cold_kib != 0 {
                                std::hint::black_box(cold.iter().step_by(8).sum::<u64>());
                            }
                            let groups = [
                                list::Group { kind: 1, count: 1 + (i % 3) as u32, barriers: textures.as_ptr().cast() },
                                list::Group { kind: 2, count: 1 + (i / 3 % 3) as u32, barriers: buffers.as_ptr().cast() },
                            ];
                            let begin = tsc();
                            list::barrier_groups(this, 2, groups.as_ptr().cast());
                            took.push(tsc() - begin);
                            // A draw between two barriers, so they do not merge.
                            if let Some(mut l) = list::vulkan(this) {
                                l.stream_mut().push(victory_vulkan::stream::Command::EndRendering);
                                if i % 256 == 255 {
                                    l.reset();
                                }
                            }
                        }
                        // SAFETY: made above, and no other thread knows it.
                        drop(unsafe { Box::from_raw(this.cast_mut().cast::<List>()) });
                        took.sort_unstable();
                        let kept = &took[..calls * 98 / 100];
                        kept.iter().sum::<u64>() as f64 / kept.len() as f64 / per_ns
                    })
                })
                .collect();
            runs.into_iter().map(|r| r.join().unwrap()).collect()
        });
        println!("barrier hook cold {cold_kib:>4} KiB: {:.0} ns a call (threads {took:.0?})", took.iter().sum::<f64>() / THREADS as f64);
    }
}
