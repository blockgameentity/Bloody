//! `cargo nextest run -p victory-gpu --release bench_bind_hook --run-ignored only --no-capture`:
//! what one recording hook (and each piece of it) costs on five job threads at once, each with
//! its own list. No device: pipelines are made ready by `TestReady`.

use std::sync::Arc;

use crate::object::This;

const THREADS: usize = 5;
const RESET_EVERY: usize = 256;

/// Mean CPU ns per call of `op` over `threads` threads, `calls` each, every thread with its own list.
///
/// Thread CPU time: on a loaded machine wall time measures who else ran. It counts the stalls of a
/// contended line and a lock's spinning, not the time a waiter sleeps.
pub(super) fn run(threads: usize, calls: usize, op: impl Fn(This, usize) + Sync) -> f64 {
    let lists: Vec<usize> = (0..threads).map(|_| Box::into_raw(crate::list::boxed(0, std::ptr::null(), false)) as usize).collect();
    for &l in &lists {
        crate::pipeline::draw_state::edit(l as This, |d| {
            d.formats = Some(Arc::new((vec![97], Some(126))));
            d.stride = Some(32);
        });
    }
    let start = std::sync::Barrier::new(threads);
    let total: f64 = std::thread::scope(|scope| {
        let handles: Vec<_> = lists
            .iter()
            .map(|&list| {
                let (start, op) = (&start, &op);
                scope.spawn(move || {
                    let this = list as This;
                    start.wait();
                    let t0 = cpu_ns();
                    for i in 0..calls {
                        op(this, i);
                        if i % RESET_EVERY == RESET_EVERY - 1
                            && let Some(mut l) = crate::list::vulkan(this)
                        {
                            l.reset();
                        }
                    }
                    (cpu_ns() - t0) as f64 / calls as f64
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    for l in lists {
        crate::pipeline::draw_state::reset(l as This);
        // SAFETY: made by `Box::into_raw` above; no thread uses it any more.
        drop(unsafe { Box::from_raw(l as *mut crate::list::List) });
    }
    total / threads as f64
}

fn cpu_ns() -> u64 {
    let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: the call writes the one `timespec` it is given.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut now) };
    now.tv_sec as u64 * 1_000_000_000 + now.tv_nsec as u64
}

/// `(old, new)` ns per call: best of `rounds` each, the switches flipped in turn, after one warm-up.
pub(super) fn both(threads: usize, rounds: usize, calls: usize, op: impl Fn(This, usize) + Sync) -> (f64, f64) {
    let mut best = [f64::MAX; 2];
    for round in 0..rounds {
        for side in [round % 2, 1 - round % 2] {
            force([2, 1][side]);
            run(threads, calls / 10 + 1, &op);
            best[side] = best[side].min(run(threads, calls, &op));
        }
    }
    force(0);
    (best[0], best[1])
}

fn force(to: u8) {
    use std::sync::atomic::Ordering::Relaxed;
    crate::mesh_fallback::MEMO.force.store(to, Relaxed);
    crate::pipeline::draw_state::SHARDED.force.store(to, Relaxed);
}

/// The one allocation a graphics bind makes (`writes`, the pipeline's eight write masks as a shared slice),
/// against keeping the list's slice when the masks are the same.
fn writes_allocation() {
    let masks = [0xfu8; 8];
    for threads in [1usize, THREADS] {
        let best = |op: &(dyn Fn(This, usize) + Sync)| (0..8).map(|_| run(threads, 200_000, op)).fold(f64::MAX, f64::min);
        let fresh = best(&|this, _| {
            crate::pipeline::draw_state::edit(this, |d| d.writes = Arc::from(std::hint::black_box(masks)));
        });
        let kept = best(&|this, _| {
            crate::pipeline::draw_state::edit(this, |d| {
                let new = std::hint::black_box(masks);
                if d.writes[..] != new {
                    d.writes = Arc::from(new);
                }
            });
        });
        println!("{threads} threads: bind state write masks: new slice each bind {fresh:.1} ns, kept when equal {kept:.1} ns, saving {:.1} ns", fresh - kept);
    }
}

#[test]
#[ignore]
fn bench_bind_hook_parts() {
    use crate::list::state;
    let _serial = crate::test_serial::lock();
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let _ready = crate::pipeline::vulkan::TestReady::new();
    let pipeline = |stages: &[&'static str], seed: u8| {
        let p = crate::pipeline::tests_graphics_pipeline(stages, seed);
        for shader in crate::pipeline::shaders_of(p).iter().filter(|s| s.stage == "vertex") {
            shader.set_inputs(&[(0, 3), (1, 4), (2, 2)]);
        }
        p
    };
    let graphics: Vec<usize> =
        (0..200u32).map(|i| pipeline(&["vertex", "pixel"], i as u8) as usize).collect();
    let mesh: Vec<usize> = (0..200u32).map(|i| pipeline(&["mesh", "pixel"], i as u8) as usize).collect();
    writes_allocation();
    let env = std::env::vars_os().count();
    println!("{env} environment variables");
    for threads in [1usize, THREADS] {
        let say = |name: &str, (old, new): (f64, f64)| println!("{threads} threads: {name}: old {old:.0} ns, new {new:.0} ns");
        say("mesh_fallback::enabled", both(threads, 6, 100_000, |_, _| {
            std::hint::black_box(crate::mesh_fallback::enabled());
        }));
        say("env var read (control)", both(threads, 6, 100_000, |_, _| {
            std::hint::black_box(std::env::var("VICTORY_MESH_FALLBACK").is_ok());
        }));
        say("draw_state edit", both(threads, 6, 100_000, |this, i| {
            crate::pipeline::draw_state::edit(this, |d| d.topology = Some(i as u32 & 1));
        }));
        say("draw_state snapshot", both(threads, 6, 100_000, |this, _| {
            std::hint::black_box(crate::pipeline::draw_state::snapshot(this));
        }));
        say("set_pipeline vertex+pixel", both(threads, 6, 20_000, |this, i| {
            crate::list::set_pipeline(this, graphics[(i / 3) % graphics.len()] as This);
        }));
        say("set_pipeline mesh+pixel", both(threads, 6, 20_000, |this, i| {
            crate::list::set_pipeline(this, mesh[(i / 3) % mesh.len()] as This);
        }));
        // The pieces of a graphics bind, each on the state a bind leaves.
        for (kind, ring) in [("mesh", &mesh), ("vertex", &graphics)] {
            let ready = |this: This, i: usize| {
                if i == 0 {
                    crate::list::set_pipeline(this, ring[0] as This);
                }
            };
            say(&format!("{kind} delta, nothing changed"), both(threads, 6, 20_000, |this, i| {
                ready(this, i);
                std::hint::black_box(crate::pipeline::dynamic::delta(this));
            }));
            say(&format!("{kind} bind_command"), both(threads, 6, 20_000, |this, i| {
                ready(this, i);
                let draw = crate::pipeline::draw_state::snapshot(this);
                let shaders = crate::pipeline::shaders_of(ring[(i / 3) % ring.len()] as This);
                std::hint::black_box(crate::pipeline::vulkan::bind_command(&draw, &shaders).is_some());
            }));
        }
        // What `dynamic::delta` costs after a change that leaves most of the block alone.
        for &l in &graphics[..1] {
            say("topology flip", both(threads, 6, 20_000, |this, i| {
                if i == 0 {
                    crate::list::set_pipeline(this, l as This);
                }
                state::topology(this, 4 + (i as u32 & 1));
            }));
            say("blend factor flip", both(threads, 6, 20_000, |this, i| {
                if i == 0 {
                    crate::list::set_pipeline(this, l as This);
                }
                state::blend_factor(this, &[(i & 1) as f32; 4]);
            }));
        }
    }
    // Pipelines are kept: the process ends here.
}
