//! `cargo nextest run -p victory-gpu --release bench_bind_hook --run-ignored only --no-capture`:
//! what one recording hook (and each piece of it) costs on five job threads at once, each with
//! its own list. No device: pipelines are made ready by `TestReady`.

use std::sync::Arc;
use std::time::Instant;

use crate::object::This;

const THREADS: usize = 5;
const RESET_EVERY: usize = 256;

/// Mean ns per call of `op` over `threads` threads, `calls` each, every thread with its own list.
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
                    let t0 = Instant::now();
                    for i in 0..calls {
                        op(this, i);
                        if i % RESET_EVERY == RESET_EVERY - 1
                            && let Some(mut l) = crate::list::vulkan(this)
                        {
                            l.reset();
                        }
                    }
                    t0.elapsed().as_nanos() as f64 / calls as f64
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
    crate::pipeline::dynamic::SEEN_LOCAL.force.store(to, Relaxed);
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
        for shader in crate::pipeline::shaders_of(&raw const *p as This).iter().filter(|s| s.stage == "vertex") {
            shader.set_inputs(&[(0, 3), (1, 4), (2, 2)]);
        }
        p
    };
    let graphics: Vec<usize> =
        (0..200u32).map(|i| Box::into_raw(pipeline(&["vertex", "pixel"], i as u8)) as usize).collect();
    let mesh: Vec<usize> = (0..200u32).map(|i| Box::into_raw(pipeline(&["mesh", "pixel"], i as u8)) as usize).collect();
    let env = std::env::vars_os().count();
    println!("{env} environment variables");
    for threads in [1usize, THREADS] {
        let say = |name: &str, (old, new): (f64, f64)| println!("{threads} threads: {name}: old {old:.0} ns, new {new:.0} ns");
        say("env var read", both(threads, 6, 100_000, |_, _| {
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
