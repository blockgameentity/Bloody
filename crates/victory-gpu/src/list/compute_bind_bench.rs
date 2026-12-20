//! `cargo nextest run -p victory-gpu bench_compute_bind --run-ignored only --no-capture` (release):
//! the title's compute `SetPipelineState` on `threads` job threads, each with its own list, over a ring
//! of pipelines, with the bind facts off and on, alternating.

use std::sync::Arc;
use std::time::Instant;

use crate::object::This;
use crate::pipeline::bind_facts::FORCE;

fn run(threads: usize, pipelines: &[usize], binds: usize) -> f64 {
    let lists: Vec<usize> = (0..threads).map(|_| Box::into_raw(super::boxed(1, std::ptr::null(), false)) as usize).collect();
    let start = Arc::new(std::sync::Barrier::new(threads + 1));
    let handles: Vec<_> = lists
        .iter()
        .enumerate()
        .map(|(t, &list)| {
            let (start, ring) = (Arc::clone(&start), pipelines.to_vec());
            std::thread::spawn(move || {
                start.wait();
                let t0 = Instant::now();
                for i in 0..binds {
                    super::set_pipeline(list as This, ring[(i + t * 7) % ring.len()] as This);
                    if i % 256 == 255 {
                        if let Some(mut l) = super::vulkan(list as This) {
                            l.reset();
                        }
                    }
                }
                t0.elapsed().as_nanos() as f64 / binds as f64
            })
        })
        .collect();
    start.wait();
    let ns: Vec<f64> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for l in lists {
        // SAFETY: made by `Box::into_raw` above; no thread uses it any more.
        drop(unsafe { Box::from_raw(l as *mut super::List) });
    }
    ns.iter().sum::<f64>() / ns.len() as f64
}

#[test]
#[ignore]
fn bench_compute_bind() {
    let _serial = crate::test_serial::lock();
    // The name table "loaded" (empty): the facts are only used once it is.
    let _ = victory_shaders::names::install(None, std::path::Path::new("/nonexistent/shaders.rpf"));
    let pipelines: Vec<usize> = (0..400u32)
        .map(|i| {
            let mut bytes = vec![0xc5u8; 4096];
            bytes[..4].copy_from_slice(&i.to_le_bytes());
            crate::pipeline::tests_compute_pipeline(&bytes) as usize
        })
        .collect();
    for threads in [1usize, 5] {
        let mut sums = [0.0f64; 2];
        for round in 0..6 {
            for side in [round % 2, 1 - round % 2] {
                FORCE.store(if side == 0 { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
                let _warm = run(threads, &pipelines, 2_000);
                sums[side] += run(threads, &pipelines, 20_000);
            }
        }
        FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
        println!("compute bind, {threads} threads: facts off {:.0} ns, on {:.0} ns per bind", sums[0] / 6.0, sums[1] / 6.0);
    }
}
