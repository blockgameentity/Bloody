//! Release latency microbenchmark comparing `pool_serial` (default rayon path)
//! vs `VICTORY_DSTORAGE_PIPELINE=1` (`Pipe` + pipelined per-queue submissions
//! with FIFO status/fence ordering).
//!
//! Run with:
//! `CARGO_BUILD_JOBS=2 cargo test --release -p victory-hle --lib bench_pipeline_vs_pool -- --ignored --nocapture`

use std::time::{Duration, Instant};

use super::*;

#[test]
#[ignore = "a release latency microbenchmark"]
fn bench_pipeline_vs_pool() {
    let pack = ZlibPack::new(160, 64 << 10);
    let pipe = test_pipe();
    const QUEUES: usize = 8;
    const SUBS_PER_QUEUE: usize = 12;
    const READS_PER_SUB: usize = 32;

    let mut bufs: Vec<Vec<Vec<u8>>> = (0..QUEUES)
        .map(|_| {
            (0..SUBS_PER_QUEUE)
                .map(|_| vec![0u8; READS_PER_SUB * (64 << 10)])
                .collect()
        })
        .collect();
    let chunks = &pack.chunks;
    let bytes_in: u64 = (0..QUEUES * SUBS_PER_QUEUE)
        .flat_map(|s| (0..READS_PER_SUB).map(move |k| chunks[(s * 7 + k) % chunks.len()].1 as u64))
        .sum();

    for mode in ["pool_serial", "pipeline"] {
        let mut lats_us = Vec::with_capacity(QUEUES * SUBS_PER_QUEUE);
        let before = latency_totals();
        let started = Instant::now();
        std::thread::scope(|scope| {
            let handles: Vec<_> = bufs
                .iter_mut()
                .enumerate()
                .map(|(q, qbufs)| {
                    let pack = &pack;
                    scope.spawn(move || {
                        let errors = Arc::new(ErrorState::new());
                        let mut local_lats = Vec::with_capacity(SUBS_PER_QUEUE);
                        if mode == "pool_serial" {
                            for (s, buf) in qbufs.iter_mut().enumerate() {
                                let t = Instant::now();
                                let mut reads = Vec::with_capacity(READS_PER_SUB);
                                let mut rest = buf.as_mut_slice();
                                for k in 0..READS_PER_SUB {
                                    let idx = ((q * SUBS_PER_QUEUE + s) * 7 + k) % pack.chunks.len();
                                    let (out, more) = std::mem::take(&mut rest).split_at_mut(64 << 10);
                                    rest = more;
                                    reads.push(pack.zlib_req(idx, out));
                                }
                                let res = execute_pooled(&reads);
                                assert!(res.iter().all(Result::is_ok));
                                for r in reads {
                                    release_instance(r.source.cast_mut().cast::<Instance<DStorageFile>>());
                                }
                                local_lats.push(t.elapsed().as_micros() as u64);
                            }
                        } else {
                            let exec = Executor::spawn_pipeline(Arc::clone(&errors), Some(pipe))
                                .expect("pipeline");
                            let status = make_status(SUBS_PER_QUEUE);
                            let starts: Vec<Instant> = (0..SUBS_PER_QUEUE)
                                .zip(qbufs.iter_mut())
                                .map(|(s, buf)| {
                                    let mut cmds = Vec::with_capacity(READS_PER_SUB + 1);
                                    let mut rest = buf.as_mut_slice();
                                    for k in 0..READS_PER_SUB {
                                        let idx = ((q * SUBS_PER_QUEUE + s) * 7 + k) % pack.chunks.len();
                                        let (out, more) = std::mem::take(&mut rest).split_at_mut(64 << 10);
                                        rest = more;
                                        cmds.push(Command::Read(pack.zlib_req(idx, out)));
                                    }
                                    add_ref_status(status);
                                    cmds.push(Command::Status { array: status as usize, index: s as u32 });
                                    let t = Instant::now();
                                    exec.push(cmds);
                                    t
                                })
                                .collect();
                            let mut seen = vec![false; SUBS_PER_QUEUE];
                            let mut done = 0;
                            let deadline = Instant::now() + Duration::from_secs(60);
                            while done < SUBS_PER_QUEUE {
                                assert!(Instant::now() < deadline, "bench timeout");
                                for s in 0..SUBS_PER_QUEUE {
                                    if !seen[s]
                                        && unsafe { &*status }.state.entries[s].load(Ordering::Acquire) != E_PENDING
                                    {
                                        seen[s] = true;
                                        done += 1;
                                        local_lats.push(starts[s].elapsed().as_micros() as u64);
                                    }
                                }
                                if done < SUBS_PER_QUEUE {
                                    std::thread::yield_now();
                                }
                            }
                            exec.drain();
                            release_instance(status);
                        }
                        local_lats
                    })
                })
                .collect();
            for h in handles {
                lats_us.extend(h.join().expect("queue thread"));
            }
        });
        let wall_ms = started.elapsed().as_secs_f64() * 1e3;
        let after = latency_totals();
        lats_us.sort_unstable();
        let n = lats_us.len();
        let pct = |p: usize| lats_us[(n * p / 100).min(n - 1)] as f64 / 1e3;
        println!(
            "{mode:12} wall={wall_ms:6.1}ms {:6.0}MB/s | p50={:5.2}ms p90={:5.2}ms p99={:5.2}ms max={:5.2}ms | fetch={}ms start={}ms tail={}ms work={}ms",
            bytes_in as f64 / 1e3 / wall_ms,
            pct(50),
            pct(90),
            pct(99),
            lats_us[n - 1] as f64 / 1e3,
            after.fetch_ms - before.fetch_ms,
            after.start_ms - before.start_ms,
            after.tail_ms - before.tail_ms,
            after.work_ms - before.work_ms,
        );
    }
}
