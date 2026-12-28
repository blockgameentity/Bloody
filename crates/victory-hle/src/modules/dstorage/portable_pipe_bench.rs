//! Submissions in the shape of the recorded loads (w381, w403: 42-90 reads of ~36 KiB compressed a
//! submission, one submission at a time a queue, 1 to 9 queues busy), the rayon path against the pipe.
//!
//! `DSTORAGE_PACKS=<dir of .ttpf>` takes real chunks, read only; without it a made-up pack is used.
//! `cargo nextest run --release -p victory-hle --lib bench_submissions --run-ignored all --no-capture`

use std::os::unix::io::AsRawFd;
use std::time::Instant;

use super::super::super::latency::{Totals, totals};
use super::*;

#[derive(Clone, Copy)]
struct Chunk {
    file: usize,
    offset: u64,
    src: u32,
    dst: u32,
}

fn set_mask(tid: i32, cpus: &[usize]) {
    let mut mask = [0u64; 16];
    for &c in cpus {
        mask[c / 64] |= 1 << (c % 64);
    }
    // SAFETY: `mask` is 128 bytes, the size given.
    unsafe { libc::sched_setaffinity(tid, 128, mask.as_ptr().cast()) };
}

/// Moves every worker of both paths to `cpus`.
fn place(cpus: &[usize]) {
    for task in std::fs::read_dir("/proc/self/task").into_iter().flatten().flatten() {
        let comm = std::fs::read_to_string(task.path().join("comm")).unwrap_or_default();
        if comm.starts_with("dstorage-") {
            set_mask(task.file_name().to_string_lossy().parse().expect("tid"), cpus);
        }
    }
}

/// The zlib chunks in `bytes` (they start on 16 bytes), found by inflating them.
fn chunks_in(file: usize, base: u64, bytes: &[u8]) -> Vec<Chunk> {
    let (mut found, mut at, mut out) = (Vec::new(), 0usize, vec![0u8; 4 << 20]);
    let mut inflate = zlib_rs::Inflate::new(true, 15);
    while at + 16 < bytes.len() {
        let head = u16::from_be_bytes([bytes[at], bytes[at + 1]]);
        if bytes[at] == 0x78 && head % 31 == 0 {
            inflate.reset(true);
            if let Ok(zlib_rs::Status::StreamEnd) = inflate.decompress(&bytes[at..], &mut out, zlib_rs::InflateFlush::Finish) {
                let (src, dst) = (inflate.total_in() as u32, inflate.total_out() as u32);
                if dst >= 4096 {
                    found.push(Chunk { file, offset: base + at as u64, src, dst });
                    at += src as usize & !15;
                }
            }
        }
        at += 16;
    }
    found
}

fn packs() -> (Vec<*mut c_void>, Vec<Chunk>, Option<Pack>) {
    let Some(dir) = std::env::var_os("DSTORAGE_PACKS") else {
        let pack = Pack::new();
        let chunks = pack.chunks.iter().map(|c| Chunk { file: 0, offset: c.0, src: c.1, dst: c.2.len() as u32 }).collect();
        return (vec![pack.file], chunks, Some(pack));
    };
    let mut paths: Vec<_> = std::fs::read_dir(dir).expect("DSTORAGE_PACKS").flatten().map(|e| e.path()).collect();
    paths.sort();
    paths.truncate(4);
    let (base, part) = (64u64 << 20, 20usize << 20);
    let found: Vec<_> = std::thread::scope(|s| {
        let all: Vec<_> = paths
            .iter()
            .enumerate()
            .map(|(i, p)| {
                s.spawn(move || {
                    use std::os::unix::fs::FileExt;
                    let file = std::fs::File::open(p).expect("a pack");
                    let mut bytes = vec![0u8; part];
                    file.read_exact_at(&mut bytes, base).expect("read");
                    (file, chunks_in(i, base, &bytes))
                })
            })
            .collect();
        all.into_iter().map(|t| t.join().expect("scan")).collect()
    });
    let (mut files, mut chunks) = (Vec::new(), Vec::new());
    for (file, found) in found {
        files.push(Instance::create(file_vtable(), DStorageFile { file, path: String::new(), direct: None }));
        chunks.extend(found);
    }
    (files, chunks, None)
}

/// Submissions of 42 to 90 reads: runs of 6 neighbours from places all over the packs.
fn submissions(chunks: &[Chunk], n: usize) -> Vec<Vec<Chunk>> {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move |below: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % below as u64) as usize
    };
    (0..n)
        .map(|_| (0..7 + next(9)).flat_map(|_| {
            let at = next(chunks.len() - 6);
            chunks[at..at + 6].to_vec()
        }).collect())
        .collect()
}

fn drop_cached(files: &[*mut c_void], subs: &[Vec<Chunk>]) {
    for c in subs.iter().flatten() {
        // SAFETY: a file object of ours; an advice on its own range.
        unsafe {
            let fd = (*files[c.file].cast::<Instance<DStorageFile>>()).state.file.as_raw_fd();
            libc::posix_fadvise(fd, c.offset as i64, i64::from(c.src), libc::POSIX_FADV_DONTNEED);
        }
    }
}

#[derive(Default)]
struct Side {
    lat_us: Vec<u64>,
    wall_ms: Vec<f64>,
    fetch: u64,
    start: u64,
    tail: u64,
    work: u64,
}

#[test]
#[ignore = "a benchmark"]
fn bench_submissions() {
    let (files, chunks, _pack) = packs();
    let mean = |f: fn(&Chunk) -> u32| (chunks.iter().map(|c| f(c) as usize).sum::<usize>() / chunks.len()) >> 10;
    println!("{} chunks, {} KiB -> {} KiB on average", chunks.len(), mean(|c| c.src), mean(|c| c.dst));
    let topo = victory_core::topology::host();
    let (p, e) = (topo.p_cores.clone(), topo.e_cores.clone());
    kernel(&files, &chunks, &p, &e);
    let pipe = pipe();
    const PER_QUEUE: usize = 4;
    let arena = 24usize << 20;
    let mut memory: Vec<Vec<u8>> = (0..9).map(|_| vec![1u8; arena]).collect();
    // What a load does beside the reads: address-space work, and destinations that are not faulted in.
    let mapper = std::env::var_os("BENCH_MAPPER").is_some();
    if mapper {
        std::thread::spawn(|| map_forever(16 << 20));
    }
    println!("mapper {mapper}, drops {:?}, batched {:?}", std::env::var("VICTORY_DROP_HOST_AVAIL_MIB"), std::env::var("VICTORY_DSTORAGE_PIPE"));
    let warmup = submissions(&chunks, 1);
    let ways: Vec<(&str, bool, &[usize])> = if e.is_empty() {
        vec![("pool", false, &p), ("pipe", true, &p)]
    } else {
        vec![("pool P", false, &p), ("pipe E", true, &e), ("pool E", false, &e), ("pipe P", true, &p)]
    };
    for queues in [1usize, 4, 9] {
        for cold in [true, false] {
            let subs = submissions(&chunks, queues * PER_QUEUE);
            let bytes: u64 = subs.iter().flatten().map(|c| u64::from(c.src)).sum();
            let mut sides: Vec<Side> = ways.iter().map(|_| Side::default()).collect();
            for round in 0..7usize {
                let mut order: Vec<usize> = (0..ways.len()).collect();
                if round % 2 == 1 {
                    order.reverse();
                }
                for w in order {
                    let (_, piped, cpus) = ways[w];
                    let run = |reads: &[Request]| if piped { pipe.execute(reads, true) } else { execute_pooled(reads) };
                    requests(&files, &warmup[0], &mut memory[0], &mut |r| drop(run(r)));
                    place(cpus);
                    if cold {
                        drop_cached(&files, &subs);
                    }
                    if mapper {
                        for m in &mut memory {
                            let from = m.as_ptr().align_offset(4096);
                            // SAFETY: whole pages of our own buffer, read again only after a write.
                            unsafe { libc::madvise(m.as_mut_ptr().add(from).cast(), (m.len() - from) & !4095, libc::MADV_DONTNEED) };
                        }
                    }
                    let (before, started) = (totals(), Instant::now());
                    let files = files.iter().map(|f| *f as usize).collect::<Vec<_>>();
                    let lat: Vec<u64> = std::thread::scope(|s| {
                        let queues: Vec<_> = subs
                            .chunks(PER_QUEUE)
                            .zip(&mut memory)
                            .map(|(mine, memory)| {
                                let (files, run) = (&files, &run);
                                s.spawn(move || {
                                    set_mask(0, cpus);
                                    let files: Vec<*mut c_void> = files.iter().map(|&f| f as *mut c_void).collect();
                                    mine.iter()
                                        .map(|sub| {
                                            let mut us = 0;
                                            requests(&files, sub, memory, &mut |reads| {
                                                let t = Instant::now();
                                                let ok = run(reads).iter().all(Result::is_ok);
                                                us = t.elapsed().as_micros() as u64;
                                                assert!(ok);
                                            });
                                            us
                                        })
                                        .collect::<Vec<_>>()
                                })
                            })
                            .collect();
                        queues.into_iter().flat_map(|q| q.join().expect("queue")).collect()
                    });
                    let (wall, after): (f64, Totals) = (started.elapsed().as_secs_f64() * 1e3, totals());
                    let side = &mut sides[w];
                    side.lat_us.extend(lat);
                    side.wall_ms.push(wall);
                    side.fetch += after.fetch_ms - before.fetch_ms;
                    side.start += after.start_ms - before.start_ms;
                    side.tail += after.tail_ms - before.tail_ms;
                    side.work += after.work_ms - before.work_ms;
                }
            }
            println!("-- {queues} queues, {} page cache, {} MiB in", if cold { "cold" } else { "warm" }, bytes >> 20);
            for ((name, ..), s) in ways.iter().zip(&mut sides) {
                s.lat_us.sort_unstable();
                s.wall_ms.sort_by(f64::total_cmp);
                let n = s.lat_us.len();
                let (wall, each) = (s.wall_ms[s.wall_ms.len() / 2], |ms: u64| ms as f64 / n as f64);
                println!(
                    "{name:7} submission p50 {:6.1} p90 {:6.1} ms | {:5.0} MB/s in | of it fetch {:5.1} start {:4.1} tail {:4.1} | work {:6.1} ms",
                    s.lat_us[n / 2] as f64 / 1e3,
                    s.lat_us[n * 9 / 10] as f64 / 1e3,
                    bytes as f64 / 1e3 / wall,
                    each(s.fetch), each(s.start), each(s.tail), each(s.work),
                );
            }
        }
    }
}

fn map_forever(len: usize) {
    loop {
        // SAFETY: a mapping of our own, made and dropped.
        unsafe {
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE;
            let at = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0);
            libc::munmap(at, len);
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// Makes `sub`'s requests over `memory` and hands them to `run`.
fn requests(files: &[*mut c_void], sub: &[Chunk], memory: &mut [u8], run: &mut dyn FnMut(&[Request])) {
    let mut rest = memory;
    let mut reads = Vec::with_capacity(sub.len());
    for c in sub {
        let Some((out, more)) = std::mem::take(&mut rest).split_at_mut_checked(c.dst as usize) else { break };
        rest = more;
        reads.push(Request { offset: c.offset, source_size: c.src, ..request(1, files[c.file], out) });
    }
    // One plain read, far from the others.
    if let (Some(c), Some((out, _))) = (sub.first(), rest.split_at_mut_checked(512 << 10)) {
        let offset = if c.offset > 32 << 20 { c.offset - (24 << 20) } else { 0 };
        reads.push(Request { offset, ..request(0, files[c.file], out) });
    }
    run(&reads);
}

/// One thread's inflate rate on each kind of core: what the workers have to multiply.
fn kernel(files: &[*mut c_void], chunks: &[Chunk], p: &[usize], e: &[usize]) {
    use std::os::unix::fs::FileExt;
    let some: Vec<(Vec<u8>, u32)> = chunks
        .iter()
        .step_by(chunks.len() / 200 + 1)
        .map(|c| {
            let mut b = vec![0u8; c.src as usize];
            // SAFETY: a file object of ours.
            unsafe { &(*files[c.file].cast::<Instance<DStorageFile>>()).state.file }.read_exact_at(&mut b, c.offset).expect("read");
            (b, c.dst)
        })
        .collect();
    let (src, dst) = some.iter().fold((0, 0), |a, c| (a.0 + c.0.len(), a.1 + c.1 as usize));
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut out = vec![0u8; 4 << 20];
            for (name, cpu) in [("P", p.first()), ("E", e.first())] {
                let Some(&cpu) = cpu else { continue };
                set_mask(0, &[cpu]);
                let best = (0..5)
                    .map(|_| {
                        let t = Instant::now();
                        for (b, n) in &some {
                            super::super::super::exec::inflate_zlib(b, &mut out[..*n as usize]).expect("inflate");
                        }
                        t.elapsed().as_secs_f64()
                    })
                    .fold(f64::MAX, f64::min);
                println!("inflate, one {name} core: {:.0} MB/s in, {:.0} MB/s out", src as f64 / best / 1e6, dst as f64 / best / 1e6);
            }
        });
    });
}
