//! Contended micro-bench: what a thread that needs the address-space lock for writing (the title's own
//! `XMemMapPhysicalPages` `mmap(MAP_FIXED)`) and a thread that page-faults wait while workers move bytes of a memfd the
//! three ways. Run: `scripts/shell cargo nextest run -p victory-gpu --run-ignored only --no-capture bench_waiter_latency`.
//! (CPU only; the workers do what `vram-shadow` / `vram-promote` do per move: small reads, 64 KiB tile reads, a write.)

use super::*;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

const PG: usize = 4096;
const WORKERS: usize = 4;
const RUN: Duration = Duration::from_millis(1500);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    /// `map_view` as before: reserve, `MAP_FIXED` over it, `munmap` on drop.
    Reserved,
    /// `map_view` with the single `mmap`.
    Direct,
    /// `pread` / `pwrite`.
    Io,
}

fn move_bytes(way: Way, fd: i32, off: u64, n: usize, write_it: bool, buf: &mut [u8]) {
    match way {
        Way::Io => {
            if write_it {
                assert!(write_mode(true, fd, off, &buf[..n]));
            } else {
                assert!(read_into_mode(true, fd, off, &mut buf[..n]));
            }
        }
        Way::Reserved | Way::Direct => {
            let page = off & !4095;
            let view = crate::phys::os::map_view_inner(fd, page, (off - page) + n as u64, 4096, way == Way::Direct).unwrap();
            // SAFETY: the view maps `(off - page) + n` bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(view.ptr.add((off - page) as usize), n) };
            if write_it {
                bytes.copy_from_slice(&buf[..n]);
            } else {
                buf[..n].copy_from_slice(bytes);
            }
        }
    }
}

fn pct(v: &mut [u32], p: f64) -> u32 {
    v.sort_unstable();
    v.get(((v.len() as f64 * p) as usize).min(v.len().saturating_sub(1))).copied().unwrap_or(0)
}

/// `(moves, title mmap latencies us, fault latencies us)` over [`RUN`].
fn run(way: Way, fd: i32, len: usize) -> (u64, Vec<u32>, Vec<u32>) {
    let stop = AtomicBool::new(false);
    let moves = AtomicU64::new(0);
    let (mut maps, mut faults) = (Vec::new(), Vec::new());
    std::thread::scope(|s| {
        for w in 0..WORKERS {
            let (stop, moves) = (&stop, &moves);
            s.spawn(move || {
                let mut buf = vec![0xA5u8; 64 << 10];
                let mut i = w * 7919;
                while !stop.load(Relaxed) {
                    // 3 small reads (a shadow's counter edge), one tile read, one small write.
                    for (n, wr) in [(528, false), (2736, false), (64, false), (64 << 10, false), (256, true)] {
                        let off = ((i * 4099) % (len - (80 << 10))) as u64;
                        move_bytes(way, fd, off, n, wr, &mut buf);
                        moves.fetch_add(1, Relaxed);
                        i += 1;
                    }
                }
            });
        }
        // The title: `mmap(MAP_FIXED)` of 64 KiB of the memfd over its own reserved slot, as XMemMapPhysicalPages does.
        let title = s.spawn(|| {
            // SAFETY: a private reservation of 64 slots of 64 KiB, replaced slot by slot.
            let base = unsafe { libc::mmap(std::ptr::null_mut(), 64 * (64 << 10), libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
            assert_ne!(base, libc::MAP_FAILED);
            let mut lat = Vec::new();
            let mut i = 0usize;
            while !stop.load(Relaxed) {
                let slot = (i % 64) * (64 << 10);
                let t = Instant::now();
                // SAFETY: inside the reservation.
                let p = unsafe { libc::mmap(base.cast::<u8>().add(slot).cast(), 64 << 10, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, fd, ((i * 17) % 100 * (64 << 10)) as libc::off_t) };
                lat.push(t.elapsed().as_micros() as u32);
                assert_ne!(p, libc::MAP_FAILED);
                i += 1;
                std::thread::sleep(Duration::from_micros(200));
            }
            lat
        });
        // A page fault: first touch of fresh anonymous memory takes the lock for reading.
        let fault = s.spawn(|| {
            // SAFETY: private anonymous memory touched once per page.
            let p = unsafe { libc::mmap(std::ptr::null_mut(), 1 << 28, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
            assert_ne!(p, libc::MAP_FAILED);
            let mut lat = Vec::new();
            let mut i = 0usize;
            while !stop.load(Relaxed) && i < (1 << 28) / PG {
                let t = Instant::now();
                // SAFETY: inside the mapping.
                unsafe { std::ptr::write_volatile(p.cast::<u8>().add(i * PG), 1) };
                lat.push(t.elapsed().as_micros() as u32);
                i += 1;
                if i % 8 == 0 {
                    std::thread::sleep(Duration::from_micros(100));
                }
            }
            // SAFETY: our mapping.
            unsafe { libc::munmap(p, 1 << 28) };
            lat
        });
        std::thread::sleep(RUN);
        stop.store(true, Relaxed);
        maps = title.join().unwrap();
        faults = fault.join().unwrap();
    });
    (moves.load(Relaxed), maps, faults)
}

#[test]
#[ignore = "bench: ~6 s, contended"]
fn bench_waiter_latency() {
    let len = 64 << 20;
    // SAFETY: a memfd of our own.
    let fd = unsafe { libc::memfd_create(c"backing-io-bench".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(fd >= 0 && unsafe { libc::ftruncate(fd, len as libc::off_t) } == 0);
    assert!(write_mode(true, fd, 0, &vec![3u8; len]));
    let mut table = String::new();
    for way in [Way::Reserved, Way::Direct, Way::Io] {
        let (moves, mut maps, mut faults) = run(way, fd, len);
        table += &format!(
            "{way:?}: {:.0} moves/s | title mmap p50 {} p99 {} max {} us (n={}) | page fault p50 {} p99 {} max {} us (n={})\n",
            moves as f64 / RUN.as_secs_f64(),
            pct(&mut maps, 0.5), pct(&mut maps, 0.99), pct(&mut maps, 1.0), maps.len(),
            pct(&mut faults, 0.5), pct(&mut faults, 0.99), pct(&mut faults, 1.0), faults.len(),
        );
    }
    eprintln!("{WORKERS} workers x (3 small reads + 1 tile read + 1 small write) per round:\n{table}");
}

/// The promotion workers' reads with a stack of buffers a thread against the bounded pool of all threads
/// (`VICTORY_SCRATCH_POOL`): batches of four runs, 64 KiB to 4 MiB each, on 1 and 6 threads, sides alternating.
/// `scripts/shell cargo nextest run -p victory-gpu --run-ignored only --no-capture bench_scratch_pool`
#[test]
#[ignore = "bench"]
fn bench_scratch_pool() {
    use super::scratch::{Pool, give_to, take_from};
    // SAFETY: a memfd of our own.
    let fd = unsafe { libc::memfd_create(c"scratch-bench".as_ptr(), libc::MFD_CLOEXEC) };
    const FILE: usize = 64 << 20;
    // SAFETY: sizing it.
    assert_eq!(unsafe { libc::ftruncate(fd, FILE as libc::off_t) }, 0);
    let chunk = vec![7u8; 1 << 20];
    for at in 0..FILE >> 20 {
        assert!(write_mode(true, fd, (at as u64) << 20, &chunk));
    }
    for (threads, cap_mib) in [(1usize, 32usize), (2, 32), (6, 32), (6, 64), (6, 128)] {
        let pool = &Pool::new(cap_mib << 20);
        let mut us: [Vec<f64>; 2] = Default::default();
        for round in 0..10 {
            let side = round % 2;
            let on = (side == 1).then_some(pool);
            let t = Instant::now();
            std::thread::scope(|s| {
                for w in 0..threads {
                    s.spawn(move || {
                        let mut x = 0x9E37_79B9u64 + w as u64;
                        for _ in 0..200 {
                            let runs: Vec<Vec<u8>> = (0..4)
                                .map(|_| {
                                    x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                                    let n = (64usize << 10) << ((x >> 40) % 7);
                                    let off = ((x >> 20) as usize % (FILE - n)) & !4095;
                                    let mut b = take_from(on, n);
                                    assert!(fill_buf_mode(true, fd, off as u64, n, &mut b));
                                    b
                                })
                                .collect();
                            runs.into_iter().for_each(|b| give_to(on, b));
                        }
                    });
                }
            });
            us[side].push(t.elapsed().as_secs_f64() * 1e6 / 200.0);
        }
        us.iter_mut().for_each(|v| v.sort_by(f64::total_cmp));
        println!("{threads} threads, pool of {cap_mib} MiB: us a batch of four runs, stack a thread {:.0}, pool {:.0} (medians of 5)", us[0][2], us[1][2]);
    }
    // SAFETY: our fd.
    unsafe { libc::close(fd) };
}
