use super::super::vram_host::{data_ranges, data_ranges_paced};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Instant;

const MIB: u64 = 1 << 20;

fn memfd(populated_mib: u64, sparse_mib: u64) -> i32 {
    // SAFETY: a fresh memfd of our own.
    let fd = unsafe { libc::memfd_create(c"seek-lock".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(fd >= 0);
    // SAFETY: sizing our own memfd.
    assert_eq!(unsafe { libc::ftruncate(fd, ((populated_mib + sparse_mib) * MIB) as i64) }, 0);
    let chunk = vec![1u8; MIB as usize];
    for i in 0..populated_mib {
        // SAFETY: writing inside our own memfd.
        assert_eq!(unsafe { libc::pwrite(fd, chunk.as_ptr().cast(), MIB as usize, (i * MIB) as i64) }, MIB as isize);
    }
    fd
}

/// The old two-call walk (what `VICTORY_SEEK_NOWALK=0` runs).
fn walk(fd: i32, start: u64, len: u64) -> Vec<(u64, u64)> {
    let (end, mut out, mut at) = (start + len, Vec::new(), start);
    while at < end {
        // SAFETY: lseek on a descriptor of ours.
        let d = unsafe { libc::lseek(fd, at as i64, libc::SEEK_DATA) };
        if d < 0 || d as u64 >= end {
            break;
        }
        let h = unsafe { libc::lseek(fd, d, libc::SEEK_HOLE) };
        let h = if h < 0 { end } else { (h as u64).min(end) };
        out.push((d as u64, h - d as u64));
        at = h;
    }
    out
}

/// The probe-only `data_ranges` returns the old walk's ranges, for short windows, windows past `PROBE_MAX`
/// (a whole chunk) and windows that start or end inside a data run.
#[test]
fn data_ranges_without_the_walk_match_the_walk() {
    let fd = memfd(0, 40);
    let page = [7u8; 4096];
    let mut at = |a: u64, n: u64| {
        for p in 0..n {
            // SAFETY: 4 KiB inside our own memfd.
            assert_eq!(unsafe { libc::pwrite(fd, page.as_ptr().cast(), 4096, (a + p * 4096) as i64) }, 4096);
        }
    };
    at(MIB, 16);
    at(3 * MIB + 0x1000, 5);
    at(8 * MIB, 256);
    at(20 * MIB, 2048);
    at(39 * MIB + 0xff000, 1);
    for (s, l) in [(0, 40 * MIB), (MIB, 0x10000), (MIB - 0x10000, 0x30000), (3 * MIB, 0x10000), (8 * MIB + 0x8000, 0x40000), (9 * MIB - 0x1000, 0x3000), (0, 12 * MIB), (21 * MIB, 25 * MIB)] {
        assert_eq!(data_ranges(fd, s, l), walk(fd, s, l), "window {s:#x}+{l:#x}");
    }
    // SAFETY: our descriptor.
    unsafe { libc::close(fd) };
}

/// Mean and max latency (us) of one `SEEK_DATA` probe of `probe_fd` while a thread loops `walker` on `walker_fd`.
fn probe_beside(probe_fd: i32, walker: &(dyn Fn() + Sync)) -> (f64, f64) {
    let stop = AtomicBool::new(false);
    let mut res = (0.0, 0.0);
    std::thread::scope(|s| {
        s.spawn(|| {
            while !stop.load(Relaxed) {
                walker();
            }
        });
        let h = s.spawn(|| {
            let (mut sum, mut mx, n) = (0f64, 0f64, 2000u64);
            for i in 0..n {
                let t = Instant::now();
                // SAFETY: lseek on a descriptor of ours.
                unsafe { libc::lseek(probe_fd, ((i % 200) * 4096) as i64, libc::SEEK_DATA) };
                let us = t.elapsed().as_secs_f64() * 1e6;
                sum += us;
                mx = f64::max(mx, us);
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            (sum / n as f64, mx)
        });
        res = h.join().unwrap();
        stop.store(true, Relaxed);
    });
    res
}

/// What a reader of one `SEEK_DATA` probe waits beside a promote-window test of the same memfd, through the old
/// `SEEK_HOLE` walk and through `data_ranges` (probe only); a file of its own per thread is no help (same inode).
/// `SEEK_PT_MIB` MiB populated (default 256); run `--run-ignored only bench_probe_latency --no-capture`.
#[test]
#[ignore = "bench: SEEK_PT_MIB MiB memfd, ~3 s"]
fn bench_probe_latency_beside_the_window_test() {
    let populated: u64 = std::env::var("SEEK_PT_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let fd = memfd(populated, 1);
    let ctl = memfd(populated, 1);
    // SAFETY: a second open file of the same inode.
    let own = unsafe { libc::open(format!("/proc/self/fd/{fd}\0").as_ptr().cast(), libc::O_RDONLY) };
    assert!(own >= 0);
    let win = 8 * MIB;
    let old = probe_beside(fd, &|| drop(walk(fd, 0, win)));
    let own_file = probe_beside(own, &|| drop(walk(fd, 0, win)));
    let other_inode = probe_beside(ctl, &|| drop(walk(fd, 0, win)));
    let new = probe_beside(fd, &|| drop(data_ranges(fd, 0, win)));
    let t = Instant::now();
    let n = 20;
    for _ in 0..n {
        drop(walk(fd, 0, win));
    }
    let walk_ms = t.elapsed().as_secs_f64() * 1e3 / n as f64;
    let t = Instant::now();
    for _ in 0..n {
        drop(data_ranges(fd, 0, win));
    }
    let probe_ms = t.elapsed().as_secs_f64() * 1e3 / n as f64;
    let t = Instant::now();
    drop(data_ranges_paced(fd, 0, win));
    let paced_ms = t.elapsed().as_secs_f64() * 1e3;
    println!("window test of 8 MiB in a {populated} MiB populated memfd: SEEK_HOLE walk {walk_ms:.2} ms, probe {probe_ms:.2} ms, paced {paced_ms:.1} ms");
    println!("SEEK_DATA probe beside a walker, mean/max us: old walk {:.1}/{:.0}; old walk, own open file of the inode {:.1}/{:.0}; old walk, other inode {:.1}/{:.0}; NOWALK data_ranges {:.1}/{:.0}", old.0, old.1, own_file.0, own_file.1, other_inode.0, other_inode.1, new.0, new.1);
    // SAFETY: our descriptors.
    unsafe {
        libc::close(own);
        libc::close(fd);
        libc::close(ctl);
    }
}
