use super::*;

fn model(data: &[(u64, u64)], at: u64) -> i64 {
    // The page-granular answer of `lseek(SEEK_DATA)` over `data` (sorted, page aligned).
    for &(s, l) in data {
        if at < s + l {
            return at.max(s) as i64;
        }
    }
    -1
}

fn old_walk(data: &[(u64, u64)], start: u64, len: u64) -> Vec<(u64, u64)> {
    // What the `SEEK_DATA` + `SEEK_HOLE` walk returns: runs clipped to the window.
    let end = start + len;
    data.iter()
        .filter_map(|&(s, l)| {
            let (a, b) = (s.max(start), (s + l).min(end));
            (a < b).then(|| (a, b - a))
        })
        .collect()
}

#[test]
fn probing_gives_the_runs_of_the_two_call_walk() {
    let data = [(0x2000u64, 0x3000u64), (0x6000, 0x1000), (0x10000, 0x20000), (0x40000, 0x1000)];
    for (start, len) in [(0u64, 0x50000u64), (0x3000, 0x4000), (0x10000, 0x10000), (0x7000, 0x9000), (0x2000, 0x1000)] {
        let got = probe_ranges(start, len, |at| model(&data, at));
        assert_eq!(got, old_walk(&data, start, len), "window {start:#x}+{len:#x}");
    }
}

#[test]
fn a_window_of_holes_costs_one_probe_and_a_full_one_a_probe_per_page() {
    let mut calls = 0;
    assert!(probe_ranges(0x10000, 0x10000, |_| { calls += 1; -1 }).is_empty());
    assert_eq!(calls, 1);
    let all = [(0u64, 1u64 << 30)];
    let mut calls = 0;
    let got = probe_ranges(0x20000, 0x10000, |at| { calls += 1; model(&all, at) });
    assert_eq!(got, vec![(0x20000, 0x10000)]);
    assert_eq!(calls, 16, "one SEEK_DATA per 4 KiB page of a 64 KiB tile");
}

#[test]
fn a_random_sparse_file_matches_the_old_walk() {
    let mut x = 0x9e3779b97f4a7c15u64;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for _ in 0..200 {
        let mut data: Vec<(u64, u64)> = Vec::new();
        let mut at = 0u64;
        while at < 0x100000 {
            let hole = (rnd() % 6) * PAGE;
            let run = (1 + rnd() % 9) * PAGE;
            if hole != 0 {
                data.push((at + hole, run));
            }
            at += hole + run + PAGE;
        }
        // Merge touching runs the way the file would see them.
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (s, l) in data {
            match merged.last_mut() {
                Some((ms, ml)) if *ms + *ml == s => *ml += l,
                _ => merged.push((s, l)),
            }
        }
        let start = (rnd() % 64) * PAGE;
        let len = (1 + rnd() % 128) * PAGE;
        assert_eq!(
            probe_ranges(start, len, |a| model(&merged, a)),
            old_walk(&merged, start, len),
            "{merged:x?} window {start:#x}+{len:#x}"
        );
    }
}

/// On a real memfd: the probe and the `SEEK_HOLE` walk agree, and the probe never visits the rest of the file.
#[test]
fn a_real_memfd_agrees_with_seek_hole() {
    // SAFETY: a fresh memfd of our own.
    let fd = unsafe { libc::memfd_create(c"hole-scan".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(fd >= 0);
    let mib = 1u64 << 20;
    // SAFETY: sizing our own memfd.
    assert_eq!(unsafe { libc::ftruncate(fd, (16 * mib) as i64) }, 0);
    let page = vec![7u8; 4096];
    let write = |at: u64| {
        // SAFETY: 4 KiB inside our own memfd.
        assert_eq!(unsafe { libc::pwrite(fd, page.as_ptr().cast(), 4096, at as i64) }, 4096);
    };
    for p in 0..16 {
        write(mib + p * 4096);
    }
    for p in [0u64, 1, 5, 6, 7] {
        write(3 * mib + p * 4096);
    }
    for p in 0..256 {
        write(8 * mib + p * 4096);
    }
    let seek = |at: u64| unsafe { libc::lseek(fd, at as i64, libc::SEEK_DATA) };
    let hole_walk = |start: u64, len: u64| {
        let end = start + len;
        let mut out = Vec::new();
        let mut at = start;
        while at < end {
            let data = unsafe { libc::lseek(fd, at as i64, libc::SEEK_DATA) };
            if data < 0 || data as u64 >= end {
                break;
            }
            let hole = unsafe { libc::lseek(fd, data, libc::SEEK_HOLE) };
            let hole = if hole < 0 { end } else { (hole as u64).min(end) };
            out.push((data as u64, hole - data as u64));
            at = hole;
        }
        out
    };
    for (start, len) in [(0, 16 * mib), (mib, 0x10000), (mib - 0x10000, 0x30000), (3 * mib, 0x10000), (8 * mib + 0x8000, 0x40000), (9 * mib - 0x1000, 0x3000)] {
        assert_eq!(probe_ranges(start, len, seek), hole_walk(start, len), "window {start:#x}+{len:#x}");
    }
    // SAFETY: our own descriptor.
    unsafe { libc::close(fd) };
}

/// Bench (opt-in: `cargo nextest run -p victory-gpu --run-ignored only bench_the_promote_hole_test --no-capture`):
/// the cost of one 8 MiB batch window (128 tiles, what `upload_and_init_batch_with` asks) in a memfd populated
/// for `HOLE_BENCH_MIB` (default 1024) after the window, by the two-call `SEEK_DATA` + `SEEK_HOLE` walk
/// (`VICTORY_HOLE_PROBE` off) and by the probe (on, and implied by `VICTORY_VRAM_PROMOTE_HOT=1`).
#[test]
#[ignore = "bench: allocates HOLE_BENCH_MIB of memfd"]
fn bench_the_promote_hole_test() {
    let mib = 1u64 << 20;
    let total: u64 = std::env::var("HOLE_BENCH_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
    // SAFETY: a fresh memfd of our own.
    let fd = unsafe { libc::memfd_create(c"hole-bench".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(fd >= 0);
    // SAFETY: sizing and allocating our own memfd.
    assert_eq!(unsafe { libc::ftruncate(fd, ((total + 16) * mib) as i64) }, 0);
    let chunk = vec![1u8; mib as usize];
    for i in 0..total {
        assert_eq!(unsafe { libc::pwrite(fd, chunk.as_ptr().cast(), mib as usize, (i * mib) as i64) }, mib as isize);
    }
    let walk = |start: u64, len: u64| {
        let end = start + len;
        let (mut out, mut at) = (Vec::new(), start);
        while at < end {
            let data = unsafe { libc::lseek(fd, at as i64, libc::SEEK_DATA) };
            if data < 0 || data as u64 >= end {
                break;
            }
            let hole = unsafe { libc::lseek(fd, data, libc::SEEK_HOLE) };
            let hole = if hole < 0 { end } else { (hole as u64).min(end) };
            out.push((data as u64, hole - data as u64));
            at = hole;
        }
        out
    };
    let seek = |at: u64| unsafe { libc::lseek(fd, at as i64, libc::SEEK_DATA) };
    let window = 8 * mib;
    let n = 50u64;
    let time = |f: &dyn Fn(u64) -> Vec<(u64, u64)>| {
        let t = std::time::Instant::now();
        let mut bytes = 0;
        for i in 0..n {
            bytes += f(i * window % (total * mib - window)).iter().map(|r| r.1).sum::<u64>();
        }
        (t.elapsed().as_secs_f64() * 1e6 / n as f64, bytes / n)
    };
    let (old_us, old_b) = time(&|s| walk(s, window));
    let (probe_us, probe_b) = time(&|s| probe_ranges(s, window, seek));
    println!("hole test per 8 MiB window, {total} MiB populated: SEEK_HOLE walk {old_us:.0} us, probe {probe_us:.0} us (x{:.0}); bytes {old_b} = {probe_b}", old_us / probe_us.max(0.01));
    assert_eq!(old_b, probe_b);
    // SAFETY: our own descriptor.
    unsafe { libc::close(fd) };
}
