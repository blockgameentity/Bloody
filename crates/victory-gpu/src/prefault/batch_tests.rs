use std::cell::RefCell;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::*;

const MIB: u64 = 1 << 20;
const PG: u64 = 64 << 10;

fn run(va: u64, offset: u64, len: u64, fd: i32) -> PhysRun {
    PhysRun { va, offset, len, backing: 1, fd, size: 1 << 40, keep: Arc::new(()) }
}

fn find(runs: &[PhysRun], at: u64) -> Option<PhysRun> {
    runs.iter().find(|r| r.va <= at && at < r.va + r.len).cloned()
}

fn after(runs: &[PhysRun], at: u64) -> NextRun {
    runs.iter().map(|r| r.va).filter(|&v| v > at).min().map_or(NextRun::Never, NextRun::At)
}

#[derive(Debug, PartialEq, Clone, Copy)]
enum Did {
    Commit(i32, u64, u64),
    Populate(u64, u64, bool),
}

#[test]
fn contiguous_same_fd_runs_coalesce_into_one_commit() {
    let runs = [
        run(0x10_0000, 0x20_0000, MIB, 3),
        run(0x20_0000, 0x30_0000, MIB, 3), // contiguous in fd 3!
        run(0x30_0000, 0x40_0000, MIB, 3), // contiguous in fd 3!
        run(0x40_0000, 0x90_0000, MIB, 3), // non-contiguous offset in fd 3
        run(0x50_0000, 0x00_0000, MIB, 4), // different fd
    ];
    let did = RefCell::new(Vec::new());
    let (ok, merged) = walk_batched(
        0x10_0000,
        0x60_0000,
        |a| find(&runs, a),
        |a| after(&runs, a),
        |fd, off, len| {
            did.borrow_mut().push(Did::Commit(fd, off, len));
            true
        },
        |at, len, c| {
            did.borrow_mut().push(Did::Populate(at, len, c));
            true
        },
    );
    assert!(ok);
    assert_eq!(merged, 2);
    assert_eq!(
        did.into_inner(),
        vec![
            Did::Commit(3, 0x20_0000, 3 * MIB), // 3 runs merged into 1!
            Did::Commit(3, 0x90_0000, MIB),
            Did::Populate(0x10_0000, 4 * MIB, true), // 1 batched populate!
            Did::Commit(4, 0, MIB),
            Did::Populate(0x50_0000, MIB, true),
        ]
    );
}

#[test]
fn refused_fd_is_not_retried_within_same_walk() {
    let runs = [
        run(0x10_0000, 0x0, MIB, 7),
        run(0x20_0000, 0x50_0000, MIB, 7), // same fd, separate commit attempt
        run(0x30_0000, 0x0, MIB, 8), // different fd still gets tried
    ];
    let mut commits = Vec::new();
    let mut pops = Vec::new();
    let (ok, _) = walk_batched(
        0x10_0000,
        0x40_0000,
        |a| find(&runs, a),
        |a| after(&runs, a),
        |fd, off, _| {
            commits.push((fd, off));
            fd != 7
        },
        |at, len, c| {
            pops.push((at, len, c));
            true
        },
    );
    assert!(ok);
    assert_eq!(commits, vec![(7, 0), (8, 0)], "fd 7 refused once and skipped thereafter");
    assert_eq!(pops, vec![(0x10_0000, 0x30_0000, false)]);
}

#[test]
fn recent_prefault_deduplicates_within_ttl_and_expires() {
    let mut recent = RecentPrefault::new(Duration::from_millis(25));
    let t0 = Instant::now();
    assert!(!recent.covers(0x1000, 0x5000, t0));
    recent.record(0x1000, 0x9000, t0);
    assert!(recent.covers(0x1000, 0x5000, t0 + Duration::from_millis(10)));
    assert!(recent.covers(0x2000, 0x9000, t0 + Duration::from_millis(24)));
    assert!(!recent.covers(0x1000, 0xa000, t0 + Duration::from_millis(10)), "extends past recorded range");
    assert!(!recent.covers(0x1000, 0x5000, t0 + Duration::from_millis(30)), "expired past TTL");
    // Ring eviction stays bounded (disjoint addresses above the recorded entry).
    for i in 0..RECENT_CAP as u64 {
        let base = 0x10_0000 + i * PG;
        recent.record(base, base + PG, t0);
    }
    assert!(!recent.covers(0x1000, 0x5000, t0));
    let last = 0x10_0000 + (RECENT_CAP as u64 - 1) * PG;
    assert!(recent.covers(last, last + PG, t0));
}

#[test]
fn batched_prepare_populates_same_pages_and_skips_repeat() {
    let len = 8 * MIB;
    // SAFETY: fresh memfd and mapping of our own.
    let (fd, p) = unsafe {
        let fd = libc::memfd_create(c"batch-prefault-test".as_ptr(), 0);
        assert!(fd >= 0 && libc::ftruncate(fd, len as i64) == 0);
        let p = libc::mmap(
            std::ptr::null_mut(),
            len as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        );
        assert_ne!(p, libc::MAP_FAILED);
        (fd, p as u64)
    };
    let n1 = prepare(p, p + len, Some((fd, 0)));
    assert!(n1 >= 2, "8 MiB in 4 MiB windows -> at least 2 slices, got {n1}");
    let n2 = prepare(p, p + len, Some((fd, 0)));
    assert_eq!(n2, 0, "immediate repeat hits RecentPrefault ring");
    let mut vec = vec![0u8; (len / PAGE) as usize];
    // SAFETY: mapping is `len` bytes long.
    unsafe { libc::mincore(p as *mut _, len as usize, vec.as_mut_ptr()) };
    assert!(vec.iter().all(|b| b & 1 == 1), "all pages resident");
    // SAFETY: ours.
    unsafe {
        libc::munmap(p as *mut _, len as usize);
        libc::close(fd);
    }
}

/// CPU micro-bench: 64 MiB batched file-commit-first prefault vs legacy 2 MiB slice populate.
/// Run with: `cargo nextest run -p victory-gpu --lib --release --run-ignored only bench_prefault_batch --no-capture`
#[test]
#[ignore = "timing micro-bench: needs 64 MiB memfd"]
fn bench_prefault_batch_vs_legacy() {
    let len = 64 * MIB;
    let make_memfd = || unsafe {
        let fd = libc::memfd_create(c"batch-bench".as_ptr(), 0);
        assert!(fd >= 0 && libc::ftruncate(fd, len as i64) == 0);
        let p = libc::mmap(
            std::ptr::null_mut(),
            len as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        );
        assert_ne!(p, libc::MAP_FAILED);
        (fd, p as u64)
    };

    let (fd_old, p_old) = make_memfd();
    let t_old = Instant::now();
    let slices_old = super::super::populate_sliced(p_old as usize, len, 2 << 20);
    let d_old = t_old.elapsed();

    let (fd_new, p_new) = make_memfd();
    let t_new = Instant::now();
    let slices_new = prepare(p_new, p_new + len, Some((fd_new, 0)));
    let d_new = t_new.elapsed();

    let t_rep = Instant::now();
    let slices_rep = prepare(p_new, p_new + len, Some((fd_new, 0)));
    let d_rep = t_rep.elapsed();

    // SAFETY: ours.
    unsafe {
        libc::munmap(p_old as *mut _, len as usize);
        libc::close(fd_old);
        libc::munmap(p_new as *mut _, len as usize);
        libc::close(fd_new);
    }
    println!(
        "prefault 64 MiB: legacy_2m={d_old:?} (slices={slices_old}) batch_4m={d_new:?} (slices={slices_new}) batch_repeat={d_rep:?} (slices={slices_rep})"
    );
}