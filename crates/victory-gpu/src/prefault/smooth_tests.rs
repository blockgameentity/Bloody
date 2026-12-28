use super::*;
use std::cell::RefCell;
use std::sync::Arc;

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

/// What a walk asks for; commits at a file offset of `refuse` are refused.
fn plan(lo: u64, hi: u64, files_only: bool, runs: &[PhysRun], refuse: Option<u64>) -> Vec<Did> {
    let did = RefCell::new(Vec::new());
    let ok = walk(
        lo,
        hi,
        files_only,
        |a| find(runs, a),
        |a| after(runs, a),
        |fd, at, len| {
            did.borrow_mut().push(Did::Commit(fd, at, len));
            refuse != Some(at)
        },
        |at, len, committed| {
            did.borrow_mut().push(Did::Populate(at, len, committed));
            true
        },
    );
    assert!(ok);
    did.into_inner()
}

#[test]
fn runs_are_committed_before_their_populate_and_gaps_are_not() {
    use Did::*;
    let runs = [run(0x10_0000, 0x70_0000, PG, 3), run(0x11_0000, 0, PG, 4), run(0x14_0000, 0x20_0000, 5 * MIB, 3)];
    let (lo, hi) = (0x10_8000, 0x14_0000 + 3 * MIB);
    let want = [
        Commit(3, 0x70_8000, 0x8000),
        Commit(4, 0, PG),
        Populate(lo, 0x1_8000, true),
        Populate(0x12_0000, 0x2_0000, false),
        Commit(3, 0x20_0000, 2 * MIB),
        Populate(0x14_0000, 2 * MIB, true),
        Commit(3, 0x40_0000, MIB),
        Populate(0x34_0000, MIB, true),
    ];
    assert_eq!(plan(lo, hi, false, &runs, None), want);
    let files: Vec<Did> = want.iter().copied().filter(|d| !matches!(d, Populate(_, _, false))).collect();
    assert_eq!(plan(lo, hi, true, &runs, None), files, "the warm leaves the gap alone");
    // One refused commit: its whole window counts as not committed.
    assert_eq!(plan(lo, hi, false, &runs, Some(0))[2], Populate(lo, 0x1_8000, false));
    // No books at all: everything at once, as memory no file backs.
    assert_eq!(plan(lo, hi, false, &[], None), [Populate(lo, hi - lo, false)]);
    assert_eq!(plan(lo, lo, false, &runs, None), []);
}

#[test]
fn any_layout_is_covered_once_in_order_and_within_the_window() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for round in 0..2000 {
        let (mut va, mut runs) = (MIB, Vec::new());
        for _ in 0..rnd(12) {
            va += rnd(3) * rnd(20) * PG;
            let len = (1 + rnd(60)) * PG;
            runs.push(run(va, rnd(1000) * PG, len, 3 + rnd(2) as i32));
            va += len;
        }
        let lo = MIB + rnd(40) * 4096;
        let hi = lo + rnd(12 * MIB / 4096) * 4096;
        let (mut at, mut committed) = (lo, lo);
        for d in plan(lo, hi, false, &runs, None) {
            match d {
                Did::Commit(fd, off, len) => {
                    let r = find(&runs, committed).unwrap();
                    assert_eq!((fd, off), (r.fd, r.offset + committed - r.va), "round {round}");
                    assert!(committed + len <= r.va + r.len);
                    committed += len;
                    assert!(committed - at <= WINDOW, "never more than a window ahead of the populate");
                }
                Did::Populate(p, len, is) => {
                    assert_eq!(p, at, "round {round}");
                    at += len;
                    if is {
                        assert!(at == committed && len <= WINDOW);
                    } else {
                        assert!(committed == p && (p..at).step_by(4096).all(|a| find(&runs, a).is_none()));
                        committed = at;
                    }
                }
            }
        }
        assert_eq!(at, hi, "round {round}");
    }
}

#[test]
fn a_refused_populate_ends_the_walk() {
    let runs = [run(0, 0, 8 * MIB, 3)];
    let (mut commits, mut asked) = (0, 0);
    let ok = walk(0, 8 * MIB, false, |a| find(&runs, a), |a| after(&runs, a), |_, _, n| { commits += n; true }, |_, _, _| { asked += 1; asked < 2 });
    assert!(!ok);
    assert_eq!((commits, asked), (2 * WINDOW, 2), "one window behind the refusal at most");
}

/// A reservation of private memory with pages of a file shown in it, as the title's arenas are.
struct Arena {
    fd: i32,
    file: u64,
    at: u64,
    len: u64,
    runs: Vec<PhysRun>,
}

impl Arena {
    fn new(len: u64, file: u64, shown: &[(u64, u64, u64)]) -> Self {
        // SAFETY: a fresh file and fresh mappings of our own; the fixed ones lie inside the reservation.
        unsafe {
            let fd = libc::memfd_create(c"smooth-test".as_ptr(), 0);
            assert!(fd >= 0 && libc::ftruncate(fd, file as i64) == 0);
            let rw = libc::PROT_READ | libc::PROT_WRITE;
            let p = libc::mmap(std::ptr::null_mut(), len as usize, rw, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0);
            assert_ne!(p, libc::MAP_FAILED);
            libc::madvise(p, len as usize, libc::MADV_NOHUGEPAGE);
            let at = p as u64;
            let runs = shown.iter().map(|&(into, offset, bytes)| {
                let q = libc::mmap((at + into) as *mut _, bytes as usize, rw, libc::MAP_SHARED | libc::MAP_FIXED, fd, offset as i64);
                assert_ne!(q, libc::MAP_FAILED);
                run(at + into, offset, bytes, fd)
            });
            Self { fd, file, at, len, runs: runs.collect() }
        }
    }

    fn prepare(&self) -> bool {
        let mut n = 0;
        walk(self.at, self.at + self.len, false, |a| find(&self.runs, a), |a| after(&self.runs, a), commit, |a, l, c| populate(a, l, c, WINDOW, &mut n))
    }

    /// Pages with an entry in the page table, by `/proc/self/pagemap`.
    fn present(&self) -> u64 {
        use std::os::unix::fs::FileExt;
        let mut b = vec![0u8; (self.len / PAGE * 8) as usize];
        std::fs::File::open("/proc/self/pagemap").unwrap().read_exact_at(&mut b, self.at / PAGE * 8).unwrap();
        // Present (63) or swapped out since (62).
        b.chunks(8).filter(|e| e[7] & 0xc0 != 0).count() as u64
    }

    fn held(&self) -> u64 {
        // SAFETY: an open file, plain data.
        unsafe {
            let mut s: libc::stat = std::mem::zeroed();
            assert_eq!(libc::fstat(self.fd, &mut s), 0);
            assert_eq!(s.st_size as u64, self.file);
            s.st_blocks as u64 * 512
        }
    }

    #[allow(clippy::mut_from_ref)]
    fn bytes(&self) -> &mut [u8] {
        // SAFETY: the whole reservation is mapped read-write and only this test uses it.
        unsafe { std::slice::from_raw_parts_mut(self.at as *mut u8, self.len as usize) }
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // SAFETY: ours.
        unsafe { (libc::munmap(self.at as *mut _, self.len as usize), libc::close(self.fd)) };
    }
}

fn scattered() -> Arena {
    Arena::new(12 * MIB, 32 * MIB, &[(PG, 9 * MIB, PG), (2 * PG, 0, PG), (MIB, 16 * MIB, 5 * MIB), (9 * MIB, 3 * MIB, MIB)])
}

#[test]
fn the_same_pages_and_bytes_as_the_old_populate() {
    let (new, old) = (scattered(), scattered());
    for a in [&new, &old] {
        (a.bytes()[0], a.bytes()[PG as usize + 9], a.bytes()[(6 * MIB) as usize - 1]) = (5, 6, 7);
        assert_eq!(a.present(), 3);
    }
    assert!(new.prepare());
    super::super::populate_sliced(old.at as usize, old.len, 2 << 20);
    assert_eq!((new.present(), old.present()), (new.len / PAGE, old.len / PAGE));
    assert_eq!(new.held(), old.held(), "no byte of the file nobody was shown");
    assert_eq!(new.held(), 6 * MIB + 2 * PG);
    assert!(new.bytes() == old.bytes());
    assert_eq!(new.bytes().iter().filter(|b| **b != 0).count(), 3);
    assert!(new.prepare(), "again: nothing to do");
}

#[test]
fn the_warm_fills_what_is_shown_and_stops_where_it_was_taken_away() {
    let a = scattered();
    assert!(warm(a.at, a.at + a.len, |x| find(&a.runs, x), |x| after(&a.runs, x)));
    assert_eq!(a.present() * PAGE, 6 * MIB + 2 * PG, "not the private memory between");
    let b = scattered();
    // SAFETY: ours: the title hides a range the books still show.
    unsafe { libc::mprotect((b.at + 3 * MIB) as *mut _, MIB as usize, libc::PROT_NONE) };
    assert!(!warm(b.at, b.at + b.len, |x| find(&b.runs, x), |x| after(&b.runs, x)));
    assert!(b.held() <= 2 * PG + 2 * WINDOW);
    assert_eq!(b.bytes()[MIB as usize], 0);
}

#[test]
fn only_large_pieces_of_the_low_arena_are_warmed_and_the_switch_is_off() {
    assert!(warmed(0xf520_0000, 0xae0_0000) && warmed(0xf510_0000, MIB));
    for (at, n) in [(0xf470_0000, PG), (0x1_0000_0000, 2 * MIB), (0xfff0_0000, 2 * MIB), (u64::MAX - 10, 2 * MIB)] {
        assert!(!warmed(at, n), "{at:#x}+{n:#x}");
    }
    if std::env::var_os("VICTORY_IMPORT_SMOOTH").is_none() {
        assert!(!on());
    }
}

#[test]
fn a_chunk_goes_through_its_file_and_page_edges_are_kept() {
    let a = Arena::new(4 * MIB, 8 * MIB, &[(0, 2 * MIB, 4 * MIB)]);
    assert_eq!(whole_pages(0x1010, 0x2001, Some((3, 0x5010))), (0x1000, 0x3000, Some((3, 0x5000))));
    let n = prepare(a.at + 100, a.at + 3 * MIB - 100, Some((a.fd, 2 * MIB + 100)), 512 << 10);
    assert!(n >= 6, "slices of 512 KiB at most, {n}");
    assert_eq!((a.held(), a.present() * PAGE), (3 * MIB, 3 * MIB));
}

/// What another thread's `mmap` waits while an import of fresh file pages is made ready the old and the new way.
/// `cargo nextest run -p victory-gpu --lib --release --run-ignored only bench_smooth --no-capture`
#[test]
#[ignore = "timing: 174 MiB, prints"]
fn bench_smooth_import_beside_mmap() {
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;
    let len = 174 * MIB;
    for round in 0..9 {
        let kind = ["old", "smooth", "smooth, warmed before"][round % 3];
        let a = Arena::new(len, len, &[(0, 0, len)]);
        if round % 3 == 2 {
            warm(a.at, a.at + len, |x| find(&a.runs, x), |x| after(&a.runs, x));
        }
        let done = AtomicBool::new(false);
        let (mut waits, mut took) = (Vec::new(), 0);
        std::thread::scope(|s| {
            s.spawn(|| {
                let began = Instant::now();
                if round % 3 == 0 {
                    super::super::populate_with_policy(a.at as usize, len, 2 << 20, true, true, 100, None);
                } else {
                    a.prepare();
                }
                took = began.elapsed().as_micros();
                done.store(true, Relaxed);
            });
            while !done.load(Relaxed) {
                let began = Instant::now();
                // SAFETY: a page of our own.
                unsafe {
                    let q = libc::mmap(std::ptr::null_mut(), 4096, libc::PROT_READ, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
                    libc::munmap(q, 4096);
                }
                waits.push(began.elapsed().as_micros() as u64);
            }
        });
        waits.sort_unstable();
        let long: u64 = waits.iter().filter(|w| **w >= 50).sum();
        println!("{kind:22} import ready in {took:6} us | mmap+munmap longest {:5} us, over 50 us in all {long:6} us", waits.last().unwrap_or(&0));
    }
}
