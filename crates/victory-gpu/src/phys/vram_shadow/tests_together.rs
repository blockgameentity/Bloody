//! The shared copy against a device made of vectors; the title's bytes are a real memfd.

use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

use super::*;
use crate::devmem::backing::Held;
use crate::phys::PhysRun;

const MIB: u64 = 1 << 20;

struct Backing {
    _fd: Arc<OwnedFd>,
    held: Arc<Held>,
    bytes: Vec<u8>,
}

impl Backing {
    fn new(len: u64) -> Backing {
        // SAFETY: a fresh memfd of our own.
        let fd = Arc::new(unsafe { OwnedFd::from_raw_fd(libc::memfd_create(c"together-test".as_ptr(), libc::MFD_CLOEXEC)) });
        let bytes: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 23) as u8).collect();
        assert!(crate::phys::backing_io::write(fd.as_raw_fd(), 0, &bytes));
        let run = PhysRun { va: 0x7000_0000, offset: 0, len, backing: 1, fd: fd.as_raw_fd(), size: len, keep: Arc::new(()) };
        Backing { held: Held::of(&run).unwrap(), _fd: fd, bytes }
    }

    /// A range of stretches `(at, len)` of the backing.
    fn range(&self, parts: &[(u64, u64)]) -> Range {
        let mut off = 0;
        let segs = parts
            .iter()
            .map(|&(at, len)| {
                off += len;
                Seg { off: off - len, len, backing: 1, at, held: self.held.clone() }
            })
            .collect();
        let want = parts.iter().flat_map(|&(at, len)| self.bytes[at as usize..((at + len) as usize).min(self.bytes.len())].to_vec()).collect();
        Range { len: off, segs, want, looks: 0.into(), abort_at: usize::MAX }
    }
}

struct Range {
    len: u64,
    segs: Vec<Seg>,
    want: Vec<u8>,
    looks: AtomicUsize,
    /// A touch comes at this look.
    abort_at: usize,
}

impl Load for Range {
    fn bytes(&self) -> u64 {
        self.len
    }

    fn segs(&self) -> &[Seg] {
        &self.segs
    }

    fn aborted(&self) -> bool {
        self.looks.fetch_add(1, SeqCst) >= self.abort_at
    }
}

struct Fake {
    staging: Vec<u8>,
    vram: Vec<Vec<u8>>,
    /// Bytes written a member.
    put: Vec<u64>,
    sends: usize,
    fails_at: usize,
}

impl Fake {
    fn new(members: &[Range], room: u64) -> Fake {
        Fake { staging: vec![0xEE; room as usize], vram: members.iter().map(|m| vec![0; m.len as usize]).collect(), put: vec![0; members.len()], sends: 0, fails_at: usize::MAX }
    }
}

impl Ship for Fake {
    fn room(&mut self) -> Option<&mut [u8]> {
        Some(&mut self.staging)
    }

    fn send(&mut self, parts: &[Part]) -> Result<(), String> {
        self.sends += 1;
        if self.sends > self.fails_at {
            return Err("lost".into());
        }
        for p in parts {
            let n = p.len as usize;
            self.vram[p.member][p.off as usize..][..n].copy_from_slice(&self.staging[p.from as usize..][..n]);
            self.put[p.member] += p.len;
        }
        // The next round must read everything anew.
        self.staging.fill(0xEE);
        Ok(())
    }
}

fn go(members: &[Range], ship: &mut Fake, most: Duration, stop: &(dyn Fn() -> bool + Sync)) -> Vec<Result<(), Why>> {
    static CREW: OnceLock<rayon::ThreadPool> = OnceLock::new();
    copy(members, ship, CREW.get_or_init(|| make_crew(4).unwrap()), most, Duration::MAX, stop)
}

fn whole(members: &[Range], ship: &Fake, i: usize) -> bool {
    ship.put[i] == members[i].len && ship.vram[i] == members[i].want
}

#[test]
fn members_of_many_segments_arrive_whole_in_one_submission() {
    let b = Backing::new(20 * MIB);
    let scattered: Vec<(u64, u64)> = (0..40).map(|i| ((37 * i % 40) * 64 * 1024 + 13 * i, 60_000 + 7 * i)).collect();
    let members = [b.range(&[(5, 1)]), b.range(&scattered), b.range(&[(3 * MIB + 77, 6 * MIB + 5), (0, 3), (11 * MIB, 2 * MIB)]), b.range(&[(19 * MIB, MIB)])];
    let mut ship = Fake::new(&members, 16 * MIB);
    let out = go(&members, &mut ship, Duration::MAX, &|| false);
    assert!(out.iter().all(Result::is_ok) && ship.sends == 1);
    assert!((0..4).all(|i| whole(&members, &ship, i)));
}

#[test]
fn what_the_staging_buffer_does_not_hold_goes_in_rounds() {
    let b = Backing::new(20 * MIB);
    let members = [b.range(&[(1, 2 * MIB)]), b.range(&[(9, 7 * MIB), (12 * MIB + 1, 3 * MIB)]), b.range(&[(100, 50_000)])];
    let mut ship = Fake::new(&members, 4 * MIB);
    let out = go(&members, &mut ship, Duration::MAX, &|| false);
    assert!(out.iter().all(Result::is_ok) && (0..3).all(|i| whole(&members, &ship, i)));
    assert_eq!(ship.sends, 4, "12 MiB and a bit through 4");
}

#[test]
fn a_member_that_is_touched_in_the_middle_leaves_alone() {
    let b = Backing::new(20 * MIB);
    for room in [16 * MIB, 4 * MIB] {
        for at in [0, 1, 3, 6] {
            let mut members = [b.range(&[(0, 2 * MIB)]), b.range(&[(2 * MIB, 8 * MIB)]), b.range(&[(10 * MIB, 3 * MIB)])];
            members[1].abort_at = at;
            let mut ship = Fake::new(&members, room);
            let out = go(&members, &mut ship, Duration::MAX, &|| false);
            assert!(out[0].is_ok() && matches!(out[1], Err(Why::Aborted)) && out[2].is_ok(), "{room} {at}");
            assert!(whole(&members, &ship, 0) && whole(&members, &ship, 2));
            assert!(ship.put[1] < members[1].len);
        }
    }
    // The touch that comes after the last read is seen before the submission: 8 looks, one a piece.
    let mut members = [b.range(&[(0, 8 * MIB)])];
    members[0].abort_at = 8;
    let mut ship = Fake::new(&members, 16 * MIB);
    assert!(matches!(go(&members, &mut ship, Duration::MAX, &|| false)[..], [Err(Why::Aborted)]) && ship.sends == 0);
}

#[test]
fn an_upload_that_fails_takes_its_members_and_no_others() {
    let b = Backing::new(20 * MIB);
    let members = [b.range(&[(0, 3 * MIB)]), b.range(&[(3 * MIB, 4 * MIB)]), b.range(&[(9 * MIB, MIB)])];
    let mut ship = Fake::new(&members, 4 * MIB);
    ship.fails_at = 1;
    let out = go(&members, &mut ship, Duration::MAX, &|| false);
    // Round one holds the first and the head of the second.
    assert!(out[0].is_ok() && whole(&members, &ship, 0));
    assert!(out[1..].iter().all(|r| matches!(r, Err(Why::Device(e)) if e == "lost")));
    assert_eq!(ship.sends, 2, "nothing goes on for a member that is lost");
}

#[test]
fn a_member_whose_segments_leave_a_hole_is_never_sent() {
    let b = Backing::new(4 * MIB);
    let mut members = [b.range(&[(0, MIB), (MIB, MIB)]), b.range(&[(2 * MIB, 2 * MIB)])];
    members[0].segs.remove(0);
    let mut ship = Fake::new(&members, 2 * MIB);
    let out = go(&members, &mut ship, Duration::MAX, &|| false);
    assert!(matches!(out[0], Err(Why::Device(_))) && ship.put[0] == 0);
    assert!(out[1].is_ok() && whole(&members, &ship, 1));
}

#[test]
fn past_the_time_the_members_not_begun_wait_for_the_next_batch() {
    let b = Backing::new(20 * MIB);
    for room in [16 * MIB, 4 * MIB] {
        let mut members: Vec<Range> = (0..4).map(|i| b.range(&[(i * 3 * MIB, 3 * MIB)])).collect();
        let mut ship = Fake::new(&members, room);
        let out = go(&members, &mut ship, Duration::ZERO, &|| false);
        assert!(out[0].is_ok() && whole(&members, &ship, 0), "one is always copied, to its end");
        assert!(out[1..].iter().all(|r| matches!(r, Err(Why::Later))) && ship.put[1..].iter().all(|n| *n == 0));
        assert_eq!(ship.sends, 1);
        // Also when the first in line is gone.
        members[0].abort_at = 0;
        let out = go(&members, &mut Fake::new(&members, room), Duration::ZERO, &|| false);
        assert!(matches!(out[..], [Err(Why::Aborted), Ok(()), Err(Why::Later), Err(Why::Later)]));
    }
}

#[test]
fn a_broken_seal_ends_the_copy() {
    let b = Backing::new(20 * MIB);
    let members = [b.range(&[(0, 6 * MIB)]), b.range(&[(6 * MIB, 6 * MIB)])];
    let looks = AtomicUsize::new(0);
    let mut ship = Fake::new(&members, 16 * MIB);
    let out = go(&members, &mut ship, Duration::MAX, &|| looks.fetch_add(1, SeqCst) >= 3);
    assert!(out.iter().all(|r| matches!(r, Err(Why::Aborted))) && ship.sends == 0);
    let gone = AtomicBool::new(false);
    let out = go(&members, &mut ship, Duration::MAX, &|| gone.swap(true, SeqCst));
    assert!(out.iter().any(Result::is_err));
}

#[test]
fn rounds_cover_every_byte_once_and_stay_in_the_buffer() {
    let lens = [1u64, 63, 64, 65, 5000, 0, 131_072, 7];
    for room in [64u64, 100, 4096, 1 << 20] {
        let all = rounds(lens.iter().copied(), room);
        let mut seen = [0u64; 8];
        for r in &all {
            let mut end = 0;
            for p in r {
                assert!(p.from >= end && p.from % ALIGN == 0 && p.off == seen[p.member] && p.len > 0);
                end = p.from + p.len;
                seen[p.member] += p.len;
            }
            assert!(end <= room);
        }
        assert_eq!(seen, lens, "room {room}");
    }
}

#[test]
fn the_switch() {
    assert_eq!([None, Some("0"), Some("1"), Some("3"), Some("99"), Some("x")].map(|v| helpers(v, 28)), [0, 0, 6, 3, 16, 0]);
    assert_eq!(helpers(Some("1"), 4), 2);
}

/// The CPU's part of both ways, 64 MiB in 2.4 MiB ranges as in w421: `cargo-slot nextest run --release -p victory-gpu --lib --run-ignored only --no-capture bench_shadow_copy`.
#[test]
#[ignore = "bench"]
fn bench_shadow_copy() {
    let b = Backing::new(64 * MIB);
    let members: Vec<Range> = (0..26).map(|i| b.range(&[(i * 2_460_000, 2_460_000)])).collect();
    let bytes: u64 = members.iter().map(|m| m.len).sum();
    struct Nowhere(Vec<u8>);
    impl Ship for Nowhere {
        fn room(&mut self) -> Option<&mut [u8]> {
            Some(&mut self.0)
        }
        fn send(&mut self, _: &[Part]) -> Result<(), String> {
            Ok(())
        }
    }
    let median = |mut f: Box<dyn FnMut() + '_>| {
        let mut us: Vec<u128> = (0..15)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_micros()
            })
            .collect();
        us.sort_unstable();
        us[7]
    };
    let say = |what: &str, us: u128| println!("{what}: {us} us, {:.1} GB/s", bytes as f64 / us as f64 / 1000.0);
    // `with_bytes` into a buffer, a copy into fresh memory (what a new staging buffer is at best), the memory given back.
    say("old, reads alone", median(Box::new(|| members.iter().for_each(|m| super::super::device::with_bytes(b.held.as_ref(), m.segs[0].at, m.len, |s| std::hint::black_box(s[0])).map(drop).unwrap()))));
    say(
        "old, reads and fresh staging",
        median(Box::new(|| {
            for m in &members {
                super::super::device::with_bytes(b.held.as_ref(), m.segs[0].at, m.len, |s| std::hint::black_box(s.to_vec().len())).unwrap();
            }
        })),
    );
    for n in [1, 2, 4, 6, 8, 12] {
        let crew = make_crew(n).unwrap();
        let mut ship = Nowhere(vec![1; 65 * MIB as usize]);
        say(&format!("new, {n} helpers"), median(Box::new(|| assert!(copy(&members, &mut ship, &crew, Duration::MAX, Duration::MAX, &|| false).iter().all(Result::is_ok)))));
    }
}
