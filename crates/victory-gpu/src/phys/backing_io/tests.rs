//! `pread` / `pwrite` against the mapping path on a real memfd, CPU only.

use super::*;

const PG: usize = 4096;

struct Memfd(i32);

impl Memfd {
    fn new(len: usize) -> Self {
        // SAFETY: a memfd of our own.
        let fd = unsafe { libc::memfd_create(c"backing-io-test".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0);
        // SAFETY: sizing it.
        assert_eq!(unsafe { libc::ftruncate(fd, len as libc::off_t) }, 0);
        Self(fd)
    }

    /// A shared mapping of the whole file, as the title's view of the pages.
    fn map(&self, len: usize, prot: i32) -> *mut u8 {
        // SAFETY: a fresh mapping of our memfd.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, prot, libc::MAP_SHARED, self.0, 0) };
        assert_ne!(p, libc::MAP_FAILED);
        p.cast()
    }
}

impl Drop for Memfd {
    fn drop(&mut self) {
        // SAFETY: our fd.
        unsafe { libc::close(self.0) };
    }
}

/// Deterministic bytes (a xorshift), different for every `seed`.
fn pattern(seed: u64, n: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

fn vmas() -> usize {
    std::fs::read_to_string("/proc/self/maps").unwrap().lines().count()
}

/// The permission string of the mapping that holds `p`.
fn perms(p: *mut u8) -> String {
    let a = p as usize;
    for l in std::fs::read_to_string("/proc/self/maps").unwrap().lines() {
        let mut it = l.split_whitespace();
        let (range, perm) = (it.next().unwrap(), it.next().unwrap());
        let (lo, hi) = range.split_once('-').unwrap();
        if usize::from_str_radix(lo, 16).unwrap() <= a && a < usize::from_str_radix(hi, 16).unwrap() {
            return perm.to_string();
        }
    }
    panic!("no mapping at {a:#x}");
}

#[test]
fn reads_equal_the_mapping_path_at_every_offset_and_length() {
    let _serial = crate::test_serial::lock();
    let len = 64 * PG;
    let f = Memfd::new(len);
    let title = f.map(len, libc::PROT_READ | libc::PROT_WRITE);
    let bytes = pattern(1, len);
    // SAFETY: inside our mapping.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), title, len) };
    for (off, n) in [(0, 1), (1, 7), (4095, 2), (4096, 4096), (5000, 9000), (PG * 3 + 17, PG * 20 + 5), (len - 1, 1), (0, len), (len - 600, 600)] {
        let mut io = vec![0u8; n];
        let mut mapped = vec![0u8; n];
        assert!(read_into_mode(true, f.0, off as u64, &mut io), "pread {off}+{n}");
        assert!(read_into_mode(false, f.0, off as u64, &mut mapped), "mapped {off}+{n}");
        assert_eq!(io, bytes[off..off + n], "pread {off}+{n}");
        assert_eq!(mapped, io, "the two paths agree at {off}+{n}");
        assert_eq!(read_with_mode(true, f.0, off as u64, n as u64, |b| b.to_vec()).unwrap(), io);
        assert_eq!(read_with_mode(false, f.0, off as u64, n as u64, |b| b.to_vec()).unwrap(), io);
    }
    // SAFETY: our mapping.
    unsafe { libc::munmap(title.cast(), len) };
}

#[test]
fn writes_reach_a_mapping_that_was_there_before_and_equal_the_mapping_path() {
    let _serial = crate::test_serial::lock();
    let len = 32 * PG;
    let f = Memfd::new(len);
    let title = f.map(len, libc::PROT_READ | libc::PROT_WRITE);
    for (seed, (off, n)) in [(0usize, 5usize), (4093, 10), (PG, PG), (PG * 5 + 1, PG * 9 + 3), (len - 3, 3)].into_iter().enumerate() {
        let data = pattern(seed as u64 + 10, n);
        assert!(write_mode(true, f.0, off as u64, &data));
        // SAFETY: inside our mapping.
        let seen = unsafe { std::slice::from_raw_parts(title.add(off), n) };
        assert_eq!(seen, data, "the title's view shows the pwrite at {off}+{n}");
        // The mapping path writes the same bytes the same way.
        let other = pattern(seed as u64 + 99, n);
        assert!(write_mode(false, f.0, off as u64, &other));
        // SAFETY: as above.
        assert_eq!(unsafe { std::slice::from_raw_parts(title.add(off), n) }, other);
        let mut back = vec![0u8; n];
        assert!(read_into_mode(true, f.0, off as u64, &mut back));
        assert_eq!(back, other, "pread sees what a mapping wrote");
    }
    // SAFETY: our mapping.
    unsafe { libc::munmap(title.cast(), len) };
}

/// The point of the shadow: its host range is `PROT_NONE` in the title's address space, and the bytes still move.
/// Nothing about that view changes (no protection, no mapping added or removed).
#[test]
fn a_protected_title_view_stays_exactly_as_it_was() {
    let _serial = crate::test_serial::lock();
    let len = 16 * PG;
    let f = Memfd::new(len);
    let title = f.map(len, libc::PROT_READ | libc::PROT_WRITE);
    let data = pattern(3, 6 * PG);
    // SAFETY: closing the view as the shadow does.
    assert_eq!(unsafe { libc::mprotect(title.add(2 * PG).cast(), 8 * PG, libc::PROT_NONE) }, 0);
    let (maps_before, perms_before) = (vmas(), (perms(title), perms(unsafe { title.add(3 * PG) })));
    assert!(write_mode(true, f.0, (3 * PG) as u64, &data));
    let mut back = vec![0u8; data.len()];
    assert!(read_into_mode(true, f.0, (3 * PG) as u64, &mut back));
    assert_eq!(back, data);
    assert_eq!(vmas(), maps_before, "no mapping appeared or went");
    assert_eq!((perms(title), perms(unsafe { title.add(3 * PG) })), perms_before, "no page changed protection");
    assert_eq!(perms_before.1, "---s", "the view is still closed");
    // Reopening the view shows the bytes the pwrite put there.
    // SAFETY: reopening what we closed.
    assert_eq!(unsafe { libc::mprotect(title.add(2 * PG).cast(), 8 * PG, libc::PROT_READ) }, 0);
    // SAFETY: inside our mapping.
    assert_eq!(unsafe { std::slice::from_raw_parts(title.add(3 * PG), data.len()) }, data);
    // SAFETY: our mapping.
    unsafe { libc::munmap(title.cast(), len) };
}

#[test]
fn a_punched_hole_reads_zero_and_is_not_filled_by_the_read() {
    let _serial = crate::test_serial::lock();
    let len = 16 * PG;
    let f = Memfd::new(len);
    assert!(write_mode(true, f.0, 0, &pattern(5, len)));
    // SAFETY: a hole in our memfd.
    assert_eq!(unsafe { libc::fallocate(f.0, libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE, (4 * PG) as i64, (4 * PG) as i64) }, 0);
    let blocks = |fd: i32| {
        // SAFETY: a plain fstat of our fd.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::fstat(fd, &mut st) }, 0);
        st.st_blocks
    };
    let before = blocks(f.0);
    let mut out = vec![1u8; 4 * PG];
    assert!(read_into_mode(true, f.0, (4 * PG) as u64, &mut out));
    assert!(out.iter().all(|b| *b == 0), "the hole reads zero");
    assert_eq!(blocks(f.0), before, "reading a hole allocates nothing (a mapping's read fault would)");
    // A write into it allocates, like a store through a view.
    assert!(write_mode(true, f.0, (5 * PG) as u64, &[7; 10]));
    assert!(blocks(f.0) > before);
    let mut back = [0u8; 10];
    assert!(read_into_mode(true, f.0, (5 * PG) as u64, &mut back));
    assert_eq!(back, [7; 10]);
}

#[test]
fn a_short_read_leaves_the_buffer_empty_and_says_no() {
    let _serial = crate::test_serial::lock();
    let f = Memfd::new(2 * PG);
    let mut buf = vec![9u8; 5];
    assert!(!fill_buf_mode(true, f.0, PG as u64, 2 * PG, &mut buf));
    assert!(buf.is_empty());
    assert!(!fill_buf_mode(false, f.0, 0, 8, &mut buf), "off: the caller maps");
    assert!(fill_buf_mode(true, f.0, 0, 2 * PG, &mut buf));
    assert_eq!(buf.len(), 2 * PG);
}

#[test]
fn reads_and_writes_make_no_mapping_at_all() {
    let _serial = crate::test_serial::lock();
    let f = Memfd::new(64 * PG);
    let data = pattern(8, 3 * PG + 5);
    let before = vmas();
    let (r0, w0, m0) = (READS.load(Relaxed), WRITES.load(Relaxed), MAPPED.load(Relaxed));
    for i in 0..200 {
        assert!(write_mode(true, f.0, ((i % 40) * 100) as u64, &data));
        let mut back = vec![0u8; data.len()];
        assert!(read_into_mode(true, f.0, ((i % 40) * 100) as u64, &mut back));
        assert_eq!(back, data);
        assert_eq!(read_with_mode(true, f.0, ((i % 40) * 100) as u64, data.len() as u64, |b| b == &data[..]), Some(true));
    }
    assert_eq!(vmas(), before);
    assert!(READS.load(Relaxed) >= r0 + 400 && WRITES.load(Relaxed) >= w0 + 200);
    assert_eq!(MAPPED.load(Relaxed), m0, "none went through a mapping");
    // The mapping path does make (and remove) one.
    let m1 = MAPPED.load(Relaxed);
    assert!(write_mode(false, f.0, 0, &data));
    assert_eq!(MAPPED.load(Relaxed), m1 + 1);
    assert_eq!(vmas(), before, "and takes it away again");
}

#[test]
fn a_read_inside_a_read_gets_its_own_buffer() {
    let _serial = crate::test_serial::lock();
    let f = Memfd::new(8 * PG);
    let a = pattern(21, 8 * PG);
    assert!(write(f.0, 0, &a));
    let r = read_with_mode(true, f.0, 0, PG as u64, |outer| {
        let inner = read_with_mode(true, f.0, PG as u64, PG as u64, |b| b.to_vec()).unwrap();
        (outer.to_vec(), inner)
    })
    .unwrap();
    assert_eq!(r.0, a[..PG]);
    assert_eq!(r.1, a[PG..2 * PG]);
    // Buffers go back; a stack of them is never longer than KEEP.
    for _ in 0..10 {
        give_buf(vec![0u8; 16]);
    }
    assert!(SCRATCH.with(|s| s.borrow().len()) <= KEEP);
    give_buf(Vec::with_capacity(SCRATCH_MAX as usize + 1));
    assert!(SCRATCH.with(|s| s.borrow().iter().all(|v| v.capacity() as u64 <= SCRATCH_MAX)));
}

#[test]
fn a_range_the_file_does_not_have_is_not_read_through_the_buffer() {
    let _serial = crate::test_serial::lock();
    let f = Memfd::new(PG);
    let mut out = vec![0u8; 8];
    // A bad descriptor: neither path reads it.
    assert!(!read_into_mode(true, -1, 0, &mut out));
    assert!(!write_mode(true, -1, 0, &out));
    assert!(read_with_mode(true, -1, 0, 8, |_| ()).is_none());
    assert!(read_into(f.0, 0, &mut []));
    assert!(write(f.0, 0, &[]));
    assert_eq!(read_with(f.0, 0, 0, |b| b.len()), Some(0));
}
