// Included by release_memfd.rs (Linux half).
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

struct Real {
    fd: OwnedFd,
    base: u64,
    alias: u64,
    side: *mut u8,
    vram: RefCell<Vec<u8>>,
    pinned: Cell<bool>,
    gpu_done: Cell<bool>,
    fail_readback: Cell<bool>,
    log: RefCell<Vec<String>>,
    /// What the image would give back (the retile's output), one copy of the texture's bytes.
    image: RefCell<Vec<u8>>,
    fail_restore: Cell<bool>,
}

fn map_at(fd: i32, at: Option<u64>, len: u64) -> u64 {
    let flags = libc::MAP_SHARED | if at.is_some() { libc::MAP_FIXED } else { 0 };
    // SAFETY: a shared mapping of our own memfd; `at` (when given) is inside a PROT_NONE reservation of ours.
    let p = unsafe { libc::mmap(at.unwrap_or(0) as *mut _, len as usize, libc::PROT_READ | libc::PROT_WRITE, flags, fd, 0) };
    assert_ne!(p, libc::MAP_FAILED);
    p as u64
}

fn aligned_reservation(len: u64) -> u64 {
    // SAFETY: anonymous PROT_NONE reservation; we trim it to a 64 KiB aligned start.
    let p = unsafe { libc::mmap(std::ptr::null_mut(), (len + GRANULE) as usize, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
    assert_ne!(p, libc::MAP_FAILED);
    (p as u64).next_multiple_of(GRANULE)
}

impl Real {
    fn new() -> Real {
        // SAFETY: memfd_create with a static name.
        let raw = unsafe { libc::memfd_create(c"memmig".as_ptr(), 0) };
        assert!(raw >= 0);
        // SAFETY: fresh descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        // SAFETY: sizing our memfd.
        assert_eq!(unsafe { libc::ftruncate(raw, (N * GRANULE) as i64) }, 0);
        let base = map_at(raw, Some(aligned_reservation(N * GRANULE)), N * GRANULE);
        let alias = map_at(raw, Some(aligned_reservation(N * GRANULE)), N * GRANULE);
        let side = map_at(raw, None, N * GRANULE) as *mut u8;
        let r = Real {
            fd,
            base,
            alias,
            side,
            vram: RefCell::new(vec![0; (4 * HEAP) as usize]),
            pinned: Cell::new(false),
            gpu_done: Cell::new(true),
            fail_readback: Cell::new(false),
            log: RefCell::new(Vec::new()),
            image: RefCell::new(Vec::new()),
            fail_restore: Cell::new(false),
        };
        // Pseudo-random contents, written through the title's view.
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..(N * GRANULE) as usize {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // SAFETY: inside the view.
            unsafe { *(base as *mut u8).add(i) = x as u8 };
        }
        r
    }

    fn blocks_bytes(&self) -> u64 {
        // SAFETY: fstat on our fd into a zeroed struct.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::fstat(self.fd.as_raw_fd(), &mut st) }, 0);
        st.st_blocks as u64 * 512
    }

    fn title_bytes(&self, g: u64) -> Vec<u8> {
        // SAFETY: only called on unprotected granules.
        unsafe { std::slice::from_raw_parts((self.base + g * GRANULE) as *const u8, GRANULE as usize).to_vec() }
    }

    /// Whether the title's view of granule `g` is PROT_NONE according to /proc/self/maps.
    fn guarded(&self, g: u64) -> bool {
        let at = self.base + g * GRANULE;
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        maps.lines().any(|l| {
            let mut it = l.split_whitespace();
            let (range, perms) = (it.next().unwrap(), it.next().unwrap());
            let (s, e) = range.split_once('-').unwrap();
            let (s, e) = (u64::from_str_radix(s, 16).unwrap(), u64::from_str_radix(e, 16).unwrap());
            s <= at && at < e && perms.starts_with("---")
        })
    }
}

fn prot(ranges: &[(u64, u64)], p: i32) -> Result<(), String> {
    for &(a, l) in ranges {
        // SAFETY: ranges inside our views.
        if unsafe { libc::mprotect(a as *mut _, l as usize, p) } != 0 {
            return Err("mprotect".into());
        }
    }
    Ok(())
}

impl Host for Real {
    fn views(&self, va: u64, len: u64) -> Vec<(u64, u64)> {
        vec![(va, len), (self.alias + (va - self.base), len)]
    }
    fn protect_none(&self, r: &[(u64, u64)]) -> Result<(), String> {
        prot(r, libc::PROT_NONE)
    }
    fn unprotect(&self, r: &[(u64, u64)]) -> Result<(), String> {
        prot(r, libc::PROT_READ | libc::PROT_WRITE)
    }
    fn upload(&self, va: u64, len: u64, s: Slot) -> Result<(), String> {
        let off = (va - self.base) as usize;
        // SAFETY: the side mapping covers the memfd and is never PROT_NONE.
        let src = unsafe { std::slice::from_raw_parts(self.side.add(off), len as usize) };
        let at = (s.heap as u64 * HEAP + s.offset) as usize;
        self.vram.borrow_mut()[at..at + len as usize].copy_from_slice(src);
        Ok(())
    }
    fn readback(&self, s: Slot, va: u64, len: u64) -> Result<(), String> {
        if self.fail_readback.get() {
            return Err("device lost".into());
        }
        let off = (va - self.base) as usize;
        let at = (s.heap as u64 * HEAP + s.offset) as usize;
        // SAFETY: as in upload; writing through the side view repopulates a punched hole.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.side.add(off), len as usize) };
        dst.copy_from_slice(&self.vram.borrow()[at..at + len as usize]);
        Ok(())
    }
    fn publish(&self, _: u64, _: u64, _: Slot) {}
    fn retract(&self, _: u64, _: u64, _: bool) {}
    fn mark(&self) -> Mark {
        Mark::default()
    }
    fn wait(&self, _: Mark) {}
    fn reached(&self, m: &mut Mark) -> bool {
        m.drained = true;
        self.gpu_done.get()
    }
    fn restore_texture(&self, _id: u64, va: u64, len: u64) -> Result<(), String> {
        if self.fail_restore.get() {
            return Err("image gone".into());
        }
        let off = (va - self.base) as usize;
        let img = self.image.borrow();
        // SAFETY: the side mapping covers the memfd; writing it repopulates the punched pages.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.side.add(off), len as usize) };
        dst.copy_from_slice(&img[off..off + len as usize]);
        self.log.borrow_mut().push("restore".into());
        Ok(())
    }
    fn exclude(&self, va: u64, _: u64) {
        self.log.borrow_mut().push(format!("exclude {}", (va - self.base) / GRANULE));
    }
    fn include(&self, va: u64, _: u64) {
        self.log.borrow_mut().push(format!("include {}", (va - self.base) / GRANULE));
    }
    fn unpin(&self, va: u64, _: u64) -> bool {
        self.log.borrow_mut().push(format!("unpin {}", (va - self.base) / GRANULE));
        !self.pinned.get()
    }
    fn punch(&self, va: u64, len: u64) -> Result<(), String> {
        let off = (va - self.base) as i64;
        // SAFETY: a hole in our own memfd.
        let r = unsafe { libc::fallocate(self.fd.as_raw_fd(), libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE, off, len as i64) };
        if r == 0 { Ok(()) } else { Err("fallocate".into()) }
    }
}

