// Included by release_memfd.rs (Windows half): `winmem::Backing` = one pagefile section per granule
// in placeholders, three views (the title's, an alias, our side view). "Punch" = unmap the granule from
// every view and drop the section (no handle is held): the pages are freed, the address stays reserved
// and inaccessible. "blocks_bytes" is what `VirtualQuery` reports committed in the title's view.
use victory_devmem::winmem::{self, Backing};

struct Real {
    mem: Backing,
    base: u64,
    alias: u64,
    side: u64,
    vram: RefCell<Vec<u8>>,
    pinned: Cell<bool>,
    gpu_done: Cell<bool>,
    fail_readback: Cell<bool>,
    log: RefCell<Vec<String>>,
    /// What the image would give back (the retile's output), one copy of the texture's bytes.
    image: RefCell<Vec<u8>>,
    fail_restore: Cell<bool>,
}

impl Real {
    fn new() -> Real {
        let mem = Backing::new(N, 3).expect("placeholders + sections (Windows 10 1803+)");
        let (base, alias, side) = (mem.view(0), mem.view(1), mem.view(2));
        let r = Real {
            mem,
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
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..(N * GRANULE) as usize {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // SAFETY: inside the title's view, all resident.
            unsafe { *(base as *mut u8).add(i) = x as u8 };
        }
        r
    }

    /// Committed bytes of the title's view, from `VirtualQuery` (a released granule is reserve-only).
    fn blocks_bytes(&self) -> u64 {
        winmem::committed_bytes(self.base, N * GRANULE)
    }

    fn title_bytes(&self, g: u64) -> Vec<u8> {
        // SAFETY: only called on unprotected granules.
        unsafe { std::slice::from_raw_parts((self.base + g * GRANULE) as *const u8, GRANULE as usize).to_vec() }
    }

    fn guarded(&self, g: u64) -> bool {
        winmem::is_guarded(self.base + g * GRANULE)
    }

    fn granules(&self, va: u64, len: u64) -> std::ops::Range<u64> {
        (va - self.base) / GRANULE..(va - self.base + len).div_ceil(GRANULE)
    }

    /// Brings the granules of `va..va+len` back (guarded), then writes `bytes(offset)` through the side view.
    fn refill(&self, va: u64, len: u64, bytes: impl Fn(usize) -> Vec<u8>) -> Result<(), String> {
        for g in self.granules(va, len) {
            self.mem.restore(g, true)?;
        }
        let off = (va - self.base) as usize;
        let src = bytes(off);
        // SAFETY: the side view of a resident range is read-write and never guarded.
        unsafe { std::slice::from_raw_parts_mut((self.side as usize + off) as *mut u8, len as usize) }.copy_from_slice(&src[..len as usize]);
        Ok(())
    }

    /// `ranges` cut to the granules that have pages (a released granule is a bare placeholder).
    fn resident(&self, ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        for &(a, l) in ranges {
            // By containment, not by order: VirtualAlloc2 may place the alias below the title's view.
            let view = if (self.alias..self.alias + N * GRANULE).contains(&a) { self.alias } else { self.base };
            for g in (a - view) / GRANULE..(a - view + l).div_ceil(GRANULE) {
                if self.mem.is_resident(g) {
                    out.push((view + g * GRANULE, GRANULE));
                }
            }
        }
        out
    }
}

impl Host for Real {
    fn views(&self, va: u64, len: u64) -> Vec<(u64, u64)> {
        vec![(va, len), (self.alias + (va - self.base), len)]
    }
    fn protect_none(&self, r: &[(u64, u64)]) -> Result<(), String> {
        winmem::protect_none(&self.resident(r))
    }
    fn unprotect(&self, r: &[(u64, u64)]) -> Result<(), String> {
        winmem::unprotect(&self.resident(r))
    }
    fn upload(&self, va: u64, len: u64, s: Slot) -> Result<(), String> {
        let off = (va - self.base) as usize;
        // SAFETY: the side view is never guarded; the granules are resident (not yet released).
        let src = unsafe { std::slice::from_raw_parts((self.side as usize + off) as *const u8, len as usize) };
        let at = (s.heap as u64 * HEAP + s.offset) as usize;
        self.vram.borrow_mut()[at..at + len as usize].copy_from_slice(src);
        Ok(())
    }
    fn readback(&self, s: Slot, va: u64, len: u64) -> Result<(), String> {
        if self.fail_readback.get() {
            return Err("device lost".into());
        }
        let at = (s.heap as u64 * HEAP + s.offset) as usize;
        self.refill(va, len, |_| {
            let mut v = vec![0; len as usize];
            v.copy_from_slice(&self.vram.borrow()[at..at + len as usize]);
            v
        })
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
        self.refill(va, len, |off| self.image.borrow()[off..off + len as usize].to_vec())?;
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
        self.granules(va, len).try_for_each(|g| self.mem.release(g))
    }
}
