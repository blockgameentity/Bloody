//! CPU-write evidence: which granules the title's CPU wrote since the last scan, through
//! any of its views. Linux: userfaultfd write-protect in async mode (no faults are taken,
//! the kernel only keeps a per-PTE "written" bit) read with `PAGEMAP_SCAN`, which also
//! re-arms what it reports (design section 5: G8).
//!
//! The bit lives in the page table of the *view*: a write through alias B is invisible to
//! A's scan. So a scan of a canonical range asks every view that shows its pages
//! ([`fold`] maps each view's dirty pages back to canonical granules and ORs them).
//!
//! No `Dirty` (kernel without the features, or `userfaultfd` forbidden) means no evidence,
//! and the host then promotes nothing: a granule nobody watched cannot be called GPU-only.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::GRANULE;

/// Page size the kernel reports in.
pub const PAGE: u64 = 4096;

/// `VICTORY_BLOOD_DIRTY_FOLD=0` disables the Blood v4 `dirty::fold` and `alias::merge` kernels.
pub(crate) fn blood_dirty_fold_on() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    #[cold]
    fn init() -> bool {
        let on = victory_blood::dirty_fold::supported()
            && std::env::var_os("VICTORY_BLOOD_DIRTY_FOLD").is_none_or(|v| v != "0");
        ON.store(if on { 1 } else { 2 }, Ordering::Relaxed);
        on
    }
    match ON.load(Ordering::Relaxed) {
        0 => init(),
        1 => true,
        _ => false,
    }
}

/// Canonical granules (index = address / `GRANULE`) hit by `dirty`: `(view index, start, end)`
/// byte ranges of written pages inside `views[view index]`. `views[i].0` shows the same
/// pages as canonical `va`, so a page at `p` in view `i` is canonical `va + (p - views[i].0)`.
pub fn fold(va: u64, views: &[(u64, u64)], dirty: impl IntoIterator<Item = (usize, u64, u64)>) -> BTreeSet<u64> {
    if !blood_dirty_fold_on() || views.is_empty() {
        return fold_rust(va, views, dirty);
    }
    // Avoid heap allocation on small inputs (<= 16 pages) where the BTreeSet path wins.
    let mut head = [(0usize, 0u64, 0u64); 17];
    let mut len = 0usize;
    let mut pages = 0u64;
    let mut iter = dirty.into_iter();
    for item in iter.by_ref() {
        if item.2 > item.1 {
            pages = pages.saturating_add((item.2 - item.1).div_ceil(PAGE));
        }
        head[len] = item;
        len += 1;
        if pages > 16 || len == head.len() {
            break;
        }
    }
    if pages <= 16 && len < head.len() {
        return fold_rust(va, views, head[..len].iter().copied());
    }
    let mut hits = Vec::with_capacity(len + iter.size_hint().0);
    hits.extend(head[..len].iter().map(|&(i, s, e)| [i as u64, s, e]));
    hits.extend(iter.map(|(i, s, e)| [i as u64, s, e]));
    fold_blood(va, views, &hits)
        .unwrap_or_else(|| fold_rust(va, views, hits.into_iter().map(|[i, s, e]| (i as usize, s, e))))
}

fn fold_blood(va: u64, views: &[(u64, u64)], hits: &[[u64; 3]]) -> Option<BTreeSet<u64>> {
    const MAX_COUNT: u64 = 1 << 20;
    let first = va / GRANULE;
    let mut count = 0u64;
    for &(b, l) in views {
        b.checked_add(l)?;
        let end = va.checked_add(l)?;
        count = count.max(end.div_ceil(GRANULE).saturating_sub(first));
    }
    if count == 0 {
        return Some(BTreeSet::new());
    }
    if count > MAX_COUNT {
        return None;
    }
    let v: Vec<[u64; 2]> = views.iter().map(|&(a, l)| [a, l]).collect();
    let count = count as usize;
    let mut words = vec![0u64; count.div_ceil(64)];
    let mut out = vec![0u64; count];
    let n = victory_blood::dirty_fold::fold(va, first, &v, hits, &mut words, &mut out)?;
    out.truncate(n);
    Some(out.into_iter().collect())
}

fn fold_rust(va: u64, views: &[(u64, u64)], dirty: impl IntoIterator<Item = (usize, u64, u64)>) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    for (i, start, end) in dirty {
        let Some(&(base, len)) = views.get(i) else { continue };
        let (start, end) = (start.max(base), end.min(base + len));
        if start >= end {
            continue;
        }
        let (a, b) = (va + (start - base), va + (end - base));
        out.extend((a / GRANULE)..=((b - 1) / GRANULE));
    }
    out
}

#[cfg(any(target_os = "linux", test))]
fn insert_interval(armed: &mut std::collections::BTreeMap<u64, u64>, s: u64, e: u64) {
    if e <= s {
        return;
    }
    let (mut ns, mut ne) = (s, e);
    if let Some((&ps, &pe)) = armed.range(..=s).next_back()
        && pe >= s
    {
        ns = ps;
        ne = ne.max(pe);
        armed.remove(&ps);
    }
    while let Some((&fs, &fe)) = armed.range(ns..=ne).next() {
        ne = ne.max(fe);
        armed.remove(&fs);
    }
    armed.insert(ns, ne);
}

#[cfg(target_os = "linux")]
pub use linux::Dirty;
#[cfg(windows)]
pub use crate::dirty_win::Dirty;

#[cfg(target_os = "linux")]
mod linux {
    use std::collections::BTreeSet;
    use std::os::fd::AsRawFd;

    use super::{PAGE, fold};

    const UFFD_USER_MODE_ONLY: i32 = 1;
    const FEAT_WP_ASYNC: u64 = 1 << 15;
    const FEAT_WP_UNPOP: u64 = 1 << 13;
    const FEAT_WP_SHMEM: u64 = 1 << 12;
    const FEAT_PAGEFAULT_FLAG_WP: u64 = 1;
    const REG_WP: u64 = 1 << 1;
    const WP_MODE_WP: u64 = 1;
    const PM_WRITTEN: u64 = 1 << 1;
    const PM_WP_MATCHING: u64 = 1;
    const PM_CHECK_WPASYNC: u64 = 1 << 1;

    #[repr(C)]
    struct Api {
        api: u64,
        features: u64,
        ioctls: u64,
    }
    #[repr(C)]
    struct Register {
        start: u64,
        len: u64,
        mode: u64,
        ioctls: u64,
    }
    #[repr(C)]
    struct Wp {
        start: u64,
        len: u64,
        mode: u64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct ScanArg {
        size: u64,
        flags: u64,
        start: u64,
        end: u64,
        walk_end: u64,
        vec: u64,
        vec_len: u64,
        max_pages: u64,
        category_inverted: u64,
        category_mask: u64,
        category_anyof_mask: u64,
        return_mask: u64,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Region {
        start: u64,
        end: u64,
        categories: u64,
    }

    const fn ioc(dir: u64, ty: u64, nr: u64, size: u64) -> u64 {
        dir << 30 | size << 16 | ty << 8 | nr
    }
    const UFFDIO_API: u64 = ioc(3, 0xAA, 0x3F, 24);
    const UFFDIO_REGISTER: u64 = ioc(3, 0xAA, 0x00, 32);
    const UFFDIO_WRITEPROTECT: u64 = ioc(3, 0xAA, 0x06, 24);
    const PAGEMAP_SCAN: u64 = ioc(3, b'f' as u64, 16, 96);

    pub struct Dirty {
        uffd: i32,
        pagemap: std::fs::File,
        /// Page-aligned ranges armed so far, by start (a second `register` of the same pages is EBUSY).
        armed: std::collections::BTreeMap<u64, u64>,
        buf: Vec<Region>,
    }

    impl Dirty {
        /// `Err` says why this kernel/user cannot (the host then promotes nothing).
        pub fn new() -> Result<Dirty, String> {
            // SAFETY: plain syscall.
            let fd = unsafe { libc::syscall(libc::SYS_userfaultfd, libc::O_CLOEXEC | libc::O_NONBLOCK | UFFD_USER_MODE_ONLY) };
            if fd < 0 {
                return Err(format!("userfaultfd: {}", std::io::Error::last_os_error()));
            }
            let fd = fd as i32;
            let mut api = Api { api: 0xAA, features: FEAT_WP_ASYNC | FEAT_WP_UNPOP | FEAT_WP_SHMEM | FEAT_PAGEFAULT_FLAG_WP, ioctls: 0 };
            // SAFETY: a valid struct for this ioctl.
            if unsafe { libc::ioctl(fd, UFFDIO_API as _, &mut api) } < 0 {
                let e = std::io::Error::last_os_error();
                // SAFETY: our own fd.
                unsafe { libc::close(fd) };
                return Err(format!("UFFDIO_API (async wp + shmem): {e}"));
            }
            let pagemap = std::fs::File::open("/proc/self/pagemap").map_err(|e| e.to_string())?;
            Ok(Dirty { uffd: fd, pagemap, armed: Default::default(), buf: vec![Region::default(); 4096] })
        }

        /// Registers and write-protects the pages of `addr..addr+len` (rounded out to pages),
        /// except what is armed already. A failure (a hole, a non-shmem VMA) is reported
        /// and the range simply stays unwatched.
        pub fn arm(&mut self, addr: u64, len: u64) -> Result<(), String> {
            if len == 0 {
                return Ok(());
            }
            let start = addr & !(PAGE - 1);
            let end = addr.saturating_add(len).next_multiple_of(PAGE);
            if end <= start {
                return Ok(());
            }
            let mut at = start;
            // Pieces not yet armed.
            let mut todo = Vec::new();
            for (&s, &e) in self.armed.range(..end) {
                if e <= at {
                    continue;
                }
                if s > at {
                    todo.push((at, s.min(end)));
                }
                at = at.max(e);
                if at >= end {
                    break;
                }
            }
            if at < end {
                todo.push((at, end));
            }
            for (s, e) in todo {
                self.arm_piece(s, e - s)?;
                super::insert_interval(&mut self.armed, s, e);
            }
            Ok(())
        }

        fn arm_piece(&self, start: u64, len: u64) -> Result<(), String> {
            let mut r = Register { start, len, mode: REG_WP, ioctls: 0 };
            // SAFETY: a range of our own address space; a failure is an errno.
            if unsafe { libc::ioctl(self.uffd, UFFDIO_REGISTER as _, &mut r) } < 0 {
                return Err(format!("UFFDIO_REGISTER {start:#x}+{len:#x}: {}", std::io::Error::last_os_error()));
            }
            let mut w = Wp { start, len, mode: WP_MODE_WP };
            // SAFETY: as above.
            if unsafe { libc::ioctl(self.uffd, UFFDIO_WRITEPROTECT as _, &mut w) } < 0 {
                return Err(format!("UFFDIO_WRITEPROTECT {start:#x}+{len:#x}: {}", std::io::Error::last_os_error()));
            }
            Ok(())
        }

        /// Written pages of `addr..addr+len` as `(start, end)` byte ranges; they are re-armed.
        /// An unarmed part of the range is skipped by the kernel check (`ENOENT`-like errors are `Err`).
        pub fn scan(&mut self, addr: u64, len: u64, mut each: impl FnMut(u64, u64)) -> Result<(), String> {
            let end = (addr + len).next_multiple_of(PAGE);
            let mut at = addr & !(PAGE - 1);
            while at < end {
                let mut a = ScanArg {
                    size: 96,
                    flags: PM_WP_MATCHING | PM_CHECK_WPASYNC,
                    start: at,
                    end,
                    vec: self.buf.as_mut_ptr() as u64,
                    vec_len: self.buf.len() as u64,
                    category_mask: PM_WRITTEN,
                    return_mask: PM_WRITTEN,
                    ..Default::default()
                };
                // SAFETY: a valid argument; `vec` points into `self.buf`.
                let n = unsafe { libc::ioctl(self.pagemap.as_raw_fd(), PAGEMAP_SCAN as _, &mut a) };
                if n < 0 {
                    return Err(format!("PAGEMAP_SCAN {at:#x}: {}", std::io::Error::last_os_error()));
                }
                for r in &self.buf[..n as usize] {
                    each(r.start, r.end);
                }
                if n as usize == self.buf.len() && a.walk_end > at && a.walk_end < end {
                    at = a.walk_end;
                } else {
                    break;
                }
            }
            Ok(())
        }

        fn forget(&mut self, addr: u64, len: u64) {
            let (s, e) = (addr & !(PAGE - 1), (addr + len).next_multiple_of(PAGE));
            let gone: Vec<u64> = self.armed.range(..e).filter(|(_, re)| **re > s).map(|(&rs, _)| rs).collect();
            for k in gone {
                self.armed.remove(&k);
            }
        }

        /// The canonical granules of `va..va+len` the CPU wrote since the last call, seen through
        /// every one of `views` (which must include the range itself; `views[i].0` shows the
        /// pages of `va`). Views that cannot be armed or scanned are skipped and counted in the
        /// returned `failed` (their writes are not seen: the caller must not trust silence then).
        pub fn written(&mut self, va: u64, views: &[(u64, u64)]) -> (BTreeSet<u64>, usize) {
            let mut hits = Vec::new();
            let mut failed = 0;
            for (i, &(a, l)) in views.iter().enumerate() {
                if self.arm(a, l).is_err() || self.scan(a, l, |s, e| hits.push((i, s, e))).is_err() {
                    // The title remapped it (a fresh VMA has no registration) or it has a hole:
                    // forget what we thought armed so the next scan registers again.
                    self.forget(a, l);
                    failed += 1;
                }
            }
            (fold(va, views, hits), failed)
        }
    }

    impl Drop for Dirty {
        fn drop(&mut self) {
            // SAFETY: our own fd (closing it drops the registrations).
            unsafe { libc::close(self.uffd) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const V: u64 = 0x1_0000_0000;
    const A: u64 = 0x9_0000_0000;

    #[test]
    fn a_write_through_an_alias_is_a_write_to_the_canonical_granule() {
        let views = [(V, 8 * GRANULE), (A, 8 * GRANULE)];
        // page in the alias, third granule
        let g = fold(V, &views, [(1, A + 2 * GRANULE + 4096, A + 2 * GRANULE + 8192)]);
        assert_eq!(g, BTreeSet::from([V / GRANULE + 2]));
    }

    #[test]
    fn views_are_ored_and_runs_cover_every_granule_they_span() {
        let views = [(V, 8 * GRANULE), (A, 8 * GRANULE)];
        let g = fold(V, &views, [(0, V, V + 1), (1, A + GRANULE - 4096, A + GRANULE + 4096)].map(|(i, s, e)| (i, s, e.max(s + 1))));
        let n = V / GRANULE;
        assert_eq!(g, BTreeSet::from([n, n + 1]));
    }

    #[test]
    fn an_offset_view_maps_back_by_its_own_base() {
        // The alias shows pages of V + 2 granules at A: canonical `va` is what `views[0]` shows.
        let g = fold(V + 2 * GRANULE, &[(V + 2 * GRANULE, GRANULE), (A, GRANULE)], [(1, A + 100, A + 200)]);
        assert_eq!(g, BTreeSet::from([V / GRANULE + 2]));
    }

    #[test]
    fn dirty_pages_outside_the_view_are_ignored() {
        let g = fold(V, &[(V, GRANULE)], [(0, V + 2 * GRANULE, V + 3 * GRANULE), (9, V, V + 1)]);
        assert!(g.is_empty());
    }

    #[test]
    fn fold_matches_rust_above_small_page_threshold() {
        let views = [(V, 512 * GRANULE), (A, 512 * GRANULE)];
        let mut hits = Vec::new();
        for k in 0..40u64 {
            let v = (k % 2) as usize;
            let base = views[v].0;
            hits.push((v, base + k * 7 * GRANULE + 4096, base + k * 7 * GRANULE + 8192));
        }
        hits.push((0, V + 20 * GRANULE, V + 200 * GRANULE)); // spans multiple u64 words
        hits.push((1, A + 500 * GRANULE, A + 600 * GRANULE)); // clamped past end
        hits.push((9, V, V + GRANULE)); // bad view
        assert_eq!(fold(V, &views, hits.iter().copied()), fold_rust(V, &views, hits.iter().copied()));
        // Also verify unaligned va maps consistently.
        let unaligned_views = [(V + 4096, 256 * GRANULE), (A, 256 * GRANULE)];
        let uhits: Vec<_> = (0..24u64).map(|k| (1, A + k * 3 * GRANULE, A + k * 3 * GRANULE + 4096)).collect();
        assert_eq!(
            fold(V + 4096, &unaligned_views, uhits.iter().copied()),
            fold_rust(V + 4096, &unaligned_views, uhits.iter().copied())
        );
    }

    #[test]
    fn insert_interval_merges_adjacent_and_overlapping_spans() {
        let mut armed = std::collections::BTreeMap::new();
        insert_interval(&mut armed, 0x2000, 0x3000);
        insert_interval(&mut armed, 0x4000, 0x5000);
        insert_interval(&mut armed, 0x1000, 0x2000); // adjacent left
        assert_eq!(armed.iter().map(|(&s, &e)| (s, e)).collect::<Vec<_>>(), vec![(0x1000, 0x3000), (0x4000, 0x5000)]);
        insert_interval(&mut armed, 0x3000, 0x4000); // bridge both
        assert_eq!(armed.iter().map(|(&s, &e)| (s, e)).collect::<Vec<_>>(), vec![(0x1000, 0x5000)]);
        insert_interval(&mut armed, 0x2000, 0x6000); // overlap right
        assert_eq!(armed.iter().map(|(&s, &e)| (s, e)).collect::<Vec<_>>(), vec![(0x1000, 0x6000)]);
        insert_interval(&mut armed, 0x7000, 0x7000); // empty ignored
        assert_eq!(armed.iter().map(|(&s, &e)| (s, e)).collect::<Vec<_>>(), vec![(0x1000, 0x6000)]);
    }
}

#[cfg(all(test, target_os = "linux"))]
mod live {
    use super::*;

    fn memfd(len: usize) -> i32 {
        // SAFETY: plain syscalls.
        unsafe {
            let fd = libc::memfd_create(c"dirty".as_ptr(), libc::MFD_CLOEXEC);
            assert!(fd >= 0 && libc::ftruncate(fd, len as i64) == 0);
            fd
        }
    }
    /// A shared mapping of `fd` at a 64 KiB-aligned address: the test names granules by address, and
    /// an address only 4 KiB aligned put the writes in a different granule from run to run (the flake).
    fn map(fd: i32, len: usize) -> u64 {
        let g = GRANULE as usize;
        // SAFETY: reserve an anonymous range, then map our memfd over its aligned part.
        unsafe {
            let r = libc::mmap(std::ptr::null_mut(), len + g, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            assert!(r != libc::MAP_FAILED);
            let at = (r as usize).next_multiple_of(g);
            let p = libc::mmap(at as *mut _, len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, fd, 0);
            assert!(p != libc::MAP_FAILED);
            p as u64
        }
    }

    /// Needs userfaultfd; skips (passes) where the kernel refuses it.
    #[test]
    fn a_write_through_either_view_marks_the_canonical_granule_and_a_rescan_is_clean() {
        let mut d = match Dirty::new() {
            Ok(d) => d,
            Err(e) => {
                eprintln!("dirty SKIP {e}");
                return;
            }
        };
        let len = (4 * GRANULE) as usize;
        let fd = memfd(len);
        let (a, b) = (map(fd, len), map(fd, len));
        // SAFETY: our mappings.
        unsafe { std::ptr::write_bytes(a as *mut u8, 1, len) };
        let views = [(a, len as u64), (b, len as u64)];
        let (first, failed) = d.written(a, &views);
        if failed > 0 {
            eprintln!("dirty SKIP cannot arm here");
            return;
        }
        assert!(first.is_empty(), "arming makes everything clean");
        // SAFETY: inside the mappings.
        unsafe {
            *(a as *mut u8).add(GRANULE as usize + 5) = 9; // granule 1 through A
            *(b as *mut u8).add(3 * GRANULE as usize + 4096) = 9; // granule 3 through B
        }
        let (got, failed) = d.written(a, &views);
        assert_eq!(failed, 0);
        let n = a / GRANULE;
        assert_eq!(got, BTreeSet::from([n + 1, n + 3]));
        assert!(d.written(a, &views).0.is_empty(), "scanning re-armed the pages");
        // SAFETY: unmap what we mapped.
        unsafe {
            libc::munmap(a as *mut _, len);
            libc::munmap(b as *mut _, len);
            libc::close(fd);
        }
    }
}

/// How many consecutive scans each watched granule has been clean for. A granule nobody
/// watched yet is not "GPU-only", it is unknown: the host promotes only what has been clean
/// for `need` scans.
#[derive(Default)]
pub struct Watch {
    clean: std::collections::BTreeMap<u64, u32>,
}

impl Watch {
    /// One scan covered `scanned` granules and found `dirty` written.
    pub fn observe(&mut self, scanned: impl IntoIterator<Item = u64>, dirty: &BTreeSet<u64>) {
        for g in scanned {
            let c = self.clean.entry(g).or_insert(0);
            *c = if dirty.contains(&g) { 0 } else { c.saturating_add(1) };
        }
    }

    /// A scan of these granules failed (not armable): they stay unknown.
    pub fn lost(&mut self, granules: impl IntoIterator<Item = u64>) {
        for g in granules {
            self.clean.remove(&g);
        }
    }

    pub fn ready(&self, g: u64, need: u32) -> bool {
        self.clean.get(&g).is_some_and(|&c| c >= need)
    }

    pub fn len(&self) -> usize {
        self.clean.len()
    }

    pub fn is_empty(&self) -> bool {
        self.clean.is_empty()
    }
}

#[cfg(test)]
mod watch_tests {
    use super::*;

    #[test]
    fn a_granule_is_ready_after_enough_clean_scans_and_a_write_resets_it() {
        let mut w = Watch::default();
        let none = BTreeSet::new();
        assert!(!w.ready(5, 2), "never scanned is unknown, not clean");
        w.observe([5, 6], &none);
        assert!(!w.ready(5, 2));
        w.observe([5, 6], &BTreeSet::from([6]));
        assert!(w.ready(5, 2));
        assert!(!w.ready(6, 1), "6 was written");
        w.lost([5]);
        assert!(!w.ready(5, 1));
    }
}
