//! Which title memory the host can read, from this module's own books.
//!
//! The GPU side asks "how far is the memory at this address readable" for
//! every texture a descriptor names (`victory_gpu::maps::readable_end`), and
//! used to answer by parsing `/proc/self/maps` (tens of thousands of rows;
//! the top frame of the job threads' stacks while the title crawled). Memory
//! `XMemVirtualAlloc` made needs none of that: it is an *arena* in
//! [`MAPPINGS`], mapped read-write, and loses readability only in the places
//! this module records as **holes**:
//!
//! * a `PROT_NONE` remap of an unmapped physical-page range
//!   (`XMemMapPhysicalPages(.., NULL)`, the scatter form of it),
//! * a `VirtualProtect` to a protection without read (`PAGE_NOACCESS`, an
//!   execute-only page), and a whole arena under `VICTORY_RESERVE_NONE`.
//!
//! A hole is made before the host call that creates it and removed after the
//! one that ends it ([`Books::forget`](super::alias) is called ahead of every
//! read-write remap), so a reader that races a change sees the shorter answer.
//! Addresses outside the arenas answer [`Probe::Unknown`] and the GPU side
//! reads the file for them, as before. `VICTORY_READABLE_PROBE=check` asks both
//! and counts the differences (`readable.check_*` in the counters).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use parking_lot::RwLock;
use victory_gpu::ReadableProbe as Probe;

/// The host's page: holes are whole pages.
const HOST_PAGE: usize = 4096;

/// Disjoint, non-adjacent ranges `start -> end`.
#[derive(Default)]
struct Holes(BTreeMap<usize, usize>);

impl Holes {
    fn add(&mut self, start: usize, len: usize) {
        let (mut lo, mut hi) = round(start, len);
        // Swallow every hole that overlaps or touches the new one.
        let touching: Vec<usize> = self
            .0
            .range(..=hi)
            .rev()
            .take_while(|&(_, &e)| e >= lo)
            .map(|(&s, _)| s)
            .collect();
        for s in touching {
            if let Some(e) = self.0.remove(&s) {
                lo = lo.min(s);
                hi = hi.max(e);
            }
        }
        self.0.insert(lo, hi);
    }

    fn cut(&mut self, start: usize, len: usize) {
        let (lo, hi) = round(start, len);
        let hit: Vec<usize> = self
            .0
            .range(..hi)
            .rev()
            .take_while(|&(_, &e)| e > lo)
            .map(|(&s, _)| s)
            .collect();
        for s in hit {
            let Some(e) = self.0.remove(&s) else { continue };
            if s < lo {
                self.0.insert(s, lo);
            }
            if e > hi {
                self.0.insert(hi, e);
            }
        }
    }

    /// The first hole that ends after `at`.
    fn from(&self, at: usize) -> Option<(usize, usize)> {
        if let Some((&s, &e)) = self.0.range(..=at).next_back()
            && e > at
        {
            return Some((s, e));
        }
        self.0.range(at..).next().map(|(&s, &e)| (s, e))
    }
}

/// `[start, start + len)` widened to host pages.
fn round(start: usize, len: usize) -> (usize, usize) {
    (
        start & !(HOST_PAGE - 1),
        start.saturating_add(len).next_multiple_of(HOST_PAGE),
    )
}

static HOLES: RwLock<Holes> = RwLock::new(Holes(BTreeMap::new()));
/// Holes now: a read of memory with none skips the lock.
static HOLE_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Bumped inside `HOLES.write()` whenever holes change, validating Eytzinger snapshots.
static HOLES_GEN: AtomicU64 = AtomicU64::new(1);

/// `[start, start + len)` is about to be (or has been made) unreadable.
pub(super) fn none(start: usize, len: usize) {
    let mut holes = HOLES.write();
    holes.add(start, len);
    HOLE_COUNT.store(holes.0.len(), Ordering::Release);
    HOLES_GEN.fetch_add(1, Ordering::AcqRel);
}

/// `[start, start + len)` is readable memory again (or was never a hole).
pub(super) fn backed(start: usize, len: usize) {
    if HOLE_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut holes = HOLES.write();
    holes.cut(start, len);
    HOLE_COUNT.store(holes.0.len(), Ordering::Release);
    HOLES_GEN.fetch_add(1, Ordering::AcqRel);
}

/// What `mprotect(start, len, ..)` makes of the range, for the title's own
/// `VirtualProtect`: readable or not. Called around the host call, `none`
/// first and `backed` after, so the answer is never longer than the truth.
pub(crate) fn protected(
    start: usize,
    len: usize,
    readable: bool,
    host_call: impl FnOnce() -> bool,
) -> bool {
    if !readable {
        none(start, len);
    }
    let done = host_call();
    if readable && done {
        backed(start, len);
    }
    done
}

/// Bumped each time [`MAPPINGS`] is taken for writing (`maps_write`): a remembered run is only good while
/// it is unchanged.
static GENERATION: AtomicU64 = AtomicU64::new(1);

/// The books of mappings are about to change.
pub(super) fn note_books_changed() {
    GENERATION.fetch_add(1, Ordering::AcqRel);
}

/// `VICTORY_PROBE_MEMO` (default on, `=0` asks the books every time).
fn memo_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PROBE_MEMO").is_none_or(|v| v != "0"))
}

thread_local! {
    /// The last four runs of touching arenas this thread was answered for: `(start, end, generation)`, and the next to replace.
    static LAST: std::cell::Cell<([(usize, usize, u64); 4], usize)> = const { std::cell::Cell::new(([(0, 0, 0); 4], 0)) };
}

/// The answer for the GPU side: how far memory readable from `address` goes.
///
/// Every texture a descriptor stamps asks, from five threads, and each answer took two shared
/// `RwLock` reads (the lines bounce between cores). A thread now keeps the run it was last told about
/// (arenas that touch, `[start, end)`) while no mapping was added or removed since (`GENERATION`) and no
/// hole exists (`HOLE_COUNT`): any address inside has the same end.
pub(super) fn probe(address: u64) -> Probe {
    let at = address as usize;
    let memo = memo_on();
    if memo && HOLE_COUNT.load(Ordering::Acquire) == 0 {
        let (runs, _) = LAST.get();
        let now = GENERATION.load(Ordering::Acquire);
        if let Some(&(_, hi, _)) = runs.iter().find(|&&(lo, hi, g)| at >= lo && at < hi && g == now) {
            return Probe::Readable(hi as u64);
        }
    }
    let (base, mut end, generation) = {
        let maps = super::MAPPINGS.read();
        // Read under the lock: writers hold it while they bump, so this is the books' generation.
        let generation = GENERATION.load(Ordering::Acquire);
        let Some((&base, mapping)) = maps.range(..=at).next_back() else {
            return Probe::Unknown;
        };
        if at >= base + mapping.size {
            return Probe::Unknown;
        }
        // Arenas that touch are one run of memory, as adjacent mappings are
        // in the file.
        let mut end = base + mapping.size;
        while let Some(next) = maps.get(&end) {
            end += next.size;
        }
        (base, end, generation)
    };
    if HOLE_COUNT.load(Ordering::Acquire) != 0 {
        match HOLES.read().from(at) {
            Some((start, _)) if start <= at => return Probe::Unreadable,
            Some((start, _)) => end = end.min(start),
            None => {}
        }
    } else if memo {
        let (mut runs, next) = LAST.get();
        runs[next] = (base, end, generation);
        LAST.set((runs, (next + 1) % 4));
    }
    Probe::Readable(end as u64)
}

fn maps_gen() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

fn maps_snapshot() -> (u64, Vec<(u64, u64)>) {
    let maps = super::MAPPINGS.read();
    let generation = GENERATION.load(Ordering::Acquire);
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(maps.len());
    for (&base, mapping) in maps.iter() {
        let lo = base as u64;
        let hi = lo.saturating_add(mapping.size as u64);
        if hi <= lo {
            continue;
        }
        match merged.last_mut() {
            Some((_, last_hi)) if *last_hi == lo => *last_hi = hi,
            _ => merged.push((lo, hi)),
        }
    }
    (generation, merged)
}

fn holes_gen() -> u64 {
    HOLES_GEN.load(Ordering::Acquire)
}

fn holes_snapshot() -> (u64, Vec<(u64, u64)>) {
    if HOLE_COUNT.load(Ordering::Acquire) == 0 {
        return (HOLES_GEN.load(Ordering::Acquire), Vec::new());
    }
    let holes = HOLES.read();
    let generation = HOLES_GEN.load(Ordering::Acquire);
    let spans = holes.0.iter().map(|(&s, &e)| (s as u64, e as u64)).collect();
    (generation, spans)
}

/// Gives the GPU side the books' answer, once.
pub(super) fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        victory_gpu::set_title_memory_readable(probe);
        victory_gpu::set_title_memory_readable_snapshots(
            maps_gen,
            maps_snapshot,
            holes_gen,
            holes_snapshot,
        );
        // The value waits read their labels with the loader's fault-safe load, not `process_vm_readv`
        // (`victory_gpu::host_read`, `VICTORY_VALUE_READ_DIRECT`).
        #[cfg(target_arch = "x86_64")]
        victory_gpu::set_fault_safe_read64(victory_loader::linux::read_u64_fault_safe);
        #[cfg(target_arch = "x86_64")]
        victory_gpu::set_fault_safe_write64(victory_loader::linux::write_u64_fault_safe);
        #[cfg(target_arch = "x86_64")]
        victory_gpu::set_fault_safe_copy(victory_loader::linux::copy_fault_safe);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spans(h: &Holes) -> Vec<(usize, usize)> {
        h.0.iter().map(|(&s, &e)| (s, e)).collect()
    }

    #[test]
    fn holes_merge_touching_ranges_and_cut_to_pieces() {
        let mut h = Holes::default();
        h.add(0x10000, 0x2000);
        h.add(0x12000, 0x1000); // touches: one hole
        h.add(0x20000, 0x1000);
        assert_eq!(spans(&h), vec![(0x10000, 0x13000), (0x20000, 0x21000)]);
        h.add(0x12800, 0x10000); // swallows the second, extends past it
        assert_eq!(spans(&h), vec![(0x10000, 0x22800 + 0x800)]);
        h.cut(0x11000, 0x1000); // a hole in the middle
        assert_eq!(spans(&h), vec![(0x10000, 0x11000), (0x12000, 0x23000)]);
        h.cut(0x0, 0x10000); // before: nothing
        h.cut(0x10000, 0x1000); // the whole first piece
        assert_eq!(spans(&h), vec![(0x12000, 0x23000)]);
        h.cut(0x12800, 0x100); // inside a page: the page goes
        assert_eq!(spans(&h), vec![(0x13000, 0x23000)]);
        h.cut(0, usize::MAX / 2);
        assert!(spans(&h).is_empty());
    }

    #[test]
    fn the_first_hole_that_ends_after_an_address() {
        let mut h = Holes::default();
        h.add(0x4000, 0x1000);
        h.add(0x8000, 0x2000);
        assert_eq!(h.from(0x1000), Some((0x4000, 0x5000)));
        assert_eq!(h.from(0x4fff), Some((0x4000, 0x5000)));
        assert_eq!(h.from(0x5000), Some((0x8000, 0xa000)));
        assert_eq!(h.from(0x9000), Some((0x8000, 0xa000)));
        assert_eq!(h.from(0xa000), None);
    }

    /// The probe against the kernel's own account, for arenas this module
    /// really mapped: the file says the same thing (the property the GPU side
    /// relies on: a host read inside the answer does not fault).
    #[cfg(target_os = "linux")]
    #[test]
    fn the_probe_agrees_with_the_proc_maps_for_arenas() {
        use super::super::*;
        use victory_gpu::ReadableProbe as P;
        const PAGE: usize = 64 << 10;
        // SAFETY: fresh reservations of our own.
        let (a, b) = unsafe {
            let a = XMemVirtualAlloc(
                std::ptr::null_mut(),
                16 * PAGE,
                MEM_RESERVE,
                0,
                PAGE_READWRITE,
            );
            let b = XMemVirtualAlloc(
                std::ptr::null_mut(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                0,
                PAGE_READWRITE,
            );
            (a as usize, b as usize)
        };
        assert!(a != 0 && b != 0);
        let file = |at: usize| -> Option<usize> {
            let text = std::fs::read_to_string("/proc/self/maps").unwrap();
            let rows: Vec<(usize, usize, bool)> = text
                .lines()
                .filter_map(|l| {
                    let mut f = l.split(' ');
                    let (r, p) = (f.next()?, f.next()?);
                    let (lo, hi) = r.split_once('-')?;
                    Some((
                        usize::from_str_radix(lo, 16).ok()?,
                        usize::from_str_radix(hi, 16).ok()?,
                        p.starts_with('r'),
                    ))
                })
                .collect();
            let i = rows.iter().position(|r| r.0 <= at && at < r.1 && r.2)?;
            let mut end = rows[i].1;
            for r in &rows[i + 1..] {
                if r.0 != end || !r.2 {
                    break;
                }
                end = r.1;
            }
            Some(end)
        };
        // A hole in the middle of `a`: made `PROT_NONE` for real, as the
        // unmap of physical pages does.
        // A run the memo holds, then a hole inside it: the next answer ends at the hole.
        assert_eq!(probe(a as u64), P::Readable((a + 16 * PAGE) as u64));
        assert_eq!(probe((a + 9 * PAGE) as u64), P::Readable((a + 16 * PAGE) as u64));
        let hole = a + 4 * PAGE;
        none(hole, 2 * PAGE);
        // SAFETY: inside the arena above.
        unsafe { libc::mprotect(hole as *mut _, 2 * PAGE, libc::PROT_NONE) };
        let ours = |at: usize| match probe(at as u64) {
            P::Readable(e) => Some(e as usize),
            P::Unreadable => None,
            P::Unknown => panic!("an arena is known"),
        };
        for at in [
            a,
            a + 3 * PAGE + 4095,
            hole - 1,
            hole,
            hole + PAGE,
            hole + 2 * PAGE,
            a + 15 * PAGE,
            b,
            b + 4 * PAGE - 1,
        ] {
            let (o, f) = (ours(at), file(at));
            match (o, f) {
                (None, None) => {}
                (Some(o), Some(f)) => assert!(
                    o <= f,
                    "{at:#x}: probe {o:#x} must not pass the file's {f:#x}"
                ),
                _ => panic!("{at:#x}: probe {o:x?} file {f:x?}"),
            }
        }
        assert_eq!(ours(a), Some(hole), "up to the hole");
        assert!(
            ours(hole + 2 * PAGE).unwrap() >= a + 16 * PAGE,
            "after the hole"
        );
        assert_eq!(probe(1), P::Unknown, "not an arena");
        // Backed again: the hole closes.
        // SAFETY: as above.
        unsafe { libc::mprotect(hole as *mut _, 2 * PAGE, libc::PROT_READ | libc::PROT_WRITE) };
        backed(hole, 2 * PAGE);
        assert!(ours(a).unwrap() >= a + 16 * PAGE);
        // SAFETY: what was mapped above.
        unsafe {
            XMemVirtualFree(a as *mut _, 0, MEM_RELEASE);
            XMemVirtualFree(b as *mut _, 0, MEM_RELEASE);
        }
        assert_eq!(probe(a as u64), P::Unknown, "released");
        assert_eq!(probe((a + 9 * PAGE) as u64), P::Unknown, "released, and not from the memo");
    }

    /// ns per probe on five threads asking about one arena: `VICTORY_PROBE_MEMO=0` against the default.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "timing"]
    fn bench_probe_five_threads() {
        use super::super::*;
        const PAGE: usize = 64 << 10;
        // SAFETY: a fresh reservation of our own.
        let a = unsafe { XMemVirtualAlloc(std::ptr::null_mut(), 64 * PAGE, MEM_RESERVE | MEM_COMMIT, 0, PAGE_READWRITE) } as usize;
        let n = 400_000usize;
        let hs: Vec<_> = (0..5)
            .map(|t| {
                std::thread::spawn(move || {
                    for k in 0..20_000 {
                        std::hint::black_box(probe((a + (k % 64) * PAGE) as u64));
                    }
                    let s = std::time::Instant::now();
                    for k in 0..n {
                        std::hint::black_box(probe((a + ((k + t) % 64) * PAGE + 8) as u64));
                    }
                    s.elapsed()
                })
            })
            .collect();
        let worst = hs.into_iter().map(|h| h.join().unwrap()).max().unwrap();
        println!("probe {:.0} ns/call (memo {})", worst.as_nanos() as f64 / n as f64, memo_on());
    }
}
