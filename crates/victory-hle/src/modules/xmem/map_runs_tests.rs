//! `map_runs` against the plain `mmap` it replaces, on real memfd mappings: two arenas, one driven by
//! `show` / `zero` / `scatter_*` with the books kept as the API keeps them, the other by `host::map_*`
//! per run as before; after every step every page of both reads and (after a write) holds the same.
#![cfg(target_os = "linux")]

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use super::*;
use super::super::pages::test_backing;
use super::super::host::Backing;

const ARENA: usize = 40;
const BACKING_PAGES: usize = 16;
const NB: usize = 3;
/// Probe offsets inside every 64 KiB page: its start, a 4 KiB page of its own, its last word.
const OFFS: [usize; 3] = [0, 4096, PAGE - 8];

/// xorshift64*.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// An arena of private anonymous read-write memory, as the title's reservations are, and backings.
struct World {
    base: usize,
    backings: Vec<Arc<Backing>>,
}

impl World {
    fn new() -> World {
        let len = (ARENA + 1) * PAGE;
        // SAFETY: an anonymous mapping owned by the test, cut to a 64 KiB boundary.
        let raw = unsafe {
            libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
        };
        assert_ne!(raw, libc::MAP_FAILED);
        let base = (raw as usize).next_multiple_of(PAGE);
        World { base, backings: (0..NB).map(|_| test_backing()).collect() }
    }
    fn at(&self, page: usize) -> usize {
        self.base + page * PAGE
    }
    fn slice(&self, b: usize, i: usize) -> PageSlice {
        PageSlice { backing: Arc::clone(&self.backings[b]), index: i }
    }
    fn write(&self, page: usize, off: usize, v: u64) {
        // SAFETY: inside the arena; its pages are read-write unless a step set them read-only and the
        // map that follows is the thing under test.
        unsafe { ((self.at(page) + off) as *mut u64).write_volatile(v) };
    }
    fn read(&self, page: usize, off: usize) -> u64 {
        // SAFETY: as `write`.
        unsafe { ((self.at(page) + off) as *const u64).read_volatile() }
    }
    fn readonly(&self, page: usize) {
        // SAFETY: the test's own page.
        unsafe { libc::mprotect(self.at(page) as *mut _, PAGE, libc::PROT_READ) };
    }
    fn snapshot(&self) -> Vec<u64> {
        (0..ARENA).flat_map(|p| OFFS.map(|o| self.read(p, o))).collect()
    }
}

impl Drop for World {
    fn drop(&mut self) {
        alias::forget(self.base, ARENA * PAGE);
        // SAFETY: the test's own arena (allocated one page longer for the alignment).
        unsafe { libc::munmap(self.base as *mut _, ARENA * PAGE) };
    }
}

/// The new path for one run, the way `map_contiguous_runs` does it.
fn new_show(w: &World, page: usize, b: usize, i: usize, run: usize) {
    let first = w.slice(b, i);
    if show(w.at(page), &first, run) != Applied::Noop {
        alias::record(w.at(page), &first, run);
    }
}

fn new_zero(w: &World, page: usize, run: usize) {
    let was = alias::shows_any(w.at(page), run * PAGE);
    alias::forget(w.at(page), run * PAGE);
    zero(w.at(page), run * PAGE, Some(was));
}

fn old_show(w: &World, page: usize, b: usize, i: usize, run: usize) {
    assert!(host::map_shared(w.at(page), run * PAGE, &w.backings[b], i * PAGE));
}

fn old_zero(w: &World, page: usize, run: usize) {
    assert!(host::map_zero(w.at(page), run * PAGE));
}

/// What a map of `run` pages from `(b, i)` at arena `page` would be: sometimes exactly what the model
/// says the pages show (a no-op), else a random run.
fn pick_map(rng: &mut Rng, model: &[Option<(usize, usize)>]) -> (usize, usize, usize, usize) {
    let run = 1 + rng.below(4);
    let page = rng.below(ARENA - run + 1);
    if rng.below(100) < 35 {
        if let Some((b, i)) = model[page] {
            let fits = i + run <= BACKING_PAGES
                && (0..run).all(|k| model[page + k] == Some((b, i + k)));
            if fits {
                return (page, b, i, run);
            }
        }
    }
    (page, rng.below(NB), rng.below(BACKING_PAGES - run + 1), run)
}

#[test]
fn random_maps_and_zeroes_read_and_write_as_plain_mmaps_do() {
    let (a, b) = (World::new(), World::new());
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut model: Vec<Option<(usize, usize)>> = vec![None; ARENA];
    let before = (C.noop_skipped.calls.load(Relaxed), C.zero_in_place.calls.load(Relaxed));
    for step in 0..4000 {
        match rng.below(100) {
            0..=44 => {
                let (page, bk, i, run) = pick_map(&mut rng, &model);
                new_show(&a, page, bk, i, run);
                old_show(&b, page, bk, i, run);
                (0..run).for_each(|k| model[page + k] = Some((bk, i + k)));
            }
            45..=64 => {
                let run = 1 + rng.below(3);
                let page = rng.below(ARENA - run + 1);
                new_zero(&a, page, run);
                old_zero(&b, page, run);
                (0..run).for_each(|k| model[page + k] = None);
            }
            65..=69 => {
                // A page the title (or a tile) made read-only: a map over it makes it read-write
                // again, even when it shows the very same page.
                let page = rng.below(ARENA);
                a.readonly(page);
                b.readonly(page);
                let (bk, i) = model[page].unwrap_or((0, 0));
                new_show(&a, page, bk, i, 1);
                old_show(&b, page, bk, i, 1);
                model[page] = Some((bk, i));
            }
            _ => {
                let page = rng.below(ARENA);
                let off = OFFS[rng.below(OFFS.len())];
                let v = rng.next() | 1;
                a.write(page, off, v);
                b.write(page, off, v);
            }
        }
        assert_eq!(a.snapshot(), b.snapshot(), "after step {step}");
    }
    // Both worlds ended read-write everywhere the model says something is shown or zero.
    for p in 0..ARENA {
        a.write(p, 8, 7);
        b.write(p, 8, 7);
    }
    assert_eq!(a.snapshot(), b.snapshot());
    let after = (C.noop_skipped.calls.load(Relaxed), C.zero_in_place.calls.load(Relaxed));
    if super::super::vma_probe::vma_at(a.base) != super::super::vma_probe::Answer::Unsupported {
        assert!(after.0 > before.0 + 50, "the sequence skipped no-op maps: {before:?} -> {after:?}");
        assert!(after.1 > before.1 + 50, "the sequence zeroed in place: {before:?} -> {after:?}");
    }
}

#[test]
fn a_scatter_list_in_any_order_leaves_what_per_entry_maps_leave() {
    let (a, b) = (World::new(), World::new());
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    for round in 0..300 {
        let n = 1 + rng.below(12);
        // Distinct arena pages in random order, mostly with pages that continue one another; a null
        // sometimes; an address twice sometimes (list order is then kept).
        let mut pages: Vec<usize> = (0..ARENA).collect();
        for k in (1..pages.len()).rev() {
            pages.swap(k, rng.below(k + 1));
        }
        let mut chosen: Vec<usize> = pages[..n].to_vec();
        if rng.below(4) == 0 {
            chosen.sort_unstable();
        }
        if rng.below(6) == 0 && n > 1 {
            chosen[1] = chosen[0];
        }
        let (bk, start) = (rng.below(NB), rng.below(BACKING_PAGES - 4));
        let entries: Vec<Option<(usize, usize)>> = chosen
            .iter()
            .enumerate()
            .map(|(k, _)| match rng.below(10) {
                0 | 1 => None,
                2..=6 => Some((bk, start + k % 4)),
                _ => Some((rng.below(NB), rng.below(BACKING_PAGES))),
            })
            .collect();
        let null_at = (rng.below(8) == 0).then(|| rng.below(n));
        let addrs_of = |w: &World| -> Vec<*mut c_void> {
            chosen.iter().enumerate().map(|(k, &p)| if Some(k) == null_at { std::ptr::null_mut() } else { w.at(p) as *mut c_void }).collect()
        };
        // New: the scatter path of `XMemMapPhysicalPagesScatter`.
        let (addrs_a, slices_a): (Vec<*mut c_void>, Vec<Option<PageSlice>>) =
            (addrs_of(&a), entries.iter().map(|e| e.map(|(x, i)| a.slice(x, i))).collect());
        let order = scatter_order(&addrs_a);
        let runs = scatter_runs(&addrs_a, &slices_a, order.as_deref());
        let mut unchanged = vec![false; n];
        for r in &runs {
            let at = |j: usize| order.as_ref().map_or(r.pos + j, |o| o[r.pos + j]);
            let base = addrs_a[at(0)] as usize;
            if r.shared {
                if show(base, slices_a[at(0)].as_ref().unwrap(), r.len) == Applied::Noop {
                    (0..r.len).for_each(|j| unchanged[at(j)] = true);
                }
            } else {
                zero(base, r.len * PAGE, None);
            }
        }
        alias::record_scatter(&addrs_a, &slices_a, &unchanged);
        // Old: one map per entry in list order.
        for (k, e) in entries.iter().enumerate() {
            if Some(k) == null_at {
                continue;
            }
            match e {
                Some((x, i)) => old_show(&b, chosen[k], *x, *i, 1),
                None => old_zero(&b, chosen[k], 1),
            }
        }
        assert_eq!(a.snapshot(), b.snapshot(), "after round {round}");
        // The books of the new world agree with what the entries mapped last.
        for (k, e) in entries.iter().enumerate() {
            let last = (0..n).rev().find(|&j| chosen[j] == chosen[k] && Some(j) != null_at);
            if Some(k) == null_at || last != Some(k) {
                continue;
            }
            let shown = alias::slices_for(a.at(chosen[k]), PAGE).map(|s| (Arc::as_ptr(&s[0].backing), s[0].index));
            let want = e.map(|(x, i)| (Arc::as_ptr(&a.backings[x]), i));
            assert_eq!(shown, want, "books, round {round} entry {k}");
        }
        for p in 0..ARENA {
            let v = rng.next() | 1;
            a.write(p, 16, v);
            b.write(p, 16, v);
        }
        assert_eq!(a.snapshot(), b.snapshot());
    }
}

#[test]
fn scatter_runs_join_what_continues_whatever_the_list_order() {
    let backing = test_backing();
    let at = |p: usize| (0x7f10_0000_0000usize + p * PAGE) as *mut c_void;
    let s = |i: usize| Some(PageSlice { backing: Arc::clone(&backing), index: i });
    // Listed 5, 3, 4, 6 with pages 8, 6, 7, 9: one run when sorted, three as listed.
    let addrs = [at(5), at(3), at(4), at(6)];
    let slices = [s(8), s(6), s(7), s(9)];
    let order = scatter_order(&addrs).expect("not ascending");
    assert_eq!(order, vec![1, 2, 0, 3]);
    assert_eq!(scatter_runs(&addrs, &slices, Some(&order)).len(), 1);
    assert_eq!(scatter_runs(&addrs, &slices, None).len(), 3);
    // Ascending, a repeated address and a null: list order stays.
    assert!(scatter_order(&[at(1), at(2)]).is_none());
    assert!(scatter_order(&[at(2), at(1), at(2)]).is_none());
    let with_null = [at(2), std::ptr::null_mut(), at(1)];
    assert_eq!(scatter_order(&with_null), Some(vec![2, 0]));
    // Zero entries join each other and not a page.
    let slices = [None, None, s(1)];
    let addrs = [at(1), at(2), at(3)];
    let runs = scatter_runs(&addrs, &slices, None);
    assert_eq!(runs.iter().map(|r| (r.len, r.shared)).collect::<Vec<_>>(), vec![(2, false), (1, true)]);
}

/// `cargo nextest run -p victory-hle --run-ignored only bench_map_calls --no-capture`
///
/// A synthetic title: map calls of ~1.9 pages over scattered backing pages, a share of them remaps
/// of what is shown already, a share unmaps (zero) of which some are over memory that is private
/// anonymous already, and the rest over pages shown. Reports the `mmap`s (each a write of the
/// address-space lock) the old path makes, the new path makes, and the wall time of both.
#[test]
#[ignore = "bench"]
fn bench_map_calls() {
    for (label, noop_pct) in [("no repeats", 0usize), ("20 % repeats", 20), ("50 % repeats", 50)] {
        let (a, b) = (World::new(), World::new());
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let mut model: Vec<Option<(usize, usize)>> = vec![None; ARENA];
        let calls = 20_000;
        let (mut mmaps_old, mut mmaps_new, mut zero_calls) = (0usize, 0usize, 0usize);
        let (mut t_new, mut t_old) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        let z0 = C.zero_in_place.calls.load(Relaxed);
        for _ in 0..calls {
            if rng.below(100) < 12 {
                let run = 1 + rng.below(3);
                let page = rng.below(ARENA - run + 1);
                let t = std::time::Instant::now();
                new_zero(&a, page, run);
                t_new += t.elapsed();
                let t = std::time::Instant::now();
                old_zero(&b, page, run);
                t_old += t.elapsed();
                mmaps_old += 1;
                zero_calls += 1;
                (0..run).for_each(|k| model[page + k] = None);
            } else {
                // ~1.9 pages a call: 1 (55 %), 2 (25 %), 3 (12 %), 4 (8 %).
                let run = match rng.below(100) { 0..=54 => 1, 55..=79 => 2, 80..=91 => 3, _ => 4 };
                let page = rng.below(ARENA - run + 1);
                let (bk, i) = if rng.below(100) < noop_pct && model[page].is_some_and(|(_, i)| i + run <= BACKING_PAGES) && (0..run).all(|k| model[page + k] == model[page].map(|(x, i)| (x, i + k))) {
                    model[page].unwrap()
                } else {
                    (rng.below(NB), rng.below(BACKING_PAGES - run + 1))
                };
                let first = a.slice(bk, i);
                let t = std::time::Instant::now();
                let applied = show(a.at(page), &first, run);
                if applied != Applied::Noop {
                    alias::record(a.at(page), &first, run);
                    mmaps_new += 1;
                }
                t_new += t.elapsed();
                let t = std::time::Instant::now();
                old_show(&b, page, bk, i, run);
                t_old += t.elapsed();
                mmaps_old += 1;
                (0..run).for_each(|k| model[page + k] = Some((bk, i + k)));
            }
        }
        let in_place = (C.zero_in_place.calls.load(Relaxed) - z0) as usize;
        println!(
            "{label}: old {mmaps_old} mmaps, new {} mmaps + {in_place} madvise; wall old {:?} new {:?}",
            mmaps_new + zero_calls.saturating_sub(in_place),
            t_old,
            t_new
        );
    }
}

/// The pool half of an alias world: every page of it shows a backing page, in the books too.
fn pool(w: &World, entries: &[Option<(usize, usize)>]) {
    for (page, e) in entries.iter().enumerate() {
        match e {
            Some((b, i)) => new_show(w, page, *b, *i, 1),
            None => new_zero(w, page, 1),
        }
    }
}

/// `CopyPageMappings` against the old path: maps (also from overlapping ranges, from pages with
/// nothing, repeats of what is shown) and unmaps, the memory and the books equal after each.
#[test]
fn alias_lists_leave_what_the_locked_path_leaves() {
    let (a, b) = (World::new(), World::new());
    let mut rng = Rng(0xA076_1D64_78BD_642F);
    let start: Vec<Option<(usize, usize)>> = (0..ARENA)
        .map(|_| (rng.below(5) != 0).then(|| (rng.below(NB), rng.below(BACKING_PAGES))))
        .collect();
    pool(&a, &start);
    pool(&b, &start);
    let shown = |w: &World, p: usize| {
        alias::slices_for(w.at(p), PAGE).map(|s| {
            let bk = w.backings.iter().position(|x| Arc::ptr_eq(x, &s[0].backing)).unwrap();
            (bk, s[0].index)
        })
    };
    for round in 0..600 {
        // A list in pages, the same for both worlds: (to, from or none, pages).
        let mut list: Vec<(usize, Option<usize>, usize)> = Vec::new();
        for _ in 0..1 + rng.below(6) {
            let run = 1 + rng.below(3);
            let (to, from) = match list.last() {
                // One that continues the last, so lists join.
                Some(&(t, f, n)) if rng.below(2) == 0 && t + n + run <= ARENA && f.is_none_or(|f| f + n + run <= ARENA) => {
                    (t + n, f.map(|f| f + n))
                }
                _ => {
                    let from = (rng.below(4) != 0).then(|| rng.below(ARENA - run + 1));
                    (rng.below(ARENA - run + 1), from)
                }
            };
            list.push((to, from, run));
            if rng.below(5) == 0 {
                list.push((to, from, run));
            }
        }
        let of = |w: &World| -> Vec<(u64, u64, u64)> {
            list.iter().map(|&(t, f, n)| (w.at(t) as u64, f.map_or(0, |f| w.at(f) as u64), (n * PAGE) as u64)).collect()
        };
        let ok_a = alias::alias_map::merged(&of(&a))
            .iter()
            .fold(true, |ok, &(t, f, n)| alias::alias_runs(t as usize, f as usize, n as usize) & ok);
        let ok_b = of(&b).iter().fold(true, |ok, &(t, f, n)| alias::alias_locked(t as usize, f as usize, n as usize) & ok);
        assert_eq!(ok_a, ok_b, "round {round} {list:?}");
        assert_eq!(a.snapshot(), b.snapshot(), "round {round} {list:?}");
        for p in 0..ARENA {
            assert_eq!(shown(&a, p), shown(&b, p), "books page {p}, round {round} {list:?}");
        }
        let (p, v) = (rng.below(ARENA), rng.next() | 1);
        a.write(p, 0, v);
        b.write(p, 0, v);
        assert_eq!(a.snapshot(), b.snapshot(), "write, round {round}");
    }
}

#[test]
fn alias_entries_join_only_where_one_after_the_other_is_the_same() {
    let p = |n: u64| n * PAGE as u64;
    let join = |l: &[(u64, u64, u64)]| alias::alias_map::merged(l).len();
    assert_eq!(join(&[(p(10), p(50), p(1)), (p(11), p(51), p(2))]), 1);
    assert_eq!(join(&[(p(10), 0, p(1)), (p(11), 0, p(1))]), 1);
    // One source page over many addresses, an unmap beside a map, a gap.
    assert_eq!(join(&[(p(10), p(50), p(1)), (p(11), p(50), p(1))]), 2);
    assert_eq!(join(&[(p(10), 0, p(1)), (p(11), p(1), p(1))]), 2);
    assert_eq!(join(&[(p(10), p(50), p(1)), (p(12), p(52), p(1))]), 2);
    // The second reads what the first mapped.
    assert_eq!(join(&[(p(11), p(10), p(1)), (p(12), p(11), p(1))]), 2);
    // Unaligned entries keep their own failure.
    assert_eq!(join(&[(p(10), p(50), 1), (p(10) + 1, p(50) + 1, p(1))]), 2);
}

/// `cargo nextest run -p victory-hle --run-ignored only bench_alias_contended --no-capture`
///
/// The title's `CopyPageMappings` pattern (one source page shown over a range page by page, ranges
/// unmapped) while other threads take the address-space lock: one populates a fresh 64 MiB mapping in
/// 2 MiB steps (a long reader), one flips a page's protection (a writer). `repeat` of 100 = how often
/// the list already describes what is mapped, which the title's real share is not known to be.
#[test]
#[ignore = "bench"]
fn bench_alias_contended() {
    use std::sync::atomic::AtomicBool;
    let stop = Arc::new(AtomicBool::new(false));
    let populate = {
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            while !stop.load(Relaxed) {
                let len = 64 << 20;
                // SAFETY: a mapping of this thread's own.
                unsafe {
                    let p = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
                    for at in (0..len).step_by(2 << 20) {
                        libc::madvise(p.cast::<u8>().add(at).cast(), 2 << 20, 23 /* MADV_POPULATE_WRITE */);
                    }
                    libc::munmap(p, len);
                }
            }
        })
    };
    let protect = {
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            let w = World::new();
            while !stop.load(Relaxed) {
                w.readonly(0);
                // SAFETY: the thread's own page.
                unsafe { libc::mprotect(w.at(0) as *mut _, PAGE, libc::PROT_READ | libc::PROT_WRITE) };
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        })
    };
    for repeat in [0usize, 50, 90] {
        let (a, b, c) = (World::new(), World::new(), World::new());
        pool(&a, &[Some((0, 0))]);
        pool(&b, &[Some((0, 0))]);
        pool(&c, &[Some((0, 0))]);
        let mut rng = Rng(0x5851_F42D_4C95_7F2D);
        // The locked path, the first version (no writers' lock), the fixed one.
        let mut spent = [std::time::Duration::ZERO; 3];
        let paths = [alias::alias_locked, alias::alias_runs_unordered, alias::alias_runs];
        let mut last = (1usize, 4usize, true);
        for round in 0..2000 {
            if rng.below(100) >= repeat {
                let run = 1 + rng.below(4);
                last = (1 + rng.below(ARENA - 1 - run), run, rng.below(3) != 0);
            }
            let (page, run, map) = last;
            // Interleaved, the order swapped every round.
            for which in if round % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] } {
                let w = [&b, &c, &a][which];
                let t = std::time::Instant::now();
                for k in 0..if map { run } else { 1 } {
                    let (to, from, len) = if map { (w.at(page + k), w.at(0), PAGE) } else { (w.at(page), 0, run * PAGE) };
                    paths[which](to, from, len);
                }
                spent[which] += t.elapsed();
            }
        }
        let [old, first, fixed] = spent;
        println!("repeat {repeat} %: 2000 lists, wall old {old:?} first {first:?} fixed {fixed:?}");
    }
    stop.store(true, Relaxed);
    populate.join().unwrap();
    protect.join().unwrap();
}

#[path = "alias_review_tests.rs"]
mod alias_review;
#[path = "alias_race_tests.rs"]
mod alias_race;
