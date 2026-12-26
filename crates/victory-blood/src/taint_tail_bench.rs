//! Time, allocations and footprint of the three checks on the same tables.
//!
//! `cargo nextest run --release -p victory-blood --run-ignored only bench_taint_tail --no-capture`

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use super::tests::{Rng, Slot, bytes, free_counts, ranges, record};
use super::*;

/// The system allocator, counting this thread's calls and bytes (a `realloc` counts as one of the new size).
struct Counting;

thread_local!(static ALLOCATED: Cell<(usize, usize)> = const { Cell::new((0, 0)) });

fn count(bytes: usize) {
    let _ = ALLOCATED.try_with(|c| c.set((c.get().0 + 1, c.get().1 + bytes)));
}

// SAFETY: every call goes to `System` unchanged; the counter is a `const` thread local that allocates nothing.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        // SAFETY: the caller's.
        unsafe { System.dealloc(p, layout) }
    }

    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count(size);
        // SAFETY: the caller's.
        unsafe { System.realloc(p, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// What `f` allocated: calls and bytes.
fn allocated(f: impl FnOnce()) -> (usize, usize) {
    let before = ALLOCATED.get();
    f();
    let after = ALLOCATED.get();
    (after.0 - before.0, after.1 - before.1)
}

/// Tails a thread keeps in the renderer (`extra_memo::SLOTS`).
const TAILS: usize = 256;
const ROUNDS: usize = 31;
const NAMES: [&str; 3] = ["Rust live", "Rust flat", "Blood flat"];

struct Set {
    tables: Vec<Vec<Slot>>,
    /// The order the tables are met in.
    order: Vec<usize>,
    live: Vec<LiveTail>,
    flat: Vec<FlatTail>,
    learned: Vec<Learned>,
}

type Learned = (Vec<[u32; 3]>, Vec<(u32, u32)>, Vec<(u64, u64)>);

impl Set {
    fn new(rng: &mut Rng, counts: &[u32; FREES_LEN], tails: usize, slots: usize, sparse: bool) -> Self {
        let tables: Vec<Vec<Slot>> = (0..tails)
            .map(|_| (0..slots).map(|i| if sparse && i % 8 == 5 { Slot::default() } else { record(rng) }).collect())
            .collect();
        let learned: Vec<Learned> = tables
            .iter()
            .map(|t| {
                let (words, frees) = learn(bytes(t), counts);
                (words, frees, ranges(rng, slots.div_ceil(4)))
            })
            .collect();
        let mut order: Vec<usize> = (0..tails).collect();
        for i in (1..tails).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let mut set = Self {
            tables,
            order,
            live: (0..tails).map(|_| LiveTail::default()).collect(),
            flat: (0..tails).map(|_| FlatTail::default()).collect(),
            learned,
        };
        set.fill_live();
        set.fill_flat();
        set
    }

    fn fill_live(&mut self) {
        for (tail, (words, frees, ranges)) in self.live.iter_mut().zip(&self.learned) {
            tail.fill(words, frees, ranges);
        }
    }

    fn fill_flat(&mut self) {
        for (tail, (words, frees, ranges)) in self.flat.iter_mut().zip(&self.learned) {
            tail.fill(words, frees, ranges);
        }
    }

    /// ns a call (check, and the ranges copied out on a hit) of each way: fastest and median round, the three taking turns.
    fn time(&self, counts: &[u32; FREES_LEN], want: Verdict) -> [(f64, f64); 3] {
        let slots = self.tables[0].len();
        let passes = (400_000 / ((slots + 8) * self.order.len())).max(2);
        let calls = (passes * self.order.len()) as f64;
        let mut out = Vec::with_capacity(slots);
        let mut ns = [const { Vec::new() }; 3];
        for round in 0..=ROUNDS {
            for turn in 0..3 {
                let way = (round + turn) % 3;
                let start = Instant::now();
                let good = match way {
                    0 => self.run(passes, want, &mut out, |i, t| self.live[i].verify(t, counts), |i, o| self.live[i].append(o)),
                    1 => self.run(passes, want, &mut out, |i, t| self.flat[i].verify_rust(t, counts), |i, o| self.flat[i].append(o)),
                    _ => self.run(
                        passes,
                        want,
                        &mut out,
                        |i, t| self.flat[i].verify_blood(t, counts).expect("taken"),
                        |i, o| self.flat[i].append(o),
                    ),
                };
                let took = start.elapsed().as_nanos() as f64 / calls;
                assert_eq!(good, calls as usize, "{} answered otherwise", NAMES[way]);
                // The first round warms up.
                if round > 0 {
                    ns[way].push(took);
                }
            }
        }
        ns.map(|mut v| {
            v.sort_by(f64::total_cmp);
            (v[0], v[ROUNDS / 2])
        })
    }

    /// How many calls answered `want`.
    #[inline(always)]
    fn run(
        &self,
        passes: usize,
        want: Verdict,
        out: &mut Vec<(u64, u64)>,
        verify: impl Fn(usize, &[u8]) -> Verdict,
        append: impl Fn(usize, &mut Vec<(u64, u64)>),
    ) -> usize {
        let mut good = 0;
        for _ in 0..passes {
            for &i in &self.order {
                let verdict = verify(i, black_box(bytes(&self.tables[i])));
                if verdict == Verdict::Hit {
                    out.clear();
                    append(i, out);
                    black_box(out.as_slice());
                }
                good += usize::from(verdict == want);
            }
        }
        good
    }
}

fn line(what: &str, ns: [(f64, f64); 3]) {
    print!("{what:34}");
    for (best, median) in ns {
        print!(" | {best:7.1} / {median:7.1}");
    }
    println!(" | x{:.2} | x{:.2}", ns[0].1 / ns[2].1, ns[1].1 / ns[2].1);
}

#[test]
#[ignore = "timing: ns a tail check, live Rust / flat Rust / flat Blood"]
fn bench_taint_tail() {
    let mut rng = Rng(7);
    let mut counts = free_counts(&mut rng);
    println!("ns a call, fastest / median of {ROUNDS} rounds; the last columns are medians, over Blood's");
    println!("{:34} | {:17} | {:17} | {:17} | live  | flat Rust", "", NAMES[0], NAMES[1], NAMES[2]);
    for (tails, place) in [(1, "one tail"), (TAILS, "256 tails")] {
        for (sparse, shape) in [(false, "dense"), (true, "1 in 8 zero")] {
            for slots in [4, 8, 16, 32, 64, 128, 240] {
                let set = Set::new(&mut rng, &counts, tails, slots, sparse);
                line(&format!("hit, {place}, {shape}, {slots}"), set.time(&counts, Verdict::Hit));
            }
        }
    }
    for slots in [16, 64] {
        let mut set = Set::new(&mut rng, &counts, 1, slots, false);
        let (last, _) = *set.learned[0].1.last().expect("a kind-0 record");
        counts[last as usize] += 1;
        line(&format!("stale at the last entry, {slots}"), set.time(&counts, Verdict::Stale));
        counts[last as usize] -= 1;
        for (at, what) in [(0, "first"), (slots - 1, "last")] {
            set.tables[0][at].0[1] ^= 1;
            line(&format!("differs at the {what} record, {slots}"), set.time(&counts, Verdict::Differs));
            set.tables[0][at].0[1] ^= 1;
        }
    }

    println!("\nmemory of {TAILS} tails a thread (Rust flat and Blood flat hold the same blocks; the kernels allocate nothing)");
    println!("a tail's fixed part: live {} B, flat {} B", size_of::<LiveTail>(), size_of::<FlatTail>());
    for slots in [16, 64, 240] {
        let mut set = Set::new(&mut rng, &counts, TAILS, slots, false);
        set.live = (0..TAILS).map(|_| LiveTail::default()).collect();
        set.flat = (0..TAILS).map(|_| FlatTail::default()).collect();
        let first = [allocated(|| set.fill_live()), allocated(|| set.fill_flat())];
        let again = [allocated(|| set.fill_live()), allocated(|| set.fill_flat())];
        let held = [
            set.live.iter().map(LiveTail::heap_bytes).sum::<usize>(),
            set.flat.iter().map(FlatTail::heap_bytes).sum::<usize>(),
        ];
        let mut out = Vec::with_capacity(slots);
        let checks = allocated(|| {
            for (i, table) in set.tables.iter().enumerate() {
                assert_eq!(set.live[i].verify(bytes(table), &counts), Verdict::Hit);
                assert_eq!(set.flat[i].verify_rust(bytes(table), &counts), Verdict::Hit);
                assert_eq!(set.flat[i].verify_blood(bytes(table), &counts), Some(Verdict::Hit));
                out.clear();
                set.flat[i].append(&mut out);
            }
        });
        for (k, name) in ["live", "flat"].iter().enumerate() {
            println!(
                "{slots:4} slots, {name}: {} allocations / {} B to learn, {} / {} B to learn again, {} B held",
                first[k].0, first[k].1, again[k].0, again[k].1, held[k]
            );
        }
        assert_eq!(checks, (0, 0), "a check allocated");
    }
}
