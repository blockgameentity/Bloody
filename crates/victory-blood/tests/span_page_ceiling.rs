//! Why the span memo's "no tile on this page" question has no Blood kernel of its own, as a test and a benchmark.
//!
//! The asker is `victory-gpu/src/resource/span_memo_pages.rs`: 256 slots of (page, tile generation) a thread, and on a
//! miss `TileMap::owns_any`, which already is Blood (`EytzRanges::overlaps_one`) from 16 spans on. [`ClearPages`] here is a copy
//! of that memo (this crate cannot see it), so a change there must be made here too.
//!
//! The `free walk` side is the memo with a map walk that costs nothing: no scan kernel, in any language, gets below it.
//! `sweep` is the aggregate form: one call at every publish refreshes each page of the frame (`cap_batch`, four lanes).
//!
//! `cargo nextest run -p victory-blood --release --run-ignored only bench_span_page_ceiling --no-capture`

use std::hint::black_box;
use std::time::Instant;

use victory_blood::range_scan::EytzRanges;

const GRANULE: u64 = 64 << 10;
const SLOTS: usize = 256;
/// `victory_devmem::vram_tiles::BLOOD_EYTZ_MIN_SPANS`.
const EYTZ_MIN: usize = 16;
const BASE: u64 = 0x6c60_0000_0000;

#[derive(Clone, Copy)]
struct Slot {
    page: u64,
    tiles: u64,
}

struct ClearPages(Vec<Slot>);

impl ClearPages {
    #[inline]
    fn owns(&mut self, address: u64, size: u64, tiles: u64, owns: impl Fn(u64, u64) -> bool) -> bool {
        let page = address & !(GRANULE - 1);
        if tiles & 1 != 0 || size == 0 || size > GRANULE - (address - page) {
            return owns(address, size);
        }
        let at = ((page / GRANULE).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SLOTS.trailing_zeros())) as usize;
        if self.0.get(at).is_some_and(|s| s.page == page && s.tiles == tiles) {
            return false;
        }
        if owns(page, GRANULE) {
            return owns(address, size);
        }
        if self.0.is_empty() {
            self.0.resize(SLOTS, Slot { page: 0, tiles: 1 });
        }
        self.0[at] = Slot { page, tiles };
        false
    }
}

/// Sorted disjoint spans and their index, as `TileMap` keeps them.
struct Spans {
    flat: Vec<(u64, u64)>,
    eytz: EytzRanges,
}

impl Spans {
    /// From sorted page numbers, touching ones joined.
    fn of(pages: impl Iterator<Item = u64>) -> Self {
        let mut flat: Vec<(u64, u64)> = Vec::new();
        for p in pages {
            let lo = BASE + p * GRANULE;
            match flat.last_mut() {
                Some((_, hi)) if *hi == lo => *hi += GRANULE,
                _ => flat.push((lo, lo + GRANULE)),
            }
        }
        let eytz = EytzRanges::from_sorted_spans(&flat);
        Self { flat, eytz }
    }

    #[inline]
    fn overlaps(&self, blood: bool, start: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let end = start + len;
        if blood && self.flat.len() >= EYTZ_MIN {
            return self.eytz.overlaps_one(start, end);
        }
        let i = self.flat.partition_point(|&(_, hi)| hi <= start);
        self.flat.get(i).is_some_and(|&(lo, _)| lo < end)
    }

    /// Out of every cache: the worst a publish by another core can leave behind.
    fn flush(&self) {
        #[cfg(target_arch = "x86_64")]
        {
            for (at, bytes) in [
                (self.flat.as_ptr().cast::<u8>(), self.flat.len() * 16),
                (self.eytz.e_bases.as_ptr().cast(), self.eytz.e_bases.len() * 8),
                (self.eytz.e_ends.as_ptr().cast(), self.eytz.e_ends.len() * 8),
            ] {
                for line in (0..bytes).step_by(64) {
                    // SAFETY: `line` is inside the live allocation of `bytes` bytes at `at`; SSE2 is baseline on x86-64.
                    unsafe { std::arch::x86_64::_mm_clflush(at.add(line)) };
                }
            }
        }
    }
}

struct Map {
    ready: Spans,
    pending: Spans,
}

impl Map {
    #[inline]
    fn owns(&self, blood: bool, start: u64, len: u64) -> bool {
        self.ready.overlaps(blood, start, len)
            || (!self.pending.flat.is_empty() && self.pending.overlaps(blood, start, len))
    }

    /// `owned[i]` = a tile is on page `starts[i]`; `ends` are the page ends, `cap` is scratch.
    fn sweep(&self, starts: &[u64], ends: &[u64], cap: &mut [u64], owned: &mut [bool]) {
        owned.fill(false);
        for spans in [&self.ready, &self.pending] {
            if spans.flat.is_empty() {
                continue;
            }
            assert!(spans.eytz.cap_batch(starts, ends, cap));
            for ((o, c), e) in owned.iter_mut().zip(cap.iter()).zip(ends) {
                *o |= c != e;
            }
        }
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Tiles come (pending), are bound (ready) and go: every way to ask gives the answer of the pages themselves.
#[test]
fn every_way_to_ask_answers_as_the_pages_do() {
    let mut x = Rng(0x9e37_79b9_7f4a_7c15);
    // Around the switch to the index, and well past it.
    for pages in [0usize, 1, 15, 16, 17, 40, 600] {
        // 0 = none, 1 = pending, 2 = ready.
        let universe = pages as u64 * 3 + 8;
        let mut state = vec![0u8; universe as usize];
        for _ in 0..pages {
            state[(x.next() % universe) as usize] = 1 + (x.next() & 1) as u8;
        }
        let (mut blood, mut rust) = (ClearPages(Vec::new()), ClearPages(Vec::new()));
        for generation in 0..400u64 {
            // An odd generation is a publish that is still running: nothing is kept.
            if generation & 1 == 0 && pages != 0 {
                let p = (x.next() % universe) as usize;
                state[p] = (state[p] + 1) % 3;
            }
            let of = |want: u8| Spans::of((0..universe).filter(|&p| state[p as usize] == want));
            let map = Map { ready: of(2), pending: of(1) };

            let starts: Vec<u64> = (0..universe).map(|p| BASE + p * GRANULE).collect();
            let ends: Vec<u64> = starts.iter().map(|s| s + GRANULE).collect();
            let (mut cap, mut swept) = (vec![0; starts.len()], vec![false; starts.len()]);
            map.sweep(&starts, &ends, &mut cap, &mut swept);
            for (p, &s) in state.iter().enumerate() {
                assert_eq!(swept[p], s != 0, "page {p} of {pages}");
            }

            for _ in 0..60 {
                let page = x.next() % universe;
                let at = BASE + page * GRANULE + [0, 4, x.next() % GRANULE, GRANULE - 4][(x.next() >> 9) as usize % 4];
                let len = [0, 1, 4, 20, GRANULE, 3 * GRANULE][(x.next() >> 9) as usize % 6];
                let want = len != 0
                    && (page..=(at - BASE + len - 1) / GRANULE).any(|p| state.get(p as usize).is_some_and(|&s| s != 0));
                assert_eq!(map.owns(true, at, len), want, "Blood {at:#x} {len:#x}");
                assert_eq!(map.owns(false, at, len), want, "Rust {at:#x} {len:#x}");
                assert_eq!(blood.owns(at, len, generation, |a, n| map.owns(true, a, n)), want, "memo, Blood");
                assert_eq!(rust.owns(at, len, generation, |a, n| map.owns(false, a, n)), want, "memo, Rust");
            }
        }
    }
}

/// What each side holds. The memo is all a thread adds; the index is the map's own, whoever asks.
#[test]
fn sizes_are_what_the_report_says() {
    assert_eq!(size_of::<Slot>() * SLOTS, 4096);
    for n in [0usize, 1, 16, 4096] {
        let spans = Spans::of((0..n as u64).map(|p| p * 2));
        assert_eq!(spans.flat.len(), n);
        assert_eq!(spans.eytz.allocated_bytes(), 16 * (n + 1));
    }
}

const PAGES: usize = 220;
/// Three arguments and their three count words a page: 5 of 6 questions repeat a page, `keep_whole`'s live 83 % (w309).
const PER_PAGE: usize = 6;
const PUBLISHES: usize = 16;
const FRAMES: usize = 24;
const SIDES: [&str; 6] = ["Rust walk", "Blood walk", "memo+Rust", "memo+Blood", "free walk", "sweep"];

struct Frame {
    maps: Vec<Map>,
    /// Address, size, index of its page.
    asks: Vec<(u64, u64, usize)>,
    starts: Vec<u64>,
    ends: Vec<u64>,
    /// By map, by page.
    owned: Vec<Vec<bool>>,
}

impl Frame {
    /// `n` ready spans of two pages with two free pages after each. The maps differ by which free pages have a pending tile.
    fn new(n: u64) -> Self {
        let maps: Vec<Map> = (0..4)
            .map(|v| Map {
                ready: Spans::of((0..n).flat_map(|i| [i * 4, i * 4 + 1])),
                pending: Spans::of((0..n).filter(|i| i % 97 == v).map(|i| i * 4 + 2)),
            })
            .collect();
        let mut x = Rng(0x9e37_79b9_7f4a_7c15 ^ n);
        // One page in 16 has a tile, the others are free (unless a map has a pending tile there).
        let starts: Vec<u64> = (0..PAGES)
            .map(|k| BASE + (x.next() % n * 4 + if k % 16 == 0 { 0 } else { 2 + (x.next() >> 9) % 2 }) * GRANULE)
            .collect();
        let ends = starts.iter().map(|s| s + GRANULE).collect();
        let asks = (0..PAGES * PER_PAGE)
            .map(|i| {
                let k = i / PER_PAGE;
                let at = starts[k] + (x.next() >> 9) % (GRANULE - 64) / 4 * 4;
                (at, if i % 2 == 0 { 20 } else { 4 }, k)
            })
            .collect();
        let owned = maps.iter().map(|m| starts.iter().map(|&s| m.owns(false, s, GRANULE)).collect()).collect();
        Self { maps, asks, starts, ends, owned }
    }

    /// ns a question and the number of owned ranges. The clock runs over the questions only, not over a flush.
    fn run(&self, side: usize, cold: bool) -> (f64, u64) {
        let mut memo = ClearPages(Vec::new());
        let (mut cap, mut swept) = (vec![0; PAGES], vec![false; PAGES]);
        let (mut spent, mut hits, mut generation) = (0u128, 0u64, 0u64);
        for frame in 0..FRAMES + 2 {
            for asks in self.asks.chunks(self.asks.len().div_ceil(PUBLISHES)) {
                generation += 2;
                let v = (generation / 2) as usize % self.maps.len();
                let (map, owned) = (black_box(&self.maps[v]), &self.owned[v]);
                if cold {
                    map.ready.flush();
                    map.pending.flush();
                }
                let from = Instant::now();
                if side == 5 {
                    // Which pages come next is not known at the publish: all of them.
                    map.sweep(&self.starts, &self.ends, &mut cap, &mut swept);
                }
                let mut n = 0u64;
                for &(at, len, k) in asks {
                    n += u64::from(black_box(match side {
                        0 => map.owns(false, at, len),
                        1 => map.owns(true, at, len),
                        2 => memo.owns(at, len, generation, |a, l| map.owns(false, a, l)),
                        3 => memo.owns(at, len, generation, |a, l| map.owns(true, a, l)),
                        4 => memo.owns(at, len, generation, |_, _| owned[k]),
                        _ => swept[k],
                    }));
                }
                let ns = from.elapsed().as_nanos();
                if frame >= 2 {
                    spent += ns;
                    hits += n;
                }
            }
        }
        (spent as f64 / (FRAMES * self.asks.len()) as f64, hits)
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// A frame of 1,320 questions with 16 publishes in it; the sides take turns, each round starting with another one.
#[test]
#[ignore = "timing"]
fn bench_span_page_ceiling() {
    const ROUNDS: usize = 24;
    // The least any exported scan costs: one range to look at, a different question each time.
    let one = EytzRanges::from_sorted_spans(&[(BASE, BASE + GRANULE)]);
    let mut floor: Vec<f64> = (0..ROUNDS)
        .map(|_| {
            let from = Instant::now();
            for i in 0..100_000u64 {
                let at = black_box(BASE + i * 64);
                black_box(one.overlaps_one(at, at + 4));
            }
            from.elapsed().as_nanos() as f64 / 1e5
        })
        .collect();
    println!("one exported call over one range: {:.2} ns", median(&mut floor));
    println!("ns a question, median of {ROUNDS} rounds; `saves` = us a frame a thread if the walk of memo+Blood were free");
    println!("{:>6} {:>5} {}  saves", "spans", "lines", SIDES.map(|s| format!("{s:>11}")).join(""));
    for n in [64u64, 512, 4096, 16384] {
        let frame = Frame::new(n);
        for cold in [false, true] {
            let mut ns: [Vec<f64>; 6] = Default::default();
            let want = frame.run(0, false).1;
            for round in 0..ROUNDS {
                for k in 0..SIDES.len() {
                    let side = (round + k) % SIDES.len();
                    let (t, hits) = frame.run(side, cold);
                    assert_eq!(hits, want, "{} answers otherwise", SIDES[side]);
                    ns[side].push(t);
                }
            }
            let ns = ns.map(|mut v| median(&mut v));
            let saves = (ns[3] - ns[4]) * frame.asks.len() as f64 / 1000.0;
            let row = ns.map(|t| format!("{t:>11.2}")).join("");
            println!("{n:>6} {:>5} {row}  {saves:.2}", if cold { "cold" } else { "warm" });
        }
        let map = &frame.maps[0];
        println!(
            "       bytes: memo {} a thread, index {} a map (spans {}), sweep {} a thread",
            SLOTS * size_of::<Slot>(),
            map.ready.eytz.allocated_bytes() + map.pending.eytz.allocated_bytes(),
            (map.ready.flat.len() + map.pending.flat.len()) * 16,
            PAGES * (8 + 8 + 8 + 1),
        );
    }
}
