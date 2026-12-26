use std::sync::atomic::AtomicU64;

use super::super::*;
use super::*;

const LO: u64 = 0xf470_0000;
const HI: u64 = 0xf6d0_0000;
const CHUNK: u64 = 0x2_0000;

struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
        (self.0 >> 33) % n
    }
}

/// The title's fills of one thread: pipelines of one to three tables, a few draws each, tables handed out downwards from
/// chunks that all threads share.
struct Title<'a> {
    rng: Rng,
    layouts: &'a [[u16; 8]],
    chunks: &'a AtomicU64,
    cursor: u64,
    room: u64,
    pipeline: usize,
    draws: u64,
    stage: usize,
    /// `false`: every fill has any layout, so nearly every guess is wrong.
    ordered: bool,
}

impl<'a> Title<'a> {
    fn new(seed: u64, layouts: &'a [[u16; 8]], chunks: &'a AtomicU64) -> Self {
        Title { rng: Rng(seed), layouts, chunks, cursor: 0, room: 0, pipeline: 0, draws: 0, stage: 0, ordered: true }
    }

    /// `(layout, table)` of the next fill.
    fn fill(&mut self) -> (u64, u64) {
        // Pipeline p has the layouts 3p .. 3p + 1 + p % 3.
        if self.stage > self.pipeline % 3 {
            self.stage = 0;
            if self.draws == 0 {
                self.draws = 1 + self.rng.next(6);
                self.pipeline = self.rng.next(self.layouts.len() as u64 / 3) as usize;
            }
            self.draws -= 1;
        }
        let layout = &self.layouts[if self.ordered { self.pipeline * 3 + self.stage } else { self.rng.next(self.layouts.len() as u64) as usize }];
        self.stage += 1;
        let size = u64::from(layout[4]) * 32;
        if self.room < size {
            let n = self.chunks.fetch_add(1, Relaxed) % ((HI - LO) / CHUNK);
            (self.cursor, self.room) = (LO + (n + 1) * CHUNK, CHUNK);
        }
        self.cursor -= size;
        self.room -= size;
        (layout.as_ptr() as u64, self.cursor)
    }
}

/// `u16` 4 of each = the slot count at +8.
fn layouts() -> Vec<[u16; 8]> {
    let mut rng = Rng(5);
    (0..120).map(|_| [0, 0, 0, 0, 1 + rng.next(15) as u16, 0, 0, 0]).collect()
}

#[test]
fn a_fill_told_ahead_or_not_is_remembered_the_same() {
    let _serial = crate::test_serial::lock();
    let layouts = layouts();
    let run = |on: bool| {
        live::set(Live::FillAhead, Some(u8::from(on)));
        clear();
        let chunks = AtomicU64::new(0);
        let mut title = Title::new(1, &layouts, &chunks);
        let mut rng = Rng(77);
        let (mut said, mut told) = (Vec::new(), Vec::new());
        for i in 0..60_000 {
            let (layout, table) = title.fill();
            note(0, layout, table);
            told.push(table);
            if i % 3000 == 0 {
                crate::frame::test_advance();
            }
            // Any table of the run, most of them old or evicted, and the one just told.
            let any = told[rng.next(told.len() as u64) as usize];
            said.push((count_at(table), count_at(any), record_at(any).map(|r| r.1), frame_at(any).is_some()));
        }
        live::set(Live::FillAhead, None);
        said
    };
    assert_eq!(run(false), run(true));
    clear();
}

#[test]
fn the_next_table_is_expected_where_the_title_puts_it() {
    let layouts = layouts();
    let chunks = AtomicU64::new(0);
    let mut title = Title::new(3, &layouts, &chunks);
    let (mut hits, mut all) = (0, 0);
    for i in 0..50_000 {
        let (layout, table) = title.fill();
        // SAFETY: a layout of this test.
        let count = u64::from(unsafe { ((layout + 8) as *const u16).read() });
        let (_, hit) = step(layout, table, count);
        if i > 5_000 {
            all += 1;
            hits += u32::from(hit == Some(true));
        }
    }
    println!("expected rightly: {hits} of {all}");
    assert!(hits * 10 > all * 5, "{hits} of {all}");
}

/// ns a fill on five threads whose tables come from shared chunks, with `COLD` KiB of other memory walked between two
/// fills. `cargo nextest run -p victory-gpu --lib --run-ignored only bench_fill_ahead --no-capture`
#[test]
#[ignore = "timing: the table fill hook with the next set fetched ahead and without"]
fn bench_fill_ahead() {
    use std::arch::x86_64::{_mm_lfence, _rdtsc};
    let _serial = crate::test_serial::lock();
    super::super::super::heap_roots::test_range(LO, HI);
    let layouts = layouts();
    // SAFETY: reads the time stamp counter.
    let tsc = || unsafe {
        _mm_lfence();
        let t = _rdtsc();
        _mm_lfence();
        t
    };
    let (t, at) = (std::time::Instant::now(), tsc());
    std::thread::sleep(std::time::Duration::from_millis(50));
    let per_ns = (tsc() - at) as f64 / t.elapsed().as_nanos() as f64;
    let chunks = AtomicU64::new(0);
    let side = |on: bool, cold_kib: usize, ordered: bool| -> f64 {
        live::set(Live::FillAhead, Some(u8::from(on)));
        let gate = std::sync::Barrier::new(5);
        std::thread::scope(|s| {
            let runs: Vec<_> = (0..5u64)
                .map(|t| {
                    let (gate, layouts, chunks) = (&gate, &layouts, &chunks);
                    s.spawn(move || {
                        let mut title = Title { ordered, ..Title::new(t + 1, layouts, chunks) };
                        let cold = vec![1u64; (cold_kib * 128).max(1)];
                        let calls = if cold_kib == 0 { 40_000 } else { 4_000 };
                        let mut at = 0;
                        let mut took = Vec::with_capacity(calls);
                        gate.wait();
                        for _ in 0..calls {
                            // A quarter of it between two fills: the whole is walked every four.
                            let part = cold.len() / 4;
                            std::hint::black_box(cold[at..at + part].iter().step_by(8).sum::<u64>());
                            at = (at + part) % (part * 4).max(1);
                            let (layout, table) = title.fill();
                            let begin = tsc();
                            note(0, layout, table);
                            took.push(tsc() - begin);
                        }
                        took.sort_unstable();
                        let kept = &took[..calls * 98 / 100];
                        kept.iter().sum::<u64>() as f64 / kept.len() as f64
                    })
                })
                .collect();
            runs.into_iter().map(|r| r.join().unwrap()).sum::<f64>() / 5.0 / per_ns
        })
    };
    side(true, 0, true);
    for (cold_kib, ordered) in [(0, true), (256, true), (2048, true), (0, false), (2048, false)] {
        let mut all = [const { Vec::new() }; 2];
        for round in 0..10 {
            for i in 0..2 {
                let on = (i + round) % 2 == 1;
                all[usize::from(on)].push(side(on, cold_kib, ordered));
            }
        }
        let [off, on] = all.map(|mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            (v[v.len() / 2], v[1], v[v.len() - 2])
        });
        println!("fill cold {cold_kib:>4} KiB, {}: ns a fill, median [2nd lowest, 2nd highest]: off {off:.0?} | ahead {on:.0?}", if ordered { "the title's order" } else { "wrong guesses" });
    }
    live::set(Live::FillAhead, None);
    super::super::super::heap_roots::test_range(0, 0);
    let ahead: Vec<_> = NAMES.iter().zip(&COUNTS.0).map(|(n, v)| (*n, v.load(Relaxed))).collect();
    println!("{ahead:?}");
}
