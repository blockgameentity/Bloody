//! Five job threads scanning world-frame tables inside the heap range with the repeat shape the w132 side 5 counters
//! describe (per table: ~1 whole stamp, ~6.6 memo hits, ~2.8 witness skips of 10.7 slots; `stamp_witness.skip` 3.28M of
//! 12.3M slots = 27 %), witnesses off / per thread / per thread + shared level.
//!
//! The benches before this one drew 80 % of their slots from one hot set of 2,000 records that every thread shared,
//! which gave a 91 % skip rate. A slot here is one of three things:
//! - a *fresh* record (`fresh` per mille): the per-draw constant view, new every time, so a whole stamp;
//! - one of `hot_n` records every thread draws from (`hot` per mille): the view constants, the materials draws share;
//! - one of `rec_n` records of the thread's own that the same scene brings back every frame (the rest): a memo hit on
//!   the thread, a witness only within the frame (a texture record) or beyond it (a constant view).
//! A table is 6..=15 slots (10.5, live 10.7), ~1,200 tables a frame a thread (live ~1,170), written into the heap
//! range and told to the hook as the title's fills are (`VICTORY_TABLE_TRANSIENT` on), `BENCH_COLD_MIB` (default 4)
//! read before every table. `private` gives each thread hot records of its own: what the shared level can only cost.
//!
//! The shape is a model: how often a record repeats across threads live is not known (`stamp_witness.shared_hit` says).
//! The bench proves what each answer costs at a given repeat rate and what the shared level adds where nothing repeats.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_witness_shared --no-capture`

use std::sync::Barrier;
use std::time::{Duration, Instant};

use super::bench::{COLD_MIB, PAGE, Rng, Slots, TEXTURES, TRIM, cool};
use super::super::heap_roots;
use super::super::heap_transient::{self, TEST_ON as TRANSIENT};
use super::super::stamp_witness::{self, TEST_ON as WITNESS, TEST_SHARED, totals};
use super::super::table_cache::stamp_table;
use crate::resource::retire_imports;

const THREADS: usize = 5;
const FRAMES: usize = 8;
/// Frames before this one warm the memos and witnesses; they are not timed.
const TIMED_FROM: usize = 4;
const TABLES: usize = 1_200;

/// Tables a frame a thread (`BENCH_TABLES`: fewer when the cold read per table is large).
fn tables() -> usize {
    std::env::var("BENCH_TABLES").ok().and_then(|v| v.parse().ok()).unwrap_or(TABLES)
}
const SCAN: u64 = 54;
/// Heap layout: each thread's recurring records, then the hot ones (room for 5 private sets), then each thread's fresh ones.
const REC_MAX: u64 = 30_000;
const HOT_AT: u64 = THREADS as u64 * REC_MAX;
const HOT_MAX: u64 = 6_000;
const FRESH_AT: u64 = HOT_AT + THREADS as u64 * HOT_MAX;
const FRESH_PER: u64 = 16_000;
const UNIVERSE: usize = (FRESH_AT + THREADS as u64 * FRESH_PER) as usize;

#[derive(Clone, Copy)]
struct Shape {
    fresh: u64,
    hot: u64,
    hot_n: u64,
    rec_n: u64,
    private: bool,
}

/// ns per slot of one thread (timed frames, slowest 1 % of the tables left out), and its counters.
fn thread_run(n: u64, page: &Slots, heap: &Slots, shape: Shape, seed: u64, sides: (bool, bool), turn: &Barrier) -> (f64, [u64; 8]) {
    super::super::stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
    TRANSIENT.with(|t| t.set(Some(true)));
    WITNESS.with(|t| t.set(Some(sides.0)));
    TEST_SHARED.with(|t| t.set(Some(sides.1)));
    TRIM.with(|t| t.set(true));
    let mut rng = Rng(seed);
    let (mut cursor, mut slots, mut spent, mut fresh) = (0usize, 0u64, Duration::ZERO, 0u64);
    let mut before = totals();
    for frame in 0..FRAMES {
        turn.wait();
        if n == 0 {
            crate::frame::test_advance();
        }
        turn.wait();
        if frame == TIMED_FROM {
            before = totals();
        }
        // The same scene again: the recurring draws replay the same sequence every frame.
        let mut scene = Rng(0x5eed ^ (n << 8));
        let mut each = Vec::with_capacity(tables());
        for _ in 0..tables() {
            cool();
            let len = 6 + scene.below(10) as usize;
            if cursor + len + SCAN as usize >= PAGE {
                cursor = 0;
            }
            let table = page.at(cursor);
            for k in 0..len {
                let r = scene.below(1000);
                let from = if r < shape.fresh {
                    fresh += 1;
                    FRESH_AT + n * FRESH_PER + fresh % FRESH_PER
                } else if r < shape.fresh + shape.hot {
                    HOT_AT + if shape.private { n * HOT_MAX } else { 0 } + rng.below(shape.hot_n)
                } else {
                    n * REC_MAX + scene.below(shape.rec_n)
                };
                // SAFETY: two 32-byte slots of the bench's own buffers.
                unsafe { std::ptr::copy_nonoverlapping(heap.at(from as usize) as *const u8, page.at(cursor + k) as *mut u8, 32) };
            }
            cursor += len;
            let t = Instant::now();
            super::super::table_fill::note_count(table, len as u64);
            let scanned = std::hint::black_box(stamp_table(table, SCAN));
            let took = t.elapsed();
            each.push(took);
            slots += u64::from(frame >= TIMED_FROM) * scanned.len;
        }
        if frame >= TIMED_FROM {
            each.sort_unstable();
            spent += each[..each.len() - each.len() / 100].iter().sum::<Duration>();
        }
    }
    let after = totals();
    let mut d = [0; 8];
    for i in 0..8 {
        d[i] = after[i] - before[i];
    }
    (spent.as_secs_f64() * 1e9 / slots as f64, d)
}

/// Mean ns per slot over the threads, and the counters summed over them.
fn run(pages: &[Slots], heap: &Slots, shape: Shape, sides: (bool, bool)) -> (f64, [u64; 8]) {
    heap_transient::reset();
    stamp_witness::clear();
    let turn = Barrier::new(THREADS);
    let out: Vec<(f64, [u64; 8])> = std::thread::scope(|s| {
        let hs: Vec<_> = pages
            .iter()
            .enumerate()
            .map(|(n, page)| {
                let turn = &turn;
                s.spawn(move || thread_run(n as u64, page, heap, shape, 0x9e37_79b9 ^ (n as u64 * 0x1234_5679 + 1), sides, turn))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let ns = out.iter().map(|o| o.0).sum::<f64>() / THREADS as f64;
    let mut sum = [0u64; 8];
    for o in &out {
        for i in 0..8 {
            sum[i] += o.1[i];
        }
    }
    (ns, sum)
}

/// Record `i`: 70 % constant views of an address of their own, 30 % views of one of the textures with a word of their own
/// (the older benches' views repeat: 512 textures, 262k addresses, so a "unique" draw was often a copy).
fn unique_view(i: u64, rng: &mut Rng, cb: u64, tex: u64, res_words: [u32; 14]) -> crate::descriptor::View {
    use crate::descriptor::View;
    if rng.below(10) < 7 {
        View::Constant(cb + i * 64, 64)
    } else {
        let addr = tex + (rng.below(TEXTURES) << 16);
        let mut view_words = [0u32; 16];
        (view_words[0], view_words[1]) = (28, 4);
        (view_words[10], view_words[11]) = (addr as u32, (addr >> 32) as u32);
        view_words[12] = i as u32 + 1;
        View::Placed(false, res_words, view_words)
    }
}

/// A heap of `UNIVERSE` constant and texture views, stamped as the heap scan leaves them (the memo is not filled).
fn universe(cb: u64, tex: u64) -> Slots {
    crate::resource::hold_import(cb, 64 << 20, 11, 0xd800_0000_0000);
    crate::resource::hold_import(tex, TEXTURES << 16, 12, 0xd900_0000_0000);
    let desc = crate::resource::ResourceDesc::sampled(28, 512, 512);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
    for k in 0..TEXTURES {
        let slot_no = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + k as u32;
        crate::pipeline::vulkan::test_seed_placed_slot(tex + (k << 16), &desc, 0, 28, slot_no);
    }
    let heap = Slots::new(UNIVERSE);
    let mut rng = Rng(0x1234_5678);
    for i in 0..UNIVERSE {
        crate::descriptor::test_record(heap.at(i), unique_view(i as u64, &mut rng, cb, tex, res_words));
    }
    super::super::stamp_memo::TEST_ON.with(|t| t.set(Some(false)));
    for i in 0..UNIVERSE {
        super::super::stamp::stamp_slot(heap.at(i));
    }
    heap
}

#[test]
#[ignore = "timing: five threads, live-shaped repeats, witnesses off / per thread / per thread + shared"]
fn bench_witness_shared() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let heap = universe(cb, tex);
    let pages: Vec<Slots> = (0..THREADS as u64).map(|t| Slots::low(PAGE + 1, 0x7a_0000_0000 + t * 0x40_0000)).collect();
    heap_roots::test_range(0x7a_0000_0000, 0x7a_0000_0000 + THREADS as u64 * 0x40_0000);
    let cold = std::env::var("BENCH_COLD_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(4usize);
    COLD_MIB.with(|c| c.set(cold));
    let shapes = [
        Shape { fresh: 90, hot: 150, hot_n: 1500, rec_n: 14_000, private: false },
        Shape { fresh: 90, hot: 150, hot_n: 1500, rec_n: 14_000, private: true },
        Shape { fresh: 90, hot: 250, hot_n: 3000, rec_n: 14_000, private: false },
        Shape { fresh: 90, hot: 400, hot_n: 1500, rec_n: 8_000, private: false },
        Shape { fresh: 90, hot: 600, hot_n: 1000, rec_n: 8_000, private: false },
        Shape { fresh: 90, hot: 100, hot_n: 1500, rec_n: 30_000, private: false },
    ];
    let only = std::env::var("BENCH_SHAPES").ok().and_then(|v| v.parse().ok()).unwrap_or(shapes.len());
    for shape in shapes.into_iter().take(only) {
        let sides = [(false, false), (true, false), (true, true)];
        let mut best = [f64::MAX; 3];
        let mut counts = [[0u64; 8]; 3];
        for _ in 0..5 {
            for (n, &side) in sides.iter().enumerate() {
                let (ns, c) = run(&pages, &heap, shape, side);
                if ns < best[n] {
                    best[n] = ns;
                    counts[n] = c;
                }
            }
        }
        let total = |c: &[u64; 8]| (c[0] + c[1]).max(1) as f64;
        println!(
            "cold {cold} MiB, fresh {}% hot {}% of {} records{} recurring {}: off {:>5.0} ns/slot | per thread {:>5.0} (skip {:.0}%) | + shared {:>5.0} (skip {:.0}%, shared hits {:.0}% of them) | x{:.2} vs per thread, x{:.2} vs off",
            shape.fresh / 10,
            shape.hot / 10,
            shape.hot_n,
            if shape.private { " (private)" } else { " (shared)" },
            shape.rec_n,
            best[0],
            best[1],
            counts[1][0] as f64 * 100.0 / total(&counts[1]),
            best[2],
            counts[2][0] as f64 * 100.0 / total(&counts[2]),
            counts[2][4] as f64 * 100.0 / counts[2][0].max(1) as f64,
            best[1] / best[2],
            best[0] / best[2],
        );
    }
    COLD_MIB.with(|c| c.set(0));
    heap_roots::test_range(0, 0);
    heap_transient::reset();
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (super::bench::TEXTURES << 16));
}
