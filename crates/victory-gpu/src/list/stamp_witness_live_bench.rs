//! The w199 live shape of a job thread's table scans, to read what the witness changes of 2026-12-20 are worth
//! (`docs/status/witness-hit-rate-2026-12-20.md`): five threads, ~1,100 tables a frame a thread, 10.5 slots a table, four classes
//! of slot visit in the proportions the w199 counters give (30.0M slot visits of 2.95M tables):
//!
//! | class | w199 share | here |
//! |---|---|---|
//! | run-stamped views (`cbv_fast.run_hit` 4.06M + `placed_run_hit` 6.88M; no memo entry, no witness) | 35 % | unique constant views, a ring of 16k addresses a thread, `Mode::Front` |
//! | indexed heap slots (`stamp_witness.indexed` 16.4M / 2 = 8.19M) | 27 % | tables of 10 slots at fixed addresses in the heap range that no fill marks, `BENCH_POOL` of them (the same slots again) |
//! | recorded witnesses (`record` 3.14M: first sight of a record on a thread) + skips (8.18M) | 10 % + 27 % | placed textures, the scene replays the same sequence every frame, 30 % from a set all threads share |
//!
//! A table is persistent (27 % of the tables: 10 indexed slots) or transient (the rest: 48 % run-stamped slots, the others
//! recurring records), told to the fill hook as the title's fills are. What the counters cannot say is how often a persistent
//! slot is visited again, so the pool is a parameter (`BENCH_POOL`, tables of 10: 40 = 400 slots, 400, 4000, 8000 = the 80k
//! distinct slots `stamp_index.slots` holds): the worst case for an address-keyed witness is a pool far larger than the
//! per-thread table (16k entries), where nothing is ever visited twice and the witness only costs its record.
//! The recurring records are placed textures (non-volatile, so the frame rule applies and `touch` is answered `true`:
//! `TEST_TOUCH`; the record kinds that never have a frame rule are not modelled: the refresh is worth most here).
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_witness_live --no-capture`
//! (`BENCH_COLD_MIB` 0/4/48, `BENCH_TABLES` tables a frame a thread, `BENCH_POOL` persistent tables, `BENCH_REPS` alternations).

use std::sync::Barrier;
use std::time::{Duration, Instant};

use super::bench::{COLD_MIB, Rng, Slots, TEXTURES, TRIM, cool};
use super::super::heap_roots;
use super::super::heap_transient::{self, TEST_ON as TRANSIENT};
use super::super::stamp_cbv::{self, Mode};
use super::super::stamp_witness::{self, COUNTERS, TEST_INDEXED, TEST_ON as WITNESS, TEST_WITNESS_REFRESH, local_all};
use super::super::table_cache::stamp_table;
use crate::resource::retire_imports;

const THREADS: usize = 5;
const FRAMES: usize = 8;
const TIMED_FROM: usize = 4;

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Universe layout: run-stamped constants, then recurring textures (own sets, then a hot set), then persistent slots.
const RUN_PER: u64 = 16_000;
const REC_PER: u64 = 2_000;
const HOT_N: u64 = 600;
const POOL_MAX: usize = 8_000;
const PERS_LEN: usize = 10;
const RUN_AT: u64 = 0;
const REC_AT: u64 = RUN_AT + THREADS as u64 * RUN_PER;
const HOT_AT: u64 = REC_AT + THREADS as u64 * REC_PER;
const PERS_AT: u64 = HOT_AT + HOT_N;
const UNIVERSE: usize = (PERS_AT + (POOL_MAX * PERS_LEN) as u64) as usize;

#[derive(Clone, Copy)]
struct Side {
    witness: bool,
    indexed: bool,
    refresh: bool,
}

/// The heap of views, stamped as the heap scan leaves them (the memo is not filled).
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
    for i in 0..UNIVERSE as u64 {
        let texture = (REC_AT..PERS_AT).contains(&i) || (i >= PERS_AT && rng.below(10) < 7);
        let view = if texture {
            let addr = tex + (rng.below(TEXTURES) << 16);
            let mut view_words = [0u32; 16];
            (view_words[0], view_words[1]) = (28, 4);
            (view_words[10], view_words[11]) = (addr as u32, (addr >> 32) as u32);
            view_words[12] = i as u32 + 1;
            crate::descriptor::View::Placed(false, res_words, view_words)
        } else {
            crate::descriptor::View::Constant(cb + i * 64, 64)
        };
        crate::descriptor::test_record(heap.at(i as usize), view);
    }
    super::super::stamp_memo::TEST_ON.with(|t| t.set(Some(false)));
    for i in 0..UNIVERSE {
        super::super::stamp::stamp_slot(heap.at(i));
    }
    heap
}

/// ns per slot of one thread by class (persistent, transient), and the slot visits of each.
struct Out {
    ns: [f64; 2],
    slots: [u64; 2],
}

#[allow(clippy::too_many_arguments)]
fn thread_run(n: u64, page: &Slots, pers: &Slots, heap: &Slots, side: Side, pool: usize, tables: usize, turn: &Barrier) -> Out {
    super::super::stamp_memo::TEST_ON.with(|t| t.set(Some(true)));
    super::super::stamp_memo::TEST_TOUCH.with(|t| t.set(Some(true)));
    TRANSIENT.with(|t| t.set(Some(true)));
    WITNESS.with(|t| t.set(Some(side.witness)));
    TEST_INDEXED.with(|t| t.set(Some(side.indexed)));
    TEST_WITNESS_REFRESH.with(|t| t.set(Some(side.refresh)));
    stamp_cbv::TEST_MODE.with(|t| t.set(Some(Mode::Front)));
    stamp_cbv::TEST_PLACED.with(|t| t.set(Some(Mode::Front)));
    super::super::stamp_witness::TEST_SHARED.with(|t| t.set(Some(false)));
    TRIM.with(|t| t.set(true));
    let mut rng = Rng(0x9e37_79b9 ^ (n * 0x1234_5679 + 1));
    let (mut cursor, mut fresh) = (0usize, 0u64);
    let mut spent = [Duration::ZERO; 2];
    let mut slots = [0u64; 2];
    for frame in 0..FRAMES {
        turn.wait();
        if n == 0 {
            crate::frame::test_advance();
        }
        turn.wait();
        // The same scene again each frame: the recurring draws replay one sequence.
        let mut scene = Rng(0x5eed ^ (n << 8));
        let mut each: Vec<(Duration, usize, u64)> = Vec::with_capacity(tables);
        for _ in 0..tables {
            cool();
            let len = 6 + scene.below(10) as usize;
            let persistent = scene.below(100) < 27;
            let (table, class) = if persistent {
                let p = scene.below(pool as u64) as usize;
                (pers.at(p * PERS_LEN), 0)
            } else {
                if cursor + len + 64 >= 60_000 {
                    cursor = 0;
                }
                let table = page.at(cursor);
                for k in 0..len {
                    let r = scene.below(1000);
                    let from = if r < 480 {
                        fresh += 1;
                        RUN_AT + n * RUN_PER + fresh % RUN_PER
                    } else if r < 480 + 156 {
                        HOT_AT + rng.below(HOT_N)
                    } else {
                        REC_AT + n * REC_PER + scene.below(1_200)
                    };
                    // SAFETY: two 32-byte slots of the bench's own buffers.
                    unsafe { std::ptr::copy_nonoverlapping(heap.at(from as usize) as *const u8, page.at(cursor + k) as *mut u8, 32) };
                }
                cursor += len;
                (table, 1)
            };
            let len = if persistent { PERS_LEN } else { len };
            let t = Instant::now();
            if !persistent {
                super::super::table_fill::note_count(table, len as u64);
            }
            let scanned = std::hint::black_box(stamp_table(table, len as u64));
            each.push((t.elapsed(), class, scanned.len));
        }
        if frame >= TIMED_FROM {
            each.sort_unstable_by_key(|e| e.0);
            let keep = each.len() - each.len() / 100;
            for &(d, class, len) in &each[..keep] {
                spent[class] += d;
                slots[class] += len;
            }
        }
    }
    Out { ns: [0, 1].map(|c| spent[c].as_secs_f64() * 1e9 / slots[c].max(1) as f64), slots }
}

/// One run of a side: mean ns per slot of the persistent and transient tables over the threads, of all slots, and the counters.
fn run(pages: &[Slots], pers: &Slots, heap: &Slots, side: Side, pool: usize, tables: usize) -> ([f64; 3], [u64; COUNTERS]) {
    heap_transient::reset();
    stamp_witness::clear();
    let turn = Barrier::new(THREADS);
    let outs: Vec<(Out, [u64; COUNTERS], [u64; COUNTERS])> = std::thread::scope(|s| {
        let hs: Vec<_> = pages
            .iter()
            .enumerate()
            .map(|(n, page)| {
                let turn = &turn;
                s.spawn(move || {
                    let o = thread_run(n as u64, page, pers, heap, side, pool, tables, turn);
                    (o, [0; COUNTERS], local_all())
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut counts = [0u64; COUNTERS];
    for (_, b, a) in &outs {
        for i in 0..counts.len() {
            counts[i] += a[i] - b[i];
        }
    }
    let mean = |f: &dyn Fn(&Out) -> f64| outs.iter().map(|o| f(&o.0)).sum::<f64>() / THREADS as f64;
    let all = |o: &Out| (o.ns[0] * o.slots[0] as f64 + o.ns[1] * o.slots[1] as f64) / (o.slots[0] + o.slots[1]).max(1) as f64;
    ([mean(&|o| o.ns[0]), mean(&|o| o.ns[1]), mean(&all)], counts)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
#[ignore = "timing: five threads, the w199 live shape, witness changes off / on"]
fn bench_witness_live() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let heap = universe(cb, tex);
    let pages: Vec<Slots> = (0..THREADS as u64).map(|t| Slots::low(65_536, 0x7a_0000_0000 + t * 0x40_0000)).collect();
    let pers = Slots::low(POOL_MAX * PERS_LEN + 1, 0x7a_0000_0000 + THREADS as u64 * 0x40_0000);
    heap_roots::test_range(0x7a_0000_0000, 0x7a_0000_0000 + THREADS as u64 * 0x40_0000 + 0x200_0000);
    for t in 0..POOL_MAX * PERS_LEN {
        // SAFETY: two 32-byte slots of the bench's own buffers.
        unsafe { std::ptr::copy_nonoverlapping(heap.at(PERS_AT as usize + t) as *const u8, pers.at(t) as *mut u8, 32) };
    }
    let cold = env("BENCH_COLD_MIB", 4);
    COLD_MIB.with(|c| c.set(cold));
    let tables = env("BENCH_TABLES", 1_100);
    let reps = env("BENCH_REPS", 6);
    let pools: Vec<usize> = std::env::var("BENCH_POOL").ok().map_or(vec![40, 400, 4000, 8000], |v| v.split(',').filter_map(|p| p.parse().ok()).collect());
    let sides = [
        ("witness off", Side { witness: false, indexed: false, refresh: false }),
        ("old (w199)", Side { witness: true, indexed: false, refresh: false }),
        ("+refresh", Side { witness: true, indexed: false, refresh: true }),
        ("+indexed", Side { witness: true, indexed: true, refresh: false }),
        ("new", Side { witness: true, indexed: true, refresh: true }),
    ];
    for pool in pools {
        let mut ns: Vec<Vec<[f64; 3]>> = vec![Vec::new(); sides.len()];
        let mut last = vec![[0u64; COUNTERS]; sides.len()];
        for _ in 0..reps {
            for (i, (_, side)) in sides.iter().enumerate() {
                let (t, c) = run(&pages, &pers, &heap, *side, pool, tables);
                ns[i].push(t);
                last[i] = c;
            }
        }
        println!("cold {cold} MiB, {tables} tables, persistent pool {pool} tables ({} slots), {reps} alternations (median | best of ns/slot: persistent, transient, all)", pool * PERS_LEN);
        for (i, (name, _)) in sides.iter().enumerate() {
            let col = |k: usize| {
                let mut v: Vec<f64> = ns[i].iter().map(|t| t[k]).collect();
                (median(&mut v), v.iter().copied().fold(f64::MAX, f64::min))
            };
            let (p, t, a) = (col(0), col(1), col(2));
            let c = &last[i];
            let visits = (c[0] + c[1] + c[7]).max(1) as f64;
            println!(
                "  {name:<12} persistent {:>5.0}|{:>5.0}  transient {:>5.0}|{:>5.0}  all {:>5.0}|{:>5.0} | skip {:>4.1}% (addr {:>4.1}%, refreshed {:>4.1}%) miss {:>4.1}% [absent {} full {} frame {} world {} holds {}] refused {} [nomemo {}/{}/{} stale {} cas {}] indexed-refused {}",
                p.0, p.1, t.0, t.1, a.0, a.1,
                c[0] as f64 * 100.0 / visits,
                c[18] as f64 * 100.0 / visits,
                c[20] as f64 * 100.0 / visits,
                c[1] as f64 * 100.0 / visits,
                c[8], c[9], c[10], c[11], c[12],
                c[3], c[13], c[14], c[15], c[16], c[17],
                c[7]
            );
        }
    }
    COLD_MIB.with(|c| c.set(0));
    heap_roots::test_range(0, 0);
    heap_transient::reset();
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (TEXTURES << 16));
}
