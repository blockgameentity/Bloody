//! Several recording threads stamping root tables at once, beside a writer that creates descriptors and
//! marks dirty keys: what the shared lines and locks on the memoised path cost per slot.
//!
//! b15 (2026-12-13): five job threads spent 24 s each in `table_stamp` over ~215k tables while the
//! nested `stamp` timer held 6 s; ~60M memoised slots (1.5 us each) answered through `is_dirty`'s one
//! mutex. `bench_table_frames` (one thread, no writer) says 2 us per table.
//!
//! `cargo nextest run -p victory-gpu --release --run-ignored only bench_table_threads --no-capture`

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::bench::{HEAP, PAGE, Rng, Slots, TEXTURES, frames};
use crate::descriptor::View;
use crate::resource::{ResourceDesc, hold_import, retire_imports};

pub(super) fn heap_view(rng: &mut Rng, cb_base: u64, tex_base: u64, res_words: [u32; 14]) -> View {
    if rng.below(10) < 7 {
        View::Constant(cb_base + rng.below(256 * 1024) * 256, 256)
    } else {
        let addr = tex_base + (rng.below(TEXTURES) << 16);
        let mut view_words = [0u32; 16];
        (view_words[0], view_words[1]) = (28, 4);
        (view_words[10], view_words[11]) = (addr as u32, (addr >> 32) as u32);
        View::Placed(false, res_words, view_words)
    }
}

/// The world of `bench_table_frames`: a stamped heap of constant and texture views.
pub(super) fn world(cb_base: u64, tex_base: u64) -> (Slots, [u32; 14]) {
    hold_import(cb_base, 64 << 20, 11, 0xd800_0000_0000);
    hold_import(tex_base, TEXTURES << 16, 12, 0xd900_0000_0000);
    let desc = ResourceDesc::sampled(28, 512, 512);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
    for k in 0..TEXTURES {
        let slot_no = victory_vulkan::pipeline::SAMPLED_COUNT / 2 + k as u32;
        crate::pipeline::vulkan::test_seed_placed_slot(tex_base + (k << 16), &desc, 0, 28, slot_no);
    }
    let heap = Slots::new(HEAP);
    let mut rng = Rng(0x1234_5678);
    for i in 0..HEAP {
        crate::descriptor::test_record(heap.at(i), heap_view(&mut rng, cb_base, tex_base, res_words));
    }
    super::super::stamp_memo::TEST_ON.with(|t| t.set(Some(false)));
    for i in 0..HEAP {
        super::super::stamp::stamp_slot(heap.at(i));
    }
    (heap, res_words)
}

/// `threads` recording threads stamping tables at once, with a writer thread that creates descriptors
/// and marks dirty keys like the title does; `marked` keys are live in the dirty map (b15: up to ~40k).
/// The mean ns per slot over the threads.
fn run(heap: &Slots, pages: &[Slots], res_words: [u32; 14], bases: (u64, u64), threads: usize, marked: usize, mode: u8, writer: bool) -> f64 {
    let keys: Vec<usize> = (0..marked).map(|i| 0x5000_0000_0000 + i * 0x1000).collect();
    crate::target::dirty_bench::mark(&keys);
    crate::target::dirty_bench::mode(mode);
    let stop = AtomicBool::new(false);
    let per_thread: Vec<f64> = std::thread::scope(|s| {
        let w = writer.then(|| {
            s.spawn(|| {
                let mut rng = Rng(0xabcdef);
                let mut n = 0u64;
                while !stop.load(Relaxed) {
                    let i = rng.below(HEAP as u64) as usize;
                    crate::descriptor::test_record(heap.at(i), heap_view(&mut rng, bases.0, bases.1, res_words));
                    n += 1;
                    if n.is_multiple_of(20) {
                        let k = 0x6000_0000_0000 + (rng.below(1 << 20) as usize) * 0x1000;
                        crate::target::dirty_bench::mark(&[k]);
                        crate::target::dirty_bench::forget(&[k]);
                    }
                    std::thread::sleep(std::time::Duration::from_micros(30));
                }
            })
        });
        let workers: Vec<_> = (0..threads)
            .map(|t| {
                let page = &pages[t];
                s.spawn(move || {
                    let (ms, calls) = frames(true, false, heap, page);
                    ms * 1e6 / calls as f64
                })
            })
            .collect();
        let out = workers.into_iter().map(|h| h.join().unwrap()).collect();
        stop.store(true, Relaxed);
        if let Some(w) = w {
            w.join().unwrap();
        }
        out
    });
    crate::target::dirty_bench::forget(&keys);
    crate::target::dirty_bench::mode(0);
    per_thread.iter().sum::<f64>() / per_thread.len() as f64
}

#[test]
#[ignore = "timing: ns per memoised slot with 1 and 5 stamping threads, a writer thread, and the dirty map's modes"]
fn bench_table_threads() {
    let _serial = crate::test_serial::lock();
    let (cb, tex) = (0x6600_0000_0000u64, 0x72_0000_0000u64);
    let (heap, res_words) = world(cb, tex);
    let pages: Vec<Slots> = (0..5).map(|t| Slots::low(PAGE + 1, 0x7a_0000_0000 + t * 0x40_0000)).collect();
    let modes = [(1u8, "mutex only"), (3, "2^16 filter (f01dc2c4)"), (2, "2^20 bitmap")];
    for (threads, marked, writer) in [(1usize, 0usize, false), (5, 0, false), (5, 40_000, false), (5, 40_000, true), (1, 40_000, true)] {
        for (mode, name) in modes {
            let ns = run(&heap, &pages, res_words, (cb, tex), threads, marked, mode, writer);
            println!("threads {threads} marked {marked:>6} writer {writer:<5} {name:<24} {ns:>7.0} ns/slot");
        }
    }
    retire_imports(cb, cb + (64 << 20));
    retire_imports(tex, tex + (TEXTURES << 16));
}
