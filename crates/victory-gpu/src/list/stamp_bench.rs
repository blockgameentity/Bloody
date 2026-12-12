//! Timing of one `stamp_slot` on the paths a world frame takes most: a placed
//! texture whose image exists (the cached-slot hit) and a constant view into an
//! imported range. Ignored by default; prints ns per stamp, 1 and 4 threads.
//!
//! `cargo nextest run -p victory-gpu --run-ignored only bench_stamp --no-capture`

use super::*;
use crate::descriptor::View;
use crate::resource::{ResourceDesc, hold_import, retire_imports};

const TEXTURES: usize = 256;
const SLOTS_PER_THREAD: usize = 4096;
const THREADS: usize = 4;
const ROUNDS: usize = 20;

struct Slots(Vec<[u64; 4]>);

impl Slots {
    fn new(n: usize) -> Self {
        Slots(vec![[0u64; 4]; n + 1])
    }
    fn at(&self, i: usize) -> u64 {
        ((self.0.as_ptr() as u64 + 31) & !31) + i as u64 * 32
    }
}

fn time_stamps(slots: &Slots, n: usize, threads: usize) -> f64 {
    let per = n / threads;
    let start = std::time::Instant::now();
    std::thread::scope(|s| {
        for t in 0..threads {
            s.spawn(move || {
                for _ in 0..ROUNDS {
                    for i in t * per..(t + 1) * per {
                        std::hint::black_box(stamp_slot(slots.at(i)));
                    }
                }
            });
        }
    });
    // Wall time per stamp per thread: equal to the 1-thread figure when the
    // threads never wait on each other.
    start.elapsed().as_nanos() as f64 / (ROUNDS * per) as f64
}

#[test]
#[ignore = "timing: prints ns per stamp_slot"]
fn bench_stamp() {
    let _serial = crate::test_serial::lock();
    let desc = ResourceDesc::sampled(28, 64, 64);
    // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
    let res_words: [u32; 14] = unsafe { std::mem::transmute(desc) };
    let tex_mem = vec![0u8; (TEXTURES + 1) << 16];
    let base = (tex_mem.as_ptr() as u64 + 0xffff) & !0xffff;
    hold_import(base, (TEXTURES as u64) << 16, 1, 0xd000_0000_0000);
    for k in 0..TEXTURES as u64 {
        crate::pipeline::vulkan::test_seed_placed_slot(base + (k << 16), &desc, 0, 28, (victory_vulkan::pipeline::SAMPLED_COUNT / 2) + k as u32);
    }
    let n = SLOTS_PER_THREAD * THREADS;
    let tex_slots = Slots::new(n);
    let cbv_slots = Slots::new(n);
    for i in 0..n {
        let addr = base + (((i % TEXTURES) as u64) << 16);
        let mut view_words = [0u32; 16];
        view_words[0] = 28;
        view_words[1] = 4; // TEXTURE2D
        view_words[10] = addr as u32;
        view_words[11] = (addr >> 32) as u32;
        crate::descriptor::test_record(tex_slots.at(i), View::Placed(false, res_words, view_words));
        crate::descriptor::test_record(cbv_slots.at(i), View::Constant(base + (i as u64 % 4096) * 256, 256));
    }
    assert_eq!(stamp_slot(tex_slots.at(0)), Stamp::Done, "the cached-slot hit");
    assert_ne!(unsafe { ((tex_slots.at(0) + 24) as *const u32).read() }, 0, "a texture slot was stamped");
    assert_eq!(stamp_slot(cbv_slots.at(0)), Stamp::Done);
    let tex1 = time_stamps(&tex_slots, n, 1);
    let tex4 = time_stamps(&tex_slots, n, THREADS);
    let cbv1 = time_stamps(&cbv_slots, n, 1);
    let cbv4 = time_stamps(&cbv_slots, n, THREADS);
    println!(
        "stamp_slot ns: placed texture hit {tex1:.0} (1 thread) {tex4:.0} ({THREADS} threads) | constant view, imported {cbv1:.0} / {cbv4:.0}"
    );
    retire_imports(base, base + ((TEXTURES as u64) << 16));
}
