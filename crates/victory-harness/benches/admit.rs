//! What admitting a run costs, measured: the per-trial setup a search performs
//! before it spawns anything (`budget::admit`).
//!
//! 200 admissions is the metric because that is what a 200-trial search pays
//! before it does any work at all. The VRAM half of the guard is off here: this
//! measurement is CPU-only (the card is the user's desktop and is not asked),
//! so what is timed is the slot counter, the RAM reading and the refusals'
//! formatting -- the part of admission that has no business costing anything.
//!
//! Both readings are cached for a second, so 200 admissions inside that second
//! pay for one `/proc/meminfo`; `available_ram` is timed on its own, uncached,
//! as the number that cache exists to avoid.
//!
//! Run: `cargo bench -p victory-harness -- admit`.

#![allow(dead_code, unused_imports)]

use std::hint::black_box;
use std::time::Instant;

#[path = "../src/budget.rs"]
mod budget;
#[path = "../src/gpu_strikes.rs"]
mod gpu_strikes;
#[path = "../src/vram.rs"]
mod vram;

/// How many admissions one sample performs.
const RUNS: u32 = 200;

fn sample(mut f: impl FnMut()) -> (f64, f64) {
    f();
    let mut samples = [f64::NAN; 11];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..RUNS {
            f();
        }
        *sample = start.elapsed().as_secs_f64() * 1000.0;
    }
    samples.sort_by(f64::total_cmp);
    (samples[samples.len() / 2], samples[samples.len() - 1])
}

fn main() {
    let budget = budget::Budget {
        vram: 0,
        ..budget::Budget::default()
    };
    let bare = budget::Budget {
        vram: 0,
        ram: 0,
        ..budget::Budget::default()
    };
    let (m, hi) = sample(|| {
        let place = budget::admit(black_box(&budget)).expect("room");
        black_box(&place);
    });
    println!("with ram guard x{RUNS}: {m:.3} ms, worst {hi:.3}");
    let (m, hi) = sample(|| {
        let place = budget::admit(black_box(&bare)).expect("room");
        black_box(&place);
    });
    println!("no ram   guard x{RUNS}: {m:.3} ms, worst {hi:.3}");
    let (m, hi) = sample(|| {
        black_box(budget::available_ram());
    });
    println!("available_ram x{RUNS}: {m:.3} ms, worst {hi:.3}");
}
