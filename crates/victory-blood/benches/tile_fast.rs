//! `Layout::tile` (what runs today) against Blood's `tile_fast`, one thread, taking turns, on the
//! ten textures of `blood/README.md`. Then `Layout::detile` as a title thread calls it (it splits
//! large copies over rayon) against the single-threaded `detile_fast`: what `xg.rs` chooses between.
use std::time::{Duration, Instant};
use victory_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

const ROUNDS: usize = 400;
const CASES: [(&str, u32, u32, u32, Swizzle, bool); 10] = [
    ("bc7_2048_64kb_d", 2048, 16, 4, Swizzle::SW_64KB_D, false),
    ("bc1_1024_64kb_s", 1024, 8, 4, Swizzle::SW_64KB_S, false),
    ("rgba8_1024_4kb_s", 1024, 4, 1, Swizzle::SW_4KB_S, false),
    ("rgba8_128_64kb_d", 128, 4, 1, Swizzle::SW_64KB_D, false),
    ("bc7_2048_64kb_d_x", 2048, 16, 4, Swizzle::SW_64KB_D_X, true),
    ("bc7_2048_64kb_s_x", 2048, 16, 4, Swizzle::SW_64KB_S_X, true),
    ("bc7_2048_64kb_r_x", 2048, 16, 4, Swizzle::SW_64KB_R_X, true),
    ("bc1_2048_4kb_s_x", 2048, 8, 4, Swizzle::SW_4KB_S_X, true),
    ("rgba8_1024_64kb_r_x", 1024, 4, 1, Swizzle::SW_64KB_R_X, true),
    ("rgba16f_512_64kb_s_x", 512, 8, 1, Swizzle::SW_64KB_S_X, true),
];

fn main() {
    let detile = std::env::var_os("BENCH_DETILE").is_some();
    let what = if detile { "detile, Rust may split over threads" } else { "tile" };
    println!("{what}: GiB/s, fastest / median of {ROUNDS} turns");
    println!("{:<24}{:>16}{:>16}{:>18}", "", "rust now", "blood fast", "fastest / median");
    for case in CASES {
        run(case, detile);
    }
}

fn run((name, side, element_bytes, block, swizzle, xor): (&str, u32, u32, u32, Swizzle, bool), detile: bool) {
    let mips = side.ilog2() + 1;
    let desc = Desc { dimension: Dimension::Tex2d, width: side, height: side, depth: 1, mips, element_bytes, block, samples: 1, swizzle };
    let mut layout = Layout::new(&desc).unwrap();
    if xor {
        layout.configure_xor(PipeConfig::Pipes32Packers8);
    }
    let pitch = layout.mips[0].width as usize * element_bytes as usize;
    let mut linear: Vec<u8> = (0..pitch * layout.mips[0].height as usize).map(|i| (i ^ (i >> 9)) as u8).collect();
    let mut tiled = vec![1u8; layout.size as usize];
    let mut times = [const { Vec::<Duration>::new() }; 2];
    for round in 0..ROUNDS {
        for turn in 0..2 {
            let which = (round + turn) % 2;
            let start = Instant::now();
            let ok = match (detile, which) {
                (false, 0) => layout.tile(&mut tiled, 0, 0, &linear, pitch, 0).is_ok(),
                (false, _) => victory_blood::tile_fast(&layout, &mut tiled, 0, 0, &linear, pitch, 0),
                (true, 0) => layout.detile(&tiled, 0, 0, &mut linear, pitch, 0).is_ok(),
                (true, _) => victory_blood::detile_fast(&layout, &tiled, 0, 0, &mut linear, pitch, 0),
            };
            times[which].push(start.elapsed());
            assert!(ok, "{name}");
            std::hint::black_box((&linear, &tiled));
        }
    }
    let rates = times.each_mut().map(|t| {
        t.sort_unstable();
        [t[0], t[ROUNDS / 2]].map(|d| linear.len() as f64 / d.as_secs_f64() / (1u64 << 30) as f64)
    });
    let [r, b] = rates;
    let show = |r: [f64; 2]| format!("{:.1} / {:.1}", r[0], r[1]);
    println!("{name:<24}{:>16}{:>16}{:>18}", show(r), show(b), format!("x{:.2} / x{:.2}", b[0] / r[0], b[1] / r[1]));
}
