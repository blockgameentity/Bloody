//! The same detile in Rust and in Blood, one thread each, on the texture mix
//! of `victory-formats/benches/detile.rs`. They take turns, so a busy
//! machine slows them alike; compare the fastest and the 25th percentile.
use std::time::{Duration, Instant};
use victory_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

const NAMES: [&str; 5] = ["rust now", "rust tuned", "rust raw", "blood raw", "blood fast"];
const ROUNDS: usize = 300;

fn main() {
    // `Layout::detile` stays on one thread when it is called from a rayon worker.
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(all);
}

fn all() {
    println!("GiB/s, fastest / 25th percentile of {ROUNDS} turns");
    print!("{:<24}", "");
    NAMES.iter().for_each(|n| print!("{n:>16}"));
    println!();
    case("bc7_2048_64kb_d", 2048, 16, 4, Swizzle::SW_64KB_D, false);
    case("bc7_4096_64kb_d", 4096, 16, 4, Swizzle::SW_64KB_D, false);
    case("bc7_512_64kb_d", 512, 16, 4, Swizzle::SW_64KB_D, false);
    case("bc1_1024_64kb_s", 1024, 8, 4, Swizzle::SW_64KB_S, false);
    case("bc1_2048_64kb_d", 2048, 8, 4, Swizzle::SW_64KB_D, false);
    case("bc3_2048_64kb_d", 2048, 16, 4, Swizzle::SW_64KB_D, false);
    case("bc4_1024_64kb_d", 1024, 8, 4, Swizzle::SW_64KB_D, false);
    case("bc5_2048_64kb_s", 2048, 16, 4, Swizzle::SW_64KB_S, false);
    case("rgba8_256_64kb_d", 256, 4, 1, Swizzle::SW_64KB_D, false);
    case("rgba8_1024_4kb_s", 1024, 4, 1, Swizzle::SW_4KB_S, false);
    case("rgba8_2048_64kb_s", 2048, 4, 1, Swizzle::SW_64KB_S, false);
    case("rgba8_128_64kb_d", 128, 4, 1, Swizzle::SW_64KB_D, false);
    case("bc7_2048_64kb_d_x", 2048, 16, 4, Swizzle::SW_64KB_D_X, true);
    case("bc7_2048_64kb_s_x", 2048, 16, 4, Swizzle::SW_64KB_S_X, true);
    case("bc7_2048_64kb_r_x", 2048, 16, 4, Swizzle::SW_64KB_R_X, true);
    case("bc1_2048_4kb_s_x", 2048, 8, 4, Swizzle::SW_4KB_S_X, true);
    case("rgba8_1024_64kb_r_x", 1024, 4, 1, Swizzle::SW_64KB_R_X, true);
    case("rgba16f_512_64kb_s_x", 512, 8, 1, Swizzle::SW_64KB_S_X, true);
}

fn case(name: &str, side: u32, element_bytes: u32, block: u32, swizzle: Swizzle, xor: bool) {
    let desc = Desc {
        dimension: Dimension::Tex2d,
        width: side,
        height: side,
        depth: 1,
        mips: side.ilog2() + 1,
        element_bytes,
        block,
        samples: 1,
        swizzle,
    };
    let mut layout = Layout::new(&desc).unwrap();
    if xor {
        layout.configure_xor(PipeConfig::Pipes32Packers8);
    }
    let tiled: Vec<u8> = (0..layout.size as usize).map(|i| (i ^ (i >> 9)) as u8).collect();
    let pitch = layout.mips[0].width as usize * element_bytes as usize;
    let mut out = vec![0u8; pitch * layout.mips[0].height as usize];
    let mut times: [Vec<Duration>; 5] = [const { Vec::new() }; 5];
    for round in 0..ROUNDS {
        for turn in 0..5 {
            let which = (round + turn) % 5;
            let start = Instant::now();
            let ok = match which {
                0 => layout.detile(&tiled, 0, 0, &mut out, pitch, 0).is_ok(),
                1 => victory_blood::tuned::detile(&layout, &tiled, 0, 0, &mut out, pitch, 0),
                2 => victory_blood::raw::detile(&layout, &tiled, 0, 0, &mut out, pitch, 0),
                3 => victory_blood::detile_raw(&layout, &tiled, 0, 0, &mut out, pitch, 0),
                _ => victory_blood::detile_fast(&layout, &tiled, 0, 0, &mut out, pitch, 0),
            };
            let took = start.elapsed();
            assert!(ok, "{name}: {}", NAMES[which]);
            std::hint::black_box(&out);
            times[which].push(took);
        }
    }
    print!("{name:<24}");
    for t in &mut times {
        t.sort_unstable();
        let rate = |d: Duration| out.len() as f64 / d.as_secs_f64() / (1u64 << 30) as f64;
        print!("{:>16}", format!("{:.1} / {:.1}", rate(t[0]), rate(t[ROUNDS / 4])));
    }
    println!();
}
