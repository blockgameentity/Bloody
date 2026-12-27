//! Signature scan: `coolfindpattern` (what `victory-remap` runs), the two-anchor walk in safe Rust, the same in Blood.
//! `PROBE_IMAGE=<exe>` scans that file; without it, made-up bytes. Pin it: `taskset -c 4`.
//!
//! `scripts/shell cargo bench -j 2 -p victory-blood --bench probe_reduce`

use std::hint::black_box;
use std::time::Instant;

use coolfindpattern::PatternSearcher;
use victory_blood::probe_reduce::Needle;

fn parse(text: &str) -> Vec<Option<u8>> {
    text.split_whitespace().map(|t| u8::from_str_radix(t, 16).ok()).collect()
}

/// Skewed as code is: zeros, `48`, `8B` and friends are common.
fn made_up(len: usize) -> Vec<u8> {
    let common = [0u8, 0, 0, 0, 0x48, 0x48, 0x8b, 0x0f, 0xff, 0x89, 0xe8, 0x24, 0x4c, 0x01, 0xcc, 0x41];
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            if s >> 40 & 1 == 0 { common[(s >> 20) as usize % 16] } else { (s >> 30) as u8 }
        })
        .collect()
}

fn main() {
    let image = match std::env::var("PROBE_IMAGE") {
        Ok(path) => std::fs::read(&path).expect("PROBE_IMAGE is readable"),
        Err(_) => made_up(128 << 20),
    };
    println!("{} MiB; GiB/s, fastest (median) of the rounds, the three taking turns", image.len() >> 20);
    println!("{:<26}{:>10}{:>18}{:>18}{:>18}{:>9}{:>9}", "signature", "range", "live", "Rust", "Blood", "B/live", "B/Rust");
    // The first is the one of `victory-remap`'s own bench; 48 8B is the commonest start of an instruction.
    let mid = image.len() / 3;
    let taken: String = image[mid..mid + 48].iter().map(|b| format!("{b:02X} ")).collect();
    for (name, text) in [
        ("48 8B 0D ?x4 E8", "48 8B 0D ?? ?? ?? ?? E8"),
        ("prologue", "48 89 5C 24 ?? 48 89 74 24 ?? 57 48 83 EC 20 48 8B F9 E8"),
        ("zeros first", "00 00 00 F3 DE AD BE EF"),
        ("E8 ?x4 84 C0 74", "E8 ?? ?? ?? ?? 84 C0 74 ?? 48 8B"),
        ("48 bytes of the image", taken.as_str()),
    ] {
        let pattern = parse(text);
        let needle = Needle::new(&pattern).expect("not only wildcards");
        for size in [32 << 10, 1 << 20, image.len()] {
            let size = size.min(image.len());
            let from = if size == image.len() { 0 } else { mid };
            let data = &image[from..][..size];
            let turns = ((8usize << 20) / size).max(1);
            let rounds = if size == image.len() { 7 } else { 31 };
            let mut times = [Vec::new(), Vec::new(), Vec::new()];
            let mut counts = [0usize; 3];
            for round in 0..rounds {
                for k in 0..3 {
                    let which = (k + round) % 3;
                    let t = Instant::now();
                    for _ in 0..turns {
                        let data = black_box(data);
                        counts[which] = match which {
                            0 => PatternSearcher::new(data, &pattern).count(),
                            1 => needle.find_all_rust(data).len(),
                            _ => needle.find_all(data).len(),
                        };
                    }
                    times[which].push((size * turns) as f64 / t.elapsed().as_secs_f64() / (1u64 << 30) as f64);
                }
            }
            assert_eq!(counts[1], counts[2]);
            if counts[0] != counts[1] {
                println!("  live finds {} of {}", counts[0], counts[1]);
            }
            let [live, rust, blood] = times.map(|mut t| {
                t.sort_by(f64::total_cmp);
                (t[t.len() - 1], t[t.len() / 2])
            });
            let show = |(best, mid): (f64, f64)| format!("{best:.2} ({mid:.2})");
            println!(
                "{name:<26}{:>6} KiB{:>18}{:>18}{:>18}{:>8.2}x{:>8.2}x",
                size >> 10, show(live), show(rust), show(blood), blood.1 / live.1, blood.1 / rust.1
            );
        }
    }
}
