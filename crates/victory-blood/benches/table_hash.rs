//! Head-to-head benchmark: `xxhash_rust::xxh3::xxh3_64` vs Blood AVX2/CLMUL 32-byte-slot hashers.

use std::hint::black_box;
use std::time::Instant;

use victory_blood::table_hash;
use xxhash_rust::xxh3::xxh3_64;

fn make_aligned_table(slots: usize) -> Vec<u8> {
    let mut buf = vec![0u8; slots * 32 + 32];
    let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ (slots as u64);
    for chunk in buf.as_chunks_mut::<8>().0 {
        s = s.wrapping_mul(0xbf58_476d_1ce4_e5b9).wrapping_add(0x94d0_49bb_1331_11eb);
        *chunk = (s ^ (s >> 29)).to_le_bytes();
    }
    buf
}

fn measure(data: &[u8], iters: usize, f: fn(&[u8]) -> u64) -> (f64, f64) {
    // Warm up
    let mut acc = 0u64;
    for _ in 0..1024 {
        acc ^= f(black_box(data));
    }
    black_box(acc);

    let mut best_ns = f64::INFINITY;
    for _ in 0..15 {
        let t0 = Instant::now();
        let mut h = 0u64;
        for _ in 0..iters {
            h ^= f(black_box(data));
        }
        let dt = t0.elapsed().as_nanos() as f64;
        black_box(h);
        let ns = dt / iters as f64;
        if ns < best_ns {
            best_ns = ns;
        }
    }
    let gib_s = (data.len() as f64 / (1024.0 * 1024.0 * 1024.0)) / (best_ns * 1e-9);
    (best_ns, gib_s)
}

fn main() {
    type HashSide = (&'static str, fn(&[u8]) -> u64);
    let fns: [HashSide; 5] = [
        ("xxh3_64", xxh3_64),
        ("blood avx2", table_hash::hash_avx2),
        ("blood avx2_4x", table_hash::hash_avx2_4x),
        ("blood avx2_lite", table_hash::hash_avx2_lite),
        ("blood u64x4", table_hash::hash_u64x4),
    ];

    print!("{:<10}", "slots/B");
    for (name, _) in fns {
        print!(" | {:>16}", name);
    }
    println!();
    println!("{}", "-".repeat(10 + fns.len() * 19));

    for slots in [4usize, 8, 12, 16, 24, 32, 48, 64] {
        let raw = make_aligned_table(slots);
        // Align start to 32 bytes to match D3D12 root-table alignment.
        let addr = raw.as_ptr() as usize;
        let off = (32 - (addr % 32)) % 32;
        let data = &raw[off..off + slots * 32];
        let iters = (400_000 / slots.max(4)).max(20_000);
        print!("{:>2}/{:<5}B", slots, data.len());
        let mut base_ns = 0.0;
        for (idx, (_, f)) in fns.iter().enumerate() {
            let (ns, gib_s) = measure(data, iters, *f);
            if idx == 0 {
                base_ns = ns;
                print!(" | {:>6.2}ns {:>5.1}G", ns, gib_s);
            } else {
                let speed = base_ns / ns;
                print!(" | {:>6.2}ns {:>5.1}G {:>.2}x", ns, gib_s, speed);
            }
        }
        println!();
    }
    println!("(best of 15 batches; ns/call, GiB/s, speedup vs xxh3_64)");
}
