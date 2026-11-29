use std::hint::black_box;
use std::time::Instant;

fn per_op(n: u64, mut f: impl FnMut()) -> f64 {
    let start = Instant::now();
    f();
    let per = start.elapsed().as_nanos() as f64 / n as f64;
    per
}

const N: u64 = 400_000;

fn hash_bench() -> Vec<(String, f64, f64)> {
    let keys: Vec<u64> = (0..N).map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20) as u64).collect();
    let mut rows = Vec::new();

    // std SipHash baseline
    let t = per_op(N, || {
        let mut m: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
        for (i, k) in keys.iter().enumerate() { m.insert(*k, i as u32); }
        let mut sum = 0u32;
        for k in &keys { sum = sum.wrapping_add(*m.get(k).unwrap_or(&0)); }
        black_box(sum);
    });
    let l = per_op(N, || {
        let mut m: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
        for (i, k) in keys.iter().enumerate() { m.insert(*k, i as u32); }
        let mut sum = 0u32;
        for k in &keys { sum = sum.wrapping_add(*m.get(k).unwrap_or(&0)); }
        black_box(sum);
    });
    rows.push(("std SipHash".into(), t, l));

    let t = per_op(N, || {
        let mut m: rustc_hash::FxHashMap<u64, u32> = rustc_hash::FxHashMap::default();
        for (i, k) in keys.iter().enumerate() { m.insert(*k, i as u32); }
        let mut sum = 0u32;
        for k in &keys { sum = sum.wrapping_add(*m.get(k).unwrap_or(&0)); }
        black_box(sum);
    });
    let l = per_op(N, || {
        let mut m: rustc_hash::FxHashMap<u64, u32> = rustc_hash::FxHashMap::default();
        for (i, k) in keys.iter().enumerate() { m.insert(*k, i as u32); }
        let mut sum = 0u32;
        for k in &keys { sum = sum.wrapping_add(*m.get(k).unwrap_or(&0)); }
        black_box(sum);
    });
    rows.push(("rustc-hash Fx".into(), t, l));

    let t = per_op(N, || {
        let mut m: ahash::AHashMap<u64, u32> = ahash::AHashMap::default();
        for (i, k) in keys.iter().enumerate() { m.insert(*k, i as u32); }
        let mut sum = 0u32;
        for k in &keys { sum = sum.wrapping_add(*m.get(k).unwrap_or(&0)); }
        black_box(sum);
    });
    let l = per_op(N, || {
        let mut m: ahash::AHashMap<u64, u32> = ahash::AHashMap::default();
        for (i, k) in keys.iter().enumerate() { m.insert(*k, i as u32); }
        let mut sum = 0u32;
        for k in &keys { sum = sum.wrapping_add(*m.get(k).unwrap_or(&0)); }
        black_box(sum);
    });
    rows.push(("ahash AHash".into(), t, l));
    rows
}

#[derive(Clone, Copy)]
struct Small { a: u32, b: u32, c: u64, d: [u8; 24] }

fn arena_bench() -> Vec<(String, f64)> {
    let n = 200_000usize;
    let mut rows = Vec::new();

    let t = per_op(n as u64, || {
        let bump = bumpalo::Bump::new();
        let mut sum = 0u64;
        for i in 0..n {
            let s: &mut Small = bump.alloc(Small { a: i as u32, b: 1, c: i as u64, d: [0; 24] });
            sum = sum.wrapping_add(s.c);
        }
        black_box(sum);
    });
    rows.push(("bumpalo Bump".into(), t));

    let t = per_op(n as u64, || {
        let arena: typed_arena::Arena<Small> = typed_arena::Arena::new();
        let mut sum = 0u64;
        for i in 0..n {
            let s: &mut Small = arena.alloc(Small { a: i as u32, b: 1, c: i as u64, d: [0; 24] });
            sum = sum.wrapping_add(s.c);
        }
        black_box(sum);
    });
    rows.push(("typed-arena Arena".into(), t));

    let t = per_op(n as u64, || {
        let mut v: Vec<Small> = Vec::with_capacity(n);
        let mut sum = 0u64;
        for i in 0..n {
            v.push(Small { a: i as u32, b: 1, c: i as u64, d: [0; 24] });
            sum = sum.wrapping_add(v[i].c);
        }
        black_box(sum);
    });
    rows.push(("Vec<Small> baseline".into(), t));
    rows
}

/// SPIR-V-shaped payload: dwords with a repeated opcode and mostly small immediates.
fn payload(bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes);
    let mut seed = 0x1234_5678u32;
    while out.len() < bytes {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        let opcode = if seed % 7 == 0 { seed % 90 } else { 61 };
        out.extend_from_slice(&(opcode | ((seed >> 16 & 0x3FF) << 16)).to_le_bytes());
        out.extend_from_slice(&(seed % 4096).to_le_bytes());
        out.extend_from_slice(&(seed % 64).to_le_bytes());
    }
    out.truncate(bytes);
    out
}

fn compress_bench() -> Vec<(String, f64, f64, f64)> {
    let raw = payload(256 * 1024);
    let mut rows = Vec::new();

    let lz = lz4_flex::compress_prepend_size(&raw);
    let t = per_op(1, || { black_box(lz4_flex::compress_prepend_size(black_box(&raw))); });
    let d = per_op(1, || { black_box(lz4_flex::decompress_size_prepended(black_box(&lz)).unwrap()); });
    rows.push(("lz4_flex".into(), t, d, raw.len() as f64 / lz.len() as f64));

    let mut enc = snap::raw::Encoder::new();
    let sn = enc.compress_vec(&raw).unwrap();
    let mut enc2 = snap::raw::Encoder::new();
    let t = per_op(1, || { black_box(enc2.compress_vec(black_box(&raw)).unwrap()); });
    let mut dec = snap::raw::Decoder::new();
    let d = per_op(1, || { black_box(dec.decompress_vec(black_box(&sn)).unwrap()); });
    rows.push(("snap".into(), t, d, raw.len() as f64 / sn.len() as f64));
    rows
}

fn main() {
    println!("== hash: 400k keys, insert pass then lookup pass ==");
    for (name, ins, look) in hash_bench() {
        println!("{name:>18}: {ins:8.1} ns/op {look:8.1} ns/op");
    }
    println!("\n== arena: 200k 40-byte objects ==");
    for (name, t) in arena_bench() {
        println!("{name:>18}: {t:8.2} ns/object");
    }
    println!("\n== compression: 256 KiB SPIR-V-shaped ==");
    for (name, c, d, ratio) in compress_bench() {
        println!("{name:>18}: compress {:9.2} ms  decompress {:9.2} ms  ratio {ratio:.2}x",
                 c / 1e6, d / 1e6);
    }
}
