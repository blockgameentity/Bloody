//! `wg_fold_survey <spirv cache dir> <hot-pipelines.txt> [perf-gpu.txt] [threads]`: which compute
//! pipelines of a run's book `VICTORY_WG_FOLD` can fold, by reading the cached SPIR-V
//! (`<dir>/<xx>/<hash>.zst`; nothing is translated). `perf-gpu.txt` is `report.txt`'s `perf gpu`
//! block: its `compute:<hash>(name)` rows give each shader's ms/frame, ms/bind and binds/frame.
//! Static (no device).
use std::collections::BTreeMap;
use std::path::Path;

use victory_shaders::fast_cache::{CachedSpirv, decode_zstd};

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().expect("spirv cache dir");
    let book = args.next().expect("hot-pipelines.txt");
    let perf = args.next();
    let threads: u32 = args.next().and_then(|t| t.parse().ok()).unwrap_or(64);
    let mut hashes: Vec<String> = std::fs::read_to_string(&book)
        .expect("book")
        .lines()
        .filter_map(|l| l.strip_prefix("hot-pipeline|c|").map(|h| h.trim().to_owned()))
        .collect();
    hashes.sort();
    hashes.dedup();
    // `compute:<hash>(<name>)` rows of a report's `perf gpu` block: (ms/frame, ms/bind, binds/frame, name).
    let mut ms: BTreeMap<String, (f64, f64, f64, String)> = BTreeMap::new();
    if let Some(p) = perf {
        for line in std::fs::read_to_string(p).expect("perf").lines() {
            let Some(at) = line.find("compute:") else { continue };
            let hash = line[at + 8..].chars().take(16).collect::<String>();
            let name = line[at + 25..].split(')').next().unwrap_or("").to_owned();
            let nums: Vec<f64> = line[..at]
                .split_whitespace()
                .filter_map(|t| t.trim_start_matches('x').parse().ok())
                .collect();
            if nums.len() >= 3 {
                ms.insert(hash, (nums[0], nums[1], nums[2], name));
            }
        }
    }
    let (mut folded, mut missing) = (0usize, 0usize);
    let mut reasons: BTreeMap<&'static str, (usize, f64)> = BTreeMap::new();
    let mut sizes: BTreeMap<[u32; 3], (usize, usize)> = BTreeMap::new();
    let mut eligible: Vec<(String, u32, [u32; 3])> = Vec::new();
    let mut gain = 0.0;
    let mut with_atomics: Vec<(String, usize, usize)> = Vec::new();
    let mut why_of: BTreeMap<String, String> = BTreeMap::new();
    for h in &hashes {
        let path = Path::new(&dir).join(&h[..2]).join(format!("{h}.zst"));
        let Ok(bytes) = std::fs::read(&path) else {
            missing += 1;
            continue;
        };
        let Ok(c) = decode_zstd::<CachedSpirv>(&bytes) else {
            missing += 1;
            continue;
        };
        let local = victory_vulkan::wg_fold::local_size(&c.spirv).unwrap_or([0; 3]);
        let t = ms.get(h).map_or(0.0, |m| m.0);
        let e = sizes.entry(local).or_default();
        e.0 += 1;
        match victory_vulkan::wg_fold::fold(&c.spirv, threads) {
            Ok(f) => {
                folded += 1;
                e.1 += 1;
                // Atomics and loops: a spin on a flag another (folded-together) workgroup sets.
                let words: Vec<u32> = c.spirv.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                let (mut at, mut atomics, mut loops) = (5, 0, 0);
                while at < words.len() {
                    let (op, n) = (words[at] & 0xffff, (words[at] >> 16) as usize);
                    atomics += usize::from((227..=242).contains(&op) && op != 227 && op != 228);
                    atomics += usize::from(op == 227);
                    loops += usize::from(op == 246);
                    at += n.max(1);
                }
                if atomics > 0 {
                    with_atomics.push((h.clone(), atomics, loops));
                }
                gain += t;
                eligible.push((h.clone(), f.k, local));
            }
            Err(why) => {
                why_of.insert(h.clone(), format!("{why} (local {local:?}, {} KiB)", c.spirv.len() / 1024));
                let r = reasons.entry(why).or_default();
                r.0 += 1;
                r.1 += t;
            }
        }
    }
    println!("compute pipelines in the book: {} ({missing} without a cached module)", hashes.len());
    println!("foldable at {threads} threads: {folded}  (b13 GPU ms/frame of those: {gain:.2})");
    println!("foldable with atomics: {} (with a loop too: {})", with_atomics.len(), with_atomics.iter().filter(|a| a.2 > 0).count());
    for (h, a, l) in with_atomics.iter().take(12) {
        println!("  {h} atomics {a} loops {l}");
    }
    println!("not foldable, by reason (count, GPU ms/frame):");
    for (why, (n, t)) in &reasons {
        println!("  {n:5} {t:8.2}  {why}");
    }
    println!("local sizes (pipelines, foldable):");
    for (l, (n, f)) in sizes.iter().filter(|(l, _)| l[0] * l[1] * l[2] < threads) {
        println!("  {:2}x{}x{}  {n:4} {f:4}", l[0], l[1], l[2]);
    }
    println!("in the perf top list:");
    for (h, (t, per_bind, binds, name)) in &ms {
        let state = eligible.iter().find(|e| &e.0 == h).map_or(format!("no: {}", why_of.get(h).map_or("?", String::as_str)), |e| format!("FOLD k={} local {:?}", e.1, e.2));
        println!("  {h} {t:8.3} ms/frame {per_bind:8.3} ms/bind x{binds:<5} {name}: {state}");
    }
}
