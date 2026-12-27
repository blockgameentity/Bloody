//! SPIR-V module -> instruction list: live `victory_spirv::parse` (two walks), safe Rust in one walk, Blood in one.
//!
//! `taskset -c 2 cargo bench -p victory-blood --bench spirv_scan`; `SPIRV_DIR=<dir of .spv>` times real modules.
use std::hint::black_box;
use std::time::Instant;
use victory_blood::spirv_scan as blood;

/// The live `Instruction`, whose fields are private.
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Inst<'a> {
    op: u32,
    operands: &'a [u8],
    count: u32,
}

fn header(w: &[u32]) -> bool {
    w.len() >= 5 && w[0] == 0x0723_0203 && matches!(w[1], 0x0001_0000..=0x0001_0600)
}

/// One walk, safe Rust, the list grown as needed from a guess of one instruction in `PER` words.
#[inline(never)]
fn rust_one<const PER: usize>(module: &[u8]) -> Option<Vec<Inst<'_>>> {
    let (words, tail) = module.as_chunks::<4>();
    if !tail.is_empty() || words.len() < 5 {
        return None;
    }
    let version = u32::from_le_bytes(words[1]);
    if u32::from_le_bytes(words[0]) != 0x0723_0203 || !matches!(version, 0x0001_0000..=0x0001_0600) {
        return None;
    }
    let mut out = Vec::with_capacity(words.len() / PER);
    let mut rest = &words[5..];
    while let Some(first) = rest.first() {
        let head = u32::from_le_bytes(*first);
        let n = (head >> 16) as usize;
        if n == 0 {
            return None;
        }
        let (this, next) = rest.split_at_checked(n)?;
        out.push(Inst { op: head & 0xffff, operands: this[1..].as_flattened(), count: head });
        rest = next;
    }
    Some(out)
}

/// The index alone, safe Rust; `out` as long as the module.
#[inline(never)]
fn rust_index(w: &[u32], out: &mut [u64]) -> Option<usize> {
    if !header(w) {
        return None;
    }
    let (mut at, mut n) = (5, 0);
    while at < w.len() {
        let head = w[at];
        let words = (head >> 16) as usize;
        if words == 0 || words > w.len() - at || n >= out.len() {
            return None;
        }
        out[n] = (at as u64) << 32 | u64::from(head);
        n += 1;
        at += words;
    }
    Some(n)
}

/// Blood's index, then the list from it: what a caller of `parse` would get without an address made of a number.
#[inline(never)]
fn blood_list<'a>(bytes: &'a [u8], w: &[u32]) -> Option<Vec<Inst<'a>>> {
    let mut index = Vec::<u64>::with_capacity(w.len());
    let index = blood::index(w, index.spare_capacity_mut())?;
    Some(
        index
            .iter()
            .map(|&e| {
                let (at, head) = ((e >> 32) as usize * 4, e as u32);
                Inst { op: head & 0xffff, operands: &bytes[at + 4..at + (head >> 16) as usize * 4], count: head }
            })
            .collect(),
    )
}

/// Blood writing the records themselves, into room for the most a module can hold.
#[inline(never)]
fn blood_direct(w: &[u32]) -> Option<Vec<blood::Inst>> {
    let mut out = Vec::<blood::Inst>::with_capacity(w.len());
    let n = blood::insts(w, out.spare_capacity_mut())?.len();
    // SAFETY: the kernel wrote `n` records.
    unsafe { out.set_len(n) };
    Some(out)
}

/// The records written into the same room as `blood_direct`'s; the walk itself is safe Rust.
#[inline(never)]
fn rust_recs(w: &[u32], out: &mut [std::mem::MaybeUninit<blood::Inst>]) -> Option<usize> {
    if !header(w) {
        return None;
    }
    let base = w.as_ptr().expose_provenance() as u64;
    let (mut at, mut n) = (5, 0);
    while at < w.len() {
        let head = w[at];
        let words = (head >> 16) as usize;
        if words == 0 || words > w.len() - at || n >= out.len() {
            return None;
        }
        let rec = blood::Inst { at: base + at as u64 * 4 + 4, len: words as u64 * 4 - 4, op: head & 0xffff, head };
        out[n].write(rec);
        n += 1;
        at += words;
    }
    Some(n)
}

#[inline(never)]
fn rust_direct(w: &[u32]) -> Option<Vec<blood::Inst>> {
    let mut out = Vec::<blood::Inst>::with_capacity(w.len());
    let n = rust_recs(w, out.spare_capacity_mut())?;
    // SAFETY: `rust_recs` wrote `n` records.
    unsafe { out.set_len(n) };
    Some(out)
}

fn synthetic(bytes: usize) -> Vec<u32> {
    let mut w = vec![0x0723_0203, 0x0001_0600, 0, 99, 0];
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    while w.len() < bytes / 4 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let n = [3, 4, 4, 5, 5, 5, 5, 2, 4, 6, 7, 3, 5, 8, 4, 5][(x >> 40) as usize & 15];
        w.push(n << 16 | (x as u32 & 0xff));
        w.extend((1..n).map(|i| i + x as u32));
    }
    w
}

fn main() {
    let mut cases: Vec<(String, Vec<u32>)> =
        [4096, 65536, 524_288, 2_097_152].iter().map(|&n| (format!("made {} KiB", n / 1024), synthetic(n))).collect();
    if let Ok(dir) = std::env::var("SPIRV_DIR") {
        let mut real: Vec<_> = std::fs::read_dir(dir).unwrap().map(|f| std::fs::read(f.unwrap().path()).unwrap()).collect();
        real.sort_by_key(Vec::len);
        for b in real {
            // A cache file has the translation's own data behind the module.
            let mut w: Vec<u32> = b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            let mut at = 5;
            while at < w.len() && w[at] >> 16 != 0 && at + (w[at] >> 16) as usize <= w.len() {
                at += (w[at] >> 16) as usize;
            }
            println!("module {} of {} bytes", at * 4, b.len());
            w.truncate(at);
            cases.push((format!("real {} KiB", b.len() / 1024), w));
        }
    }
    const NAMES: [&str; 8] =
        ["live", "Rust /4", "Rust direct", "Blood list", "Blood direct", "|idx Rust", "|idx Blood", "|rec Blood"];
    print!("ns/instruction, fastest (median)\n{:<16}{:>8}", "case", "insts");
    NAMES.iter().for_each(|n| print!("{n:>15}"));
    println!();
    for (name, w) in &cases {
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let count = victory_spirv::parse(&bytes).unwrap().len();
        let mut out = vec![0u64; w.len()];
        assert_eq!(rust_index(w, &mut out), Some(count));
        let mut spare = Vec::<u64>::with_capacity(w.len());
        assert_eq!(blood::index(w, spare.spare_capacity_mut()).unwrap(), &out[..count]);
        let mut recs = Vec::<blood::Inst>::with_capacity(w.len());
        assert_eq!(blood_direct(w).unwrap(), rust_direct(w).unwrap());
        assert_eq!(rust_one::<4>(&bytes).unwrap().len(), count);
        assert_eq!(blood_list(&bytes, w).unwrap().len(), count);
        let reps = (200_000 / count).max(1);
        let mut t: [Vec<f64>; 8] = Default::default();
        for round in 0..201 {
            for k in 0..8 {
                let k = (k + round) % 8;
                let start = Instant::now();
                for _ in 0..reps {
                    let (b, w) = (black_box(&bytes[..]), black_box(&w[..]));
                    match k {
                        0 => drop(black_box(victory_spirv::parse(b))),
                        1 => drop(black_box(rust_one::<4>(b))),
                        2 => drop(black_box(rust_direct(w))),
                        3 => drop(black_box(blood_list(b, w))),
                        4 => drop(black_box(blood_direct(w))),
                        5 => _ = black_box(rust_index(w, &mut out)),
                        6 => _ = black_box(blood::index(w, spare.spare_capacity_mut()).map(<[u64]>::len)),
                        _ => _ = black_box(blood::insts(w, recs.spare_capacity_mut()).map(<[blood::Inst]>::len)),
                    }
                }
                t[k].push(start.elapsed().as_nanos() as f64 / (reps * count) as f64);
            }
        }
        print!("{name:<16}{count:>8}");
        for v in &mut t {
            v.sort_by(f64::total_cmp);
            print!("{:>15}", format!("{:.2} ({:.2})", v[0], v[v.len() / 2]));
        }
        println!();
    }
}
