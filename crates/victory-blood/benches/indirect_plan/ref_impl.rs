use std::collections::HashMap;
use std::hint::black_box;
use std::time::Instant;

use crate::{delta_alloc, reset_alloc};

// 3. hoist::anchor + has_opens
// ---------------------------------------------------------------------------
#[inline(never)]
pub(crate) fn hoist_anchor_rust(tags: &[u8], start: usize) -> usize {
    let mut at = start;
    while at > 0 && (tags[at - 1] & 0x02) == 0 {
        at -= 1;
    }
    if at > 0 && (tags[at - 1] & 0x04) != 0 {
        return at - 1;
    }
    while at < start && (tags[at] & 0x01) != 0 {
        at += 1;
    }
    at
}

#[inline(never)]
pub(crate) fn hoist_has_opens_rust(tags: &[u8], from: usize, to: usize) -> bool {
    tags[from..to].iter().any(|&t| (t & 0x08) != 0)
}

#[inline(never)]
pub(crate) fn hoist_live_apply_sim(tags: &[u8], starts: &[usize]) -> usize {
    let mut sum = 0usize;
    for &start in starts {
        let to = hoist_anchor_rust(tags, start);
        let pass_exists = tags[..start].iter().any(|&t| (t & 0x04) != 0);
        if to == start || !pass_exists || !hoist_has_opens_rust(tags, to, start) {
            continue;
        }
        sum += to;
    }
    sum
}

// ---------------------------------------------------------------------------
// 4. writes::scan
// ---------------------------------------------------------------------------
#[inline(never)]
pub(crate) fn writes_scan_live(words: &[u32]) -> (bool, bool) {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return (true, true);
    }
    let mut ptr_class: HashMap<u32, u32> = HashMap::new();
    let mut texel_buffers = false;
    let mut i = 5;
    while i < words.len() {
        let (count, op) = ((words[i] >> 16) as usize, words[i] & 0xffff);
        if count == 0 || i + count > words.len() { return (true, true); }
        match op {
            32 if count >= 4 => { ptr_class.insert(words[i + 1], words[i + 2]); }
            25 if count >= 4 && words[i + 3] == 5 => { texel_buffers = true; }
            17 if count >= 2 && matches!(words[i + 1], 53 | 4473) => return (true, true),
            _ => {}
        }
        i += count;
    }
    let mut class_of: HashMap<u32, u32> = HashMap::new();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        if count >= 3 {
            if let Some(&c) = ptr_class.get(&words[i + 1]) {
                class_of.insert(words[i + 2], c);
            }
        }
        i += count;
    }
    let (mut ptr, mut img) = (false, false);
    let mut i = 5;
    while i < words.len() {
        let (count, op) = ((words[i] >> 16) as usize, words[i] & 0xffff);
        match op {
            62..=64 | 228 if count >= 2 => {
                match class_of.get(&words[i + 1]) {
                    Some(&c) => ptr |= matches!(c, 2 | 5 | 12 | 5349),
                    None => ptr = true,
                }
            }
            229..=242 if count >= 4 => {
                match class_of.get(&words[i + 3]) {
                    Some(&c) => ptr |= matches!(c, 2 | 5 | 12 | 5349),
                    None => ptr = true,
                }
            }
            60 | 99 if texel_buffers => img = true,
            6032..=6040 | 5334..=5350 => ptr = true,
            _ => {}
        }
        i += count;
    }
    (ptr, img)
}

#[inline(never)]
pub(crate) fn writes_scan_flat_rust(words: &[u32], id_class: &mut [u8]) -> (bool, bool) {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return (true, true);
    }
    let bound = words[3] as usize;
    if bound > id_class.len() {
        return writes_scan_live(words);
    }
    id_class[..bound].fill(0);
    let mut texel_buffers = false;
    let mut i = 5;
    while i < words.len() {
        let (count, op) = ((words[i] >> 16) as usize, words[i] & 0xffff);
        if count == 0 || i + count > words.len() { return (true, true); }
        match op {
            32 if count >= 4 => {
                let id = words[i + 1] as usize;
                if id >= bound { return (true, true); }
                let sc = words[i + 2];
                id_class[id] = if matches!(sc, 2 | 5 | 12 | 5349) { 1 } else { 2 };
            }
            25 if count >= 4 && words[i + 3] == 5 => texel_buffers = true,
            17 if count >= 2 && matches!(words[i + 1], 53 | 4473) => return (true, true),
            _ => {}
        }
        i += count;
    }
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        if count >= 3 {
            let ty = words[i + 1] as usize;
            if ty < bound {
                let pc = id_class[ty] & 3;
                if pc != 0 {
                    let rid = words[i + 2] as usize;
                    if rid >= bound { return (true, true); }
                    id_class[rid] = (id_class[rid] & 3) | (pc << 2);
                }
            }
        }
        i += count;
    }
    let (mut ptr, mut img) = (false, false);
    let mut i = 5;
    while i < words.len() {
        let (count, op) = ((words[i] >> 16) as usize, words[i] & 0xffff);
        match op {
            62..=64 | 228 if count >= 2 => {
                let t = words[i + 1] as usize;
                if t >= bound || (id_class[t] >> 2) != 2 { ptr = true; }
            }
            229..=242 if count >= 4 => {
                let t = words[i + 3] as usize;
                if t >= bound || (id_class[t] >> 2) != 2 { ptr = true; }
            }
            60 | 99 if texel_buffers => img = true,
            6032..=6040 | 5334..=5350 => ptr = true,
            _ => {}
        }
        i += count;
    }
    (ptr, img)
}

pub(crate) fn build_spirv(num_insns: usize, has_ssbo_write: bool) -> Vec<u32> {
    let mut w = vec![0x0723_0203u32, 0x0001_0500, 0, 0, 0];
    let mut id = 1u32;
    let mut buf_ptrs = Vec::new();
    let mut priv_ptrs = Vec::new();
    for k in 0..8 {
        let sc = if k < 2 { 12 } else { 6 };
        w.extend([0x0004_0020, id, sc, 1000]);
        if k < 2 { buf_ptrs.push(id); } else { priv_ptrs.push(id); }
        id += 1;
    }
    let mut priv_vars = Vec::new();
    for &p in &priv_ptrs {
        for _ in 0..4 {
            w.extend([0x0004_003b, p, id, 6]);
            priv_vars.push(id);
            id += 1;
        }
    }
    w.extend([0x0004_003b, buf_ptrs[0], id, 12]);
    let buf_var = id;
    id += 1;
    for k in 0..num_insns {
        if k % 16 == 0 {
            let target = priv_vars[k % priv_vars.len()];
            w.extend([0x0003_003e, target, 1]);
        } else {
            w.extend([0x0005_0080, 999, id, 1, 2]);
            id += 1;
        }
    }
    if has_ssbo_write {
        w.extend([0x0003_003e, buf_var, 1]);
    }
    w[3] = id.max(1024);
    w
}

pub(crate) fn bench_ns<F: FnMut() -> u64>(iters: usize, rounds: usize, mut f: F) -> (f64, u64, u64, u64) {
    let mut chk = 0u64;
    for _ in 0..(iters / 10).max(4) {
        chk ^= black_box(f());
    }
    let a0 = reset_alloc();
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..iters {
            chk ^= black_box(f());
        }
        times.push(t0.elapsed().as_nanos() as f64 / iters as f64);
    }
    let (ac, ab) = delta_alloc(a0);
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times[times.len() / 2];
    (med, ac / (rounds * iters) as u64, ab / (rounds * iters) as u64, chk)
}

pub(crate) fn print_row(name: &str, live: (f64, u64, u64), flat: (f64, u64, u64), blood: (f64, u64, u64)) {
    println!(
        "{name:<32} | live {l:>8.1} ns ({la}/{lb}B) | flat {f:>7.1} ns ({fa}/{fb}B) | blood {b:>7.1} ns ({ba}/{bb}B) | {vl:>5.2}x live | {vf:>5.2}x flat",
        l = live.0, la = live.1, lb = live.2,
        f = flat.0, fa = flat.1, fb = flat.2,
        b = blood.0, ba = blood.1, bb = blood.2,
        vl = live.0 / blood.0, vf = flat.0 / blood.0,
    );
}

