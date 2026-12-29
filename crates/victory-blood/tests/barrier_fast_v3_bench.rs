//! Pinned-core Rust-vs-Blood benchmarks for `victory_blood::barrier_fast_v3` (W10-03).

use std::hint::black_box;
use std::time::Instant;
use victory_blood::barrier_fast_v3 as bf3;
use victory_blood::barrier_v2 as bv2;
use victory_blood::cmd_replay as cr;

const COLS: usize = 12;
const ALL_COLS: u16 = (1 << COLS) - 1;
const AS_WRITER: u8 = 12;
const VIRTUAL: u8 = 13;
const FS: u16 = 1 << 5;
const COLOR: u16 = 1 << 7;
const CS: u16 = 1 << 8;
const OTHER: u16 = 1 << 11;
const AVAIL: u32 = 12;
const MAX_EPOCHS: usize = 4;

const PS_FRAGMENT_SHADER: u64 = 0x80;
const PS_COMPUTE_SHADER: u64 = 0x800;
const PS_ALL_TRANSFER: u64 = 0x1000;
const PS_ALL_GRAPHICS: u64 = 0x8000;
const PS_ALL_COMMANDS: u64 = 0x1_0000;
const PS_PRE_RAST: u64 = 0x40_0000_0000;

const AC_SHADER_READ: u64 = 0x20;
const AC_SHADER_WRITE: u64 = 0x40;
const AC_COLOR_WRITE: u64 = 0x100;
const AC_TRANSFER_WRITE: u64 = 0x1000;
const AC_MEMORY_READ: u64 = 0x8000;
const AC_MEMORY_WRITE: u64 = 0x1_0000;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn ref_col(p: u8) -> u16 {
    if p >= VIRTUAL { 0 } else if p == AS_WRITER { OTHER } else { 1u16 << p }
}
fn ref_dbit(p: u8) -> u16 {
    if p <= AS_WRITER { 1u16 << p } else { 0 }
}
fn ref_pack_meta(p: u8) -> u64 {
    cr::pack_meta(ref_col(p), ref_dbit(p), p)
}
fn ref_global(st: u64, p: u8, se: u16, de: u16, wr: u16, vis: u64) -> u64 {
    let exec = (se as u64) & (ref_col(p) as u64 | st) != 0;
    let direct = p < VIRTUAL && (wr & (1 << p)) != 0;
    let avail = direct || ((se as u64) & (st >> AVAIL) != 0);
    let mut out = 0u64;
    if exec { out |= de as u64; }
    if avail { out |= ((de as u64) << AVAIL) | vis; }
    out
}

fn ref_dedup(soa: &mut [u64; cr::SOA_LEN], n: usize) -> usize {
    let mut seen = [[0u64; MAX_EPOCHS]; AS_WRITER as usize + 1];
    let mut len = [0usize; AS_WRITER as usize + 1];
    let mut w = 0usize;
    for i in 0..n {
        let st = soa[i];
        let meta = soa[cr::SOA_META_OFF + i];
        let p = ((meta >> 32) & 0xff) as usize;
        let mut keep = true;
        if p < len.len() {
            let cnt = len[p];
            if seen[p][..cnt].contains(&st) {
                keep = false;
            } else if cnt < MAX_EPOCHS {
                seen[p][cnt] = st;
                len[p] = cnt + 1;
            }
        }
        if keep {
            soa[w] = st;
            soa[cr::SOA_META_OFF + w] = meta;
            w += 1;
        }
    }
    w
}

fn ref_flush_batch(soa: &mut [u64; cr::SOA_LEN], n: usize, batch: &[(u64, u64)]) -> usize {
    let mut changed = false;
    for i in 0..n {
        let st = soa[i];
        let p = ((soa[cr::SOA_META_OFF + i] >> 32) & 0xff) as u8;
        let mut add = 0u64;
        for &(dp, dv) in batch {
            let se = (dp & 0xffff) as u16;
            let de = ((dp >> 16) & 0xffff) as u16;
            let wr = ((dp >> 32) & 0xffff) as u16;
            add |= ref_global(st, p, se, de, wr, dv);
        }
        changed |= (add & !st) != 0;
        soa[i] = st | add;
    }
    if changed { ref_dedup(soa, n) } else { n }
}

fn ref_ranges_intersect(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let ae = a[i].0.saturating_add(a[i].1);
        let be = b[j].0.saturating_add(b[j].1);
        if a[i].1 != 0 && b[j].1 != 0 && a[i].0 < be && b[j].0 < ae {
            return true;
        }
        if ae <= be { i += 1; } else { j += 1; }
    }
    false
}

fn ref_ranges_cover(sup: &[(u64, u64)], sub: &[(u64, u64)]) -> bool {
    let mut i = 0;
    for &(bs, bl) in sub {
        if bl == 0 { continue; }
        let be = bs.saturating_add(bl);
        while i < sup.len() && sup[i].0.saturating_add(sup[i].1) <= bs { i += 1; }
        if i >= sup.len() || sup[i].0 > bs || sup[i].0.saturating_add(sup[i].1) < be {
            return false;
        }
    }
    true
}

fn gen_sorted_ranges(rng: &mut Rng, n: usize, max_base: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(n);
    let mut cur = rng.next() % (max_base / 4 + 1);
    for _ in 0..n {
        let gap = 1 + (rng.next() % 128);
        let len = 1 + (rng.next() % 64);
        cur = cur.saturating_add(gap);
        if cur == u64::MAX { break; }
        out.push((cur, len));
        cur = cur.saturating_add(len);
    }
    out
}

fn ref_drop_split_begins(v: &mut Vec<[u32; 4]>) {
    const SPLIT: u32 = 0x8000_0000;
    const NO_ACCESS: u32 = 0x8000_0000;
    v.retain(|&[sb, sa, _, aa]| !(sa == SPLIT && sb != SPLIT && aa != NO_ACCESS));
}

#[test]
#[ignore]
fn bench_barrier_fast_v3_vs_rust() {
    if !bf3::supported() { return; }
    let mut rng = Rng(0xbf3_be4c_0006);

    let stages = [PS_COMPUTE_SHADER, PS_ALL_GRAPHICS, PS_ALL_COMMANDS, PS_FRAGMENT_SHADER, PS_ALL_TRANSFER, PS_PRE_RAST];
    let accesses = [AC_SHADER_WRITE, AC_SHADER_READ, AC_MEMORY_WRITE | AC_MEMORY_READ, AC_TRANSFER_WRITE, AC_COLOR_WRITE];
    for &n in &[16usize, 64, 256, 512] {
        let ss: Vec<u64> = (0..n).map(|_| stages[rng.range(stages.len())]).collect();
        let ds: Vec<u64> = (0..n).map(|_| stages[rng.range(stages.len())]).collect();
        let sa: Vec<u64> = (0..n).map(|_| accesses[rng.range(accesses.len())]).collect();
        let da: Vec<u64> = (0..n).map(|_| accesses[rng.range(accesses.len())]).collect();
        let (mut p2, mut v2, mut m2) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
        let (mut p3, mut v3, mut m3) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
        let iters = 20_000u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(bv2::lower_batch(black_box(&ss), black_box(&ds), black_box(&sa), black_box(&da), true, &mut p2, &mut v2, &mut m2));
        }
        let dt_v2 = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(bf3::lower_batch(black_box(&ss), black_box(&ds), black_box(&sa), black_box(&da), true, &mut p3, &mut v3, &mut m3));
        }
        let dt_v3 = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;
        println!("lower_batch n={n:3}: bv2={dt_v2:7.1} ns  bf3={dt_v3:7.1} ns  ratio={:.2}x", dt_v2 / dt_v3);
    }

    let mut base_soa = [0u64; cr::SOA_LEN];
    for i in 0..25 {
        base_soa[i] = if i >= 13 { (1 << (i - 13)) | (1 << (i - 13 + 12)) } else { 0 };
        base_soa[cr::SOA_META_OFF + i] = ref_pack_meta(i as u8);
    }
    for &bn in &[1usize, 2, 4, 8] {
        let mut b_pairs = Vec::new();
        let mut b_soa = Vec::new();
        for _ in 0..bn {
            let dp = cr::pack_dep(CS | FS, CS | FS | COLOR, CS, 0);
            let dv = 1u64 << 37;
            b_pairs.push((dp, dv));
            b_soa.push(dp);
            b_soa.push(dv);
        }
        let iters = 100_000u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut s = base_soa;
            black_box(ref_flush_batch(black_box(&mut s), 25, black_box(&b_pairs)));
        }
        let dt_r = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters {
            let mut s = base_soa;
            black_box(bf3::ledger_flush_batch_dedup(black_box(&mut s), 25, black_box(&b_soa), bn));
        }
        let dt_b = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let mut dt_cr = 0.0;
        if bn == 1 {
            let t2 = Instant::now();
            for _ in 0..iters {
                let mut s = base_soa;
                black_box(cr::ledger_flush_single_dedup(black_box(&mut s), 25, b_pairs[0].0, b_pairs[0].1));
            }
            dt_cr = t2.elapsed().as_secs_f64() * 1e9 / iters as f64;
        }
        println!("ledger_flush bn={bn}: rust={dt_r:6.1} ns  bf3={dt_b:6.1} ns  cr={dt_cr:6.1} ns  bf3/rust={:.2}x", dt_r / dt_b);
    }

    for &ev_n in &[32usize, 128, 512] {
        let mut ev_kind = Vec::new();
        let mut ev_arg = Vec::new();
        let mut dp = Vec::new();
        let mut dv = Vec::new();
        for i in 0..ev_n {
            if i % 16 == 0 { ev_kind.push(1); ev_arg.push(CS as u64); }
            else if i % 2 == 0 { ev_kind.push(0); ev_arg.push(FS as u64); }
            else {
                let first = dp.len() as u32;
                dp.push(bv2::pack_global_dep(CS | FS, CS | FS, CS, true));
                dv.push(1u64 << 37);
                ev_kind.push(2);
                ev_arg.push((i as u64) | ((first as u64) << 32));
            }
        }
        let deps_n = dp.len();
        let (mut oc, mut of, mut ocols) = (vec![0u32; ev_n], vec![0u32; ev_n], vec![0u16; deps_n]);
        let iters = 20_000u32;
        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(cr::later_back(&ev_kind, &ev_arg, ev_n, &dp, &dv, deps_n, &mut oc, &mut of, &mut ocols));
        }
        let dt_cr = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t2 = Instant::now();
        for _ in 0..iters {
            black_box(bf3::later_back(&ev_kind, &ev_arg, ev_n, &dp, &dv, deps_n, &mut oc, &mut of, &mut ocols));
        }
        let dt_v3 = t2.elapsed().as_secs_f64() * 1e9 / iters as f64;
        println!("later_back ev_n={ev_n:3}: cr={dt_cr:7.1} ns  bf3={dt_v3:7.1} ns  bf3/cr={:.2}x", dt_cr / dt_v3);
    }

    for &(na, nb) in &[(1usize, 64usize), (2, 128), (16, 16), (64, 64), (128, 128), (256, 256)] {
        let a = gen_sorted_ranges(&mut rng, na, 65536);
        let b = gen_sorted_ranges(&mut rng, nb, 65536);
        let mut out = vec![(0u64, 0u64); na + nb];
        let iters = 50_000u32;
        let t0 = Instant::now();
        for _ in 0..iters { black_box(ref_ranges_intersect(black_box(&a), black_box(&b))); }
        let dt_ri = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters { black_box(bf3::ranges_intersect_aos(black_box(&a), black_box(&b))); }
        let dt_bi = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t2 = Instant::now();
        for _ in 0..iters { black_box(bv2::ranges_intersect_aos(black_box(&a), black_box(&b))); }
        let dt_v2i = t2.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t3 = Instant::now();
        for _ in 0..iters { black_box(bf3::ranges_merge_aos(black_box(&a), black_box(&b), &mut out)); }
        let dt_bm = t3.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t4 = Instant::now();
        for _ in 0..iters { black_box(bv2::ranges_merge_aos(black_box(&a), black_box(&b), &mut out)); }
        let dt_v2m = t4.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t5 = Instant::now();
        for _ in 0..iters { black_box(ref_ranges_cover(black_box(&b), black_box(&a))); }
        let dt_rc = t5.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t6 = Instant::now();
        for _ in 0..iters { black_box(bf3::ranges_cover_aos(black_box(&b), black_box(&a))); }
        let dt_bc = t6.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t7 = Instant::now();
        for _ in 0..iters { black_box(bv2::ranges_cover_aos(black_box(&b), black_box(&a))); }
        let dt_v2c = t7.elapsed().as_secs_f64() * 1e9 / iters as f64;
        println!("ranges ({na:3},{nb:3}): isect r={dt_ri:5.1} v2={dt_v2i:5.1} v3={dt_bi:5.1} ({:.1}x) | cover r={dt_rc:5.1} v2={dt_v2c:5.1} v3={dt_bc:5.1} ({:.1}x) | merge v2={dt_v2m:6.1} v3={dt_bm:6.1}", dt_ri / dt_bi, dt_rc / dt_bc);
    }

    for &n in &[16usize, 64, 256, 512] {
        let base: Vec<[u32; 4]> = (0..n).map(|i| if i % 8 == 0 { [1, 0x8000_0000, 0, 1] } else { [1, 2, 3, 4] }).collect();
        let iters = 50_000u32;
        let t0 = Instant::now();
        for _ in 0..iters { let mut v = base.clone(); ref_drop_split_begins(&mut v); black_box(v.len()); }
        let dt_r = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters { let mut v = base.clone(); black_box(bf3::drop_split_begins(&mut v)); }
        let dt_b = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;
        println!("drop_split_begins n={n:3}: rust={dt_r:6.1} ns  bf3={dt_b:6.1} ns  ratio={:.2}x", dt_r / dt_b);
    }
    let _ = ALL_COLS;
}
