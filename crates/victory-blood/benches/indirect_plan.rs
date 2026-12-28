//! Head-to-head `--release` benchmark for `victory-vulkan::indirect_clamp`:
//! Live Rust vs Matched-algorithm Safe Rust vs Blood (`blood/kernels/indirect_plan.blood`).
//!
//! Tracks BOTH wall-clock time (ns/op, median of 15 rounds) AND heap allocations/bytes
//! via a counting global allocator.
//!
//! Run: `CARGO_BUILD_JOBS=4 scripts/shell cargo bench -p victory-blood --bench indirect_plan`

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use victory_blood::indirect_plan as bp;

struct CountingAlloc;
static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Relaxed);
        if new_size > layout.size() {
            ALLOC_BYTES.fetch_add((new_size - layout.size()) as u64, Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn reset_alloc() -> (u64, u64) {
    (ALLOC_COUNT.load(Relaxed), ALLOC_BYTES.load(Relaxed))
}
fn delta_alloc(start: (u64, u64)) -> (u64, u64) {
    (
        ALLOC_COUNT.load(Relaxed) - start.0,
        ALLOC_BYTES.load(Relaxed) - start.1,
    )
}

#[derive(Clone, Copy)]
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
}

// ---------------------------------------------------------------------------
// 1. precise::Writers
// ---------------------------------------------------------------------------
#[inline]
fn live_overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.1 != 0 && b.1 != 0 && a.0 < b.0.saturating_add(b.1) && b.0 < a.0.saturating_add(a.1)
}

#[derive(Default)]
struct LiveWriters {
    unknown: bool,
    heap: bool,
    ranges: Vec<(u64, u64)>,
}
impl LiveWriters {
    fn note(&mut self, ranges: &[(u64, u64)], heap: bool) {
        if self.unknown {
            return;
        }
        self.heap |= heap;
        for &r in ranges.iter().filter(|r| r.1 != 0) {
            if self.ranges.contains(&r) {
                continue;
            }
            if self.ranges.len() == 96 {
                self.unknown = true;
                break;
            }
            self.ranges.push(r);
        }
    }
    fn may_hold(&self, rec: (u64, u64), in_uav: bool) -> bool {
        if self.unknown {
            return true;
        }
        (self.heap && in_uav) || self.ranges.iter().any(|&w| live_overlap(w, rec))
    }
}

struct FlatWriters {
    unknown: bool,
    n_flags: u64,
    soa: [u64; bp::W_LEN],
}
impl Default for FlatWriters {
    fn default() -> Self {
        Self { unknown: false, n_flags: 0, soa: [0; bp::W_LEN] }
    }
}
impl FlatWriters {
    #[inline]
    fn len(&self) -> usize {
        (self.n_flags & 0x3fff_ffff_ffff_ffff) as usize
    }
    #[inline]
    fn has_hi(&self) -> bool {
        (self.n_flags >> 63) != 0
    }
    #[inline]
    fn note_rust(&mut self, ranges: &[(u64, u64)]) {
        if self.unknown {
            return;
        }
        let mut n = self.len();
        let mut or_hi = self.n_flags & (1u64 << 63);
        for &(s, l) in ranges {
            if l == 0 {
                continue;
            }
            let e = s.saturating_add(l);
            let mut dup = false;
            for i in 0..n {
                if self.soa[i] == s && self.soa[bp::W_ENDS + i] == e {
                    dup = true;
                    break;
                }
            }
            if dup {
                continue;
            }
            if n == bp::W_CAP {
                self.unknown = true;
                break;
            }
            self.soa[n] = s;
            self.soa[bp::W_ENDS + n] = e;
            or_hi |= (s | e) & (1u64 << 63);
            n += 1;
        }
        self.n_flags = (n as u64) | or_hi;
    }
    #[inline]
    fn may_hold_rust(&self, qs: u64, qe: u64) -> bool {
        let n = self.len();
        if n == 0 || qs >= qe {
            return false;
        }
        if !self.has_hi() && ((qs | qe) >> 63) == 0 {
            let iqs = qs as i64;
            let iqe = qe as i64;
            let mut i = 0;
            while i + 4 <= n {
                let h0 = (self.soa[i] as i64).wrapping_sub(iqe)
                    & iqs.wrapping_sub(self.soa[bp::W_ENDS + i] as i64);
                let h1 = (self.soa[i + 1] as i64).wrapping_sub(iqe)
                    & iqs.wrapping_sub(self.soa[bp::W_ENDS + i + 1] as i64);
                let h2 = (self.soa[i + 2] as i64).wrapping_sub(iqe)
                    & iqs.wrapping_sub(self.soa[bp::W_ENDS + i + 2] as i64);
                let h3 = (self.soa[i + 3] as i64).wrapping_sub(iqe)
                    & iqs.wrapping_sub(self.soa[bp::W_ENDS + i + 3] as i64);
                if ((h0 | h1 | h2 | h3) as u64) >> 63 != 0 {
                    return true;
                }
                i += 4;
            }
            while i < n {
                if self.soa[i] < qe && qs < self.soa[bp::W_ENDS + i] {
                    return true;
                }
                i += 1;
            }
            return false;
        }
        for i in 0..n {
            if self.soa[i] < qe && qs < self.soa[bp::W_ENDS + i] {
                return true;
            }
        }
        false
    }
}

// ---------------------------------------------------------------------------
// 2. dedup::Cache
// ---------------------------------------------------------------------------
#[derive(Clone, Copy)]
struct LiveEntry {
    kind: u32,
    src: u64,
    src_offset: u64,
    records: u32,
    words: u32,
    count: Option<(u64, u64)>,
    record: Option<((u64, u64), bool)>,
    abs_dst: u64,
    epoch: u64,
}

#[derive(Clone, Copy)]
struct SoaDedup {
    u64s: [u64; bp::D_U64_LEN],
    u32s: [u32; bp::D_U32_LEN],
    flags: [u8; bp::D_CAP],
    len: usize,
}
impl Default for SoaDedup {
    fn default() -> Self {
        Self {
            u64s: [0; bp::D_U64_LEN],
            u32s: [0; bp::D_U32_LEN],
            flags: [0; bp::D_CAP],
            len: 0,
        }
    }
}

#[inline]
fn is_live(cur_off: u64, cur_epoch: u64, e_epoch: u64, e_dst: u64, ring: u64, res: u64, margin: u64) -> bool {
    if cur_epoch == e_epoch {
        if cur_off.saturating_add(res) <= ring { true } else { res.saturating_add(margin) <= e_dst }
    } else if cur_epoch == e_epoch.wrapping_add(1) {
        cur_off.saturating_add(res).saturating_add(margin) <= e_dst
    } else {
        false
    }
}

#[inline(never)]
fn dedup_lookup_live(
    entries: &[LiveEntry],
    q_kind: u32,
    q_src: u64,
    q_off: u64,
    q_rec: u32,
    q_words: u32,
    q_cnt: Option<(u64, u64)>,
    q_cur: (u64, u64, u64, u64, u64),
) -> Option<usize> {
    let rec_bytes = u64::from(q_words) * 4;
    let q_end = q_off.saturating_add(u64::from(q_rec).saturating_mul(rec_bytes));
    for (idx, e) in entries.iter().enumerate().rev() {
        if e.kind != q_kind || e.src != q_src || e.words != q_words || e.count != q_cnt {
            continue;
        }
        if q_cnt.is_some() {
            if e.src_offset == q_off && e.records == q_rec && is_live(q_cur.0, q_cur.1, e.epoch, e.abs_dst, q_cur.2, q_cur.3, q_cur.4) {
                return Some(idx);
            }
        } else {
            let e_end = e.src_offset.saturating_add(u64::from(e.records).saturating_mul(rec_bytes));
            if q_off >= e.src_offset && q_end <= e_end && (q_off - e.src_offset) % rec_bytes == 0
                && is_live(q_cur.0, q_cur.1, e.epoch, e.abs_dst, q_cur.2, q_cur.3, q_cur.4)
            {
                return Some(idx);
            }
        }
    }
    None
}

#[inline(never)]
fn dedup_lookup_soa_rust(d: &SoaDedup, q: &[u64; 14]) -> Option<usize> {
    let q_src = q[0];
    let q_off = q[1];
    let q_rec = q[2] as u32;
    let q_kw = q[3] as u32;
    let q_hc = q[4] != 0;
    let q_cb = q[5];
    let q_co = q[6];
    let rec_bytes = q[12];
    let q_end = q[13];
    for i in (0..d.len).rev() {
        if d.u64s[i] != q_src || d.u32s[bp::D_KW + i] != q_kw {
            continue;
        }
        if q_hc {
            if d.u64s[bp::D_CB + i] == q_cb && d.u64s[bp::D_CO + i] == q_co && d.u64s[bp::D_OFF + i] == q_off && d.u32s[i] == q_rec
                && is_live(q[7], q[8], d.u64s[bp::D_EPOCH + i], d.u64s[bp::D_DST + i], q[9], q[10], q[11])
            {
                return Some(i);
            }
        } else {
            let eo = d.u64s[bp::D_OFF + i];
            let ee = eo.saturating_add(u64::from(d.u32s[i]).saturating_mul(rec_bytes));
            if q_off >= eo && q_end <= ee && (q_off - eo) % rec_bytes == 0
                && is_live(q[7], q[8], d.u64s[bp::D_EPOCH + i], d.u64s[bp::D_DST + i], q[9], q[10], q[11])
            {
                return Some(i);
            }
        }
    }
    None
}

#[inline(never)]
fn dedup_invalidate_live(entries: &[LiveEntry], writes: &[(u64, u64)], is_heap: bool, keep: &mut [u64; 2]) -> usize {
    *keep = [0, 0];
    let mut kept = 0usize;
    for (i, e) in entries.iter().enumerate() {
        let Some((at, in_uav)) = e.record else { continue };
        if is_heap && in_uav {
            continue;
        }
        if !writes.iter().any(|&w| live_overlap(w, at)) {
            keep[i >> 6] |= 1u64 << (i & 63);
            kept += 1;
        }
    }
    kept
}

#[inline(never)]
fn dedup_invalidate_soa_rust(d: &SoaDedup, w_pairs: &[u64], w_n: usize, is_heap: bool, keep: &mut [u64; 2]) -> usize {
    *keep = [0, 0];
    let mut kept = 0usize;
    let drop_mask = if is_heap { 3u8 } else { 1u8 };
    for i in 0..d.len {
        if (d.flags[i] & drop_mask) != 1 {
            continue;
        }
        let rs = d.u64s[bp::D_RS + i];
        let re = d.u64s[bp::D_RE + i];
        let mut ok = true;
        for w in 0..w_n {
            let ws = w_pairs[w * 2];
            let wl = w_pairs[w * 2 + 1];
            if wl == 0 { continue; }
            let we = ws.saturating_add(wl);
            if rs < re && ws < we && ws < re && rs < we {
                ok = false;
                break;
            }
        }
        if ok {
            keep[i >> 6] |= 1u64 << (i & 63);
            kept += 1;
        }
    }
    kept
}

// ---------------------------------------------------------------------------
// 3. hoist::anchor + has_opens
// ---------------------------------------------------------------------------
#[inline(never)]
fn hoist_anchor_rust(tags: &[u8], start: usize) -> usize {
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
fn hoist_has_opens_rust(tags: &[u8], from: usize, to: usize) -> bool {
    tags[from..to].iter().any(|&t| (t & 0x08) != 0)
}

#[inline(never)]
fn hoist_live_apply_sim(tags: &[u8], starts: &[usize]) -> usize {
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
fn writes_scan_live(words: &[u32]) -> (bool, bool) {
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
fn writes_scan_flat_rust(words: &[u32], id_class: &mut [u8]) -> (bool, bool) {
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

fn build_spirv(num_insns: usize, has_ssbo_write: bool) -> Vec<u32> {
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

fn bench_ns<F: FnMut() -> u64>(iters: usize, rounds: usize, mut f: F) -> (f64, u64, u64, u64) {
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

fn print_row(name: &str, live: (f64, u64, u64), flat: (f64, u64, u64), blood: (f64, u64, u64)) {
    println!(
        "{name:<32} | live {l:>8.1} ns ({la}/{lb}B) | flat {f:>7.1} ns ({fa}/{fb}B) | blood {b:>7.1} ns ({ba}/{bb}B) | {vl:>5.2}x live | {vf:>5.2}x flat",
        l = live.0, la = live.1, lb = live.2,
        f = flat.0, fa = flat.1, fb = flat.2,
        b = blood.0, ba = blood.1, bb = blood.2,
        vl = live.0 / blood.0, vf = flat.0 / blood.0,
    );
}

fn main() {
    assert!(bp::supported(), "AVX2 + BMI1 required");
    let _ = black_box(bp::anchor());
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);

    println!("=== indirect_clamp Blood vs Rust benchmark (median ns/op, allocs/bytes per op) ===");
    println!();

    // --- 1. Writers ---
    for &n in &[4usize, 16, 48, 96] {
        let mut lw = LiveWriters::default();
        let mut fw = FlatWriters::default();
        let mut bw = FlatWriters::default();
        let mut ranges = Vec::with_capacity(n);
        let mut pairs = Vec::with_capacity(n * 2);
        for k in 0..n {
            let s = 0x7000_0000_0000u64 + (k as u64) * 0x10000;
            let l = 0x1000u64;
            ranges.push((s, l));
            pairs.push(s);
            pairs.push(l);
        }
        lw.note(&ranges, false);
        fw.note_rust(&ranges);
        bw.n_flags = bp::writers_note_pairs(&mut bw.soa, 0, &pairs, n).unwrap();

        let q_miss = (0x7800_0000_0000u64, 12u64);
        assert_eq!(lw.may_hold(q_miss, false), fw.may_hold_rust(q_miss.0, q_miss.0 + q_miss.1));
        assert_eq!(lw.may_hold(q_miss, false), bp::writers_overlap_1(&bw.soa, bw.n_flags, q_miss.0, q_miss.0 + q_miss.1));
        let q_hit = (0x7000_0000_0000u64 + ((n - 1) as u64) * 0x10000 + 8, 12u64);
        assert!(bp::writers_overlap_1(&bw.soa, bw.n_flags, q_hit.0, q_hit.0 + q_hit.1));

        let r_live = bench_ns(5000, 15, || u64::from(lw.may_hold(black_box(q_miss), false)));
        let r_flat = bench_ns(5000, 15, || u64::from(fw.may_hold_rust(black_box(q_miss.0), black_box(q_miss.0 + q_miss.1))));
        let r_blood = bench_ns(5000, 15, || u64::from(bp::writers_overlap_1(&bw.soa, bw.n_flags, black_box(q_miss.0), black_box(q_miss.0 + q_miss.1))));
        print_row(&format!("writers_miss_n{n}"), (r_live.0, r_live.1, r_live.2), (r_flat.0, r_flat.1, r_flat.2), (r_blood.0, r_blood.1, r_blood.2));

        let recs: Vec<(u64, u64)> = (0..8).map(|k| (0x7900_0000_0000u64 + k * 64, 12)).collect();
        let rec_flat: Vec<u64> = recs.iter().flat_map(|&(s, l)| [s, l, 1u64]).collect();
        let q_s: Vec<u64> = recs.iter().map(|&(s, _)| s).collect();
        let q_e: Vec<u64> = recs.iter().map(|&(s, l)| s + l).collect();
        let b_live = bench_ns(2000, 15, || recs.iter().any(|&r| lw.may_hold(r, false)) as u64);
        let b_flat = bench_ns(2000, 15, || q_s.iter().zip(&q_e).any(|(&s, &e)| fw.may_hold_rust(s, e)) as u64);
        let b_blood = bench_ns(2000, 15, || bp::writers_may_hold_records(&bw.soa, bw.len(), bw.has_hi(), false, &rec_flat, recs.len()) as u64);
        print_row(&format!("writers_batch8_miss_n{n}"), (b_live.0, b_live.1, b_live.2), (b_flat.0, b_flat.1, b_flat.2), (b_blood.0, b_blood.1, b_blood.2));

        let mut rep_ranges = Vec::new();
        let mut rep_pairs = Vec::new();
        for _ in 0..8 {
            for k in 0..n {
                let s = 0x7000_0000_0000u64 + (k as u64) * 0x10000;
                rep_ranges.push((s, 0x1000u64));
                rep_pairs.push(s);
                rep_pairs.push(0x1000u64);
            }
        }
        let n_live = bench_ns(400, 15, || {
            let mut w = LiveWriters::default();
            for chunk in rep_ranges.chunks(n) { w.note(chunk, false); }
            w.ranges.len() as u64
        });
        let n_flat = bench_ns(400, 15, || {
            let mut w = FlatWriters::default();
            for chunk in rep_ranges.chunks(n) { w.note_rust(chunk); }
            w.len() as u64
        });
        let n_blood = bench_ns(400, 15, || {
            let mut w = FlatWriters::default();
            let mut nf = 0u64;
            for chunk in rep_pairs.chunks(n * 2) {
                nf = bp::writers_note_pairs(&mut w.soa, nf, chunk, n).unwrap();
            }
            nf & 0x7fff_ffff_ffff_ffff
        });
        print_row(&format!("writers_note_8x{n}"), (n_live.0, n_live.1, n_live.2), (n_flat.0, n_flat.1, n_flat.2), (n_blood.0, n_blood.1, n_blood.2));
    }

    // Edge check: high-bit address fallback.
    let mut hi_soa = [0u64; bp::W_LEN];
    let hi_pairs = [u64::MAX - 16, 10, u64::MAX, 5];
    let hi_nf = bp::writers_note_pairs(&mut hi_soa, 0, &hi_pairs, 2).unwrap();
    assert!(bp::writers_overlap_1(&hi_soa, hi_nf, u64::MAX - 12, u64::MAX - 8));
    assert!(!bp::writers_overlap_1(&hi_soa, hi_nf, u64::MAX, u64::MAX));

    println!();
    // --- 2. Dedup Cache ---
    let mut live_entries = Vec::with_capacity(128);
    let mut soa = SoaDedup::default();
    for i in 0..128usize {
        let src = 0x100 + (i as u64 % 32);
        let off = (i as u64) * 256;
        let rec = 4u32;
        let words = 3u32;
        let rs = 0x7100_0000_0000u64 + (i as u64) * 0x1000;
        let rl = 0x100u64;
        let in_uav = (i & 3) == 0;
        live_entries.push(LiveEntry {
            kind: 1, src, src_offset: off, records: rec, words,
            count: None, record: Some(((rs, rl), in_uav)), abs_dst: (i as u64) * 512, epoch: 0,
        });
        soa.u64s[i] = src;
        soa.u64s[bp::D_OFF + i] = off;
        soa.u32s[i] = rec;
        soa.u32s[bp::D_KW + i] = bp::pack_kw(1, false, words);
        soa.u64s[bp::D_DST + i] = (i as u64) * 512;
        soa.u64s[bp::D_EPOCH + i] = 0;
        soa.u64s[bp::D_RS + i] = rs;
        soa.u64s[bp::D_RE + i] = rs + rl;
        soa.flags[i] = 1 | if in_uav { 2 } else { 0 };
    }
    soa.len = 128;

    let q_miss: [u64; 14] = [0x9999, 0, 1, bp::pack_kw(1, false, 3) as u64, 0, 0, 0, 1024, 0, 1 << 24, 64, 1 << 20, 12, 12];
    let q_hit: [u64; 14] = [soa.u64s[64], soa.u64s[bp::D_OFF + 64] + 12, 1, bp::pack_kw(1, false, 3) as u64, 0, 0, 0, 1024, 0, 1 << 24, 64, 1 << 20, 12, soa.u64s[bp::D_OFF + 64] + 24];
    let cur = (1024u64, 0u64, 1u64 << 24, 64u64, 1u64 << 20);
    assert_eq!(dedup_lookup_live(&live_entries, 1, 0x9999, 0, 1, 3, None, cur), None);
    assert_eq!(dedup_lookup_soa_rust(&soa, &q_miss), None);
    assert_eq!(bp::dedup_lookup(&soa.u64s, &soa.u32s, soa.len, &q_miss), None);
    assert_eq!(dedup_lookup_live(&live_entries, 1, q_hit[0], q_hit[1], 1, 3, None, cur), Some(64));
    assert_eq!(bp::dedup_lookup(&soa.u64s, &soa.u32s, soa.len, &q_hit), Some(64));

    let dl_live = bench_ns(2000, 15, || dedup_lookup_live(&live_entries, 1, 0x9999, 0, 1, 3, None, cur).unwrap_or(999) as u64);
    let dl_flat = bench_ns(2000, 15, || dedup_lookup_soa_rust(&soa, &q_miss).unwrap_or(999) as u64);
    let dl_blood = bench_ns(2000, 15, || bp::dedup_lookup(&soa.u64s, &soa.u32s, soa.len, &q_miss).unwrap_or(999) as u64);
    print_row("dedup_lookup_128_miss", (dl_live.0, dl_live.1, dl_live.2), (dl_flat.0, dl_flat.1, dl_flat.2), (dl_blood.0, dl_blood.1, dl_blood.2));

    let dh_live = bench_ns(2000, 15, || dedup_lookup_live(&live_entries, 1, q_hit[0], q_hit[1], 1, 3, None, cur).unwrap_or(999) as u64);
    let dh_flat = bench_ns(2000, 15, || dedup_lookup_soa_rust(&soa, &q_hit).unwrap_or(999) as u64);
    let dh_blood = bench_ns(2000, 15, || bp::dedup_lookup(&soa.u64s, &soa.u32s, soa.len, &q_hit).unwrap_or(999) as u64);
    print_row("dedup_lookup_128_hit64", (dh_live.0, dh_live.1, dh_live.2), (dh_flat.0, dh_flat.1, dh_flat.2), (dh_blood.0, dh_blood.1, dh_blood.2));

    for &wn in &[1usize, 4, 16] {
        let writes: Vec<(u64, u64)> = (0..wn).map(|k| (0x7100_0000_0000u64 + (k as u64 * 7 + 3) * 0x1000, 0x80)).collect();
        let w_pairs: Vec<u64> = writes.iter().flat_map(|&(s, l)| [s, l]).collect();
        let mut kl = [0u64; 2];
        let mut kf = [0u64; 2];
        let mut kb = [0u64; 2];
        let cl = dedup_invalidate_live(&live_entries, &writes, false, &mut kl);
        let cf = dedup_invalidate_soa_rust(&soa, &w_pairs, wn, false, &mut kf);
        let cb = bp::dedup_invalidate(&soa.u64s, &soa.flags, soa.len, &w_pairs, wn, false, &mut kb);
        assert_eq!((cl, kl), (cf, kf));
        assert_eq!((cl, kl), (cb, kb));

        let il = bench_ns(1000, 15, || dedup_invalidate_live(&live_entries, &writes, false, &mut kl) as u64);
        let ifl = bench_ns(1000, 15, || dedup_invalidate_soa_rust(&soa, &w_pairs, wn, false, &mut kf) as u64);
        let ib = bench_ns(1000, 15, || bp::dedup_invalidate(&soa.u64s, &soa.flags, soa.len, &w_pairs, wn, false, &mut kb) as u64);
        print_row(&format!("dedup_inval_128_w{wn}"), (il.0, il.1, il.2), (ifl.0, ifl.1, ifl.2), (ib.0, ib.1, ib.2));
    }

    println!();
    // --- 3. Hoist anchor + apply ---
    let mut tags = vec![0u8; 4096];
    let mut batch_starts = Vec::new();
    let mut i = 0;
    while i + 64 < tags.len() {
        tags[i] = 0x02 | 0x04 | 0x08;
        let pass_len = 20 + (rng.next() as usize % 36);
        for j in 1..pass_len {
            tags[i + j] = if j % 11 == 0 { 0x01 } else if j % 3 == 0 { 0x08 } else { 0x00 };
        }
        batch_starts.push(i + pass_len - 1);
        tags[i + pass_len] = 0x02;
        i += pass_len + 1;
    }
    for &st in &batch_starts {
        assert_eq!(hoist_anchor_rust(&tags, st), bp::hoist_anchor(&tags, st));
    }
    let hl_live = bench_ns(400, 15, || hoist_live_apply_sim(&tags, &batch_starts) as u64);
    let hl_flat = bench_ns(400, 15, || {
        let first_bt = tags.iter().position(|&t| (t & 0x04) != 0).unwrap_or(usize::MAX);
        let mut s = 0usize;
        for &st in &batch_starts {
            let to = hoist_anchor_rust(&tags, st);
            if to != st && st > first_bt && hoist_has_opens_rust(&tags, to, st) { s += to; }
        }
        s as u64
    });
    let hl_blood = bench_ns(400, 15, || {
        let first_bt = tags.iter().position(|&t| (t & 0x04) != 0).unwrap_or(usize::MAX);
        let mut s = 0usize;
        for &st in &batch_starts {
            let to = bp::hoist_anchor(&tags, st);
            if to != st && st > first_bt && bp::hoist_has_opens(&tags, to, st) { s += to; }
        }
        s as u64
    });
    print_row("hoist_apply_4096cmds", (hl_live.0, hl_live.1, hl_live.2), (hl_flat.0, hl_flat.1, hl_flat.2), (hl_blood.0, hl_blood.1, hl_blood.2));

    let ha_flat = bench_ns(500, 15, || batch_starts.iter().map(|&st| hoist_anchor_rust(&tags, st)).sum::<usize>() as u64);
    let ha_blood = bench_ns(500, 15, || batch_starts.iter().map(|&st| bp::hoist_anchor(&tags, st)).sum::<usize>() as u64);
    print_row("hoist_anchor_only", (ha_flat.0, ha_flat.1, ha_flat.2), (ha_flat.0, ha_flat.1, ha_flat.2), (ha_blood.0, ha_blood.1, ha_blood.2));

    println!();
    // --- 4. writes::scan ---
    let mut id_class = vec![0u8; 16384];
    for &n_ins in &[128usize, 1024, 4096] {
        let spv = build_spirv(n_ins, false);
        assert_eq!(writes_scan_live(&spv), writes_scan_flat_rust(&spv, &mut id_class));
        assert_eq!(Some(writes_scan_live(&spv)), bp::spirv_writes(&spv, &mut id_class));
        let wl = bench_ns(300, 15, || { let (p, im) = writes_scan_live(&spv); u64::from(p) | (u64::from(im) << 1) });
        let wf = bench_ns(300, 15, || { let (p, im) = writes_scan_flat_rust(&spv, &mut id_class); u64::from(p) | (u64::from(im) << 1) });
        let wb = bench_ns(300, 15, || { let (p, im) = bp::spirv_writes(&spv, &mut id_class).unwrap(); u64::from(p) | (u64::from(im) << 1) });
        print_row(&format!("writes_scan_{n_ins}ins"), (wl.0, wl.1, wl.2), (wf.0, wf.1, wf.2), (wb.0, wb.1, wb.2));
    }
    // Verify out-of-order SPIR-V fallback parity.
    let ooo_spv = vec![0x0723_0203u32, 0x0001_0500, 0, 100, 0, 0x0003_003e, 4, 9, 0x0004_003b, 2, 4, 6, 0x0004_0020, 2, 6, 1];
    assert_eq!(Some(writes_scan_live(&ooo_spv)), bp::spirv_writes(&ooo_spv, &mut id_class));
}
