// Strong 8-core Rust + AVX2 + BMI2 single-file entry for the One Billion Row Challenge (1BRC).
// Compiled with: rustc -C opt-level=3 -C lto=thin -C codegen-units=1 -C target-cpu=x86-64-v3 -C panic=abort rust_1brc.rs -o rust_1brc
use std::arch::x86_64::{_mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi8, __m256i};
use std::cmp::Ordering;
use std::env;
use std::fs::File;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrd};
use std::thread;

const TABLE_BITS: usize = 14;
const TABLE_SIZE: usize = 1 << TABLE_BITS;
const TABLE_MASK: usize = TABLE_SIZE - 1;
const SEGMENT_BYTES: usize = 1 << 21;

unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Entry {
    w0: u64,
    w1: u64,
    sum: i64,
    count: u64,
    key_off: u32,
    key_len: u32,
    min: i32,
    max: i32,
    tail_word: u64,
    pad: u64,
}

impl Entry {
    #[inline(always)]
    const fn empty() -> Self {
        Self {
            w0: 0,
            w1: 0,
            sum: 0,
            count: 0,
            key_off: 0,
            key_len: 0,
            min: 9999,
            max: -9999,
            tail_word: 0,
            pad: 0,
        }
    }
}

struct WorkerTable {
    slots: Box<[Entry]>,
    names: Vec<u8>,
    used: Vec<u32>,
}

impl WorkerTable {
    fn new() -> Self {
        Self {
            slots: vec![Entry::empty(); TABLE_SIZE].into_boxed_slice(),
            names: Vec::with_capacity(65536),
            used: Vec::with_capacity(512),
        }
    }
}

#[derive(Clone, Copy)]
struct StationRow {
    name_off: u32,
    name_len: u32,
    min: i32,
    max: i32,
    sum: i64,
    count: u64,
}

#[inline(always)]
fn load_u64_le(data: &[u8], at: usize) -> u64 {
    unsafe { (data.as_ptr().add(at) as *const u64).read_unaligned() }
}

#[inline(always)]
fn mask64_semi(data: &[u8], at: usize) -> u64 {
    unsafe {
        let p = data.as_ptr().add(at);
        let semi = _mm256_set1_epi8(b';' as i8);
        let v0 = _mm256_loadu_si256(p as *const __m256i);
        let v1 = _mm256_loadu_si256(p.add(32) as *const __m256i);
        let m0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, semi)) as u32;
        let m1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, semi)) as u32;
        (m0 as u64) | ((m1 as u64) << 32)
    }
}

#[inline(always)]
fn hash_words(w0: u64, w1: u64, name_len: usize) -> usize {
    let h = w0.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ w1.wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (name_len as u64);
    ((h ^ (h >> 29) ^ (h >> 15)) as usize) & TABLE_MASK
}

#[inline(always)]
fn load_prefix_fast(data: &[u8], row_start: usize, name_len: usize) -> (u64, u64) {
    let n = name_len.min(8);
    let tail = name_len.saturating_sub(8);
    let off = tail.min(8);
    let mask = u64::MAX >> (((8 - n) << 3) & 63);
    let w0 = load_u64_le(data, row_start) & mask;
    let w1 = load_u64_le(data, row_start + off) & mask;
    (w0, w1)
}

fn load_prefix_tail(data: &[u8], row_start: usize, name_len: usize) -> (u64, u64) {
    let n = name_len.min(8);
    let tail = name_len.saturating_sub(8);
    let off = tail.min(8);
    let (mut w0, mut w1) = (0u64, 0u64);
    for i in 0..n {
        w0 |= (data[row_start + i] as u64) << (i << 3);
        w1 |= (data[row_start + off + i] as u64) << (i << 3);
    }
    (w0, w1)
}

#[inline(always)]
fn parse_temp_fast(nw: u64) -> (i32, usize) {
    let dec_pos = (!nw & 0x1010_1000).trailing_zeros() as u64;
    let shift = 28 - dec_pos;
    let signed_u = 0u64.wrapping_sub(((!nw) >> 4) & 1);
    let design_mask = !(signed_u & 0xff);
    let digits = ((nw & design_mask) << shift) & 0x0f00_0f0f00;
    let abs_val = ((digits.wrapping_mul(0x640a_0001)) >> 32) & 0x3ff;
    let val_u = (abs_val ^ signed_u).wrapping_sub(signed_u);
    (val_u as i32, ((dec_pos >> 3) + 4) as usize)
}

fn parse_temp_tail(data: &[u8], from: usize, end: usize) -> (i32, usize) {
    let mut p = from;
    let mut neg = false;
    if p < end && data[p] == b'-' {
        neg = true;
        p += 1;
    }
    let mut acc = 0i32;
    while p < end {
        let b = data[p];
        p += 1;
        if b == b'\n' {
            break;
        }
        if b.is_ascii_digit() {
            acc = acc * 10 + (b - b'0') as i32;
        }
    }
    (if neg { -acc } else { acc }, p)
}

#[inline(always)]
fn snap_after_nl(data: &[u8], pos: usize) -> usize {
    if pos == 0 {
        return 0;
    }
    if pos >= data.len() {
        return data.len();
    }
    match data[pos..].iter().position(|&b| b == b'\n') {
        Some(rel) => pos + rel + 1,
        None => data.len(),
    }
}

#[cold]
#[inline(never)]
fn record_slow(
    wt: &mut WorkerTable,
    data: &[u8],
    row_start: usize,
    semi_pos: usize,
    name_len: usize,
    w0: u64,
    w1: u64,
    start_idx: usize,
    temp: i32,
) {
    let tail_word = if name_len > 16 { load_u64_le(data, semi_pos - 8) } else { 0 };
    let len32 = name_len as u32;
    let mut idx = start_idx & TABLE_MASK;
    loop {
        let e = unsafe { wt.slots.get_unchecked_mut(idx) };
        if e.key_len == len32 && e.w0 == w0 && e.w1 == w1 {
            if name_len <= 16
                || (e.tail_word == tail_word
                    && (name_len <= 24
                        || wt.names[e.key_off as usize + 16..e.key_off as usize + name_len - 8]
                            == data[row_start + 16..row_start + name_len - 8]))
            {
                if temp < e.min {
                    e.min = temp;
                }
                if temp > e.max {
                    e.max = temp;
                }
                e.sum += temp as i64;
                e.count += 1;
                return;
            }
        } else if e.key_len == 0 {
            let off32 = wt.names.len() as u32;
            wt.names.extend_from_slice(&data[row_start..row_start + name_len]);
            wt.used.push(idx as u32);
            *e = Entry {
                w0,
                w1,
                sum: temp as i64,
                count: 1,
                key_off: off32,
                key_len: len32,
                min: temp,
                max: temp,
                tail_word,
                pad: 0,
            };
            return;
        }
        idx = (idx + 1) & TABLE_MASK;
    }
}

fn scan_range(wt: &mut WorkerTable, data: &[u8], start: usize, end: usize) {
    let mut base = start;
    let mut row_start = start;
    let file_len = data.len();
    while base + 64 <= end && base + 80 <= file_len {
        let mut semis = mask64_semi(data, base);
        while semis != 0 {
            let semi_pos = base + semis.trailing_zeros() as usize;
            semis &= semis - 1;
            let name_len = semi_pos - row_start;
            let (w0, w1) = load_prefix_fast(data, row_start, name_len);
            let (temp, adv) = parse_temp_fast(load_u64_le(data, semi_pos + 1));
            let idx = hash_words(w0, w1, name_len);
            let e = unsafe { wt.slots.get_unchecked_mut(idx) };
            if name_len <= 16 && e.key_len == name_len as u32 && e.w0 == w0 && e.w1 == w1 {
                if temp < e.min { e.min = temp; }
                if temp > e.max { e.max = temp; }
                e.sum += temp as i64;
                e.count += 1;
            } else {
                record_slow(wt, data, row_start, semi_pos, name_len, w0, w1, idx, temp);
            }
            row_start = semi_pos + adv;
        }
        base += 64;
    }

    while row_start < end {
        let Some(rel) = data[row_start..end].iter().position(|&b| b == b';') else { break };
        let semi_pos = row_start + rel;
        let name_len = semi_pos - row_start;
        let (w0, w1) = if row_start + 16 <= file_len {
            load_prefix_fast(data, row_start, name_len)
        } else {
            load_prefix_tail(data, row_start, name_len)
        };
        let (temp, next_row) = if semi_pos + 9 <= file_len {
            let (t, adv) = parse_temp_fast(load_u64_le(data, semi_pos + 1));
            (t, semi_pos + adv)
        } else {
            parse_temp_tail(data, semi_pos + 1, end)
        };
        let idx = hash_words(w0, w1, name_len);
        record_slow(wt, data, row_start, semi_pos, name_len, w0, w1, idx, temp);
        row_start = next_row;
    }
}

fn merge_into(dst: &mut WorkerTable, src_e: Entry, src_names: &[u8]) {
    let name_len = src_e.key_len as usize;
    let src_off = src_e.key_off as usize;
    let mut idx = hash_words(src_e.w0, src_e.w1, name_len);
    loop {
        let e = &mut dst.slots[idx];
        if e.key_len == src_e.key_len && e.w0 == src_e.w0 && e.w1 == src_e.w1 {
            if name_len <= 16
                || (e.tail_word == src_e.tail_word
                    && (name_len <= 24
                        || dst.names[e.key_off as usize + 16..e.key_off as usize + name_len - 8]
                            == src_names[src_off + 16..src_off + name_len - 8]))
            {
                if src_e.min < e.min {
                    e.min = src_e.min;
                }
                if src_e.max > e.max {
                    e.max = src_e.max;
                }
                e.sum += src_e.sum;
                e.count += src_e.count;
                return;
            }
        } else if e.key_len == 0 {
            let off32 = dst.names.len() as u32;
            dst.names.extend_from_slice(&src_names[src_off..src_off + name_len]);
            dst.used.push(idx as u32);
            *e = Entry { key_off: off32, ..src_e };
            return;
        }
        idx = (idx + 1) & TABLE_MASK;
    }
}

#[inline(always)]
fn round_half_to_pos_inf(x: f64) -> i64 {
    let t = x.trunc();
    let f = x - t;
    if f >= 0.5 {
        t as i64 + 1
    } else if f < -0.5 {
        t as i64 - 1
    } else {
        t as i64
    }
}

fn push_tenths(out: &mut Vec<u8>, tenths: i64) {
    let mut v = tenths;
    if v < 0 {
        out.push(b'-');
        v = -v;
    }
    let whole = v / 10;
    let frac = (v % 10) as u8;
    if whole >= 100 {
        out.push(b'0' + (whole / 100) as u8);
        out.push(b'0' + ((whole / 10) % 10) as u8);
        out.push(b'0' + (whole % 10) as u8);
    } else if whole >= 10 {
        out.push(b'0' + (whole / 10) as u8);
        out.push(b'0' + (whole % 10) as u8);
    } else {
        out.push(b'0' + whole as u8);
    }
    out.push(b'.');
    out.push(b'0' + frac);
}

fn main() {
    let path = env::args().nth(1).unwrap_or_else(|| "./measurements.txt".to_string());
    let file = File::open(&path).expect("open");
    let len = file.metadata().expect("metadata").len() as usize;
    if len == 0 {
        std::io::stdout().write_all(b"{}\n").unwrap();
        return;
    }

    let ptr = unsafe {
        mmap(
            std::ptr::null_mut(),
            len,
            PROT_READ,
            MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        )
    };
    drop(file);
    assert!((ptr as isize) != -1, "mmap failed");
    let data: &[u8] = unsafe { std::slice::from_raw_parts(ptr, len) };

    let ncpu = thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(64);
    let num_segs = ((len - 1) / SEGMENT_BYTES + 1) as u64;
    let workers = (num_segs as usize).min(ncpu);
    let next_seg = AtomicU64::new(0);

    let mut tables: Vec<WorkerTable> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for _ in 1..workers {
            handles.push(s.spawn(|| {
                let mut wt = WorkerTable::new();
                loop {
                    let seg = next_seg.fetch_add(1, AtomicOrd::AcqRel);
                    if seg >= num_segs {
                        break;
                    }
                    let nom_lo = (seg as usize) * SEGMENT_BYTES;
                    let nom_hi = (nom_lo + SEGMENT_BYTES).min(len);
                    let lo = snap_after_nl(data, nom_lo);
                    let hi = snap_after_nl(data, nom_hi);
                    if lo < hi {
                        scan_range(&mut wt, data, lo, hi);
                    }
                }
                wt
            }));
        }
        let mut wt0 = WorkerTable::new();
        loop {
            let seg = next_seg.fetch_add(1, AtomicOrd::AcqRel);
            if seg >= num_segs {
                break;
            }
            let nom_lo = (seg as usize) * SEGMENT_BYTES;
            let nom_hi = (nom_lo + SEGMENT_BYTES).min(len);
            let lo = snap_after_nl(data, nom_lo);
            let hi = snap_after_nl(data, nom_hi);
            if lo < hi {
                scan_range(&mut wt0, data, lo, hi);
            }
        }
        let mut out = Vec::with_capacity(workers);
        out.push(wt0);
        for h in handles {
            out.push(h.join().unwrap());
        }
        out
    });

    unsafe {
        munmap(ptr, len);
    }

    let mut acc = tables.pop().unwrap();
    for wt in tables {
        for &sidx in &wt.used {
            merge_into(&mut acc, wt.slots[sidx as usize], &wt.names);
        }
    }

    let mut rows: Vec<StationRow> = acc
        .used
        .iter()
        .map(|&idx| {
            let e = acc.slots[idx as usize];
            StationRow {
                name_off: e.key_off,
                name_len: e.key_len,
                min: e.min,
                max: e.max,
                sum: e.sum,
                count: e.count,
            }
        })
        .collect();

    rows.sort_unstable_by(|a, b| -> Ordering {
        let sa = &acc.names[a.name_off as usize..(a.name_off + a.name_len) as usize];
        let sb = &acc.names[b.name_off as usize..(b.name_off + b.name_len) as usize];
        sa.cmp(sb)
    });

    let mut out = Vec::with_capacity(rows.len() * 48 + 16);
    out.push(b'{');
    for (i, r) in rows.iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(b", ");
        }
        out.extend_from_slice(&acc.names[r.name_off as usize..(r.name_off + r.name_len) as usize]);
        out.push(b'=');
        push_tenths(&mut out, r.min as i64);
        out.push(b'/');
        let mean_unrounded = (r.sum as f64 / 10.0) / (r.count as f64);
        let mean_tenths = round_half_to_pos_inf(mean_unrounded * 10.0);
        push_tenths(&mut out, mean_tenths);
        out.push(b'/');
        push_tenths(&mut out, r.max as i64);
    }
    out.extend_from_slice(b"}\n");
    std::io::stdout().write_all(&out).unwrap();
}