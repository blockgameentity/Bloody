// Reference Rust implementations for the `vk_sanitize` benchmark.

const MAX_ENTRIES: usize = 1024;
const COUNT_AT_W: usize = 4096;
const HOT_AT_W: usize = 4098;
const DIR_AT_W: usize = 4160;
const BUCKETS: usize = 8192;
const CELLS_AT_W: usize = 12352;
const CELL_WORDS: usize = 4;
const CELLS_LEN_W: usize = BUCKETS * CELL_WORDS;
const TABLE_WORDS: usize = CELLS_AT_W + CELLS_LEN_W;
const BUCKET_BITS: u32 = 23;
const PAGE_BITS: u32 = 16;
const SEARCH: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    base: u64,
    span: u64,
}

impl Range {
    #[inline]
    fn end(self) -> u64 {
        self.base + self.span
    }
    #[inline]
    fn contains(self, addr: u64, span: u64) -> bool {
        if span == 0 {
            return false;
        }
        let Some(end) = addr.checked_add(span) else {
            return false;
        };
        self.base <= addr && end <= self.end()
    }
}

#[inline(never)]
fn live_contains_batch(ranges: &[Range], addrs: &[u64], spans: &[u64], out: &mut [u8]) {
    for i in 0..addrs.len() {
        let a = addrs[i];
        let s = spans[i];
        let ok = if s == 0 || a.checked_add(s).is_none() {
            false
        } else {
            let at = ranges.partition_point(|r| r.end() <= a);
            ranges.get(at).is_some_and(|r| r.contains(a, s))
        };
        out[i] = u8::from(ok);
    }
}

#[inline(never)]
fn safe_rust_contains_scan(bases: &[u64], ends: &[u64], addrs: &[u64], spans: &[u64], out: &mut [u8]) {
    let n = bases.len().min(ends.len());
    for q in 0..addrs.len() {
        let a = addrs[q];
        let eq = a.wrapping_add(spans[q]);
        if eq <= a {
            out[q] = 0;
            continue;
        }
        let mut hit = 0u8;
        let bc = bases[..n].chunks_exact(4);
        let ec = ends[..n].chunks_exact(4);
        let rem_b = bc.remainder();
        let rem_e = ec.remainder();
        for (b, e) in bc.zip(ec) {
            let m = ((b[0] <= a) & (eq <= e[0]))
                | ((b[1] <= a) & (eq <= e[1]))
                | ((b[2] <= a) & (eq <= e[2]))
                | ((b[3] <= a) & (eq <= e[3]));
            if m {
                hit = 1;
                break;
            }
        }
        if hit == 0 {
            for (&b, &e) in rem_b.iter().zip(rem_e.iter()) {
                if b <= a && eq <= e {
                    hit = 1;
                    break;
                }
            }
        }
        out[q] = hit;
    }
}

#[inline(never)]
fn safe_rust_contains_bsearch(bases: &[u64], ends: &[u64], addrs: &[u64], spans: &[u64], out: &mut [u8]) {
    let n = bases.len().min(ends.len());
    if n == 0 {
        out[..addrs.len()].fill(0);
        return;
    }
    if n == 1 {
        let (b, e) = (bases[0], ends[0]);
        for q in 0..addrs.len() {
            let a = addrs[q];
            let eq = a.wrapping_add(spans[q]);
            out[q] = u8::from(eq > a && b <= a && eq <= e);
        }
        return;
    }
    let hi_bit = 63 - (n - 1).leading_zeros();
    let step = 1usize << hi_bit;
    let tail = n - step;
    let b_tail = bases[tail];
    let mut q = 0usize;
    while q + 4 <= addrs.len() {
        let (a0, a1, a2, a3) = (addrs[q], addrs[q + 1], addrs[q + 2], addrs[q + 3]);
        let (e0, e1, e2, e3) = (
            a0.wrapping_add(spans[q]),
            a1.wrapping_add(spans[q + 1]),
            a2.wrapping_add(spans[q + 2]),
            a3.wrapping_add(spans[q + 3]),
        );
        let mut lo0 = if b_tail <= a0 { tail } else { 0 };
        let mut lo1 = if b_tail <= a1 { tail } else { 0 };
        let mut lo2 = if b_tail <= a2 { tail } else { 0 };
        let mut lo3 = if b_tail <= a3 { tail } else { 0 };
        let mut b = hi_bit;
        while b > 0 {
            let nb = b - 1;
            let s = 1usize << nb;
            let (m0, m1, m2, m3) = (lo0 + s, lo1 + s, lo2 + s, lo3 + s);
            if m0 >= n || m1 >= n || m2 >= n || m3 >= n {
                break;
            }
            lo0 += usize::from(bases[m0] <= a0) << nb;
            lo1 += usize::from(bases[m1] <= a1) << nb;
            lo2 += usize::from(bases[m2] <= a2) << nb;
            lo3 += usize::from(bases[m3] <= a3) << nb;
            b = nb;
        }
        out[q] = u8::from(e0 > a0 && bases[lo0] <= a0 && e0 <= ends[lo0]);
        out[q + 1] = u8::from(e1 > a1 && bases[lo1] <= a1 && e1 <= ends[lo1]);
        out[q + 2] = u8::from(e2 > a2 && bases[lo2] <= a2 && e2 <= ends[lo2]);
        out[q + 3] = u8::from(e3 > a3 && bases[lo3] <= a3 && e3 <= ends[lo3]);
        q += 4;
    }
    while q < addrs.len() {
        let a = addrs[q];
        let eq = a.wrapping_add(spans[q]);
        let mut lo = if b_tail <= a { tail } else { 0 };
        let mut b = hi_bit;
        while b > 0 && lo + (1usize << (b - 1)) < n {
            b -= 1;
            let mid = lo + (1usize << b);
            lo += usize::from(bases[mid] <= a) << b;
        }
        out[q] = u8::from(eq > a && bases[lo] <= a && eq <= ends[lo]);
        q += 1;
    }
}

#[inline(never)]
fn safe_rust_contains_dir(
    bases: &[u64],
    ends: &[u64],
    dir: &[u32],
    addrs: &[u64],
    spans: &[u64],
    out: &mut [u8],
) {
    let n = bases.len().min(ends.len());
    if n == 0 {
        out[..addrs.len()].fill(0);
        return;
    }
    for q in 0..addrs.len() {
        let a = addrs[q];
        let eq = a.wrapping_add(spans[q]);
        if eq <= a {
            out[q] = 0;
            continue;
        }
        let bi = ((a >> BUCKET_BITS) as usize).min(BUCKETS - 1);
        let w = dir[bi];
        let mut at = (w & 0xffff) as usize;
        let past = (w >> 16) as usize;
        let mut len = past - at;
        while len > 1 {
            let half = len >> 1;
            let mid = at + half;
            if mid < n && bases[mid] <= a {
                at = mid;
            }
            len -= half;
        }
        out[q] = u8::from(at < n && bases[at] <= a && eq <= ends[at]);
    }
}

#[inline]
fn bucket(addr: u64) -> usize {
    ((addr >> BUCKET_BITS) as usize).min(BUCKETS - 1)
}

#[inline(never)]
fn live_dir_write(bases: &[u64], out: &mut [u32]) {
    let mut it = bases.iter().copied().peekable();
    let mut before_end = 0u32;
    for (k, word) in out.iter_mut().enumerate() {
        let start = (k as u64) << BUCKET_BITS;
        let end = if k + 1 == BUCKETS { u64::MAX } else { start + (1 << BUCKET_BITS) };
        let mut at_start = before_end;
        while let Some(&base) = it.peek() {
            if base >= end && k + 1 != BUCKETS {
                break;
            }
            it.next();
            before_end += 1;
            if base <= start {
                at_start = before_end;
            }
        }
        let first = at_start.saturating_sub(1);
        let past = before_end.max(first + u32::from(before_end != 0));
        *word = first | (past << 16);
    }
}

#[inline(never)]
fn safe_rust_dir_write(bases: &[u64], out: &mut [u32]) {
    let n = bases.len();
    let mut idx = 0usize;
    let mut cur_k = 0usize;
    while idx < n {
        let next_k = bucket(bases[idx]);
        if next_k > cur_k {
            let f_run = idx.saturating_sub(1) as u32;
            let fill = f_run | ((idx as u32) << 16);
            out[cur_k..next_k].fill(fill);
            cur_k = next_k;
        }
        let start = (cur_k as u64) << BUCKET_BITS;
        let end = start + (1u64 << BUCKET_BITS);
        let is_last = cur_k + 1 == BUCKETS;
        let mut at_start = idx;
        while idx < n {
            let b = bases[idx];
            if !is_last && b >= end {
                break;
            }
            idx += 1;
            if b <= start {
                at_start = idx;
            }
        }
        let first = at_start.saturating_sub(1) as u32;
        let past = (idx as u32).max(first + u32::from(idx != 0));
        out[cur_k] = first | (past << 16);
        cur_k += 1;
    }
    if cur_k < BUCKETS {
        let f_tail = idx.saturating_sub(1) as u32;
        let fill = f_tail | ((idx as u32) << 16);
        out[cur_k..BUCKETS].fill(fill);
    }
}

#[inline(never)]
fn live_hot2(ranges: &[Range]) -> [Option<Range>; 2] {
    let mut top: [Option<Range>; 2] = [None; 2];
    for &r in ranges {
        let better = |cand: Range, cur: Range| {
            cand.span > cur.span || (cand.span == cur.span && cand.base < cur.base)
        };
        if top[0].is_none_or(|cur| better(r, cur)) {
            top[1] = top[0];
            top[0] = Some(r);
        } else if top[1].is_none_or(|cur| better(r, cur)) {
            top[1] = Some(r);
        }
    }
    top
}

#[inline(never)]
fn safe_rust_hot2(bases: &[u64], spans: &[u64]) -> (Option<(u64, u64)>, Option<(u64, u64)>) {
    let n = bases.len().min(spans.len());
    let (mut h0, mut h1) = (false, false);
    let (mut b0, mut s0, mut b1, mut s1) = (0u64, 0u64, 0u64, 0u64);
    let mut i = 0usize;
    while i + 4 <= n {
        let any = !h1
            || spans[i] >= s1
            || spans[i + 1] >= s1
            || spans[i + 2] >= s1
            || spans[i + 3] >= s1;
        if any {
            for k in 0..4 {
                let (b, s) = (bases[i + k], spans[i + k]);
                if !h0 || s > s0 || (s == s0 && b < b0) {
                    h1 = h0; b1 = b0; s1 = s0; h0 = true; b0 = b; s0 = s;
                } else if !h1 || s > s1 || (s == s1 && b < b1) {
                    h1 = true; b1 = b; s1 = s;
                }
            }
        }
        i += 4;
    }
    while i < n {
        let (b, s) = (bases[i], spans[i]);
        if !h0 || s > s0 || (s == s0 && b < b0) {
            h1 = h0; b1 = b0; s1 = s0; h0 = true; b0 = b; s0 = s;
        } else if !h1 || s > s1 || (s == s1 && b < b1) {
            h1 = true; b1 = b; s1 = s;
        }
        i += 1;
    }
    (h0.then_some((b0, b0 + s0)), h1.then_some((b1, b1 + s1)))
}

#[inline(never)]
fn live_write_cells(ranges: &[Range], out: &mut [u32]) {
    out.fill(0);
    for r in ranges {
        let end = r.base + r.span;
        let whole = (r.base | end) & ((1 << PAGE_BITS) - 1) == 0 && end >> 48 == 0;
        let pair = [(r.base >> PAGE_BITS) as u32, (r.span >> PAGE_BITS) as u32];
        for k in bucket(r.base)..=bucket(end - 1) {
            let cell = &mut out[k * CELL_WORDS..][..CELL_WORDS];
            if whole && cell[1] == 0 {
                cell[..2].copy_from_slice(&pair);
            } else if whole && cell[3] == 0 && cell[2] != SEARCH {
                cell[2..].copy_from_slice(&pair);
            } else {
                let widest = [[cell[0], cell[1]], [cell[2], cell[3]], if whole { pair } else { [0, 0] }]
                    .into_iter()
                    .max_by_key(|p| p[1])
                    .unwrap_or_default();
                cell[..2].copy_from_slice(&widest);
                cell[2..].copy_from_slice(&[SEARCH, 0]);
            }
        }
    }
    out[(BUCKETS - 1) * CELL_WORDS..].copy_from_slice(&[0, 0, SEARCH, 0]);
}

#[inline(never)]
fn live_encode_words(ranges: &[Range], bases: &[u64], out: &mut [u32]) {
    out.fill(0);
    for (i, r) in ranges.iter().enumerate() {
        let at = i * 4;
        out[at] = r.base as u32;
        out[at + 1] = (r.base >> 32) as u32;
        out[at + 2] = r.span as u32;
        out[at + 3] = (r.span >> 32) as u32;
    }
    out[COUNT_AT_W] = ranges.len() as u32;
    for (i, r) in live_hot2(ranges).into_iter().enumerate() {
        if let Some(r) = r {
            let at = HOT_AT_W + i * 4;
            let end = r.end();
            out[at] = r.base as u32;
            out[at + 1] = (r.base >> 32) as u32;
            out[at + 2] = end as u32;
            out[at + 3] = (end >> 32) as u32;
        }
    }
    let (dir, cells) = out[DIR_AT_W..].split_at_mut(BUCKETS);
    live_dir_write(bases, dir);
    live_write_cells(ranges, cells);
}

#[inline(never)]
fn safe_rust_encode_words(bases: &[u64], spans: &[u64], out: &mut [u32]) {
    let n = bases.len();
    for i in 0..n {
        let at = i * 4;
        out[at] = bases[i] as u32;
        out[at + 1] = (bases[i] >> 32) as u32;
        out[at + 2] = spans[i] as u32;
        out[at + 3] = (spans[i] >> 32) as u32;
    }
    out[n * 4..DIR_AT_W].fill(0);
    out[COUNT_AT_W] = n as u32;
    let mut top: [(u64, u64); 2] = [(0, 0); 2];
    let (mut h0, mut h1) = (false, false);
    for i in 0..n {
        let (b, s) = (bases[i], spans[i]);
        if !h0 || s > top[0].1 || (s == top[0].1 && b < top[0].0) {
            top[1] = top[0];
            h1 = h0;
            top[0] = (b, s);
            h0 = true;
        } else if !h1 || s > top[1].1 || (s == top[1].1 && b < top[1].0) {
            top[1] = (b, s);
            h1 = true;
        }
    }
    if h0 {
        let (b, s) = top[0];
        let e = b + s;
        out[HOT_AT_W..HOT_AT_W + 4].copy_from_slice(&[b as u32, (b >> 32) as u32, e as u32, (e >> 32) as u32]);
    }
    if h1 {
        let (b, s) = top[1];
        let e = b + s;
        out[HOT_AT_W + 4..HOT_AT_W + 8].copy_from_slice(&[b as u32, (b >> 32) as u32, e as u32, (e >> 32) as u32]);
    }
    let (dir, cells) = out[DIR_AT_W..].split_at_mut(BUCKETS);
    safe_rust_dir_write(bases, dir);
    cells[..CELLS_LEN_W].fill(0);
    for i in 0..n {
        let (base, span) = (bases[i], spans[i]);
        let end = base + span;
        let whole = (base | end) & ((1 << PAGE_BITS) - 1) == 0 && end >> 48 == 0;
        let pair = [(base >> PAGE_BITS) as u32, (span >> PAGE_BITS) as u32];
        for k in bucket(base)..=bucket(end - 1) {
            let co = k * CELL_WORDS;
            let (c0, c1, c2, c3) = (cells[co], cells[co + 1], cells[co + 2], cells[co + 3]);
            if whole && c1 == 0 {
                cells[co] = pair[0];
                cells[co + 1] = pair[1];
            } else if whole && c3 == 0 && c2 != SEARCH {
                cells[co + 2] = pair[0];
                cells[co + 3] = pair[1];
            } else {
                let w2 = if whole { pair } else { [0, 0] };
                let (mut bp, mut bs) = (c0, c1);
                if c3 >= bs {
                    bp = c2;
                    bs = c3;
                }
                if w2[1] >= bs {
                    bp = w2[0];
                }
                cells[co] = bp;
                cells[co + 1] = if w2[1] >= bs { w2[1] } else { bs };
                cells[co + 2] = SEARCH;
                cells[co + 3] = 0;
            }
        }
    }
    cells[(BUCKETS - 1) * CELL_WORDS..][..CELL_WORDS].copy_from_slice(&[0, 0, SEARCH, 0]);
}
