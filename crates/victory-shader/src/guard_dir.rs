//! The guard table's bucket directory: which entries can hold an address, in one word.
//!
//! The pointer guard finds the imported range that holds an address (`victory_vulkan::sanitize` writes the table,
//! `emitter::ptr_reach` and `emitter::ptr_regs` read it). A live run has ~600 ranges, so the binary search made ten
//! dependent loads for every pointer outside the two widest ranges: about half the GPU time of a small kernel
//! (`G21`, `guard-hit` against `guard-miss`, 2026-12-25). The directory cuts the address space into 8 MiB buckets
//! from address 0 (the driver hands out device addresses from the bottom: a load's imports lie in 0.06..28 GiB); each
//! word names the window of table entries an address in that bucket can belong to. Most windows hold one or two.
//!
//! The answer is the search's own, for every address: the window always holds the last entry whose base is at or
//! below the address, and that entry is the only one that can contain it. The last bucket stands for everything
//! above the directory too, so a high address searches a longer window and is never refused for being high.
//!
//! Beside the window, every bucket has a *cell*: the ranges that overlap it, up to two, as `(first page, pages)` in
//! 64 KiB pages (every import of a load is 64 KiB aligned). Nine lookups in ten are answered by that one 16-byte
//! read. A bucket with more ranges, or with one that is not page aligned, is marked and takes the window search.
//!
//! It is part of the table slot, so it is as immutable as the entries it indexes (`sanitize_publish`).

/// log2 of a bucket's bytes: 8 MiB.
pub const BUCKET_BITS: u32 = 23;

/// Buckets, one `u32` each: 64 GiB of device addresses.
pub const BUCKETS: usize = 8192;

/// Byte offset of the directory in the table slot: past the 1024 entries, the count, the counter and the two hot
/// pairs, on a 256-byte boundary.
pub const DIR_AT: usize = 1024 * 16 + 256;

/// Bytes of the directory.
pub const DIR_BYTES: usize = BUCKETS * 4;

/// Byte offset of the cells, [`CELL_WORDS`] words a bucket.
pub const CELLS_AT: usize = DIR_AT + DIR_BYTES;

/// Words of a cell: two `(first page, pages)` pairs.
pub const CELL_WORDS: usize = 4;

/// Bytes of the cells.
pub const CELLS_BYTES: usize = BUCKETS * CELL_WORDS * 4;

/// log2 of a cell's page: 64 KiB.
pub const PAGE_BITS: u32 = 16;

/// The second pair's first page in a cell that does not hold every range of its bucket: a miss there must search.
pub const SEARCH: u32 = u32::MAX;

/// Writes the cells of the disjoint `(base, span)` ranges at `ranges` into `out`.
///
/// A pair names a whole range, not its part in the bucket, so a hit gives the range's own end. The last bucket also
/// stands for the addresses above the directory, whose pages may not fit a word: it holds no pair and is marked.
pub fn write_cells(ranges: impl IntoIterator<Item = (u64, u64)>, out: &mut [u32]) {
    assert_eq!(out.len(), BUCKETS * CELL_WORDS);
    out.fill(0);
    for (base, span) in ranges {
        let end = base + span;
        let whole = (base | end) & ((1 << PAGE_BITS) - 1) == 0 && end >> 48 == 0;
        let pair = [(base >> PAGE_BITS) as u32, (span >> PAGE_BITS) as u32];
        for k in bucket(base)..=bucket(end - 1) {
            let cell = &mut out[k * CELL_WORDS..][..CELL_WORDS];
            if whole && cell[1] == 0 {
                cell[..2].copy_from_slice(&pair);
            } else if whole && cell[3] == 0 && cell[2] != SEARCH {
                cell[2..].copy_from_slice(&pair);
            } else {
                // One pair stays, the widest: it is the likeliest to be asked for.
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

/// The bucket of `addr`.
pub fn bucket(addr: u64) -> usize {
    ((addr >> BUCKET_BITS) as usize).min(BUCKETS - 1)
}

/// The window a word names: `[first, end)`.
pub fn window(word: u32) -> (u32, u32) {
    (word & 0xffff, word >> 16)
}

/// Writes the directory of the entries at `bases` (ascending) into `out` ([`BUCKETS`] words).
///
/// A word's window starts at the last entry with `base <=` the bucket's first address (entry 0 when there is none)
/// and ends past the last entry with a base inside the bucket; it holds at least one entry unless the table is empty.
pub fn write(bases: impl IntoIterator<Item = u64>, out: &mut [u32]) {
    assert_eq!(out.len(), BUCKETS);
    let mut bases = bases.into_iter().peekable();
    // Entries whose base is below the current bucket's end, and at or below its start.
    let mut before_end = 0u32;
    for (k, word) in out.iter_mut().enumerate() {
        let start = (k as u64) << BUCKET_BITS;
        let end = if k + 1 == BUCKETS { u64::MAX } else { start + (1 << BUCKET_BITS) };
        let mut at_start = before_end;
        while let Some(&base) = bases.peek() {
            // The last bucket takes every remaining entry, one at `u64::MAX` included.
            if base >= end && k + 1 != BUCKETS {
                break;
            }
            bases.next();
            before_end += 1;
            if base <= start {
                at_start = before_end;
            }
        }
        let first = at_start.saturating_sub(1);
        let past = before_end.max(first + u32::from(before_end != 0));
        // No entry at or below this bucket, but some above: the window is entry 0, which the containment test
        // refuses. The word stays 0 (an empty window), which the shader's search reads as entry 0 as well.
        *word = first | past << 16;
    }
    assert!(before_end <= u32::from(u16::MAX));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The search the shader makes over a window: the end of the range holding `addr`, 0 for none, and its steps.
    fn search(table: &[(u64, u64)], dir: &[u32], addr: u64) -> (u64, usize) {
        let (mut at, end) = window(dir[bucket(addr)]);
        let (mut len, mut steps) = (end - at, 0);
        while len > 1 {
            let half = len / 2;
            if table[(at + half) as usize].0 <= addr {
                at += half;
            }
            len -= half;
            steps += 1;
        }
        let (base, span) = table[at as usize];
        (if addr >= base && addr < base + span { base + span } else { 0 }, steps)
    }

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// Sorted, disjoint, never touching; gaps and spans over many scales so buckets hold zero, one and many entries.
    fn table(n: usize, seed: u64, gap_bits: u64) -> Vec<(u64, u64)> {
        let mut next = rng(seed);
        let mut at = next() % (1 << 24);
        (0..n)
            .map(|_| {
                let span = 1 + (next() >> (next() % 24 + 40));
                let entry = (at, span);
                let gap = next() % gap_bits;
                at += span + 1 + next() % (1 << (gap + 1));
                entry
            })
            .collect()
    }

    /// The shader's cell test: the end of the range holding `addr`, `Some(0)` for none, `None` to search.
    fn cell(cells: &[u32], addr: u64) -> Option<u64> {
        let c = &cells[bucket(addr) * CELL_WORDS..][..CELL_WORDS];
        let page = (addr >> PAGE_BITS) as u32;
        for p in [&c[..2], &c[2..]] {
            if page.wrapping_sub(p[0]) < p[1] {
                return Some(u64::from(p[0].wrapping_add(p[1])) << PAGE_BITS);
            }
        }
        (c[2] != SEARCH).then_some(0)
    }

    fn check(t: &[(u64, u64)], seed: u64) {
        check_table(t, seed);
        // The same shape on 64 KiB pages, as imports are; a gap of a page keeps the ranges apart.
        let mut at = 0;
        let paged: Vec<(u64, u64)> = t
            .iter()
            .filter(|r| r.0 + r.1 < 1 << 47)
            .map(|(b, s)| {
                let base = (b >> PAGE_BITS << PAGE_BITS).max(at);
                let span = s.next_multiple_of(1 << PAGE_BITS);
                at = base + span + (1 << PAGE_BITS);
                (base, span)
            })
            .collect();
        check_table(&paged, seed);
    }

    fn check_table(t: &[(u64, u64)], seed: u64) {
        let mut cells = vec![9; BUCKETS * CELL_WORDS];
        write_cells(t.iter().copied(), &mut cells);
        let mut dir = vec![0; BUCKETS];
        write(t.iter().map(|r| r.0), &mut dir);
        let mut next = rng(seed);
        let mut probes = vec![0, 1, u64::MAX, (BUCKETS as u64) << BUCKET_BITS, ((BUCKETS as u64) << BUCKET_BITS) - 1];
        for (base, span) in t {
            let end = base + span;
            for a in [*base, end] {
                let edge = a >> BUCKET_BITS << BUCKET_BITS;
                probes.extend([a.saturating_sub(1), a, a + 1, edge, edge.saturating_sub(1), edge.saturating_add(1 << BUCKET_BITS)]);
            }
        }
        let top = t.last().map_or(1, |r| (r.0 + r.1).saturating_add(1 << 25));
        probes.extend((0..2000).map(|_| next() % top));
        for addr in probes {
            let want = t.iter().find(|(b, s)| addr >= *b && addr < b + s).map_or(0, |(b, s)| b + s);
            assert_eq!(search(t, &dir, addr).0, want, "n={} addr={addr:#x}", t.len());
            assert!(cell(&cells, addr).is_none_or(|end| end == want), "cell: n={} addr={addr:#x}", t.len());
        }
        for w in &dir {
            let (first, end) = window(*w);
            assert!(first < t.len() as u32 && end as usize <= t.len(), "a window inside the table: {first}..{end}");
        }
    }

    #[test]
    fn every_address_finds_the_range_the_whole_table_gives() {
        for (i, n) in [1usize, 2, 3, 5, 17, 100, 600, 1023, 1024].into_iter().enumerate() {
            for gap_bits in [4, 16, 24, 30, 36] {
                check(&table(n, 0x9E37_79B9 + i as u64 * 77 + gap_bits, gap_bits), 5 + i as u64);
            }
        }
    }

    #[test]
    fn a_range_over_many_buckets_and_ranges_past_the_directory() {
        let g = 1u64 << 30;
        check(&[(g, 40 * g), (50 * g, 1), (70 * g, g), (90 * g, 0x1000), (512 * g, 512 * g), (u64::MAX - 0xfff, 0xff)], 3);
        // Exactly on a bucket's edge, and starting at 0.
        check(&[(0, 1 << 23), ((1 << 23) + 1, 5), (3 << 23, 1 << 23), (5 << 23, 1)], 4);
    }

    #[test]
    fn an_empty_table_names_no_entry() {
        let mut dir = vec![7; BUCKETS];
        write([], &mut dir);
        assert!(dir.iter().all(|w| *w == 0));
    }

    #[test]
    fn a_spread_like_a_live_load_takes_about_one_step() {
        // 600 ranges over 28 GiB.
        let mut next = rng(99);
        let mut bases: Vec<u64> = (0..600).map(|_| (next() % (28 << 30)) & !0xffff).collect();
        bases.sort_unstable();
        bases.dedup();
        let t: Vec<(u64, u64)> = bases.iter().map(|b| (*b, 0x8000)).collect();
        let mut dir = vec![0; BUCKETS];
        write(bases.iter().copied(), &mut dir);
        let steps: usize = t.iter().map(|r| search(&t, &dir, r.0 + 5).1).sum();
        assert!(steps * 10 < t.len() * 15, "{steps} steps over {} ranges", t.len());
        let t: Vec<(u64, u64)> = bases.iter().map(|b| (*b, 1 << PAGE_BITS)).collect();
        let mut cells = vec![0; BUCKETS * CELL_WORDS];
        write_cells(t.iter().copied(), &mut cells);
        let answered = t.iter().filter(|r| cell(&cells, r.0 + 5) == Some(r.0 + r.1)).count();
        assert!(answered * 10 > t.len() * 9, "{answered} of {} answered by one read", t.len());
    }
}
