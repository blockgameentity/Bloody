//! The pointer guard's flat page table: how many bytes from a 64 KiB page's start stay inside its range, in one word.
//!
//! The guard asks "how far may an access starting here go" for every pointer a shader uses. The bucket directory
//! ([`crate::guard_dir`]) answers with one 16-byte read, but the shader still carries the two hot ranges in eight
//! registers, compares against them, decodes the cell and holds a copy of the search for marked buckets: ~45
//! machine instructions a lookup, 13-31 % of the longest path of the big kernels (2026-12-25, against
//! `VICTORY_PTR_CHECK=0`). This table has one `u32` for every page of the first 64 GiB of device addresses:
//!
//! `word = min(end of the page's range - start of the page, i32::MAX)`, 0 for a page no range covers from its start,
//! and `reach(addr) = max(word - addr % 64 KiB, 0)`, signed: `max(word, low) - low` is a saturating subtraction to
//! NVIDIA's compiler, which makes eight 64-bit instructions of it. An access more than 2 GiB past its pointer is refused.
//!
//! One word is the whole answer, so the table is changed in place: a reader sees a page's old word or its new one, never
//! a mix. That is the guarantee the rotating tables give: memory is freed only after a publish without its
//! range and the end of every submission issued before it (`remap::take_due`), so an old word names live memory.
//!
//! **The sparse window** (512 GiB of device addresses the VRAM tiles are bound into, `victory_vulkan::sparse_window`) lies past
//! the table's top: far too many pages for a word each, and it needs none. Its unbound pages read 0 and drop writes by
//! `residencyNonResidentStrict`, so an address in it reaches as far as any access goes. The header names it in one word
//! ([`window_word`]) and, the window starting on a 4 GiB boundary, the shader tests the address's high dword.
//!
//! A range that starts inside a page loses the bytes up to the next page (every import of a load is 64 KiB aligned; the
//! host says so when one is not), and any other range past 64 GiB is refused: safe for the device, but what it holds reads 0
//! (w274, 2026-12-25: without the window the world was gone and the load looked 31 % faster).

/// log2 of a page: 64 KiB.
pub const PAGE_BITS: u32 = 16;

/// The first high dword of an address past the table: 64 GiB.
pub const TOP_HIGH: u32 = 16;

/// Words of the table, one a page: 4 MiB.
pub const PAGES: usize = ((TOP_HIGH as u64) << (32 - PAGE_BITS)) as usize;

/// Byte offset of the table from the guard's header, whose address every parameter slice carries. The whole table is
/// within the 8 MiB a load instruction's immediate offset can name, or each lookup adds it in two instructions.
pub const AT: usize = 64 << 10;

/// Byte offset from the header of bytes that are never written and always 0, before the table: what a refused load reads
/// under `VICTORY_ZERO_REDIRECT`.
pub const ZEROS_AT: usize = 4 << 10;

/// Bytes of them.
pub const ZEROS_BYTES: usize = AT - ZEROS_AT;

const _: () = assert!(AT + PAGES * 4 <= 8 << 20);

/// Byte offset in the guard's header of the window's word, one `u64` ([`window_word`]).
pub const WINDOW_AT: usize = 56;

/// Bytes an access may go past its pointer: the table's words saturate there.
const REACH: u64 = 1 << 31;

/// The range the header's window word stands for: the largest one past the table's top that starts on a 4 GiB boundary, of
/// 8 GiB or more.
pub fn window(ranges: &[(u64, u64)]) -> Option<(u64, u64)> {
    let past = |&&(base, span): &&(u64, u64)| base >> 32 >= u64::from(TOP_HIGH) && base as u32 == 0 && span >= 8 << 30;
    ranges.iter().filter(past).max_by_key(|r| r.1).copied()
}

/// `base | highs` of [`window`], 0 for none: `addr` is in it when its high dword less the base's is below `highs`. Every
/// such address has [`REACH`] bytes of the range after it, so nothing else needs checking. One word, one store.
pub fn window_word(ranges: &[(u64, u64)]) -> u64 {
    window(ranges).map_or(0, |(base, span)| base | (span - REACH) >> 32)
}

/// The pages a range `base .. base + span` answers for: those it covers from their first byte on, below the table's top.
pub fn pages(base: u64, span: u64) -> std::ops::Range<usize> {
    let up = |a: u64| (a.div_ceil(1 << PAGE_BITS) as usize).min(PAGES);
    // Page 0 holds no range: an address below 64 KiB is never a pointer.
    let first = up(base).max(1);
    first..up(base.saturating_add(span)).max(first)
}

/// The word of page `page` in a range ending at `end`.
pub fn word(page: usize, end: u64) -> u32 {
    (end - ((page as u64) << PAGE_BITS)).min(i32::MAX as u64) as u32
}

/// Whether [`pages`] answers for every byte of the range.
pub fn whole(base: u64, span: u64) -> bool {
    base & ((1 << PAGE_BITS) - 1) == 0 && base >> PAGE_BITS != 0 && (base + span).div_ceil(1 << PAGE_BITS) <= PAGES as u64
}

/// Calls `put(page, word)` for every word that turns the table of `old` into the table of `new`, once a page and with its
/// final value: a page live before and after never reads 0 in between. Both lists are sorted, disjoint `(base, span)`.
pub fn update(old: &[(u64, u64)], new: &[(u64, u64)], mut put: impl FnMut(usize, u32)) {
    let (mut o, mut n) = (0, 0);
    // Pages below `done` are settled.
    let mut done = 0;
    while o < old.len() || n < new.len() {
        if o < old.len() && n < new.len() && old[o] == new[n] {
            // Unchanged; a dropped range that ended inside its first page never owned that page.
            done = done.max(pages(new[n].0, new[n].1).end);
            (o, n) = (o + 1, n + 1);
            continue;
        }
        let take_new = n < new.len() && (o >= old.len() || new[n].0 <= old[o].0);
        if take_new {
            let (base, span) = new[n];
            let own = pages(base, span);
            for page in own.clone() {
                put(page, word(page, base + span));
            }
            done = done.max(own.end);
            n += 1;
        } else {
            let own = pages(old[o].0, old[o].1);
            // Up to the next new range: its pages get its words.
            let stop = new.get(n).map_or(own.end, |r| own.end.min(pages(r.0, r.1).start));
            for page in own.start.max(done)..stop.max(own.start.max(done)) {
                put(page, 0);
            }
            done = done.max(stop);
            // What is left of it past that range is looked at again after it.
            if stop < own.end {
                let (base, span) = new[n];
                let next = pages(base, span);
                for page in next.clone() {
                    put(page, word(page, base + span));
                }
                done = done.max(next.end);
                n += 1;
            } else {
                o += 1;
            }
        }
    }
}

/// The reach of `addr` in `table` and the window of `word`, as the shader computes it.
pub fn reach(table: &[u32], word: u64, addr: u64) -> u32 {
    let (first, highs) = ((word >> 32) as u32, word as u32);
    let have = if addr >> 32 < u64::from(TOP_HIGH) {
        table[(addr >> PAGE_BITS) as usize]
    } else if ((addr >> 32) as u32).wrapping_sub(first) < highs {
        i32::MAX as u32
    } else {
        0
    };
    let low = addr as u32 & ((1 << PAGE_BITS) - 1);
    have.saturating_sub(low)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// Sorted, disjoint, never touching ranges on the 64 KiB grid, with some ends inside a page.
    fn ranges(next: &mut impl FnMut() -> u64, n: usize) -> Vec<(u64, u64)> {
        let (mut at, mut out) = (1 + next() % 40, Vec::new());
        for _ in 0..n {
            let pages = 1 + next() % 12;
            let short = if next() % 3 == 0 { 4096 * (next() % 16) } else { 0 };
            out.push((at << PAGE_BITS, (pages << PAGE_BITS) - short));
            at += pages + 1 + next() % 5;
        }
        out
    }

    fn fresh(ranges: &[(u64, u64)]) -> Vec<u32> {
        let mut t = vec![0; PAGES];
        update(&[], ranges, |p, w| t[p] = w);
        t
    }

    #[test]
    fn the_reach_is_the_distance_to_the_end_of_the_range() {
        let mut next = rng(7);
        for _ in 0..40 {
            let r = ranges(&mut next, 30);
            let t = fresh(&r);
            for _ in 0..4000 {
                let addr = next() % ((r[29].0 + r[29].1) + (1 << 18));
                let want = r.iter().find(|(b, s)| addr >= *b && addr < b + s).map_or(0, |(b, s)| b + s - addr);
                assert_eq!(u64::from(reach(&t, 0, addr)), want, "{addr:#x}");
            }
            assert!(r.iter().all(|&(b, s)| whole(b, s)));
        }
    }

    #[test]
    fn wide_high_and_low_addresses() {
        let six = 6u64 << 30;
        let t = fresh(&[(1 << 32, six), ((63 << 30), 1 << 30)]);
        assert_eq!(reach(&t, 0, 1 << 32), i32::MAX as u32, "saturated, not wrapped");
        assert_eq!(reach(&t, 0, (1 << 32) + six - 1), 1);
        assert_eq!(reach(&t, 0, (1 << 32) + six), 0);
        assert_eq!(reach(&t, 0, (64 << 30) - 4), 4);
        for a in [0, 8, 0xffff, 64 << 30, (1 << 48) | (1 << 32), 0x4549_5676_0000_0000 | 1 << 32, u64::MAX] {
            assert_eq!(reach(&t, 0, a), 0, "{a:#x}");
        }
        // Not on the grid, on page 0 or past the top: never looser than the range.
        for (b, s) in [(0x1_8000, 0x2_0000), (0x100, 0x3_0000), ((64 << 30) - (1 << 16), 1 << 17), (1 << 40, 1 << 20)] {
            assert!(!whole(b, s));
            let t = fresh(&[(b, s)]);
            for a in [b, b + 0x7fff, b + 0x8000, b + 0xffff, b + s - 1, b + s] {
                assert!(u64::from(reach(&t, 0, a)) <= (b + s).saturating_sub(a), "{a:#x}");
            }
        }
    }

    /// The live window (`sparse_window`): every address of its 512 GiB is admitted, none outside, and no admitted access
    /// leaves the buffer.
    #[test]
    fn the_sparse_window_is_one_word() {
        const PAD: u64 = crate::emit::SPARSE_PAD_BYTES;
        let (base, size) = (0x5f_0000_0000u64, crate::emit::SPARSE_WINDOW_BYTES);
        let low = (0x1_0000_0000, 0x10_0000);
        let ranges = [low, (base, size + PAD)];
        let (t, w) = (fresh(&ranges), window_word(&ranges));
        assert_eq!(w, base | 128);
        let mut next = rng(5);
        let edges = [base, base + 4, base + 0xf9c2_78d0, base + 0x73_bad7_fe68, base + size - 4];
        for a in edges.into_iter().chain((0..10_000).map(|_| base + next() % size)) {
            let r = u64::from(reach(&t, w, a));
            assert!(r >= (1 << 31) - (1 << 16) - 1, "{a:#x}");
            assert!(a + r <= base + size + PAD, "{a:#x}");
        }
        for a in [0, 8, 16 << 32, base - 1, base - 4, base - (1 << 32), base + size, base + size + PAD, 1 << 48 | base, u64::MAX] {
            assert_eq!(reach(&t, w, a), 0, "{a:#x}");
        }
        assert_eq!(reach(&t, w, low.0 + 16), 0x10_0000 - 16);
        // Without the pad the last 4 GiB are given up rather than run past; a small range past the top is no window.
        assert_eq!(window_word(&[(base, size)]), base | 127);
        assert_eq!((window_word(&[low, (base, 1 << 30)]), window_word(&[])), (0, 0));
        assert_eq!(window_word(&[(base - (1 << 25), size)]), 0, "not on a 4 GiB boundary");
    }

    #[test]
    fn an_update_in_place_is_the_fresh_table_and_never_blanks_a_live_page() {
        let mut next = rng(99);
        let mut old = Vec::new();
        let mut table = fresh(&old);
        for round in 0..600 {
            // Drop some, keep some, change some ends; now and then something entirely new.
            let new: Vec<(u64, u64)> = if round % 9 == 0 {
                ranges(&mut next, 25)
            } else {
                let mut all = ranges(&mut next, 25);
                all.extend(old.iter().filter(|_| next() % 4 != 0));
                all.sort_unstable();
                let mut merged: Vec<(u64, u64)> = Vec::new();
                for (b, s) in all {
                    match merged.last_mut() {
                        Some(l) if b <= l.0 + l.1 => l.1 = (l.0 + l.1).max(b + s) - l.0,
                        _ => merged.push((b, s)),
                    }
                }
                merged.truncate(60);
                merged
            };
            let want = fresh(&new);
            let mut seen = std::collections::BTreeSet::new();
            update(&old, &new, |p, w| {
                assert!(seen.insert(p), "page {p} is written once");
                assert_eq!(w, want[p], "with its final word");
                table[p] = w;
            });
            assert!(table == want, "round {round}");
            old = new;
        }
    }

    #[test]
    fn nothing_is_written_for_a_table_that_did_not_change() {
        let r = ranges(&mut rng(3), 40);
        update(&r, &r, |p, _| panic!("page {p}"));
        let mut grown = r.clone();
        grown.push((1 << 34, 1 << 20));
        let mut n = 0;
        update(&r, &grown, |_, _| n += 1);
        assert_eq!(n, 16);
    }
}
