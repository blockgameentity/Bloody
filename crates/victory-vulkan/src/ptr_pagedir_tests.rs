//! The page directory: never looser than the guard's table, incremental updates equal a
//! rebuild, and the header word's flags.

use super::*;
use crate::sanitize::ImportTable;

/// A small deterministic generator (no `rand` dependency).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Imports shaped like a run's: 4 KiB-aligned host imports of 4 KiB..1 MiB, 256 MiB
/// chunks, a few odd-sized heaps, clustered so they touch and overlap.
fn imports(r: &mut Lcg, n: usize) -> Vec<(u64, u64)> {
    (0..n)
        .map(|_| {
            let base = 0x5_0000_0000 + r.below(1 << 14) * 0x1000;
            let span = match r.below(10) {
                0 => 256 << 20,
                1 => 1 + r.below(0x30000),
                _ => (1 + r.below(256)) * 0x1000,
            };
            (base, span)
        })
        .collect()
}

/// An access the guard sees: near an import edge, inside one, or wild.
fn access(r: &mut Lcg, imports: &[(u64, u64)]) -> (u64, u64) {
    let span = [1u64, 2, 4, 8, 12, 16, 32, 64][r.below(8) as usize];
    let (b, s) = imports[r.below(imports.len() as u64) as usize];
    let addr = match r.below(6) {
        0 => b.wrapping_sub(r.below(128)),
        1 => (b + s).wrapping_sub(r.below(128)),
        2 => b + r.below(s.max(1)),
        3 => (b & !0xffff) + 0x10000 - r.below(64),
        4 => r.next() << r.below(24),
        _ => 0x5_0000_0000 + r.below(1 << 27),
    };
    (addr, span)
}

#[test]
fn the_directory_never_admits_what_the_table_refuses_nor_refuses_what_it_admits() {
    let mut r = Lcg(0x1234_5678);
    let (mut admit, mut refuse, mut scan) = (0u64, 0u64, 0u64);
    for round in 0..40 {
        let imps = imports(&mut r, 5 + round * 3);
        let table = ImportTable::of(imps.iter().copied());
        assert_eq!(table.dropped(), 0, "keep under the table's bound so both see every import");
        let ext = merged(imps.iter().copied());
        let words = build(&ext);
        let hw = header_word(0x1_0000_0000, &ext);
        for _ in 0..4000 {
            let (addr, span) = access(&mut r, &imps);
            let truth = table.contains(addr, span);
            match decide(&words, hw, addr, span) {
                Decision::Admit => {
                    admit += 1;
                    assert!(truth, "admitted {addr:#x}+{span} the table refuses");
                }
                Decision::Refuse => {
                    refuse += 1;
                    assert!(!truth, "refused {addr:#x}+{span} the table admits");
                }
                Decision::Scan => scan += 1,
            }
        }
    }
    // The directory decides most accesses alone; the scan is for edges and straddles.
    assert!(admit + refuse > 4 * scan, "admit {admit} refuse {refuse} scan {scan}");
}

#[test]
fn an_incremental_update_equals_a_rebuild() {
    let mut r = Lcg(99);
    let mut words = vec![0u32; PAGEDIR_WORDS];
    let mut header = [0u64; 32];
    // SAFETY: both buffers are live for the test and large enough.
    let mut dir = unsafe { PageDir::new(words.as_mut_ptr() as usize, 0x7_0000_0000, header.as_mut_ptr() as usize) };
    let mut live: Vec<(u64, u64)> = Vec::new();
    for step in 0..200 {
        if live.is_empty() || r.below(3) != 0 {
            let n = 1 + r.below(3) as usize;
            live.extend(imports(&mut r, n));
        } else {
            let at = r.below(live.len() as u64) as usize;
            live.swap_remove(at);
        }
        if step == 150 {
            live.push((SPAN - 0x2000, 0x10000)); // reaches past the coverage
        }
        if step == 170 {
            live.retain(|&(b, _)| b < SPAN - 0x2000);
        }
        dir.update(live.iter().copied());
        let ext = merged(live.iter().copied());
        assert!(words == build(&ext), "step {step}: the in-place words differ from a rebuild");
        let hw = u64::from_le(header[PAGEDIR_HEADER_AT as usize / 8]);
        assert_eq!(hw, header_word(0x7_0000_0000, &ext), "step {step}");
        assert_eq!(hw & PAGEDIR_COMPLETE != 0, !(150..170).contains(&step), "step {step}");
    }
}

#[test]
fn page_states_at_the_edges() {
    let p = 1u64 << PAGEDIR_PAGE_BITS;
    let ext = merged([(10 * p, 2 * p), (12 * p, p / 2), (20 * p + 4096, p)]);
    assert_eq!(ext, vec![(10 * p, 12 * p + p / 2), (20 * p + 4096, 21 * p + 4096)]);
    assert_eq!(page_state(&ext, 9), PAGE_NONE);
    assert_eq!(page_state(&ext, 10), PAGE_FULL);
    assert_eq!(page_state(&ext, 11), PAGE_FULL);
    assert_eq!(page_state(&ext, 12), PAGE_PARTIAL, "half a page");
    assert_eq!(page_state(&ext, 13), PAGE_NONE);
    assert_eq!(page_state(&ext, 20), PAGE_PARTIAL);
    assert_eq!(page_state(&ext, 21), PAGE_PARTIAL);
    assert_eq!(page_state(&ext, 22), PAGE_NONE);
    let hw = header_word(0x100, &ext);
    let words = build(&ext);
    assert_eq!(decide(&words, hw, 11 * p + 8, 4), Decision::Admit);
    assert_eq!(decide(&words, hw, 11 * p - 2, 4), Decision::Scan, "straddles pages 10 and 11");
    assert_eq!(decide(&words, hw, 13 * p, 4), Decision::Refuse);
    assert_eq!(decide(&words, hw, 12 * p, 4), Decision::Scan);
    assert_eq!(decide(&words, hw, u64::MAX - 1, 4), Decision::Refuse, "wraps: past the coverage, complete");
    assert_eq!(decide(&words, hw, 11 * p + p - 4, 4), Decision::Admit, "the last dword of a page");
    assert_eq!(decide(&words, hw, 11 * p + p - 3, 4), Decision::Scan, "one byte into the next page");
    assert_eq!(decide(&words, hw, 1 << 41, 4), Decision::Refuse, "complete: past the coverage");
    assert_eq!(decide(&words, hw & !PAGEDIR_COMPLETE, 1 << 41, 4), Decision::Scan);
    assert_eq!(decide(&words, 0, 11 * p, 4), Decision::Scan, "no directory published");
}

/// Applies `ranges` (words) mirror -> device, as the GPU runs a prologue's copy.
fn apply(device: &mut [u32], mirror: &[u32], ranges: &[std::ops::Range<usize>]) -> usize {
    ranges.iter().map(|r| {
        device[r.clone()].copy_from_slice(&mirror[r.clone()]);
        r.len()
    }).sum()
}

#[test]
fn staged_copies_bring_each_queue_up_to_the_last_publish_with_only_changed_words() {
    let mut r = Lcg(0xD1);
    let mut mirror = vec![0u32; PAGEDIR_WORDS];
    let mut header = [0u64; 32];
    // SAFETY: both buffers are live for the test and large enough.
    let mut dir = unsafe { PageDir::new(mirror.as_mut_ptr() as usize, 0x9_0000_0000, header.as_mut_ptr() as usize) };
    let mut pending = Pending::default();
    pending.add(0..PAGEDIR_WORDS);
    dir.stage = Some(Stage { mirror: ash::vk::Buffer::null(), device: ash::vk::Buffer::null(), pending });
    // The device buffer starts as garbage: no queue may read it before its first copy.
    let mut device = vec![0x5555_5555u32; PAGEDIR_WORDS];
    let mut live: Vec<(u64, u64)> = Vec::new();
    // A queue-0 copy recorded now whose execution the GPU puts after queue 1's newer copy.
    let mut late: Option<Vec<std::ops::Range<usize>>> = None;
    let mut since = [PAGEDIR_WORDS, PAGEDIR_WORDS];
    let (mut copied_total, mut written_total) = (0usize, 0usize);
    for step in 0..300 {
        if live.is_empty() || r.below(3) != 0 {
            let n = 1 + r.below(3) as usize;
            live.extend(imports(&mut r, n));
        } else {
            let at = r.below(live.len() as u64) as usize;
            live.swap_remove(at);
        }
        let written = dir.update(live.iter().copied());
        written_total += written;
        since.iter_mut().for_each(|s| *s += written);
        let want = build(&merged(live.iter().copied()));
        let q = r.below(2) as usize;
        if q == 0 {
            if let Some(old) = late.take() {
                // One queue runs its own copies in order: the late one lands first.
                apply(&mut device, &mirror, &old);
            }
        }
        let ranges = dir.stage.as_mut().unwrap().pending.take(q);
        let n: usize = ranges.iter().map(std::ops::Range::len).sum();
        // Only words some publish since this queue's last copy wrote (the first: all of them).
        assert!(n <= since[q], "step {step}: queue {q} copies {n} words, {} written since its last copy", since[q]);
        since[q] = 0;
        if q == 0 && step % 7 == 3 {
            late = Some(ranges);
            continue;
        }
        copied_total += apply(&mut device, &mirror, &ranges);
        if q == 1 {
            if let Some(old) = late.take() {
                // Across queues the old copy may run after the new one: it reads the mirror as
                // it is when it runs, so it writes the newest words, never older ones.
                apply(&mut device, &mirror, &old);
            }
        }
        assert!(device == want, "step {step}: queue {q} reads a directory other than the last publish");
    }
    // Two whole first copies, then a small fraction of the directory per publish.
    assert!(copied_total < 2 * PAGEDIR_WORDS + 4 * written_total, "copied {copied_total}, written {written_total}");
}

#[test]
fn a_staged_update_queues_exactly_the_written_words() {
    let mut mirror = vec![0u32; PAGEDIR_WORDS];
    let mut header = [0u64; 32];
    // SAFETY: both buffers are live for the test and large enough.
    let mut dir = unsafe { PageDir::new(mirror.as_mut_ptr() as usize, 0x9_0000_0000, header.as_mut_ptr() as usize) };
    dir.stage = Some(Stage { mirror: ash::vk::Buffer::null(), device: ash::vk::Buffer::null(), pending: Pending::default() });
    let p = 1u64 << PAGEDIR_PAGE_BITS;
    let written = dir.update([(0x5_0000_0000, 40 * p), (0x6_0000_0000 + 4096, p)]);
    let ranges = dir.stage.as_mut().unwrap().pending.take(0);
    assert_eq!(ranges.iter().map(std::ops::Range::len).sum::<usize>(), written);
    assert_eq!(written, 3 + 1, "40 pages = 3 words (16 pages each), the odd range one word");
    // Retiring the second import queues its word again (pages go NONE), nothing else.
    let written = dir.update([(0x5_0000_0000, 40 * p)]);
    assert_eq!(written, 1);
    assert_eq!(dir.stage.as_mut().unwrap().pending.take(1).len(), 2, "queue 1 still has both publishes, merged per range");
    assert_eq!(dir.stage.as_mut().unwrap().pending.take(0), vec![((0x6_0000_0000u64 >> 20) as usize)..((0x6_0000_0000u64 >> 20) as usize + 1)]);
}

#[test]
fn the_directory_is_four_mib_and_its_header_word_fits_the_guard_header() {
    assert_eq!(BYTES, 4 << 20);
    assert!(PAGEDIR_HEADER_AT as usize + 8 <= crate::sanitize_publish::HEADER_BYTES);
}

#[test]
fn two_pointer_changed_words_matches_reference_and_cursor_matches_word() {
    fn covered_ref(ranges: &[(u64, u64)], addr: u64) -> bool {
        let at = ranges.partition_point(|r| r.1 <= addr);
        ranges.get(at).is_some_and(|r| r.0 <= addr)
    }
    fn changed_words_ref(old: &[(u64, u64)], new: &[(u64, u64)]) -> Vec<std::ops::Range<usize>> {
        let mut cuts: Vec<u64> = old.iter().chain(new).flat_map(|r| [r.0, r.1]).collect();
        cuts.sort_unstable();
        cuts.dedup();
        let mut out: Vec<std::ops::Range<usize>> = Vec::new();
        for pair in cuts.windows(2) {
            let (x, y) = (pair[0], pair[1]);
            if covered_ref(old, x) == covered_ref(new, x) {
                continue;
            }
            let ws = words_of(x, y);
            if ws.is_empty() {
                continue;
            }
            match out.last_mut() {
                Some(last) if ws.start <= last.end => last.end = last.end.max(ws.end),
                _ => out.push(ws),
            }
        }
        out
    }

    let mut r = Lcg(0xCAFE_BABE);
    let mut old = merged(imports(&mut r, 25));
    for round in 0..80 {
        let mut raw = imports(&mut r, 20);
        if round % 5 == 0 {
            // Touching edges and ranges crossing SPAN.
            raw.push((SPAN - 0x4000, 0x1_0000));
            raw.push((0x5_0000_0000, 0x1000));
            raw.push((0x5_0000_1000, 0x2000));
        }
        let new = merged(raw);
        let got = changed_words(&old, &new);
        let want = changed_words_ref(&old, &new);
        assert_eq!(got, want, "round {round}");
        let mut cursor = 0usize;
        for span in &got {
            for w in span.clone() {
                assert_eq!(word_with_cursor(&new, w, &mut cursor), word(&new, w), "round {round} word {w}");
            }
        }
        old = new;
    }
}

#[test]
fn partial_to_partial_and_identical_updates_skip_writes_and_staged_copies() {
    let mut mirror = vec![0u32; PAGEDIR_WORDS];
    let mut header = [0u64; 32];
    // SAFETY: both buffers are live for the test and large enough.
    let mut dir = unsafe { PageDir::new(mirror.as_mut_ptr() as usize, 0x9_0000_0000, header.as_mut_ptr() as usize) };
    dir.stage = Some(Stage { mirror: ash::vk::Buffer::null(), device: ash::vk::Buffer::null(), pending: Pending::default() });
    let page = 0x5_0000_0000u64;
    let first = [(page, 0x1000)];
    assert_eq!(dir.update(first), 1);
    assert_eq!(dir.stage.as_mut().unwrap().pending.take(0).len(), 1);
    assert_eq!(dir.stage.as_mut().unwrap().pending.take(1).len(), 1);

    // Identical publish writes and queues nothing.
    assert_eq!(dir.update(first), 0);
    assert!(dir.stage.as_ref().unwrap().pending.is_empty(0));
    assert!(dir.stage.as_ref().unwrap().pending.is_empty(1));

    // Adding another 4 KiB import inside the same already-PARTIAL 64 KiB page keeps the
    // directory word identical, so neither mapped writes nor staged GPU copies/barriers occur.
    let both = [(page, 0x1000), (page + 0x4000, 0x1000)];
    assert_eq!(dir.update(both), 0);
    assert!(dir.stage.as_ref().unwrap().pending.is_empty(0));
    assert!(dir.stage.as_ref().unwrap().pending.is_empty(1));

    // Completing the rest of the 64 KiB page transitions PARTIAL -> FULL, writing & staging 1 word.
    let full = [(page, 1u64 << PAGEDIR_PAGE_BITS)];
    assert_eq!(dir.update(full), 1);
    let w = (page >> 20) as usize;
    assert_eq!(dir.stage.as_mut().unwrap().pending.take(0), vec![w..w + 1]);
}
