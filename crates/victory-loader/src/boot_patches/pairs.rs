//! +0x2473e20's pairwise page-overlap pass, done with an index instead of by
//! comparing every pair.
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1): it is handed `N`
//! entries of 24 bytes (`E`), each `[E+0]` pointing at the object's pointer
//! and `[E+8] >> 16` the count `M` of 64 KiB pages it needs. It gives each
//! entry its pages from a bitmap (the first half of the function), then, for
//! each entry `i`, lists the objects the entry must wait for or alias with
//! and hands the list to +0x146f230: first those `j < i` whose dependency
//! node names `i`'s object (left as the title's code), then every `j > i`
//! whose pages share one with `i`'s, in increasing `j`. That second part
//! compares every page of `i` with every page of every later `j`: O(N² M²),
//! 0.85 s of one guest thread at boot (2,265 of 2,999 samples a second at
//! +0x2474200..+0x24742ff, guest-3, before the loading screen's prompt).
//!
//! Here the second part is one host call per `i`: an index from page to the
//! entries holding it (built when `i` is 0, which every pass starts with)
//! answers it in the size of the overlap. The list is the same, in the same
//! order, so +0x146f230 is handed what the title's own loop would have made.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// `VICTORY_BOOT_PATCH_CHECK=1`: each entry's list is also made by the
/// title's own pairwise test, and a difference is logged (slow: the title's
/// O(N² M²) again).
pub static CHECK: AtomicBool = AtomicBool::new(false);
static CHECKED: AtomicU64 = AtomicU64::new(0);
static DIFFERED: AtomicU64 = AtomicU64::new(0);

/// One pass's index: for each page, the entries that hold it, ascending.
#[derive(Default)]
pub struct Index {
    /// `(page, entry)`, sorted by page then entry.
    by_page: Vec<(u64, u32)>,
    /// `stamp[j] == i + 1`: entry `j` is already listed for `i`.
    stamp: Vec<u32>,
    found: Vec<u32>,
}

impl Index {
    /// Indexes `pages[j]` for every entry `j`.
    pub fn build(&mut self, pages: &[&[u64]]) {
        self.by_page.clear();
        for (j, list) in pages.iter().enumerate() {
            self.by_page.extend(list.iter().map(|&p| (p, j as u32)));
        }
        self.by_page.sort_unstable();
        self.stamp.clear();
        self.stamp.resize(pages.len(), 0);
    }

    /// The entries after `i` that share a page with `i`'s pages, ascending:
    /// what the title's loop over `j > i` lists.
    pub fn after(&mut self, i: usize, mine: &[u64]) -> &[u32] {
        self.found.clear();
        let mark = i as u32 + 1;
        for &page in mine {
            let from = self.by_page.partition_point(|&(p, _)| p < page);
            for &(p, j) in &self.by_page[from..] {
                if p != page {
                    break;
                }
                if (j as usize) > i && self.stamp[j as usize] != mark {
                    self.stamp[j as usize] = mark;
                    self.found.push(j);
                }
            }
        }
        self.found.sort_unstable();
        &self.found
    }
}

/// The title's own test: does any page of `a` equal any of `b`? What
/// `VICTORY_BOOT_PATCH_CHECK=1` compares the index with, pass by pass.
fn overlap(a: &[u64], b: &[u64]) -> bool {
    a.iter().any(|x| b.contains(x))
}

thread_local! {
    /// The pass in progress on this thread: its frame and entries, and the
    /// index of them.
    static PASS: RefCell<(usize, usize, Index)> = RefCell::new((0, 0, Index::default()));
}

/// The 24-byte entry `j` of the array at `entries`: its page count.
///
/// # Safety
/// `entries` is the title's array, holding at least `j + 1` entries.
unsafe fn page_count(entries: usize, j: usize) -> usize {
    // SAFETY: the caller's array.
    (unsafe { ((entries + j * 24 + 8) as *const u32).read_unaligned() } >> 16) as usize
}

/// Entry `j`'s pages: `[frame+0x10]` is the array of per-entry page lists.
///
/// # Safety
/// The title's frame and array, as [`after`] is handed them.
unsafe fn pages_of<'a>(frame: usize, entries: usize, j: usize) -> &'a [u64] {
    // SAFETY: the caller's frame: `[rbp+0x10]` is the list array, filled for
    // every entry with pages before this pass starts.
    unsafe {
        let count = page_count(entries, j);
        if count == 0 {
            return &[];
        }
        let lists = *((frame + 0x10) as *const *const *const u64);
        std::slice::from_raw_parts(*lists.add(j), count)
    }
}

/// Called by the title in place of its loop over `j > i` (at +0x24741f2,
/// once `[rbp+8]` and `rsi` are set as the title sets them): appends the
/// objects of the entries after `i` sharing a page with it to the list at
/// `[frame+0x18]`, after the `count` already there, and returns the new
/// count. `frame` is the function's `rbp`; `[frame-8]` is `N`.
///
/// # Safety
/// Called only from the patched code, with the title's frame and entries.
pub unsafe extern "win64" fn after(frame: usize, i: u64, count: u32, entries: usize) -> u32 {
    let i = i as usize;
    // SAFETY: the title's frame, as the patched code hands it over.
    let n = unsafe { *((frame - 8) as *const u64) } as usize;
    // SAFETY: the same.
    let out = unsafe { *((frame + 0x18) as *const *mut u64) };
    PASS.with_borrow_mut(|(at_frame, at_entries, index)| {
        // Every pass starts at `i == 0`; a pass at the same frame and array
        // is still a new one there.
        if i == 0 || *at_frame != frame || *at_entries != entries {
            // SAFETY: the title's frame and entries.
            let all: Vec<&[u64]> = (0..n).map(|j| unsafe { pages_of(frame, entries, j) }).collect();
            index.build(&all);
            (*at_frame, *at_entries) = (frame, entries);
        }
        // SAFETY: the title's frame and entries.
        let mine = unsafe { pages_of(frame, entries, i) };
        let mut count = count as usize;
        let found = index.after(i, mine);
        if CHECK.load(Ordering::Relaxed) {
            // SAFETY: the title's frame and entries.
            let by_pairs: Vec<u32> =
                (i + 1..n).filter(|&j| overlap(mine, unsafe { pages_of(frame, entries, j) })).map(|j| j as u32).collect();
            CHECKED.fetch_add(1, Ordering::Relaxed);
            if by_pairs != found {
                let wrong = DIFFERED.fetch_add(1, Ordering::Relaxed) + 1;
                tracing::warn!(i, n, index = ?found, title = ?by_pairs, wrong, "boot patch pairs: the index and the title's loop differ");
            }
            if i + 1 == n {
                tracing::info!(
                    entries = n,
                    checked = CHECKED.load(Ordering::Relaxed),
                    differed = DIFFERED.load(Ordering::Relaxed),
                    "boot patch pairs: a pass checked against the title's loop"
                );
            }
        }
        for &j in found {
            // SAFETY: `[E+0]` points at the pointer to entry `j`'s object,
            // and the list has room for every entry (N words).
            unsafe {
                let object = **((entries + j as usize * 24) as *const *const u64);
                out.add(count).write(object);
            }
            count += 1;
        }
        count as u32
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title's loop, as written: for each `j > i`, any page in common.
    fn by_pairs(pages: &[&[u64]], i: usize) -> Vec<u32> {
        (i + 1..pages.len())
            .filter(|&j| overlap(pages[i], pages[j]))
            .map(|j| j as u32)
            .collect()
    }

    #[test]
    fn the_index_lists_what_the_pairs_do() {
        // Entries with no pages, with shared and private pages, and one
        // sharing several pages with another (listed once).
        let lists: Vec<Vec<u64>> = vec![
            vec![1, 2, 3],
            vec![],
            vec![3, 4],
            vec![9],
            vec![2, 3, 9],
            vec![4],
            vec![1],
            vec![],
            vec![7, 8],
            vec![8, 2],
        ];
        let pages: Vec<&[u64]> = lists.iter().map(Vec::as_slice).collect();
        let mut index = Index::default();
        index.build(&pages);
        for i in 0..pages.len() {
            assert_eq!(
                index.after(i, pages[i]),
                by_pairs(&pages, i).as_slice(),
                "entry {i}"
            );
        }
    }

    #[test]
    fn a_rebuilt_index_forgets_the_last_pass() {
        let first: Vec<&[u64]> = vec![&[1], &[1], &[1]];
        let second: Vec<&[u64]> = vec![&[1], &[2], &[1]];
        let mut index = Index::default();
        index.build(&first);
        assert_eq!(index.after(0, first[0]), [1, 2]);
        index.build(&second);
        assert_eq!(index.after(0, second[0]), [2]);
        assert_eq!(index.after(1, second[1]), [] as [u32; 0]);
    }

    /// Larger, pseudo-random passes: the same lists as the title's loop.
    #[test]
    fn random_passes_match() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..20 {
            let n = (next() % 120) as usize + 1;
            let lists: Vec<Vec<u64>> = (0..n)
                .map(|_| (0..next() % 6).map(|_| next() % 40).collect())
                .collect();
            let pages: Vec<&[u64]> = lists.iter().map(Vec::as_slice).collect();
            let mut index = Index::default();
            index.build(&pages);
            for i in 0..n {
                assert_eq!(index.after(i, pages[i]), by_pairs(&pages, i).as_slice());
            }
        }
    }

    /// The call the patched code makes, on a frame and array laid out as the
    /// title's: the objects appended after what the list held.
    #[test]
    fn the_call_appends_objects_in_the_titles_layout() {
        let lists: Vec<Vec<u64>> = vec![vec![5, 6], vec![7], vec![6], vec![5]];
        let objects: Vec<u64> = vec![0xa0, 0xa1, 0xa2, 0xa3];
        let holders: Vec<*const u64> = objects.iter().map(|o| o as *const u64).collect();
        let mut entries = vec![0u8; 24 * lists.len()];
        for (j, list) in lists.iter().enumerate() {
            entries[j * 24..j * 24 + 8].copy_from_slice(&(holders[j] as u64).to_le_bytes());
            entries[j * 24 + 8..j * 24 + 12]
                .copy_from_slice(&((list.len() as u32) << 16).to_le_bytes());
        }
        let list_ptrs: Vec<*const u64> = lists.iter().map(|l| l.as_ptr()).collect();
        let mut out = vec![0u64; lists.len()];
        out[0] = 0xff;
        // rbp-8: N; rbp+0x10: the page lists; rbp+0x18: the output list.
        let mut frame = [0u64; 8];
        frame[0] = lists.len() as u64;
        frame[3] = list_ptrs.as_ptr() as u64;
        frame[4] = out.as_mut_ptr() as u64;
        let rbp = &frame[1] as *const u64 as usize;
        // SAFETY: the frame and arrays above, laid out as the title's.
        let count = unsafe { after(rbp, 0, 1, entries.as_ptr() as usize) };
        assert_eq!(count, 3);
        assert_eq!(out[..3], [0xff, 0xa2, 0xa3]);
        // SAFETY: the same.
        assert_eq!(unsafe { after(rbp, 1, 0, entries.as_ptr() as usize) }, 0);
    }
}
